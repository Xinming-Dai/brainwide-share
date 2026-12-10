import json
import multiprocessing
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

from src.constants import CONTINUOUS_BEHAVIOR, DISCRETE_BEHAVIOR
from src.data.collate import custom_collate_fn
from src.data.dataset import BaseDataset
from src.engine.inference import InferenceFactory
from src.utils.build import (
    build_model, check_run_config, load_checkpoint, load_vocab, read_regions,
    register_calibration_from_train, register_input_stats_from_train, resolve_session_ids,
)


def _eval_one_session(cfg, model, eid, input_mods, target_mods, val_metric, device, in_tag):
    """Evaluate one session on its own neuron layout (eval_recon assumes a single
    session's (B,T,N) ordering).  Writes results.npz + per_region_bps.json under
    ``<ckpt>/results/in_<tag>/<eid>/`` and returns ``(metrics, per_neuron)``."""
    dc = cfg.trainer.data
    # Spikes + trained modalities + requested inputs + PSTH covariates for viz.
    # ``eval_rows`` defaults to "trial": the test splits gained inter-trial (ITI)
    # rows on 2026-08-17, and scoring them together with the trial rows changes the
    # quantity — bits_per_spike derives its null from the mean rate of whatever
    # rows it is handed, so a pooled run moves the reference too and cannot be
    # compared against the cmp4 / cmp6 tables.
    dataset = BaseDataset(
        dataset_dir=cfg.data_path,
        partition=[f"test_{eid}"],
        selected_cols=sorted(set(cfg.data_streams) | set(input_mods)
                             | set(DISCRETE_BEHAVIOR) | set(CONTINUOUS_BEHAVIOR)),
        config=dc,
        row_filter=str(cfg.get("eval_rows", "trial")),
    )
    pad_args = (int(dc.max_time_len), int(dc.max_space_len), float(dc.pad_value))
    # Use a worker process only where workers are forked (Linux / HPC).  Under "spawn"
    # (macOS) the dataset and collate_fn must be pickled, and neither the open h5py
    # handles nor the lambda can be, so load in the main process there.
    num_workers = 1 if multiprocessing.get_start_method() == "fork" else 0
    loader = DataLoader(
        dataset=dataset,
        batch_size=int(dc.test_batch_size),
        shuffle=False,                       # single session -> batches are homogeneous
        num_workers=num_workers,
        persistent_workers=bool(dc.persistent_workers) and num_workers > 0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda batch: custom_collate_fn(batch, *pad_args),
    )
    factory = InferenceFactory(
        model=model, dataloader=loader, dataset=dataset, device=device,
        verbose=True, plot=cfg.save_plot, val_metric=val_metric,
    )
    save_dir = Path(cfg.checkpoint_path) / "results" / f"in_{in_tag}" / eid
    (save_dir / "figs").mkdir(parents=True, exist_ok=True)

    preds, targets, metrics, per_neuron = factory.eval_recon(
        input_mods=input_mods,
        target_mods=target_mods,
        save_path=save_dir / "figs",
        save_plot=cfg.save_plot,
        max_plot_neurons=cfg.get("max_plot_neurons", None),
        eval_mode=cfg.get("eval_mode", "encoding"),
    )
    np.savez(
        save_dir / "results.npz",
        preds=preds, targets=targets, metrics=metrics,
        neuron_index=per_neuron.get("index"),
        neuron_region=per_neuron.get("region"),
        neuron_uuid=per_neuron.get("uuid"),
        neuron_metric=per_neuron.get("metric"),
    )
    region_bps = {
        k.rsplit("/", 1)[-1].removesuffix("_metric"): v
        for k, v in metrics.items()
        if k.endswith("_metric") and k.rsplit("/", 1)[-1] not in ("mean_metric", "spikes_metric")
    }
    with open(save_dir / "per_region_bps.json", "w") as f:
        json.dump({
            "eid": eid, "per_region": region_bps,
            "mean": metrics.get("test/mean_metric"),
            "spikes": metrics.get("test/spikes_metric"),
            "input_mods": input_mods,
            "rows": str(cfg.get("eval_rows", "trial")),
            "n_rows": len(dataset),
        }, f, indent=2)
    return metrics, per_neuron


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:

    # session_id may be a single eid, a list, or "all" (every preprocessed test session).
    session_ids = resolve_session_ids(cfg.session_id, cfg.data_path, split="test")
    data_streams = list(cfg.data_streams)
    target_mods = list(cfg.target_mods)
    best_ckpt = Path(cfg.checkpoint_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open_dict(cfg):
        cfg.trainer.data.streams = data_streams
        cfg.trainer.data.test_partition = [f"test_{e}" for e in session_ids]

    # Warn (never rewrite) when this eval's config differs from how the checkpoint
    # was trained — objective, signature_source, spatial-readout shape and the rest
    # all load silently under strict=False, so a mismatch scores a different
    # quantity with no error.  Checked before the model is built so the warning
    # arrives before anything expensive.
    check_run_config(best_ckpt, cfg)

    # Build once; register calibration for EVERY eval session (each from its own
    # train split, keyed by eid) so the per-session decode can find its buffers.
    # Pin the checkpoint's snapshotted subject/session vocab when present so the
    # prefix-embedding ids match training, regardless of how the global txt files
    # have since grown; fall back to the live txt files for old checkpoints.
    region_list = read_regions() if "spikes" in data_streams else None
    vocab = load_vocab(best_ckpt)
    subjects, sessions = vocab if vocab is not None else (None, None)
    if vocab is None:
        print(f"[eval] no {best_ckpt}/vocab.json — using live subjects/sessions.txt "
              "(ok for single-vocab runs; risky if the txt files changed since training).")
    model = build_model(cfg, data_streams, device, region_list=region_list,
                        subjects=subjects, sessions=sessions)
    if model.region_embedding is not None:
        register_calibration_from_train(
            model=model,
            data_path=cfg.data_path,
            session_ids=session_ids,
            calib_batch_size=int(cfg.model.region_tokenizer.calib_batch_size),
            max_time_len=int(cfg.trainer.data.max_time_len),
        )
    # Recompute per-session feature stats from the TRAIN split (never test).  No-op
    # unless input normalization is on (model.input_norm / model.tcn.input_norm).
    register_input_stats_from_train(model, cfg, session_ids)
    if getattr(model, "param_dtype", None) is not None:
        model.to(dtype=model.param_dtype)
    load_checkpoint(model, best_ckpt, use_ensemble=cfg.use_ensemble, device=device)

    # Resolve behavior/video inputs to feed: any CLI subset (empty = all the model
    # was trained with).  Drop entries the checkpoint has no embedder for.
    available = set(model.input_modalities() if hasattr(model, "input_modalities")
                    else model.encoder_embeddings.keys())
    requested = list(cfg.input_mods) or sorted(available)
    unknown = [m for m in requested if m not in available]
    if unknown:
        print(f"[eval] WARNING: no embedder for {unknown}; dropping. Available: {sorted(available)}")
    input_mods = [m for m in requested if m in available]
    in_tag = "all" if set(input_mods) == available else ("-".join(input_mods) if input_mods else "none")
    eval_mode = cfg.get("eval_mode", "encoding")
    if eval_mode != "encoding":
        in_tag = f"{in_tag}_{eval_mode}"      # keep cross_region results in their own dir
    eval_rows = str(cfg.get("eval_rows", "trial"))
    if eval_rows != "trial":
        # Only the default (trial-only) keeps the historical path, so an ITI or
        # pooled run can never overwrite a directory holding trial-only numbers.
        in_tag = f"{in_tag}_rows-{eval_rows}"
    sig_src = cfg.model.region_tokenizer.get("signature_source", "calibration") \
        if "spikes" in data_streams else "n/a"
    print(f"[eval] sessions={len(session_ids)} | mode={eval_mode} | rows={eval_rows} | "
          f"signature_source={sig_src} | feeding inputs: {input_mods or '(none)'}")

    val_metric = OmegaConf.to_container(cfg.trainer.val_metric, resolve=True)

    # Per-session eval; aggregate per-region BPS by pooling neurons across sessions.
    region_to_metrics: dict[str, list[float]] = {}
    all_neuron_metrics: list[float] = []
    per_session_mean: dict[str, float] = {}
    for eid in session_ids:
        print(f"\n[eval] === session {eid} ===")
        metrics, per_neuron = _eval_one_session(
            cfg, model, eid, input_mods, target_mods, val_metric, device, in_tag,
        )
        per_session_mean[eid] = metrics.get("test/mean_metric")
        for region, m in zip(per_neuron.get("region", []), per_neuron.get("metric", [])):
            region_to_metrics.setdefault(str(region), []).append(float(m))
            all_neuron_metrics.append(float(m))
        print(f"[eval] {eid} mean BPS: {metrics.get('test/mean_metric', float('nan')):.4f} "
              f"| all-neurons: {metrics.get('test/spikes_metric', float('nan')):.4f}")

    # Cross-session summary (neuron-pooled per-region BPS).
    agg_region_bps = {r: float(np.nanmean(v)) for r, v in sorted(region_to_metrics.items())}
    region_mean = float(np.nanmean(list(agg_region_bps.values()))) if agg_region_bps else float("nan")
    neuron_mean = float(np.nanmean(all_neuron_metrics)) if all_neuron_metrics else float("nan")

    summary_dir = best_ckpt / "results" / f"in_{in_tag}"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / "summary.json", "w") as f:
        json.dump({
            "sessions": session_ids,
            "per_region": agg_region_bps,               # pooled over neurons across sessions
            "region_mean": region_mean,
            "spikes_mean": neuron_mean,
            "per_session_mean": per_session_mean,
            "input_mods": input_mods,
            "rows": eval_rows,
        }, f, indent=2)

    print(f"\nPer-region BPS (pooled over {len(session_ids)} session(s)):")
    for region, v in sorted(agg_region_bps.items()):
        print(f"  {region:<14s} {v:.4f}")
    print(f"  {'region-mean':<14s} {region_mean:.4f}")
    print(f"  {'all-neurons':<14s} {neuron_mean:.4f}")
    if len(session_ids) > 1:
        print("Per-session mean BPS:")
        for eid, v in per_session_mean.items():
            print(f"  {eid[:8]}..    {float('nan') if v is None else v:.4f}")


if __name__ == "__main__":
    main()
