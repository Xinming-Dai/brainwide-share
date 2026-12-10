import os
import random
from functools import partial
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.collate import prepare_model_input, to_device
from src.data.dataset import BaseDataset
from src.engine.baseline import build_baseline_features
from src.utils.metrics import compute_bps_metrics, compute_r2_metrics
from src.utils.plotting import plot_each_dimension, plot_heatmap, viz_single_cell

# PSTH covariate layout for single-neuron eval plots (behaviors as covariates,
# not as targets — they're never predicted).
VAR_NAME2IDX = {"block": [1], "choice": [0], "wheel": [3], "reward": [2]}
VAR_VALUE2LABEL = {
    "block": {(0.2,): "p(left)=0.2", (0.5,): "p(left)=0.5", (0.8,): "p(left)=0.8"},
    "choice": {(-1.0,): "right", (1.0,): "left"},
    "reward": {(0.0,): "no reward", (1.0,): "reward"},
}
VAR_TASKLIST = ["block", "choice", "reward"]
VAR_BEHLIST: list[str] = []

_METRIC_FNS = {
    "bps": partial(compute_bps_metrics, population=False),
    "r2": compute_r2_metrics,
}


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.cpu().detach().to(torch.float32).numpy()


def _is_rank_0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _concat_nested(d: dict[str, dict[str, list[np.ndarray]]]) -> dict[str, dict[str, np.ndarray]]:
    """Concatenate each ``eid -> region -> [ (b, T, N_r) … ]`` list along trials."""
    return {
        eid: {r: np.concatenate(chunks, axis=0) for r, chunks in rmap.items()}
        for eid, rmap in d.items()
    }


def _gather_nested(d: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """All-gather per-``(eid, region)`` arrays across ranks and concat along trials.

    Under DDP each rank only sees its shard of the val set, so a session's trials
    are split across ranks; gathering lets each ``(session, region)`` BPS see all
    its trials.  Ranks are merged in rank order, so separately-gathered buffers
    that were accumulated in the same loop (model rates, targets, baseline rates)
    stay row-aligned.  No-op when not distributed.  Collective — call on every
    rank."""
    if not _is_distributed():
        return d
    gathered: list = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, d)
    merged: dict[str, dict[str, list[np.ndarray]]] = {}
    for part in gathered:
        for eid, rmap in (part or {}).items():
            for r, arr in rmap.items():
                merged.setdefault(eid, {}).setdefault(r, []).append(arr)
    return _concat_nested(merged)


def _subset_rows(
    rates_by: dict[str, dict[str, np.ndarray]],
    targets_by: dict[str, dict[str, np.ndarray]],
    flags_by: dict[str, dict[str, np.ndarray]],
    keep_trial: bool,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """Row-subset every ``(eid, region)`` buffer by the per-row trial flag.

    ``flags_by`` is accumulated and gathered alongside the rates in the same loop,
    so its rows line up one-for-one; a length mismatch means they don't, and that
    ``(eid, region)`` is dropped rather than silently mis-masked."""
    out_r: dict[str, dict[str, np.ndarray]] = {}
    out_t: dict[str, dict[str, np.ndarray]] = {}
    for eid, rmap in rates_by.items():
        for region, rate in rmap.items():
            flags = flags_by.get(eid, {}).get(region)
            if flags is None or len(flags) != len(rate):
                continue
            mask = flags.astype(bool)
            if not keep_trial:
                mask = ~mask
            if not mask.any():
                continue
            out_r.setdefault(eid, {})[region] = rate[mask]
            out_t.setdefault(eid, {})[region] = targets_by[eid][region][mask]
    return out_r, out_t


def _behavior_covariates(dataset) -> np.ndarray:
    """Stack per-trial choice/block/reward/wheel covariates for PSTH plots."""
    trials = list(dataset)
    cols = []
    for k in ["choice", "block", "reward", "wheel"]:
        arr = np.array([t[k] for t in trials])
        cols.append(arr.squeeze(-1) if k == "wheel" else arr.argmax(-1))
    return np.stack(cols, axis=-1)


class InferenceFactory:
    """Validation + test-time inference helper.  Only spike (region-name) targets
    are supported — the model returns log spike rates per region; this factory
    routes them through the "spikes" metric (BPS or R2) and produces figures."""

    def __init__(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        dataset: BaseDataset,
        device: torch.device,
        verbose: bool = True,
        plot: bool = False,
        val_metric: dict[str, str] | None = None,
    ) -> None:
        self.model = model.module if hasattr(model, "module") else model
        self.dataloader = dataloader
        self.dataset = dataset
        self.device = device
        self.verbose = verbose
        self.plot = plot
        self.metric_fn = _METRIC_FNS[(val_metric or {"spikes": "bps"})["spikes"]]
        # Optional Poisson-GLM behavior→spikes reference baselines (set by the
        # trainer after fitting on the train split) — one GLM **per session**,
        # keyed by eid, since each session has its own neuron columns.  Their
        # per-region BPS is logged alongside the model's as
        # ``{mode}/baseline/{region}_metric`` (same per-session-then-average
        # aggregation as the model).
        # eid -> {"trial": GLM, "non_trial": GLM} (a bare GLM is also accepted and
        # used for every row, which is what a split with only one regime yields).
        self.baselines: dict[str, object] = {}
        # Per-session feature ordering used to fit each GLM (eid -> extras list).
        # Sessions can expose different behavior/video subsets (e.g. no body cam),
        # so predict-time features must use the same per-session list the GLM was
        # fit on, or the design matrix width won't match ``PoissonGLMBaseline.W``.
        self.baseline_extras: dict[str, list[str]] = {}
        self.model.eval()
        self.model.to(self.device)

    def _active_regions(self, cluster_regions) -> list[str]:
        emb = self.model.region_embedding
        known = set(emb.region_list)
        return sorted(set(emb.get_region_to_indices(cluster_regions)).intersection(known))

    def _baseline_rates(self, glm, feats: torch.Tensor, flags: np.ndarray | None) -> np.ndarray:
        """GLM rates for a batch, each row predicted by ITS OWN regime's GLM.

        The baselines are fit per regime because BPS scores each row set against
        its own mean-rate null; mixing them at predict time would put the wrong
        intercept on half the rows and undo that.  Falls back to the single
        available GLM when a batch holds a regime that was never fit (or when the
        flags are absent, i.e. a pre-ITI dataset)."""
        if not isinstance(glm, dict):
            return _to_numpy(glm.predict(feats))
        if flags is None or len(glm) == 1:
            only = glm.get("trial") or next(iter(glm.values()))
            return _to_numpy(only.predict(feats))
        out: np.ndarray | None = None
        for kind, model in glm.items():
            mask = flags if kind == "trial" else ~flags
            if not mask.any():
                continue
            sel = torch.as_tensor(mask, device=feats.device)
            part = _to_numpy(model.predict(feats[sel]))
            if out is None:
                out = np.zeros((len(flags), *part.shape[1:]), dtype=part.dtype)
            out[mask] = part
        return out

    def _all_extras(self) -> list[str]:
        """Every input modality the model can be fed (incl. region-tokenized LFP)."""
        fn = getattr(self.model, "input_modalities", None)
        return fn() if fn is not None else sorted(self.model.encoder_embeddings.keys())

    def set_baseline(self, baselines: dict[str, object], extras_by_eid: dict[str, list[str]]) -> None:
        """Register the per-session GLM baselines (``eid -> {regime: GLM}``, or a
        bare GLM) and the per-session feature ordering each was fit on."""
        self.baselines = dict(baselines)
        self.baseline_extras = {k: list(v) for k, v in extras_by_eid.items()}

    def _region_means_over_sessions(
        self,
        rates_by: dict[str, dict[str, np.ndarray]],
        targets_by: dict[str, dict[str, np.ndarray]],
        mode: str,
        prefix: str = "",
    ) -> dict[str, float]:
        """Per-``(session, region)`` BPS, averaged over sessions for each region,
        then over regions for the mean.  Used for **both** the model (``prefix=""``)
        and the GLM baseline (``prefix="baseline/"``) with the identical metric_fn
        and aggregation, so the two are directly comparable."""
        per_region: dict[str, list[float]] = {}
        for eid, rmap in rates_by.items():
            for region, rate in rmap.items():
                per_region.setdefault(region, []).append(
                    self.metric_fn(rate, targets_by[eid][region])
                )
        out: dict[str, float] = {}
        region_means: list[float] = []
        for region, vals in sorted(per_region.items()):
            m = float(np.nanmean(vals))
            out[f"{mode}/{prefix}{region}_metric"] = m
            region_means.append(m)
        if region_means:
            out[f"{mode}/{prefix}mean_metric"] = float(np.nanmean(region_means))
        return out

    @torch.no_grad()
    def run(
        self,
        input_mods: list[str] | None = None,
        target_mods: list[str] | None = None,
        inference_mode: str = "val",
    ) -> dict[str, float]:
        """Per-region BPS from a single forward: the model reconstructs every
        scored region from the given behavior/video inputs (all extras by
        default).  Multi-session safe: predictions/targets are bucketed by
        ``(eid, region)`` so BPS is computed once per session over all its trials,
        then averaged across sessions for each region (and over regions for the
        mean).  When per-session GLM baselines are set, their BPS is computed the
        **same way** and logged as ``{mode}/baseline/{region}_metric`` (+ mean).

        ``{mode}/{region}_metric`` reflects the model's **operating mode**: when it
        was trained with the region-side MAE (``model.region_target_max > 0``), each
        region is scored leave-one-region-out — the encoder sees all behavior/video
        **plus every other active region's spikes** as context (R forwards/batch).
        When ``region_target_max == 0`` it is the pure-encoding single forward
        (behavior/video → all regions).  Either way there is one ``val/{region}``
        curve.  The GLM baseline stays behavior/video-only as a fixed reference."""
        if not input_mods:
            input_mods = self._all_extras()

        # eid -> region -> [ (b, T, N_r) … ].  Keying by eid keeps N_r constant
        # within each buffer, so concatenation never mixes sessions' neuron sets.
        model_rates: dict[str, dict[str, list[np.ndarray]]] = {}
        target_buf: dict[str, dict[str, list[np.ndarray]]] = {}
        base_rates: dict[str, dict[str, list[np.ndarray]]] = {}
        # Per-row trial/ITI flags, buffered per (eid, region) exactly where the
        # rates are, so the two stay row-aligned through concat + all_gather even
        # when a region is missing from some batch.
        flag_buf: dict[str, dict[str, list[np.ndarray]]] = {}

        # When the model was trained with the region-side MAE (region_target_max
        # > 0) and the spike encoder exists, ``val/{region}`` is scored in the
        # model's actual operating mode: leave-one-region-out, feeding every other
        # active region's spikes as context (R forwards/batch).  A model attribute,
        # so it's identical across ranks and the post-loop gather stays collective.
        cross_region = (
            self.model.region_target_max > 0
            and self.model.region_embedding is not None
            and self.model.region_embedding.supports_region_context()
        )

        self.model.eval()
        total_loss = torch.tensor(0.0, device=self.device)
        normalizer = torch.tensor(0.0, device=self.device)

        for batch in tqdm(self.dataloader, disable=not self.verbose):
            batch = to_device(batch, self.device)
            mod_dict = prepare_model_input(batch)
            eid = self.model._batch_eid(mod_dict["spikes"])              # session-homogeneous batch
            cluster_regions = mod_dict["spikes"]["cluster_regions"]
            # Absent for datasets built from pre-ITI h5s -> no split is logged.
            flags = (batch["is_trial"].detach().cpu().numpy().astype(bool)
                     if "is_trial" in batch else None)
            active = self._active_regions(cluster_regions)
            pool = [r for r in (target_mods or active) if r in active]

            # GLM baseline rates (behavior/video only) — a fixed reference,
            # independent of the model's scoring mode.
            glm = self.baselines.get(eid)
            glm_rates = None
            if glm is not None:
                feats = build_baseline_features(mod_dict, self.baseline_extras[eid])
                glm_rates = self._baseline_rates(glm, feats, flags)      # (B, T, N)
            r2i = self.model.region_embedding.get_region_to_indices(cluster_regions)

            # Per-region (pred, target).  Cross-region mode scores each region
            # leave-one-out — the encoder also sees every OTHER active region's
            # spikes (never the held-out region's) — so one forward per region.
            # Otherwise a single encoding forward predicts all regions at once.
            # Fall back to encoding when <2 active (no context region available).
            if cross_region and len(active) >= 2:
                region_outs = {}
                for region in pool:
                    ctx = [r for r in active if r != region]
                    out = self.model.generate(
                        mod_dict=mod_dict, input_mods=input_mods,
                        target_mods=[region], context_mods=ctx,
                    )
                    total_loss += out.loss
                    normalizer += out.n_examples
                    region_outs[region] = out
            else:
                shared = self.model.generate(
                    mod_dict=mod_dict, input_mods=input_mods, target_mods=pool or None,
                )
                total_loss += shared.loss
                normalizer += shared.n_examples
                region_outs = {region: shared for region in pool}

            for region in pool:
                out = region_outs.get(region)
                if out is None or region not in out.mod_preds:
                    continue
                model_rates.setdefault(eid, {}).setdefault(region, []).append(
                    _to_numpy(out.mod_preds[region].exp())               # log -> rate
                )
                target_buf.setdefault(eid, {}).setdefault(region, []).append(
                    _to_numpy(out.mod_targets[region])
                )
                if glm_rates is not None:
                    base_rates.setdefault(eid, {}).setdefault(region, []).append(
                        glm_rates[..., r2i[region]]
                    )
                if flags is not None:
                    flag_buf.setdefault(eid, {}).setdefault(region, []).append(flags)

        if _is_distributed():
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(normalizer, op=dist.ReduceOp.SUM)
            total_loss /= dist.get_world_size()
            normalizer /= dist.get_world_size()

        # Concat this rank's trials per (eid, region), then gather across ranks so
        # each session's BPS sees all its trials.  Collectives — every rank calls.
        model_rates = _gather_nested(_concat_nested(model_rates))
        target_buf = _gather_nested(_concat_nested(target_buf))
        base_rates = _gather_nested(_concat_nested(base_rates))
        flag_buf = _gather_nested(_concat_nested(flag_buf))

        metrics: dict[str, float] = {}
        if _is_rank_0():
            metrics[f"{inference_mode}/total_loss"] = total_loss.item()
            metrics[f"{inference_mode}/normalized_total_loss"] = (total_loss / normalizer).item()
            # Per-(session, region) BPS -> per-region mean over sessions -> global mean.
            metrics.update(self._region_means_over_sessions(model_rates, target_buf, inference_mode))
            # Baseline in a separate ``baseline/`` namespace (same aggregation) so
            # it overlays the model's curves in wandb without affecting them.
            if base_rates:
                metrics.update(self._region_means_over_sessions(
                    base_rates, target_buf, inference_mode, prefix="baseline/"))
            # Trial vs non-trial (ITI) split of the SAME predictions.  Only the two
            # means are logged — per-region stays combined, or every region curve
            # triples.  These do NOT decompose the combined number: bits_per_spike
            # builds its null from the mean rate of the rows it is handed, so each
            # subset is scored against its own null.  ``{mode}/trial/mean_metric``
            # is therefore the one comparable to the pre-ITI runs.
            for name, keep_trial in (("trial", True), ("nontrial", False)):
                for rates, pre in ((model_rates, ""), (base_rates, "baseline/")):
                    if not rates:
                        continue
                    sub_rates, sub_targets = _subset_rows(
                        rates, target_buf, flag_buf, keep_trial)
                    if not sub_rates:
                        continue
                    split = self._region_means_over_sessions(
                        sub_rates, sub_targets, inference_mode, prefix=f"{pre}{name}/")
                    key = f"{inference_mode}/{pre}{name}/mean_metric"
                    if key in split:
                        metrics[key] = split[key]
            # Figures from a single randomly-sampled session (its regions share one
            # neuron set, so the per-region concatenation is well-defined).
            if self.plot and model_rates:
                plot_eid = random.choice(sorted(model_rates))
                self.plot_figures = self._plot(
                    model_rates[plot_eid],
                    {r: target_buf[plot_eid][r] for r in model_rates[plot_eid]},
                    f"{inference_mode}:{plot_eid[:8]}",
                )
        return metrics

    @torch.no_grad()
    def eval_recon(
        self,
        input_mods: list[str] | None = None,
        target_mods: list[str] | None = None,
        save_path: Path | str = "./figs",
        save_plot: bool = False,
        inference_mode: str = "test",
        max_plot_neurons: int | None = None,
        eval_mode: str = "encoding",
    ) -> tuple:
        """Full-dataset reconstruction: per-region predictions scattered back to
        the original ``(B, T, N)`` neuron layout, with per-region + per-neuron BPS.

        ``eval_mode`` selects what the encoder sees:
          * ``"encoding"`` (default): behavior/video only → all scored regions in
            one forward per batch (the training/val protocol).
          * ``"cross_region"``: leave-one-region-out — for each scored region, one
            forward feeds behavior/video **plus every other active region's spikes**
            as context and predicts only that held-out region (R forwards per batch).

        Each region's predictions are scattered into the full (B, T, N) slot.
        Returns ``(preds, targets, metrics, per_neuron)`` where ``metrics`` carries
        ``{mode}/{region}_metric`` (per region), ``{mode}/mean_metric`` (mean over
        regions) and ``{mode}/spikes_metric`` (mean over scored neurons);
        ``per_neuron`` is a dict of aligned ``index / region / uuid / metric`` arrays.
        """
        if not input_mods:
            input_mods = self._all_extras()
        if eval_mode not in ("encoding", "cross_region"):
            raise ValueError(f"Unknown eval_mode {eval_mode!r} (encoding | cross_region).")
        if eval_mode == "cross_region" and not self.model.region_embedding.supports_region_context():
            raise RuntimeError("eval_mode='cross_region' needs readout_type='cross_attn'.")
        self.model.eval()

        brain_regions = list(self.dataset[0]["cluster_regions"])
        uuids = self.dataset[0]["uuids"]
        N = len(brain_regions)
        # When target_mods is empty, every region present in the dataset is
        # scored (full reconstruction).
        scoring_regions = list(target_mods) if target_mods else self._active_regions(brain_regions)
        target_mask = np.array([r in set(scoring_regions) for r in brain_regions], dtype=bool)

        preds_list, targets_list = [], []
        for batch in tqdm(self.dataloader, desc="eval spikes", disable=not self.verbose):
            batch = to_device(batch, self.device)
            mod_dict = prepare_model_input(batch)
            cluster_regions = mod_dict["spikes"]["cluster_regions"]
            active = self._active_regions(cluster_regions)
            pool = [r for r in scoring_regions if r in active]
            B, T = mod_dict["spikes"]["spikes"].shape[:2]

            full_pred = torch.full((B, T, N), 1e-9, device=self.device, dtype=torch.float32)
            full_target = torch.full((B, T, N), 1e-9, device=self.device, dtype=torch.float32)
            # One forward in encoding mode; per-region leave-one-out forwards in
            # cross_region mode.  Either way, ``outs`` maps region -> the output
            # that holds that region's prediction.
            outs: dict[str, object] = {}
            if eval_mode == "cross_region":
                for region in pool:
                    ctx = [r for r in active if r != region]
                    outs[region] = self.model.generate(
                        mod_dict=mod_dict, input_mods=input_mods,
                        target_mods=[region], context_mods=ctx,
                    )
            else:
                shared = self.model.generate(
                    mod_dict=mod_dict, input_mods=input_mods, target_mods=pool or None,
                )
                outs = {region: shared for region in pool}
            if not _is_rank_0():
                continue
            for region in pool:
                out = outs[region]
                if region not in out.mod_preds:
                    continue
                idx = out.mod_shape_info[region]["r2i"]
                full_pred[:, :, idx] = out.mod_preds[region].exp().float()
                full_target[:, :, idx] = out.mod_targets[region].float()
            preds_list.append(_to_numpy(full_pred))
            targets_list.append(_to_numpy(full_target))

        preds = np.concatenate(preds_list, axis=0)
        targets = np.concatenate(targets_list, axis=0)

        metrics: dict[str, float] = {}
        per_neuron: dict[str, np.ndarray] = {}
        if _is_rank_0():
            # Per-neuron BPS for every scored neuron, tagged with its region.
            scored_idx = np.where(target_mask)[0]
            neuron_metrics, neuron_regions, neuron_uuids = [], [], []
            region_bps: dict[str, list[float]] = {}
            for i in tqdm(scored_idx, desc="compute metric"):
                bps = self.metric_fn(preds[..., [i]], targets[..., [i]])
                region = brain_regions[i]
                neuron_metrics.append(bps)
                neuron_regions.append(region)
                neuron_uuids.append(uuids[i])
                region_bps.setdefault(region, []).append(bps)

            for region, vals in sorted(region_bps.items()):
                metrics[f"{inference_mode}/{region}_metric"] = float(np.nanmean(vals))
            region_means = [metrics[f"{inference_mode}/{r}_metric"] for r in sorted(region_bps)]
            if region_means:
                metrics[f"{inference_mode}/mean_metric"] = float(np.nanmean(region_means))
            metrics[f"{inference_mode}/spikes_metric"] = float(np.nanmean(neuron_metrics)) if neuron_metrics else float("nan")

            per_neuron = {
                "index": np.asarray(scored_idx),
                "region": np.asarray(neuron_regions),
                "uuid": np.asarray(neuron_uuids),
                "metric": np.asarray(neuron_metrics, dtype=float),
            }

            if save_plot:
                self._plot_single_neuron(
                    targets, preds, _behavior_covariates(self.dataset),
                    uuids, brain_regions, save_path,
                    neuron_idx=scored_idx, max_neurons=max_plot_neurons,
                )

        return preds, targets, metrics, per_neuron

    def _plot(
        self,
        mod_preds: dict[str, np.ndarray],
        mod_targets: dict[str, np.ndarray],
        tag: str = "",
    ) -> dict[str, list[plt.Figure]]:
        """Per-target: heatmap of mean target vs prediction + top-5 firing-units plot."""
        figures: dict[str, list[plt.Figure]] = {}
        for region, preds in mod_preds.items():
            targets = mod_targets[region]
            title = f"{region} ({tag})" if tag else region
            top = np.argsort(np.sum(targets, axis=1).mean(axis=0))[-5:]
            figures[region] = [
                plot_heatmap(targets.mean(0), preds.mean(0), modality=region, title=title),
                plot_each_dimension(
                    targets[..., top].mean(0), preds[..., top].mean(0),
                    compute_metrics_fn={"spikes": self.metric_fn},
                    modality="spikes", title=title,
                ),
            ]
        return figures

    def _plot_single_neuron(self, y, y_pred, X, uuids, brain_regions, save_path,
                            neuron_idx=None, max_neurons: int | None = None):
        """PSTH-style single-cell viz; only runs when ``eval_recon(save_plot=True)``.

        ``neuron_idx`` (default all columns) selects which neurons to plot — pass
        the scored-neuron indices to skip unscored filler.  ``max_neurons`` caps
        the count (per-neuron spectral clustering is slow).  PNGs are written to
        per-region subfolders under ``save_path``.
        """
        idxs = np.arange(y.shape[-1]) if neuron_idx is None else np.asarray(neuron_idx)
        if max_neurons is not None:
            idxs = idxs[:int(max_neurons)]
        os.makedirs(save_path, exist_ok=True)
        for i in tqdm(idxs, desc="plot single neuron"):
            region = brain_regions[i]
            region_dir = os.path.join(save_path, str(region).replace("/", "-"))
            os.makedirs(region_dir, exist_ok=True)
            viz_single_cell(
                X, y[..., i], y_pred[..., i],
                VAR_NAME2IDX, VAR_TASKLIST, VAR_VALUE2LABEL, VAR_BEHLIST,
                "task", [20], "y_pred",
                neuron_idx=uuids[i][:8], neuron_region=region,
                method="causal", save_path=region_dir, save_plot=True,
            )
