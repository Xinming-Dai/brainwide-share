import yaml
import logging
from datetime import datetime
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, open_dict

from src.engine.trainer import Trainer
from src.utils.build import (
    build_model, read_regions, register_calibration_from_train,
    register_input_stats_from_train, resolve_session_ids,
)
from src.utils.checkpoint import initialize_model
from src.utils.logger import is_rank_0

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:

    # session_id may be a single eid, a list of eids, or "all" (every preprocessed
    # session).  Multi-session training is session-homogeneous-batched downstream.
    session_ids = resolve_session_ids(cfg.session_id, cfg.data_path, split="train")
    input_mods = list(cfg.input_mods)
    target_mods = list(cfg.target_mods)
    data_streams = list(cfg.data_streams)

    base_ckpt = Path(cfg.checkpoint_base or cfg.data_path) / "checkpoints"
    resume_state_dir = cfg.get("resume_state_dir", None)

    if resume_state_dir:
        # Opt-in resume: continue the run that owns resume_state_dir, writing new
        # checkpoints back into the same run dir.  Accept either the state dir
        # (<run>/last, has model.safetensors) or the run dir (use its last/).
        resume_path = Path(resume_state_dir)
        if (resume_path / "last").exists() and not (resume_path / "model.safetensors").exists():
            resume_path = resume_path / "last"
        if not (resume_path / "model.safetensors").exists():
            raise FileNotFoundError(
                f"resume_state_dir {resume_path} has no accelerate state (model.safetensors)."
            )
        run_ckpt = resume_path.parent
        run_id = run_ckpt.name
    elif cfg.get("run_name", None):
        # Explicit name override — keeps the run dir short when input_mods is long
        # (the auto name below joins every input modality and overflows 255 chars).
        run_id = str(cfg.run_name)
        run_ckpt = base_ckpt / run_id
        if run_ckpt.exists():
            run_id = f"{run_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            run_ckpt = base_ckpt / run_id
    else:
        in_str = "-".join(input_mods) if input_mods else "all"
        out_str = "-".join(target_mods) if target_mods else "all"
        sess_tag = session_ids[0][:5] if len(session_ids) == 1 else f"multi{len(session_ids)}"
        run_id = f"{sess_tag}_in_{in_str}_out_{out_str}"
        run_ckpt = base_ckpt / run_id
        if run_ckpt.exists():
            run_id = f"{run_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            run_ckpt = base_ckpt / run_id

    with open_dict(cfg):
        cfg.run_id = run_id
        cfg.log_path = cfg.log_path or str(Path(cfg.data_path) / "logs")
        cfg.checkpoint_path = str(run_ckpt)
        if resume_state_dir:
            cfg.resume_state_dir = str(resume_path)
        cfg.trainer.data.streams = data_streams
        cfg.trainer.data.train_partition = [f"train_{e}" for e in session_ids]
        cfg.trainer.data.val_partition = [f"val_{e}" for e in session_ids]
        cfg.trainer.data.test_partition = [f"test_{e}" for e in session_ids]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if is_rank_0():
        logger.info(f"Using device: {device}")

    # Guard the silent-garbage config: with no behavior/video streams and the
    # cross-region MAE off, the encoder sees only the [subject, session] prefix, so
    # the model can do no better than a PSTH and BPS collapses toward 0 — with no
    # error anywhere.  (configs/config.yaml defaults data_streams to [spikes], so
    # this is one forgotten flag away.)
    extras = [m for m in data_streams if m != "spikes"]
    if not extras and int(cfg.model.region_target_max) == 0:
        raise ValueError(
            "data_streams has no behavior/video modalities and model.region_target_max=0, "
            "so the model has no inputs at all (prefix-only -> PSTH predictor). Pass "
            "--mode encoding / --mode all (or set data_streams explicitly), or set "
            "model.region_target_max>0 for a spikes-only cross-region model."
        )

    region_list = read_regions() if "spikes" in data_streams else None
    model = build_model(cfg, data_streams, device, region_list=region_list)

    if model.region_embedding is not None:
        # Calibrate from every training session's train split (one buffer per
        # (session, region)).  Derive eids from the train partitions so this stays
        # correct as the session list grows.
        train_eids = [p.removeprefix("train_") for p in cfg.trainer.data.train_partition]
        register_calibration_from_train(
            model=model,
            data_path=cfg.data_path,
            session_ids=train_eids,
            calib_batch_size=int(cfg.model.region_tokenizer.calib_batch_size),
            max_time_len=int(cfg.trainer.data.max_time_len),
        )
    # Per-session train-split feature stats (upstream `norm_X`).  No-op unless
    # input normalization is on (model.input_norm / model.tcn.input_norm).
    register_input_stats_from_train(model, cfg, session_ids)

    tokenizer_ckpt_map: dict = {}
    if cfg.tokenizer_ckpt_map_path is not None:
        with open(cfg.tokenizer_ckpt_map_path) as f:
            tokenizer_ckpt_map = yaml.safe_load(f) or {}

    model = initialize_model(
        model=model,
        tokenizer_ckpt_map=tokenizer_ckpt_map,
        checkpoint_path=base_ckpt,
        session_id=session_ids[0],   # only used for the (opt-in) pretrained-tokenizer path
        data_streams=data_streams,
    )

    torch.cuda.empty_cache()
    Trainer(model=model, config=cfg).train()


if __name__ == "__main__":
    main()
