import json
import logging
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file as load_safetensors

from src.config import ModelConfig, RegionTokenizerConfig
from src.constants import (
    ALLEN_EYE_FLAG_MODS,
    EPHYS_N_FEATURES,
    LFP_MODS,
    LITPOSE_CONF_MODS,
    LITPOSE_GATE_MODS,
    MM_CONF_MODS,
    MERFISH_N_FEATURES,
    PIXEL_H,
    PIXEL_MODS,
    PIXEL_W,
)
from src.models.brainwide import BrainWide
from src.models.embedder import BehaviorEmbedder, ProbeEmbedder, RegionSpikeEmbedding
from src.utils.checkpoint import model_ensembling


logger = logging.getLogger(__name__)

_NEURAL_DIR = Path(__file__).parent.parent / "datasets" / "neural"


def _vocab_dir() -> Path:
    """Where regions/subjects/sessions.txt are read from: ``$BRAINWIDE_VOCAB_DIR`` when set (the Mighty
    Mouse paper keeps its own under ``$MM_DATA_ROOT/vocab``), else the repo's ``datasets/neural``."""
    d = os.environ.get("BRAINWIDE_VOCAB_DIR")
    return Path(d) if d else _NEURAL_DIR

# Brain-wide Gaussian-splat anchor atlas (tier 2 of the spatial readout), built by
# src/datasets/ephys/precompute_gs_anchors.py.  Relative to `data_path`.
_GS_ANCHOR_PATH = Path("ephys") / "gs_anchors.npz"


def _read_txt(path: Path) -> list[str]:
    """Read one entry per line, skipping blanks and ``#``-prefixed comments."""
    with open(path) as f:
        return [s for line in f
                if (s := line.strip()) and not s.startswith("#")]


def read_regions() -> list[str]:
    return _read_txt(_vocab_dir() / "regions.txt")


def read_subjects() -> list[str]:
    return _read_txt(_vocab_dir() / "subjects.txt")


def read_sessions() -> list[str]:
    return _read_txt(_vocab_dir() / "sessions.txt")


# --- Per-checkpoint subject/session vocab -------------------------------------
# The [subject, session] prefix embeddings are indexed by *position* in the
# ordered vocab the model was built with (datasets/neural/{subjects,sessions}.txt
# at train time).  Those global files grow/reorder as new sessions are
# preprocessed, which silently shifts every id and breaks loading an old
# multi-session checkpoint.  So we snapshot the exact ordered vocab next to each
# checkpoint and reload it at eval, instead of trusting the live txt files.
_VOCAB_FILE = "vocab.json"
_RUN_CONFIG_FILE = "run_config.json"


def save_vocab(ckpt_dir: str | Path, model: BrainWide) -> None:
    """Write the model's ordered subject/session vocab into ``ckpt_dir`` so eval
    can rebuild the identical id mapping.  Dict keys are insertion-ordered, so
    ``list(...)`` recovers the exact vocab order each embedding row maps to."""
    payload = {
        "subjects": list(model.subject_to_id),
        "sessions": list(model.session_to_id),
    }
    with open(Path(ckpt_dir) / _VOCAB_FILE, "w") as f:
        json.dump(payload, f, indent=2)


def load_vocab(ckpt_dir: str | Path) -> tuple[list[str], list[str]] | None:
    """Return ``(subjects, sessions)`` snapshotted next to a checkpoint, or
    ``None`` when absent (old checkpoints / non-checkpoint dirs).  Looks in
    ``ckpt_dir`` then its parent (covers ``--checkpoint_path <run>/best`` whether
    the snapshot sits in ``best/`` or the run root)."""
    for cand in (Path(ckpt_dir), Path(ckpt_dir).parent):
        path = cand / _VOCAB_FILE
        if path.is_file():
            with open(path) as f:
                payload = json.load(f)
            return list(payload.get("subjects", [])), list(payload.get("sessions", []))
    return None


#: Config keys that change WHAT a checkpoint computes rather than how it is run.
#: A mismatch between training and eval is silent — the state dict loads either
#: way — so these are snapshotted next to the weights and compared.
_RUN_CONFIG_KEYS = (
    "model.arch",
    "model.tcn.input_clip",
    "model.tcn.likelihood_gate",
    "model.rrr.n_comp",
    "model.rrr.l2",
    "model.rrr.dtype",
    "model.cnn.channels",
    "model.cnn.pool",
    "model.cnn.neighbor_frames",
    "model.cnn.head",
    "model.cnn.pixel_norm",
    "model.cnn.objective",
    "model.objective",
    "model.input_norm",
    "model.model_dim",
    "model.inter_size",
    "model.encoder_depth",
    "model.decoder_depth",
    "model.num_heads",
    "model.region_target_max",
    "model.use_spatial_field",
    "model.aux_parcel_mean",
    "model.use_identity_tokens",
    "model.region_tokenizer.signature_source",
    "model.region_tokenizer.zero_init_readout",
    "model.region_tokenizer.hidden_dim",
    "model.region_tokenizer.calib_batch_size",
    "model.region_tokenizer.num_anchors",
    "model.region_tokenizer.num_ctx_tokens",
    "model.region_tokenizer.locate_layers",
    "model.region_tokenizer.identify_layers",
    "model.region_tokenizer.gs_code_dim",
    "model.region_tokenizer.anchor_code_scale",
    "model.lfp_tokens",
    "model.lfp_exclude_target",
    "model.lfp_exclude_buffer_um",
    "model.spike_context",
    # trainer.data.non_trial_ratio is deliberately NOT here: it decided the row
    # draw for the input-norm stats, but those buffers are persistent now, so eval
    # loads training's values and the knob no longer changes anything at eval.
    # Warning about a key that cannot affect the result only teaches people to
    # ignore the warning.
)


def save_run_config(ckpt_dir: str | Path, cfg: DictConfig) -> None:
    """Snapshot the fully resolved run config next to the weights.

    ``vocab.json`` pins the subject/session ordering; this pins everything else
    that decides what the checkpoint MEANS.  The objective is the canonical case:
    it is not recoverable from the state dict (the difference is buffers plus how
    the head's output is interpreted), so a pre-2026-08-08 poisson checkpoint
    evaluated under the mse default silently scores the wrong quantity with no
    error.  Written by every checkpoint save, so a resumed run refreshes it."""
    payload = OmegaConf.to_container(cfg, resolve=True)
    with open(Path(ckpt_dir) / _RUN_CONFIG_FILE, "w") as f:
        json.dump(payload, f, indent=2, default=str)


def load_run_config(ckpt_dir: str | Path) -> dict | None:
    """The snapshotted run config, or None for checkpoints written without one.
    Looks in ``ckpt_dir`` then its parent, like ``load_vocab``."""
    for cand in (Path(ckpt_dir), Path(ckpt_dir).parent):
        path = cand / _RUN_CONFIG_FILE
        if path.is_file():
            with open(path) as f:
                return json.load(f)
    return None


def check_run_config(ckpt_dir: str | Path, cfg: DictConfig) -> list[tuple[str, object, object]]:
    """Warn when eval's config disagrees with how the checkpoint was TRAINED.

    Returns the ``(key, trained, now)`` mismatches (empty when they agree or no
    snapshot exists).  Warn-only by design: the command you typed stays
    authoritative, so this reports rather than silently rewriting your run."""
    trained = load_run_config(ckpt_dir)
    if trained is None:
        print(f"[eval] no {_RUN_CONFIG_FILE} next to {ckpt_dir} — cannot verify this "
              "checkpoint's training config. Checkpoints written before 2026-08-22 have "
              "none; for those, --objective / --signature / --spatial_field must match "
              "training by hand.")
        return []

    def _get(d, dotted):
        cur = d
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return "<absent>"
            cur = cur[part]
        return cur

    live = OmegaConf.to_container(cfg, resolve=True)
    diffs = [(k, _get(trained, k), _get(live, k)) for k in _RUN_CONFIG_KEYS
             if _get(trained, k) != _get(live, k)]
    if diffs:
        print(f"[eval] WARNING: {len(diffs)} config key(s) differ from how this checkpoint "
              "was trained — eval runs as YOU asked, which may score a different quantity:")
        for k, was, now in diffs:
            print(f"    {k}: trained={was!r} -> now={now!r}")
    return diffs


def discover_sessions(data_path: str | Path, split: str = "train") -> list[str]:
    """Sorted eids with a processed ``{split}_<eid>.h5`` under ``data_path``."""
    proc = Path(data_path) / "neural" / "processed"
    prefix, suffix = f"{split}_", ".h5"
    return sorted(p.name[len(prefix):-len(suffix)] for p in proc.glob(f"{split}_*.h5"))


def resolve_session_ids(session_id, data_path: str | Path, split: str = "train") -> list[str]:
    """Normalize ``cfg.session_id`` (a single eid, a list, or the string ``"all"``)
    into a list of eids.  ``"all"`` expands to every session with a processed
    ``{split}`` h5 under ``data_path`` (the ground truth for what data exists).
    An all-digit eid (Allen VBN, ``session_id=1062755779``) reaches us as an ``int`` from Hydra; IBL eids hold ``-``."""
    if isinstance(session_id, int):
        session_id = str(session_id)
    if isinstance(session_id, str):
        if session_id == "all":
            eids = discover_sessions(data_path, split)
            if not eids:
                raise FileNotFoundError(
                    f"session_id='all' but no {split}_*.h5 under {data_path}/neural/processed."
                )
            return eids
        return [session_id]
    return [str(s) for s in session_id]


def build_model(
    cfg: DictConfig,
    data_streams: list[str],
    device,
    region_list: list[str] | None = None,
    subjects: list[str] | None = None,
    sessions: list[str] | None = None,
) -> BrainWide:
    """Build BrainWide from cfg.  Spikes go through RegionSpikeEmbedding;
    every non-spike modality in ``data_streams`` gets a BehaviorEmbedder.
    Subject + session vocabularies default to datasets/neural/{subjects,sessions}.txt;
    pass ``subjects`` / ``sessions`` to pin a checkpoint's snapshotted vocab (see
    ``load_vocab``), so prefix-embedding ids match how the model was trained."""
    model_dict = OmegaConf.to_container(cfg.model, resolve=True)
    region_tokenizer_cfg = model_dict.pop("region_tokenizer", None)
    tcn_cfg = model_dict.pop("tcn", None)
    rrr_cfg = model_dict.pop("rrr", None)
    cnn_cfg = model_dict.pop("cnn", None)
    model_config = ModelConfig(**model_dict)
    arch = str(getattr(model_config, "arch", "transformer"))
    if arch not in ("transformer", "tcn", "rrr", "cnn"):
        raise ValueError(f"model.arch must be 'transformer', 'tcn', 'rrr' or 'cnn', got {arch!r}")

    # The TCN reference trunk reuses this repo's per-(session, region) linear
    # readout, so it needs the SAME region_embedding plumbing (lazy head build at
    # calibration, get_region_to_indices, region_list) — only readout_type is
    # forced to "linear", since the cross-attention detokenizer is part of the
    # BrainWide design under test, not part of the TCN baseline.
    if arch == "tcn":
        return _build_tcn(
            cfg, data_streams, model_config, tcn_cfg, region_tokenizer_cfg,
            region_list=region_list, subjects=subjects, sessions=sessions,
        )

    if arch == "rrr":
        return _build_rrr(
            cfg, data_streams, model_config, rrr_cfg, region_tokenizer_cfg,
            region_list=region_list, subjects=subjects, sessions=sessions,
        )

    if arch == "cnn":
        return _build_cnn(
            cfg, data_streams, model_config, cnn_cfg, tcn_cfg, region_tokenizer_cfg,
            region_list=region_list, subjects=subjects, sessions=sessions,
        )

    encoder_embeddings = {
        mod: BehaviorEmbedder(
            mod_key=mod,
            token_dim=model_config.model_dim,
            dropout=model_config.dropout,
        )
        for mod in data_streams
        if mod != "spikes" and mod not in LFP_MODS
    }
    # LFP probes share one read-in trunk (owned by the first requested probe) and
    # differ only by a learned probe identity — see ProbeEmbedder.
    lfp_mods = [m for m in LFP_MODS if m in data_streams]
    lfp_tokens = str(getattr(model_config, "lfp_tokens", "probe"))
    if lfp_tokens not in ("probe", "region"):
        raise ValueError(f"model.lfp_tokens must be 'probe' or 'region', got {lfp_tokens!r}.")
    if getattr(model_config, "lfp_exclude_target", False) and lfp_tokens != "region":
        raise ValueError("model.lfp_exclude_target needs model.lfp_tokens='region' "
                         "(a per-probe token cannot withhold one region's channels).")
    lfp_tokenizer = None
    if lfp_mods and lfp_tokens == "region":
        from src.models.lfp_tokenizer import RegionLFPTokenizer
        lfp_tokenizer = RegionLFPTokenizer(
            lfp_mods, model_config.model_dim,
            hidden_dim=int(getattr(model_config, "lfp_hidden_dim", 64)),
            dropout=model_config.dropout,
            buffer_um=float(getattr(model_config, "lfp_exclude_buffer_um", 200.0)),
        )
    else:
        lfp_trunk = None
        for mod in lfp_mods:
            emb = ProbeEmbedder(mod, model_config.model_dim, model_config.dropout, shared=lfp_trunk)
            lfp_trunk = emb.trunk
            encoder_embeddings[mod] = emb

    region_embedding = None
    if "spikes" in data_streams and region_list and region_tokenizer_cfg:
        region_config = RegionTokenizerConfig(**region_tokenizer_cfg)
        if model_config.use_spatial_field:
            # Global locate→identify readout (drop-in for region_embedding).
            from src.models.spatial_field import GlobalSpikeReadout
            region_embedding = GlobalSpikeReadout(
                region_list=sorted(set(region_list)),
                output_dim=model_config.model_dim,
                cfg=region_config,
            )
        else:
            region_embedding = RegionSpikeEmbedding(
                region_list=sorted(set(region_list)),
                output_dim=model_config.model_dim,
                cfg=region_config,
            )
        region_embedding.set_use_gradient_checkpointing(model_config.use_gradient_checkpointing)

    return BrainWide(
        encoder_embeddings=encoder_embeddings,
        config=model_config,
        region_embedding=region_embedding,
        subjects=read_subjects() if subjects is None else subjects,
        sessions=read_sessions() if sessions is None else sessions,
        lfp_tokenizer=lfp_tokenizer,
    )


def _build_tcn(
    cfg: DictConfig,
    data_streams: list[str],
    model_config: ModelConfig,
    tcn_cfg: dict | None,
    region_tokenizer_cfg: dict | None,
    region_list: list[str] | None,
    subjects: list[str] | None,
    sessions: list[str] | None,
):
    """Build the ported TCN reference model (``model.arch = "tcn"``).

    Encoding only, so ``region_target_max`` is ignored and the readout is forced to
    the per-(session, region) linear head — the same parameterization as upstream's
    per-session ``Linear(n_latents, N_s)``, split by region so the existing
    per-region loss/metric bucketing works unchanged.
    """
    from src.config import TCNConfig
    from src.models.tcn import BrainWideTCN

    if "spikes" not in data_streams or not region_list or not region_tokenizer_cfg:
        raise ValueError("model.arch='tcn' needs spikes in data_streams and a region list.")

    tcn_config = TCNConfig(**(tcn_cfg or {}))
    # Upstream clamps the temporal kernel to the trial length: min(kernel_size, n_bins).
    n_bins = int(cfg.trainer.data.max_time_len)
    if tcn_config.kernel_size > n_bins:
        tcn_config.kernel_size = n_bins

    region_config = RegionTokenizerConfig(**{**region_tokenizer_cfg, "readout_type": "linear"})
    region_embedding = RegionSpikeEmbedding(
        region_list=sorted(set(region_list)),
        output_dim=model_config.model_dim,
        cfg=region_config,
    )

    feature_mods = [m for m in data_streams if m != "spikes"]
    return BrainWideTCN(
        feature_mods=feature_mods,
        config=model_config,
        tcn_config=tcn_config,
        region_embedding=region_embedding,
        subjects=read_subjects() if subjects is None else subjects,
        sessions=read_sessions() if sessions is None else sessions,
    )


def _build_cnn(
    cfg: DictConfig,
    data_streams: list[str],
    model_config: ModelConfig,
    cnn_cfg: dict | None,
    tcn_cfg: dict | None,
    region_tokenizer_cfg: dict | None,
    region_list: list[str] | None,
    subjects: list[str] | None,
    sessions: list[str] | None,
):
    """Build the direct pixels-to-spikes CNN (``model.arch = "cnn"``, Wang et al. 2026).

    Encoding only; the readout is the TCN's per-(session, region) linear head.  ``data_streams`` carries the raw-frame
    streams ``pixels_<view>`` (one trunk per camera) and, optionally, behaviors (``--mm_keypoints pixels``); the
    behaviors form the same fixed design matrix as the TCN's, the frames are read separately.
    """
    from src.config import CNNConfig, TCNConfig
    from src.models.cnn import BrainWideCNN

    if "spikes" not in data_streams or not region_list or not region_tokenizer_cfg:
        raise ValueError("model.arch='cnn' needs spikes in data_streams and a region list.")

    cnn_config = CNNConfig(**{**(cnn_cfg or {}), "channels": tuple((cnn_cfg or {}).get("channels", (16, 32, 32)))})
    tcn_config = TCNConfig(**(tcn_cfg or {}))
    n_bins = int(cfg.trainer.data.max_time_len)
    if tcn_config.kernel_size > n_bins:
        tcn_config.kernel_size = n_bins

    region_config = RegionTokenizerConfig(**{**region_tokenizer_cfg, "readout_type": "linear"})
    region_embedding = RegionSpikeEmbedding(
        region_list=sorted(set(region_list)),
        output_dim=model_config.model_dim,
        cfg=region_config,
    )

    pixel_mods = [m for m in data_streams if m in PIXEL_MODS]
    feature_mods = [m for m in data_streams if m != "spikes" and m not in PIXEL_MODS]
    return BrainWideCNN(
        feature_mods=feature_mods,
        pixel_mods=pixel_mods,
        config=model_config,
        cnn_config=cnn_config,
        tcn_config=tcn_config,
        region_embedding=region_embedding,
        subjects=read_subjects() if subjects is None else subjects,
        sessions=read_sessions() if sessions is None else sessions,
    )


def _build_rrr(
    cfg: DictConfig,
    data_streams: list[str],
    model_config: ModelConfig,
    rrr_cfg: dict | None,
    region_tokenizer_cfg: dict | None,
    region_list: list[str] | None,
    subjects: list[str] | None,
    sessions: list[str] | None,
):
    """Build the ported reduced-rank-regression model (``model.arch = "rrr"``).

    Encoding only.  The per-(session, region) ``U`` / bias are created lazily at
    calibration time (``BrainWideRRR.register_target_stats``); ``region_embedding``
    is kept only for ``region_list`` / ``get_region_to_indices`` / calibration, with
    ``output_dim=1`` so its (unused) per-region linear heads are negligible.
    """
    from src.config import RRRConfig
    from src.models.rrr import BrainWideRRR

    if "spikes" not in data_streams or not region_list or not region_tokenizer_cfg:
        raise ValueError("model.arch='rrr' needs spikes in data_streams and a region list.")

    rrr_config = RRRConfig(**(rrr_cfg or {}))
    region_config = RegionTokenizerConfig(**{**region_tokenizer_cfg, "readout_type": "linear"})
    region_embedding = RegionSpikeEmbedding(
        region_list=sorted(set(region_list)),
        output_dim=1,
        cfg=region_config,
    )

    feature_mods = [m for m in data_streams if m != "spikes"]
    return BrainWideRRR(
        feature_mods=feature_mods,
        config=model_config,
        rrr_config=rrr_config,
        n_time=int(cfg.trainer.data.max_time_len),
        region_embedding=region_embedding,
        subjects=read_subjects() if subjects is None else subjects,
        sessions=read_sessions() if sessions is None else sessions,
    )


def register_gs_anchors_from_atlas(model, data_path: str | Path) -> bool:
    """Register the brain-wide Gaussian-splat anchor atlas on a spatial readout.

    Tier 2 of ``model.use_spatial_field``: a static, session-independent cloud of
    ``(xyz, merfish ⊕ ephys)`` anchors built once by
    ``src/datasets/ephys/precompute_gs_anchors.py`` (voxelized ABC-MERFISH cell
    cloud, one anchor per occupied voxel at a 200-300µm pitch).  ``GSField`` reads
    its ``k`` nearest anchors per neuron and Gaussian-weights them, so this is the
    *fine* spatial tier the ``M`` coarse field latents cannot represent.

    Without it ``GlobalSpikeReadout._ensure_anchors()`` bootstraps the cloud from
    the recorded neurons themselves, which is degenerate: on the 6 IBL sessions
    that is 6,987 anchors at only 1,708 distinct coordinates concentrated on 6
    probe tracks, with a median 16th-NN distance of ~40µm against a 300µm
    bandwidth — the Gaussian weights come out uniform, ``log_sigma`` gets no
    usable gradient, and ``gs`` degenerates into "mean atlas feature of my own
    recording site".  The real atlas puts the 16th neighbour at ~389µm, i.e. on
    the same scale as sigma, so the interpolation actually interpolates.

    No-op (returns False, with a warning) for the per-region readout or when the
    atlas file is absent — the bootstrap still runs, so this is additive.

    Args:
        model: A built model whose ``region_embedding`` may be a ``GlobalSpikeReadout``.
        data_path: Data root; the atlas is read from ``<data_path>/ephys/gs_anchors.npz``.

    Returns:
        True if the atlas was registered.

    Raises:
        ValueError: If the atlas feature width does not match ``merfish ⊕ ephys``.
    """
    region_embedding = getattr(model, "region_embedding", None)
    if region_embedding is None or not hasattr(region_embedding, "register_gs_anchors"):
        return False                                   # per-region path: nothing to do
    path = Path(data_path) / _GS_ANCHOR_PATH
    if not path.exists():
        logger.warning(
            "Spatial readout: no GS anchor atlas at %s — falling back to the "
            "recorded-neuron bootstrap, which has no usable spatial extent. "
            "Build it with `python -m src.datasets.ephys.precompute_gs_anchors "
            "--data_dir %s`.", path, Path(data_path),
        )
        return False
    with np.load(path) as npz:
        xyz = np.ascontiguousarray(npz["xyz"], dtype=np.float32)      # (K, 3) CCF metres
        feat = np.ascontiguousarray(npz["feat"], dtype=np.float32)    # (K, 34+48)
    expected = MERFISH_N_FEATURES + EPHYS_N_FEATURES
    if feat.shape[1] != expected:
        raise ValueError(
            f"GS anchor atlas {path} has {feat.shape[1]} features, expected "
            f"{expected} (merfish {MERFISH_N_FEATURES} + ephys {EPHYS_N_FEATURES}) "
            f"in that order — rebuild it with precompute_gs_anchors.py."
        )
    region_embedding.register_gs_anchors(torch.from_numpy(xyz), torch.from_numpy(feat))
    logger.info("Spatial readout: registered %d GS anchors from %s", len(xyz), path)
    return True


def register_lfp_layout(model, data_path: str | Path, sid: str, eid: str,
                        cluster_regions: list[str], cluster_xyz) -> None:
    """Register one session's LFP channel layout on ``model.lfp_tokenizer``.

    Lives in the calibration pass so train and eval both run it.  Reads the
    per-channel region/xyz/depth that extract_lfp.py writes (identical in every
    split), and the neurons' positions per region, which widen a withheld
    region's exclusion zone.  No-op unless ``model.lfp_tokens='region'``."""
    tok = getattr(model, "lfp_tokenizer", None)
    if tok is None or tok.has_layout(eid):
        return
    path = Path(data_path) / "lfp" / "processed" / f"train_{sid}.h5"
    if not path.exists():
        raise FileNotFoundError(f"model.lfp_tokens='region' needs {path} (run extract_lfp.sh).")
    probes = []
    with h5py.File(path, "r") as f:
        for mod in tok.mods:
            tag = mod.split("_")[-1]
            if mod not in f or f"chan_region_{tag}" not in f:
                if mod in f:
                    raise KeyError(f"{path} lacks the channel layout; run "
                                   "extract_lfp.py --meta_only.")
                probes.append(None)
                continue
            probes.append({
                "region": f[f"chan_region_{tag}"][:].astype(str),
                "xyz": f[f"chan_xyz_{tag}"][:],
                "axial_um": f[f"chan_axial_um_{tag}"][:],
                "valid": np.asarray(f.attrs[f"valid_channels_{tag}"], dtype=bool),
            })
    neuron_xyz: dict[str, np.ndarray] = {}
    if cluster_xyz is not None:
        xyz = np.asarray(cluster_xyz, dtype=np.float64)
        regs = np.asarray([str(r) for r in cluster_regions])
        neuron_xyz = {r: xyz[regs == r] for r in np.unique(regs)}
    tok.register_layout(eid, probes, neuron_xyz)
    device = next(model.parameters()).device
    tok.to(device)


def register_calibration_from_train(
    model: BrainWide,
    data_path: str | Path,
    session_ids: str | list[str],
    calib_batch_size: int,
    max_time_len: int,
) -> None:
    """Register a fixed per-``(session, region)`` calibration buffer on
    ``model.region_embedding`` from each session's train split.

    For every eid in ``session_ids``, samples the first ``calib_batch_size`` train
    trials and registers them keyed by that session (each session has its own
    neurons per region).  No-op when the model has no region embedding.  Buffers
    are non-persistent so checkpoints stay portable; eval re-registers from the
    same train split so the test split is never touched until evaluation."""
    if model.region_embedding is None:
        return
    # Tier-2 GS anchors first: register_calibration() clears the per-session k-NN
    # cache, so registering the atlas before it guarantees no neuron ever caches a
    # neighbour list computed against the bootstrap cloud.  No-op off the spatial path.
    register_gs_anchors_from_atlas(model, data_path)
    if isinstance(session_ids, str):
        session_ids = [session_ids]
    for sid in session_ids:
        h5_path = Path(data_path) / "neural" / "processed" / f"train_{sid}.h5"
        with h5py.File(h5_path, "r") as f:
            n_avail = len(f["spikes"])
            m = min(calib_batch_size, n_avail)
            spikes_np = np.asarray(f["spikes"][:m])[:, :max_time_len, :]      # (m, T, N)
            meta = f["metadata"]
            attrs = dict(meta.attrs)
            cluster_regions = list(attrs["cluster_regions"])
            eid = str(attrs.get("eid", sid))      # key by the metadata eid forward reads
            # Static per-neuron atlas features for the feature-based neuron
            # signature (signature_source != "calibration"); stored as h5
            # metadata-group DATASETS (too big for attrs).  Absent on un-enriched
            # sessions — only read what's there; the model raises if a needed one
            # is missing.
            features = {
                k: torch.from_numpy(np.ascontiguousarray(meta[k][:])).float()
                for k in ("cluster_xyz", "cluster_merfish", "cluster_ephys", "cluster_waveform")
                if k in meta
            }
        spikes = torch.from_numpy(np.ascontiguousarray(spikes_np)).float()
        model.region_embedding.register_calibration(
            eid, spikes, cluster_regions, features=features or None,
        )
        register_lfp_layout(model, data_path, sid, eid, cluster_regions,
                            features.get("cluster_xyz") if features else None)
        # The "mse" objective additionally needs per-(session, region)
        # smoothing/z-scoring stats from the SAME train-split trials.  Both trunks
        # implement register_target_stats; it is a no-op under "poisson".
        if hasattr(model, "register_target_stats"):
            model.register_target_stats(eid, spikes, cluster_regions)


#: Streams that bypass ``input_norm``: ``-gate`` is already z-scored (then multiplied by the raw
#: likelihood, so a z-score on top would turn c=0 into ``-mean/std`` instead of 0) and ``-conf``
#: is the raw likelihood in [0, 1], which is deliberately never normalized.
IDENTITY_NORM_MODS = tuple(LITPOSE_GATE_MODS) + tuple(LITPOSE_CONF_MODS) + tuple(MM_CONF_MODS) + tuple(ALLEN_EYE_FLAG_MODS)


def _pin_identity_norm(mean: torch.Tensor, std: torch.Tensor,
                       feature_slices: dict[str, tuple[int, int]],
                       mods=IDENTITY_NORM_MODS) -> None:
    """In place: make ``(x - mean) / std`` the identity on every stream in ``mods``."""
    for m in mods:
        if m in feature_slices:
            lo, hi = feature_slices[m]
            mean[lo:hi] = 0.0
            std[lo:hi] = 1.0


def register_input_stats_from_train(
    model,
    cfg: DictConfig,
    session_ids: list[str],
    max_trials: int | None = 512,
) -> None:
    """Register per-session, per-feature train-split mean/std on ``model``.

    This is upstream's ``preprocess_session`` ``norm_X`` step: each session's inputs
    are z-scored with THAT session's train statistics.  It must be per session — a
    single global normalizer would be inconsistent with session-homogeneous batching
    (train would normalize by the batch's own session, eval by a global average).

    Both trunks expose the same ``n_feat`` / ``feature_slices`` / ``register_input_stats``
    contract (``BrainWideTCN`` concatenates the features into one design matrix, while
    ``BrainWide`` slices the flat vector back out per modality at embed time), so this
    serves either.  No-op unless input normalization is on (``model.input_norm`` /
    ``model.tcn.input_norm``).

    Rows are a ``max_trials``-capped draw at the SAME trial / ITI mix the batch
    sampler feeds (``trainer.data.non_trial_ratio``; None = the split's own
    proportion), not the first ``max_trials`` rows — a prefix is trial-heavy
    because preprocessing writes trial rows first, and ITI inputs genuinely leave
    the trial range (behaviors are min/max-scaled from trial rows only, so e.g.
    left-nose reaches 27.4 on a [0, 10] trial scale).  Normalizing what the model
    is fed by statistics of a different population is the failure this avoids.

    **These buffers are non-persistent**: eval recomputes them here rather than
    loading them from the checkpoint, so a run trained with a non-default
    ``non_trial_ratio`` must pass the same value at eval or it will z-score its
    inputs differently than training did.
    """
    if not getattr(model, "use_input_norm", False):
        return
    from src.data.dataset import BaseDataset, stratified_row_indices

    dc = cfg.trainer.data
    ratio = dc.get("non_trial_ratio", None)
    seed = int(cfg.trainer.get("seed", 0))
    for eid in session_ids:
        ds = BaseDataset(
            dataset_dir=cfg.data_path,
            partition=[f"train_{eid}"],
            selected_cols=sorted(set(cfg.data_streams)),
            config=dc,
        )
        rows = stratified_row_indices(ds.row_is_trial, max_trials, ratio, seed)
        n_iti = int((~ds.row_is_trial[rows]).sum())
        if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
            print(f"[input_stats] {eid[:8]}: {len(rows)} rows "
                  f"({len(rows) - n_iti} trial / {n_iti} ITI, ratio="
                  f"{'natural' if ratio is None else ratio}) of {len(ds)}")
        F = model.n_feat
        # Welford-free two-pass-free accumulation: sums over (trials x time) per feature.
        count = 0
        s1 = torch.zeros(F, dtype=torch.float64)
        s2 = torch.zeros(F, dtype=torch.float64)
        # Raw-frame cameras (BrainWideCNN): per-pixel sums over the CENTRE frames of every row, on the [0, 1] scale.
        pix_mods = [m for m in getattr(model, "pixel_mods", []) if getattr(model, "pixel_norm", False)]
        px1 = {m: np.zeros((PIXEL_H, PIXEL_W), np.float64) for m in pix_mods}
        px2 = {m: np.zeros((PIXEL_H, PIXEL_W), np.float64) for m in pix_mods}
        px_n = 0
        for i in rows:
            item = ds[int(i)]
            if pix_mods:
                pos = np.asarray(item["pixels_index"])                          # (T,) clip position of each bin's frame
                for m in pix_mods:
                    if m in item:
                        fr = np.asarray(item[m])[pos].astype(np.float64) / 255.0       # (T, H, W): the frames the bins use
                        px1[m] += fr.sum(0)
                        px2[m] += (fr * fr).sum(0)
                px_n += len(pos)
            X = torch.zeros(int(dc.max_time_len), F, dtype=torch.float64)
            for m, (lo, hi) in model.feature_slices.items():
                if m not in item:
                    continue                       # session lacks this stream -> stays 0
                v = torch.as_tensor(np.asarray(item[m]), dtype=torch.float64)
                if v.dim() == 1:
                    v = v.unsqueeze(-1)
                t = min(v.shape[0], X.shape[0])
                X[:t, lo:hi] = v[:t, : hi - lo]
            s1 += X.sum(0)
            s2 += (X * X).sum(0)
            count += X.shape[0]
        mean = s1 / max(count, 1)
        var = (s2 / max(count, 1)) - mean * mean
        std = var.clamp_min(0).sqrt()
        _pin_identity_norm(mean, std, model.feature_slices)
        # fp64 in; each model casts to its own ``stat_dtype`` (fp32 by default).
        model.register_input_stats(eid, mean, std)
        for m in pix_mods:
            pm = px1[m] / max(px_n, 1)
            pv = px2[m] / max(px_n, 1) - pm * pm
            model.register_pixel_stats(eid, m.removeprefix("pixels_"), torch.from_numpy(pm),
                                       torch.from_numpy(np.sqrt(np.clip(pv, 0.0, None))))
            if not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0:
                print(f"[pixel_stats] {eid[:8]} {m}: mean {pm.mean():.3f}, per-pixel sd {np.sqrt(np.clip(pv, 0, None)).mean():.3f} "
                      f"over {px_n} frames")


def _warn_on_key_mismatch(result, ckpt_path: Path) -> None:
    """Surface a silent ``strict=False`` mismatch.

    Checkpoint keys with no home in the freshly-built model (``unexpected_keys``)
    are dropped, and model params with no checkpoint value (``missing_keys``) keep
    their random init — neither raises.  That is the failure mode when the build
    config (e.g. ``model.region_tokenizer.signature_source`` or ``model=...``
    depth/width) does not match how the checkpoint was trained, so a whole module
    (e.g. ``signature_field``) loads as no-op without any error.  Persistent-False
    buffers (e.g. per-(eid,region) calibration) are expected to be missing and are
    not flagged.

    Per-session statistic buffers ARE persistent (so eval loads training's values)
    but are keyed by eid, so evaluating a subset of the trained sessions leaves the
    rest as unexpected keys, and a checkpoint written before they were persisted has
    none of them — both are normal, and filtered here rather than reported as a
    config mismatch."""
    def _is_stat(key: str) -> bool:
        leaf = key.rsplit(".", 1)[-1]
        return leaf.startswith(("_inmean_", "_insd_", "_inmu_", "_inpxmu_", "_inpxsd_", "_tgtmu_", "_tgtsd_"))

    missing = [k for k in getattr(result, "missing_keys", [])
               if not k.startswith("region_embedding._") and not _is_stat(k)]
    unexpected = [k for k in getattr(result, "unexpected_keys", []) if not _is_stat(k)]
    if not missing and not unexpected:
        return
    print(f"[load_checkpoint] WARNING: state_dict mismatch loading {ckpt_path} — "
          "the build config may not match how this checkpoint was trained.")
    if unexpected:
        print(f"  {len(unexpected)} checkpoint key(s) DROPPED (no module in built model): "
              f"{unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")
    if missing:
        print(f"  {len(missing)} model key(s) left at RANDOM INIT (absent from checkpoint): "
              f"{missing[:8]}{' ...' if len(missing) > 8 else ''}")


def load_checkpoint(model, ckpt_path: Path, use_ensemble: bool, device: str) -> None:
    """Load a single checkpoint or ensemble into ``model`` in-place."""
    if use_ensemble:
        ckpts = [p for p in ckpt_path.glob("best_*") if p.is_dir()]
        result = model.load_state_dict(model_ensembling(ckpts, device=device), strict=False)
        _warn_on_key_mismatch(result, ckpt_path)
        return
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path {ckpt_path} does not exist.")
    result = model.load_state_dict(load_safetensors(ckpt_path / "model.safetensors", device=device), strict=False)
    _warn_on_key_mismatch(result, ckpt_path)
    # TrainerState is the only registered custom object, so accelerate writes it
    # as custom_checkpoint_0.pkl; glob so we don't depend on the index, and treat
    # it as informational only (model weights are already loaded above).
    epoch = step = 0
    state_files = sorted(ckpt_path.glob("custom_checkpoint_*.pkl"))
    if state_files:
        try:
            state = torch.load(state_files[0], map_location="cpu", weights_only=False)
            epoch, step = state.get("epoch", 0), state.get("step", 0)
        except Exception as e:  # noqa: BLE001 — informational only
            print(f"Warning: could not read {state_files[0].name}: {e}")
    print(f"Loaded {ckpt_path} (epoch={epoch}, step={step})")
