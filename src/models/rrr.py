"""Reduced-rank regression (RRR) encoder as a drop-in alternative to the BrainWide transformer.

Ported from pose2visual's ``pose2visual/encoding/rrr_encoder.py::RRRGD`` (the "RRR" in
``scripts/delta/lightningpose_encoding/step2_run_encoding.sh``).  Like the TCN
(``src/models/tcn.py``), it runs through the SAME dataloader, splits, trainer and BPS
metric as ``BrainWide``, so the architecture is the only thing that changes.

The model is a time-varying linear map from the concatenated behavior/video features to
the (smoothed, z-scored) spike rates of each neuron::

    pred[b, t, n] = sum_f X[b, t, f] * beta[n, f, t] + bias[n, t]
    beta[n, :, t] = U[n] @ V[:, t]                    # U: (N, F, n_comp), V: (n_comp, T)

``V`` is a temporal basis SHARED across every session and region; ``U`` and the bias are
per neuron.  There are no temporal lags — time enters only through ``V(t)`` — so the
trial windows must all be ``T`` bins long.

**Encoding only**, like the TCN: ``region_target_max`` is pinned to 0 and ``context_mods``
is rejected.  The objective is always upstream's (MSE on the Gaussian-smoothed, per-neuron
z-scored target, de-standardized to a rate for BPS), because the regression is linear in
that space; there is no Poisson variant.

Optimizer difference from upstream: upstream fits a full-batch LBFGS; here the model is
trained by the repo's minibatch AdamW/OneCycle trainer so it shares checkpoints, logging
and validation with the other archs.  The ridge penalty on ``beta`` is returned as
``aux_loss`` (see ``RRRConfig`` for how upstream's ``l2`` is rescaled).
"""

from __future__ import annotations

import zlib

import torch
from torch import Tensor, nn

from src.config import BrainWideOutput, ModelConfig, RRRConfig
from src.constants import MODALITY_INFO
from src.models.normalization import TargetNormalizer
from src.models.tcn import BrainWideTCN


class BrainWideRRR(BrainWideTCN):
    """Shared temporal basis ``V`` + per-``(session, region)`` ``U`` / bias.

    Upstream keeps one ``U`` / bias per session over all of its neurons.  Regions
    partition a session's neurons, so splitting ``U`` and the bias per ``(session,
    region)`` is the SAME parameterization, and lets the existing per-region loss and
    BPS bucketing work unchanged.  ``V`` stays a single tensor shared by everything.

    Reuses ``BrainWideTCN``'s feature layout, per-session input z-scoring, modality
    dropout, and target normalization.  It deliberately does NOT call
    ``BrainWideTCN.__init__`` (which would build a ``TCNCore``), so it initializes
    only the attributes those inherited methods read.
    """

    def __init__(
        self,
        feature_mods: list[str],
        config: ModelConfig,
        rrr_config: RRRConfig,
        n_time: int,
        region_embedding=None,
        subjects: list[str] | None = None,
        sessions: list[str] | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.model_dim = config.model_dim
        self.region_embedding = region_embedding
        self.rrr_config = rrr_config
        self.objective = "mse"          # fixed: RRR is linear in z-space

        # Encoding only — same contract as BrainWideTCN.
        self.region_target_max = 0
        self.region_target_min = 1
        self.use_spatial_field = False
        self.aux_parcel_mean = 0.0
        self.use_gradient_checkpointing = False

        # Fixed concat layout (see BrainWideTCN): absent / dropped mods read as 0.
        self.feature_mods = sorted(feature_mods)
        self.feature_slices: dict[str, tuple[int, int]] = {}
        off = 0
        for m in self.feature_mods:
            dim = int(MODALITY_INFO[m]["dim"])
            self.feature_slices[m] = (off, off + dim)
            off += dim
        self.n_feat = off
        if self.n_feat == 0:
            raise ValueError("BrainWideRRR needs at least one behavior/video modality in data_streams.")
        # Repo-wide "which behavior/video can this checkpoint be fed" registry (0 params).
        self.encoder_embeddings = nn.ModuleDict({m: nn.Identity() for m in self.feature_mods})

        self.param_dtype = getattr(torch, str(rrr_config.dtype))
        if not self.param_dtype.is_floating_point:
            raise ValueError(f"model.rrr.dtype must be a float dtype, got {rrr_config.dtype!r}")
        self.stat_dtype = self.param_dtype

        self.use_input_norm = bool(rrr_config.input_norm)
        self._input_stats_eids: set[str] = set()
        self.target_norm = TargetNormalizer(rrr_config.smooth_sigma, dtype=self.param_dtype)
        self.dynamic_mask_ratio_min = config.dynamic_mask_ratio_min
        self.dynamic_mask_ratio_max = config.dynamic_mask_ratio_max

        subjects = subjects or []
        sessions = sessions or []
        self.subject_to_id = {s: i for i, s in enumerate(subjects)}
        self.session_to_id = {e: i for i, e in enumerate(sessions)}

        # --- RRR parameters ---------------------------------------------------
        self.n_time = int(n_time)
        self.n_comp = int(rrr_config.n_comp)
        gen = torch.Generator().manual_seed(0)           # upstream seeds numpy with 0
        scale = 1.0 / (self.n_time * self.n_comp) ** 0.5
        self.V = nn.Parameter(
            (torch.randn(self.n_comp, self.n_time, generator=gen, dtype=torch.float64) * scale)
            .to(self.param_dtype)
        )
        # Per-(session, region) U / bias, created lazily in register_target_stats.
        self.U = nn.ParameterDict()
        self.bias = nn.ParameterDict()
        self._init_scale = scale

    # -- parameter registration -------------------------------------------
    @staticmethod
    def _pkey(eid: str, region: str) -> str:
        """ParameterDict key (no dots allowed)."""
        return f"{eid}_{region}".replace(".", "_").replace("-", "_").replace("/", "_")

    def register_target_stats(self, eid: str, spikes: Tensor, cluster_regions) -> None:
        """Register target stats (as the TCN does) AND create this session's U / bias.

        Runs from ``register_calibration_from_train`` — before the optimizer is built
        (train) and before the checkpoint is loaded (eval) — so the lazily created
        parameters are picked up by both.  Idempotent.
        """
        super().register_target_stats(eid, spikes, cluster_regions)
        if self.region_embedding is None:
            return
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        known = set(self.region_embedding.region_list)
        for region, idx in r2i.items():
            if region not in known:
                continue
            key = self._pkey(eid, region)
            if key in self.U:
                continue
            n_r = len(idx)
            gen = torch.Generator().manual_seed(zlib.crc32(key.encode()))   # stable across processes
            self.U[key] = nn.Parameter(
                (torch.randn(n_r, self.n_feat, self.n_comp, generator=gen, dtype=torch.float64)
                 * self._init_scale).to(self.param_dtype)
            )
            self.bias[key] = nn.Parameter(torch.zeros(n_r, 1, self.n_time, dtype=self.param_dtype))

    # -- forward -----------------------------------------------------------
    def forward(
        self,
        mod_dict: dict[str, dict[str, Tensor]],
        input_mods: list[str] | None = None,
        target_mods: list[str] | None = None,
        context_mods: list[str] | None = None,
        region_masking: bool = False,
    ) -> BrainWideOutput:
        """Behavior/video → per-region spike rates (encoding only)."""
        input_mods = list(input_mods or [])
        target_mods = list(target_mods or [])
        if context_mods:
            raise ValueError(
                "BrainWideRRR is encoding-only and cannot take cross-region spike context "
                "(got context_mods=%r). Evaluate it with --mode encoding." % (context_mods,)
            )
        if not self.is_region_mode(input_mods, target_mods):
            raise ValueError(f"target_mods must be brain regions; got {target_mods}.")

        spikes = mod_dict["spikes"]["spikes"]                       # (B, T, N) raw counts
        cluster_regions = mod_dict["spikes"]["cluster_regions"]
        eid = self._batch_eid(mod_dict["spikes"])
        B, T, _ = spikes.shape
        device = spikes.device
        if T != self.n_time:
            raise ValueError(
                f"BrainWideRRR has a time-varying beta over {self.n_time} bins but the batch has "
                f"T={T}; set trainer.data.max_time_len to match."
            )

        known = set(self.region_embedding.region_list)
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        active_regions = sorted(set(r2i).intersection(known))
        scored_regions = [r for r in active_regions if not target_mods or r in target_mods] or active_regions
        if not scored_regions:
            raise ValueError("No active known regions in batch — nothing to predict.")

        dt = self.param_dtype
        X = self._build_features(mod_dict, input_mods, B, T, device, dt, eid=eid)

        mod_preds, mod_targets, mod_loss, mod_n_examples, mod_shape_info = {}, {}, {}, {}, {}
        batch_idx = torch.arange(B, device=device)
        beta_sq, n_scored = X.new_zeros(()), 0     # X is already param_dtype
        for region in scored_regions:
            idx = r2i[region]
            gt = spikes[:, :, idx]                                  # (B, T, N_r) raw counts
            key = self._pkey(eid, region)
            if key not in self.U:
                raise RuntimeError(
                    f"No RRR parameters for ({eid}, {region}); register_calibration_from_train() "
                    "must run before training/eval."
                )
            beta = self.U[key] @ self.V                              # (N_r, F, T)
            head_out = torch.einsum("btf,nft->btn", X, beta) + self.bias[key].squeeze(1).T

            mu, sd = self.target_norm.stats(eid, region)
            tgt_z = (self.target_norm.smooth(gt.to(dt)) - mu) / sd
            mod_loss[region] = ((head_out - tgt_z) ** 2).sum()
            rate = (head_out * sd + mu).clamp_min(1e-3)
            log_rates = rate.log()                                   # mod_preds are LOG rates

            # Upstream penalizes beta INCLUDING the bias column.
            beta_sq = beta_sq + (beta ** 2).sum() + (self.bias[key] ** 2).sum()
            n_scored += gt.shape[-1]

            mod_preds[region] = log_rates
            mod_targets[region] = gt
            mod_n_examples[region] = log_rates.numel()
            mod_shape_info[region] = {
                "r2i": idx, "B": B, "T": T, "N": gt.shape[-1], "batch_idx": batch_idx,
            }

        n = max(len(mod_loss), 1)
        total_loss = sum(mod_loss.values()) / n

        # Ridge penalty on beta, added by the trainer AFTER per-region normalization.
        cfg = self.rrr_config
        aux = None
        if cfg.l2 > 0.0:
            aux = cfg.l2 * beta_sq / (cfg.l2_ref_trials * T * max(n_scored, 1))

        return BrainWideOutput(
            loss=total_loss,
            n_examples=torch.tensor(float(sum(mod_n_examples.values()) / n), device=device),
            aux_loss=aux,
            mod_loss=mod_loss,
            mod_n_examples=mod_n_examples,
            mod_preds=mod_preds,
            mod_targets=mod_targets,
            mod_shape_info=mod_shape_info,
        )
