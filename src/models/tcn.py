"""Facemap-style TCN encoder as a drop-in alternative to the BrainWide transformer.

Ported from Tianshu Tan's ``IBLChronic_RRR_TCN/src/run_tcn_global_chronic.py``,
which builds ``facemap.neural_prediction.neural_model.KeypointsNetwork`` and keeps
only its ``.core`` (discarding facemap's own readout), then attaches ONE linear
head per session.  ``facemap`` is not a dependency of this repo, so ``Core`` and
``gabor_wavelet`` are vendored below — see ``TCNCore`` for the exact provenance.

The point of this module is an apples-to-apples comparison: the TCN runs through
the SAME dataloader, splits, trainer, calibration and BPS metric as ``BrainWide``,
so the architecture is the only thing that changes.  ``BrainWideTCN`` therefore
mirrors ``BrainWide``'s public surface (``forward`` / ``generate`` /
``region_embedding`` / ``encoder_embeddings`` / ``_batch_eid`` / ``region_target_max``).

**Encoding only.**  The upstream model predicts spikes from behavior/video and has
no notion of cross-region context, so ``region_target_max`` is pinned to 0 and
``supports_region_context()`` is False on its readout.  ``eval_mode=cross_region``
is rejected rather than silently mis-scored.

Two objectives are available (``model.tcn.objective``):

* ``poisson`` (default) — the head emits log rates, trained with the same Poisson
  NLL as ``BrainWide``.  This is the apples-to-apples setting: identical loss,
  identical targets (raw counts), so only the architecture differs.
* ``mse`` — faithful to the upstream script: the target is Gaussian-smoothed
  (``smooth_sigma`` bins) and per-neuron z-scored with TRAIN statistics, and the
  head regresses it under MSE.  Predictions are de-standardized back to a rate at
  read-out time so BPS is still computed against raw counts, exactly as the
  upstream ``evaluate_on_test`` does.  Note this changes what is optimized, not
  just how it is parameterized — see the module docstring in ``README`` terms:
  a model trained under ``mse`` is NOT loss-comparable to the transformer, only
  metric-comparable.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.config import BrainWideOutput, ModelConfig, TCNConfig
from src.constants import MM_MOD_SOURCE, MODALITY_INFO
from src.models.normalization import TargetNormalizer


# ---------------------------------------------------------------------------
# Vendored facemap pieces
# ---------------------------------------------------------------------------

def gabor_wavelet(sigma, f, ph, n_pts: int = 201):
    """Verbatim port of ``facemap.utils.gabor_wavelet`` (numpy branch).

    Used only to initialize the temporal conv bank, matching upstream.  Note the
    normalization divides by the norm of the WHOLE bank (not per-filter), which is
    what facemap does — kept as-is so the init is bit-comparable.
    """
    x = np.linspace(0, 2 * np.pi, n_pts + 1)[:-1].astype("float32")
    xc = x - x.mean()
    cosine = np.cos(ph + f * xc)
    gaussian = np.exp(-(xc**2) / (2 * sigma**2))
    G = gaussian * cosine
    G /= (G**2).sum() ** 0.5
    return G


class TCNCore(nn.Module):
    """Port of ``facemap.neural_prediction.neural_model.Core``.

    Structure (upstream docstring): ``linear -> conv1d -> relu -> linear -> relu``.

    * ``linear0``  mixes the ``n_in`` input features into ``n_kp`` channels.
    * ``wavelet0`` is a depthwise-style ``Conv1d(1, n_filt, kernel_size)`` applied
      to EACH of the ``n_kp`` channels independently (upstream folds the channel
      axis into the batch), Gabor-initialized.  This is the "TCN" — a single wide
      temporal filter bank, not a stack of dilated residual blocks.
    * ``latent``   maps ``n_kp * n_filt -> n_latents``.

    ``self.features[1]`` is the conv, which the upstream training loop penalizes
    via ``diff(weight)**2`` for temporal smoothness — exposed here as
    ``smoothness_penalty()``.

    Kept faithful to upstream, including ``n_filt`` being rounded DOWN to even and
    the ReLUs on both the wavelet output and the latents.  Deviation: upstream
    returns a flattened ``(B*T, n_latents)``; this returns ``(B, T, n_latents)``
    and slices the conv's padding overhang, which the caller previously did.
    """

    def __init__(
        self,
        n_in: int,
        n_kp: int | None = None,
        n_filt: int = 10,
        kernel_size: int = 201,
        n_layers: int = 1,
        n_med: int = 50,
        n_latents: int = 256,
        relu_wavelets: bool = True,
        relu_latents: bool = True,
    ) -> None:
        super().__init__()
        self.n_in = n_in
        self.n_kp = n_in if n_kp is None else n_kp
        self.n_filt = (n_filt // 2) * 2          # must be even for the gabor init
        self.kernel_size = int(kernel_size)
        self.n_layers = n_layers
        self.n_latents = n_latents
        self.relu_wavelets = relu_wavelets
        self.relu_latents = relu_latents

        self.features = nn.Sequential()
        self.features.add_module("linear0", nn.Sequential(nn.Linear(self.n_in, self.n_kp)))

        # Gabor-initialized temporal filter bank (half cos-phase, half sin-phase).
        f = np.geomspace(1, 10, self.n_filt // 2).astype("float32")
        gw0 = gabor_wavelet(1, f[:, np.newaxis], 0, n_pts=self.kernel_size)
        gw1 = gabor_wavelet(1, f[:, np.newaxis], np.pi / 2, n_pts=self.kernel_size)
        wav_init = np.vstack((gw0, gw1))
        self.features.add_module(
            "wavelet0",
            nn.Conv1d(1, self.n_filt, kernel_size=self.kernel_size,
                      padding=self.kernel_size // 2, bias=False),
        )
        self.features[-1].weight.data = torch.from_numpy(wav_init).unsqueeze(1)

        for n in range(1, n_layers):
            n_in_l = self.n_kp * self.n_filt if n == 1 else n_med
            self.features.add_module(f"linear{n}", nn.Sequential(nn.Linear(n_in_l, n_med)))

        n_med = n_med if n_layers > 1 else self.n_filt * self.n_kp
        self.features.add_module("latent", nn.Sequential(nn.Linear(n_med, n_latents)))

    def smoothness_penalty(self) -> Tensor:
        """``sum(diff(conv_weight)**2)`` — upstream's temporal-smoothness penalty."""
        return (torch.diff(self.features[1].weight) ** 2).sum()

    def forward(self, x: Tensor) -> Tensor:
        """``(B, T, n_in) -> (B, T, n_latents)``."""
        B, T, _ = x.shape
        out = self.features[0](x.reshape(-1, x.shape[-1]))
        out = out.reshape(B, T, -1).transpose(2, 1)          # (B, n_kp, T)
        out = out.reshape(-1, out.shape[-1]).unsqueeze(1)    # (B*n_kp, 1, T)
        out = self.features[1](out)                          # (B*n_kp, n_filt, T')
        Tp = out.shape[-1]
        out = out.reshape(B, self.n_kp * self.n_filt, Tp).transpose(2, 1)
        out = out.reshape(-1, self.n_kp * self.n_filt)
        if self.relu_wavelets:
            out = F.relu(out)
        for n in range(1, self.n_layers):
            out = F.relu(self.features[n + 1](out))
        latents = self.features[-1](out)
        if self.relu_latents:
            latents = F.relu(latents)
        # Even kernels pad to T+1; upstream slices back to T after reshaping.
        return latents.reshape(B, Tp, -1)[:, :T, :]


# ---------------------------------------------------------------------------
# Keypoint-glitch robustness (TCNConfig.likelihood_gate / input_clip)
# ---------------------------------------------------------------------------

def likelihood_groups(feature_slices: dict[str, tuple[int, int]]) -> list[tuple[slice, slice, slice]]:
    """``(speed, pos, conf)`` column slices of every Mighty-Mouse camera that is in the feature layout.

    Per ``(source, view)`` the three streams ``<src>-<view>-{speed,pos,conf}`` list the same kept keypoints in the same order (``pos`` has x and y
    interleaved), so keypoint k's likelihood is conf column k, its speed column k and its pos columns 2k, 2k + 1.  A camera with speed or pos
    but no conf cannot be gated and raises: a silent no-op would make the ablation meaningless.
    """
    stems = sorted({m.rsplit("-", 1)[0] for m in feature_slices if m in MM_MOD_SOURCE and m.endswith(("-speed", "-pos"))})
    out = []
    for stem in stems:
        sp, po, cf = (feature_slices.get(f"{stem}-{k}") for k in ("speed", "pos", "conf"))
        if cf is None:
            raise ValueError(f"model.tcn.likelihood_gate needs the likelihood stream {stem}-conf (train.sh --mm_feat speed pos tongue conf)")
        for name, sl, width in (("speed", sp, 1), ("pos", po, 2)):
            if sl is not None and sl[1] - sl[0] != width * (cf[1] - cf[0]):
                raise ValueError(f"{stem}-{name} has {sl[1] - sl[0]} columns but {stem}-conf has {cf[1] - cf[0]} keypoints")
        out.append(tuple(slice(*sl) if sl is not None else None for sl in (sp, po, cf)))
    if not out:
        raise ValueError("model.tcn.likelihood_gate=true but no <src>-<view>-speed/-pos streams are in the inputs")
    return out


def gate_and_clip(X: Tensor, groups: list, clip: float | None) -> Tensor:
    """Gate the z-scored keypoint features by their likelihood, then clamp every feature to ``[-clip, clip]``.

    ``X`` is ``(B, T, n_feat)`` AFTER the per-session z-score; the conf columns are raw likelihoods (``build._pin_identity_norm`` leaves them
    un-normalized) and are not changed.  x, y * c_t and speed * min(c_{t-1}, c_t) (the speed of a bin comes from two frames; the first bin
    uses its own c), so c = 0 gives exactly 0 = the feature's mean.  ``groups = []`` and ``clip = None`` leave ``X`` untouched.
    """
    if groups:
        X = X.clone()
        for sp, po, cf in groups:
            c = torch.nan_to_num(X[:, :, cf])                                   # (B, T, K) raw likelihood
            if sp is not None:
                X[:, :, sp] = X[:, :, sp] * torch.minimum(torch.cat([c[:, :1], c[:, :-1]], dim=1), c)
            if po is not None:
                X[:, :, po] = X[:, :, po] * c.repeat_interleave(2, dim=-1)
    if clip is not None:
        X = X.clamp(-float(clip), float(clip))
    return X


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class BrainWideTCN(nn.Module):
    """Shared TCN core + per-``(session, region)`` linear heads.

    Upstream attaches one ``Linear(n_latents, N_session)`` head per session.  Here
    the head is split per (session, region), which is mathematically the SAME
    parameterization — regions partition a session's neurons, so a per-session
    ``Linear(n_latents, N)`` is exactly the concatenation of its per-region blocks —
    but it lets the existing per-region loss/metric bucketing work unchanged.

    The heads live on ``region_embedding`` (a ``RegionSpikeEmbedding`` with
    ``readout_type='linear'``), reusing this repo's lazy per-(session, region) head
    construction at calibration time.  Set ``model.model_dim = tcn.n_latents`` so the
    head reads the core's latents directly with no intervening projection (the
    default preset does this); if they differ, a single ``Linear`` bridges them.
    """

    # Keypoint-glitch options (TCNConfig.input_clip / likelihood_gate).  CLASS-LEVEL defaults, off: ``BrainWideRRR`` reuses ``_build_features`` but
    # skips this ``__init__`` (it would build a TCNCore), so without these an RRR model has no such attributes and every RRR run crashed with
    # AttributeError (the 2026-12-01 sweep cells started after the clip/gate change).  ``__init__`` overrides them per instance for the TCN.
    input_clip: float | None = None
    _gate_groups: tuple = ()


    def __init__(
        self,
        feature_mods: list[str],
        config: ModelConfig,
        tcn_config: TCNConfig,
        region_embedding=None,
        subjects: list[str] | None = None,
        sessions: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.model_dim = config.model_dim
        self.region_embedding = region_embedding
        self.tcn_config = tcn_config
        self.objective = str(tcn_config.objective)
        if self.objective not in ("poisson", "mse"):
            raise ValueError(f"model.tcn.objective must be 'poisson' or 'mse', got {self.objective!r}")

        # Encoding only — there is no cross-region path in the upstream model.
        self.region_target_max = 0
        self.region_target_min = 1
        self.use_spatial_field = False
        self.aux_parcel_mean = 0.0
        self.use_gradient_checkpointing = False

        # ------------------------------------------------------------------
        # Fixed feature layout.  The core's input width must be constant, so the
        # (B, T, F) design matrix is laid out once here from the FULL set of
        # behavior/video streams; at forward time a modality that is absent from
        # the batch or excluded from input_mods contributes ZEROS to its own slice
        # rather than changing F.  That is what makes --input_mods subsets and
        # modality dropout well-defined for a concat-input model.
        # ------------------------------------------------------------------
        self.feature_mods = sorted(feature_mods)
        self.feature_slices: dict[str, tuple[int, int]] = {}
        off = 0
        for m in self.feature_mods:
            dim = int(MODALITY_INFO[m]["dim"])
            self.feature_slices[m] = (off, off + dim)
            off += dim
        self.n_feat = off
        if self.n_feat == 0:
            raise ValueError("BrainWideTCN needs at least one behavior/video modality in data_streams.")

        # `encoder_embeddings` is the repo-wide registry of "which behavior/video
        # this checkpoint can be fed" (eval.py reads its keys to resolve
        # --input_mods).  The TCN consumes raw concatenated features rather than
        # per-modality token embedders, so these are Identity placeholders that
        # exist purely to keep that contract (0 params).
        self.encoder_embeddings = nn.ModuleDict({m: nn.Identity() for m in self.feature_mods})

        self.core = TCNCore(
            n_in=self.n_feat,
            n_kp=tcn_config.n_kp,
            n_filt=tcn_config.n_filt,
            kernel_size=tcn_config.kernel_size,
            n_layers=tcn_config.n_layers,
            n_med=tcn_config.n_med,
            n_latents=tcn_config.n_latents,
            relu_wavelets=tcn_config.relu_wavelets,
            relu_latents=tcn_config.relu_latents,
        )
        # Bridge only if the readout width was configured away from n_latents.
        self.latent_proj = (
            nn.Identity() if tcn_config.n_latents == config.model_dim
            else nn.Linear(tcn_config.n_latents, config.model_dim)
        )

        # Per-feature input standardization — upstream's `norm_X`.  See TCNConfig.
        # PER SESSION with fixed train statistics, matching preprocess_session:
        # a single global normalizer (e.g. one BatchNorm) is WRONG here because
        # batches are session-homogeneous, so it would normalize each training
        # batch by that session's statistics but evaluate with a global average
        # matching no session — a train/eval mismatch that shows up as a healthy
        # train loss beside a degrading val metric.  Buffers are registered from
        # the train split (build.register_input_stats_from_train) and are
        # non-persistent, like the calibration buffers.
        self.use_input_norm = bool(tcn_config.input_norm)
        self._input_stats_eids: set[str] = set()
        # Keypoint-glitch robustness: both act on the z-scored design matrix (see TCNConfig), so they need input_norm.
        self.input_clip = None if tcn_config.input_clip is None else float(tcn_config.input_clip)
        self._gate_groups = likelihood_groups(self.feature_slices) if tcn_config.likelihood_gate else []
        if (self._gate_groups or self.input_clip is not None) and not self.use_input_norm:
            raise ValueError("model.tcn.input_clip / likelihood_gate act on the z-scored inputs: they need model.tcn.input_norm=true")

        self.target_norm = TargetNormalizer(tcn_config.smooth_sigma) if self.objective == "mse" else None

        # Input-modality dropout (shared semantics with BrainWide: per-sample, whole
        # modality).  Upstream has none, so the preset leaves it at 0 — but keeping it
        # configurable means the two architectures can be compared under the SAME
        # augmentation when that is the question being asked.
        self.dynamic_mask_ratio_min = config.dynamic_mask_ratio_min
        self.dynamic_mask_ratio_max = config.dynamic_mask_ratio_max

        # Subject/session vocab: unused by the TCN itself (no identity prefix), but
        # `build.save_vocab` snapshots these next to every checkpoint, so keep the
        # same attribute contract.
        subjects = subjects or []
        sessions = sessions or []
        self.subject_to_id: dict[str, int] = {s: i for i, s in enumerate(subjects)}
        self.session_to_id: dict[str, int] = {e: i for i, e in enumerate(sessions)}

    # -- BrainWide-compatible helpers -------------------------------------
    @staticmethod
    def _batch_eid(spk: dict[str, Tensor]) -> str:
        """The single session id for a batch (batches must be session-homogeneous)."""
        eids = spk.get("eid")
        if eids is None:
            raise ValueError(
                "BrainWideTCN expects per-sample 'eid' in mod_dict['spikes']. "
                "Ensure trainer.data.load_meta=true and the dataset emits metadata."
            )
        uniq = set(eids) if isinstance(eids, (list, tuple)) else {eids}
        if len(uniq) != 1:
            raise ValueError(
                f"Batch mixes sessions {sorted(uniq)!r}; batches must be session-homogeneous."
            )
        return next(iter(uniq))

    def is_region_mode(self, input_mods: list[str], target_mods: list[str]) -> bool:
        if self.region_embedding is None:
            return False
        if not target_mods:
            return True
        return set(target_mods).issubset(set(self.region_embedding.region_list))

    @staticmethod
    def _in_stat_name(eid: str, what: str) -> str:
        safe = str(eid).replace(".", "_").replace("-", "_").replace("/", "_")
        return f"_in{what}_{safe}"

    def register_input_stats(self, eid: str, mean: Tensor, std: Tensor) -> None:
        """Register this session's per-feature train-split mean/std (upstream ``norm_X``).

        ``mean``/``std`` are ``(n_feat,)`` in this model's fixed feature layout.
        Idempotent.  Buffers are PERSISTENT: eval loads training's stats from the
        checkpoint rather than re-deriving them from its own config (see
        ``BrainWide.register_input_stats``).
        """
        if not self.use_input_norm:
            return
        key = self._in_stat_name(eid, "mu")
        if key in self._input_stats_eids:
            return
        if mean.numel() != self.n_feat or std.numel() != self.n_feat:
            raise ValueError(
                f"input stats for {eid} have {mean.numel()} features, expected {self.n_feat}."
            )
        dt = getattr(self, "stat_dtype", torch.float32)
        self.register_buffer(key, mean.detach().to(dt).contiguous(), persistent=True)
        self.register_buffer(self._in_stat_name(eid, "sd"),
                             std.detach().to(dt).clamp_min(1e-8).contiguous(), persistent=True)
        self._input_stats_eids.add(key)

    def _input_stats(self, eid: str) -> tuple[Tensor, Tensor]:
        mu_name = self._in_stat_name(eid, "mu")
        if not hasattr(self, mu_name):
            raise RuntimeError(
                f"model.tcn.input_norm is on but no train-split feature stats for session {eid!r}. "
                "Ensure build.register_input_stats_from_train() ran before training/eval."
            )
        return getattr(self, mu_name), getattr(self, self._in_stat_name(eid, "sd"))

    def register_target_stats(self, eid: str, spikes: Tensor, cluster_regions) -> None:
        """Register per-(session, region) train-split target stats (``mse`` only)."""
        if self.target_norm is None or self.region_embedding is None:
            return
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        known = set(self.region_embedding.region_list)
        for region, idx in r2i.items():
            if region in known:
                self.target_norm.register(str(eid), region, spikes[:, :, idx])

    # -- design matrix -----------------------------------------------------
    def _build_features(self, mod_dict, input_mods: list[str], B: int, T: int, device, dtype,
                        eid: str | None = None) -> Tensor:
        """``(B, T, n_feat)`` with a fixed column layout; absent/dropped mods are 0."""
        X = torch.zeros(B, T, self.n_feat, device=device, dtype=dtype)
        usable = [m for m in self.feature_mods if m in input_mods and m in mod_dict]
        if not usable:
            return X

        for m in usable:
            s, e = self.feature_slices[m]
            v = mod_dict[m][m].to(device=device, dtype=dtype)
            if v.dim() == 2:                       # (B, T) -> (B, T, 1)
                v = v.unsqueeze(-1)
            v = v[:, :T, :]
            if v.shape[-1] != e - s:
                raise ValueError(
                    f"Modality {m!r} has width {v.shape[-1]} but MODALITY_INFO says {e - s}."
                )
            X[:, :, s:e] = v

        # Standardize BEFORE masking, so a dropped modality reads as exactly 0 =
        # that feature's mean (i.e. "no information") rather than as a large
        # negative value, which is what zeroing a raw non-zero-mean stream would do.
        if self.use_input_norm and eid is not None:
            # Fixed per-session train stats (upstream norm_X).  Done in fp32 and
            # cast back: the batch is bf16 under accelerate's mixed precision
            # (trainer.use_bf16), where normalization statistics are inaccurate.
            mu, sd = self._input_stats(eid)
            x_dtype = X.dtype
            X = (X.float() - mu) / sd
            if self._gate_groups or self.input_clip is not None:
                X = gate_and_clip(X, self._gate_groups, self.input_clip)
            X = X.to(x_dtype)

        if self.training and self.dynamic_mask_ratio_max > 0.0:
            E = len(usable)
            lo, hi = self.dynamic_mask_ratio_min, self.dynamic_mask_ratio_max
            ratios = lo + (hi - lo) * torch.rand(B, device=device)
            ks = (ratios * E).round().long().clamp(min=0, max=E)
            if (ks > 0).any():
                perm = torch.argsort(torch.rand(B, E, device=device), dim=1)
                below_k = torch.arange(E, device=device).unsqueeze(0) < ks.view(B, 1)
                drop_mask = torch.zeros(B, E, dtype=torch.bool, device=device)
                drop_mask.scatter_(1, perm, below_k)
                keep = torch.ones(B, T, self.n_feat, device=device, dtype=dtype)
                for mi, m in enumerate(usable):
                    s, e = self.feature_slices[m]
                    keep[:, :, s:e] = (~drop_mask[:, mi]).view(B, 1, 1).to(dtype)
                X = X * keep
        return X

    def _latents(self, mod_dict, input_mods: list[str], X: Tensor, eid: str) -> Tensor:
        """``(B, T, n_feat)`` design matrix -> ``(B, T, model_dim)`` latents the region heads read.  A hook:
        ``BrainWideCNN`` overrides it to put its pixel trunks in front (it also reads the raw frames in ``mod_dict``)."""
        return self.latent_proj(self.core(X))

    # -- forward -----------------------------------------------------------
    def forward(
        self,
        mod_dict: dict[str, dict[str, Tensor]],
        input_mods: list[str] | None = None,
        target_mods: list[str] | None = None,
        context_mods: list[str] | None = None,
        region_masking: bool = False,
    ) -> BrainWideOutput:
        """Behavior/video → per-region spike rates (encoding only).

        ``context_mods`` / ``region_masking`` are accepted so the signature matches
        ``BrainWide`` (the trainer and inference call both), but the upstream model
        has no cross-region path — passing region context is a configuration error
        rather than something to silently ignore.
        """
        input_mods = list(input_mods or [])
        target_mods = list(target_mods or [])
        if context_mods:
            raise ValueError(
                "BrainWideTCN is encoding-only and cannot take cross-region spike context "
                "(got context_mods=%r). Evaluate it with --mode encoding." % (context_mods,)
            )
        if not self.is_region_mode(input_mods, target_mods):
            raise ValueError(f"target_mods must be brain regions; got {target_mods}.")

        spikes = mod_dict["spikes"]["spikes"]                       # (B, T, N) raw counts
        cluster_regions = mod_dict["spikes"]["cluster_regions"]
        eid = self._batch_eid(mod_dict["spikes"])
        B, T, _ = spikes.shape
        device = spikes.device

        known = set(self.region_embedding.region_list)
        r2i = self.region_embedding.get_region_to_indices(cluster_regions)
        active_regions = sorted(set(r2i).intersection(known))
        scored_regions = [r for r in active_regions if not target_mods or r in target_mods] or active_regions
        if not scored_regions:
            raise ValueError("No active known regions in batch — nothing to predict.")

        X = self._build_features(mod_dict, input_mods, B, T, device, spikes.dtype, eid=eid)
        z = self._latents(mod_dict, input_mods, X, eid)             # (B, T, D)

        poisson = nn.PoissonNLLLoss(reduction="sum", log_input=True)
        mod_preds, mod_targets, mod_loss, mod_n_examples, mod_shape_info = {}, {}, {}, {}, {}
        batch_idx = torch.arange(B, device=device)
        for region in scored_regions:
            idx = r2i[region]
            gt = spikes[:, :, idx]                                  # (B, T, N_r) raw counts
            head_out = self.region_embedding.decode(z, region, eid)  # (B, T, N_r)

            if self.objective == "poisson":
                log_rates = head_out
                mod_loss[region] = poisson(log_rates, gt)
            else:
                # Faithful upstream objective: regress the smoothed, z-scored target.
                mu, sd = self.target_norm.stats(eid, region)
                tgt_z = (self.target_norm.smooth(gt) - mu) / sd
                mod_loss[region] = ((head_out - tgt_z) ** 2).sum()
                # De-standardize to a rate for the metric path (upstream clips at 1e-3).
                rate = (head_out * sd + mu).clamp_min(1e-3)
                log_rates = rate.log()

            # mod_preds is consumed as LOG rates everywhere downstream (inference
            # exponentiates it), so both objectives publish log rates here.
            mod_preds[region] = log_rates
            mod_targets[region] = gt
            mod_n_examples[region] = log_rates.numel()
            mod_shape_info[region] = {
                "r2i": idx, "B": B, "T": T, "N": gt.shape[-1], "batch_idx": batch_idx,
            }

        n = max(len(mod_loss), 1)
        total_loss = sum(mod_loss.values()) / n if mod_loss else torch.zeros((), device=device)

        # Upstream's temporal-smoothness penalty on the conv bank.  Routed through
        # aux_loss because the trainer adds it AFTER per-region normalization (it is
        # a single model-level regularizer, not a per-region term).
        aux = None
        if self.tcn_config.smoothing_penalty > 0.0:
            aux = self.tcn_config.smoothing_penalty * self.core.smoothness_penalty()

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

    def generate(self, mod_dict, input_mods=None, target_mods=None, context_mods=None) -> BrainWideOutput:
        return self.forward(
            mod_dict, input_mods=input_mods, target_mods=target_mods, context_mods=context_mods,
        )
