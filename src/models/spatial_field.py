"""Continuous spatial-field readout core (locate → identify design).

New modules for the global tokenizer/detokenizer refactor (see
``DESIGN_global_readout.md``).  Additive and self-contained — nothing here is
wired into ``BrainWide`` yet; these are unit-tested in isolation first.

Two anchor tiers, opposite cost profiles (the key design decision):

* **Coarse field latents** ``M`` — the decoder's brain-field tokens (built in
  ``brainwide.py``); deep, ``O((M·T)²)``, kept small (``M≈32`` for 6 sessions).
* **Fine Gaussian-splat anchors** ``K_gs`` — a *static, brain-wide* atlas of
  MERFISH+ephys splats (``K_gs≈10k–30k`` at 200–300µm) read by ``GSField`` via
  cheap k-NN.  Parcellation fineness lives here, never in deep attention.

Unlike the neuron-*signature* path (`FeatureNeuronSignature`), coordinates DO
enter here — the whole point of a spatial field is that nearby locations behave
similarly.  xyz is fed to the location query and to the GS k-NN; it is never used
to *identify* a neuron (co-located neurons share it), only to *place* it.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from src.constants import EPHYS_N_FEATURES, MERFISH_N_FEATURES, WAVEFORM_N_FEATURES
from src.models.embedder import (
    FeatureNeuronSignature,
    NeuronIDEmbedder,
    _MultiLayerCrossAttention,
    compute_neuron_stats_signature,
    stats_signature_dim,
)


def orthogonal_anchor_code(num_anchors: int, dim: int, scale: float = 1.0) -> Tensor:
    """``(M, dim)`` fixed, mutually orthogonal identity codes for the M field anchors.

    Rows 1..M of the DCT-II basis (row 0, the constant, is skipped — it would just
    reproduce the shared ``mask_token`` direction).  Closed-form, so it is
    identical at train and eval time with no seed or checkpoint to carry, and
    exactly orthogonal, so no two anchor query groups start alike.

    Why fixed rather than learned: the M anchor groups enter the decoder
    permutation-identical (same ``mask_token``, same sinusoidal time PE, same RoPE
    positions) and are consumed by ONE shared readout, so nothing breaks the
    symmetry — unlike ``region_pe``, whose R groups each feed their own
    detokenizer against their own targets.  The learnable zero-init ``anchor_pe``
    this replaces bore that out: after 8000 steps its 32 codes were 98.6%
    collinear and only 11% of their norm was anchor-distinguishing, so the field
    ran at rank ≈1.  (Same checkpoint, per-region ``region_pe``: 98%.)

    ``scale`` is in units of the sinusoidal time PE's norm, ``sqrt(dim/2)`` — the
    other half of the fix, since the code shares a residual stream with that PE
    and the old one sat at 0.07% of it.
    """
    if num_anchors >= dim:
        raise ValueError(f"num_anchors ({num_anchors}) must be < model_dim ({dim}) "
                         f"for the anchor codes to be mutually orthogonal.")
    m = torch.arange(1, num_anchors + 1, dtype=torch.float32).unsqueeze(1)   # (M,1)
    d = torch.arange(dim, dtype=torch.float32).unsqueeze(0)                  # (1,D)
    code = torch.cos(math.pi * m * (2.0 * d + 1.0) / (2.0 * dim))            # (M,D)
    code = code / code.norm(dim=1, keepdim=True)                             # unit rows
    return code * (float(scale) * math.sqrt(dim / 2.0))


# ---------------------------------------------------------------------------
# Fine Gaussian-splat spatial term (tier 2: K_gs anchors, cheap k-NN)
# ---------------------------------------------------------------------------

class GSField(nn.Module):
    """k-NN Gaussian-splat over static atlas anchors: query xyz → ``(..., out_dim)``.

    Holds a *brain-wide* anchor cloud (``xyz (K,3)`` in metres, ``feat (K,F)`` =
    MERFISH⊕ephys payload) registered once as non-persistent buffers.  A query
    coordinate reads its ``k`` nearest anchors, Gaussian-weights them by distance
    (learnable ``sigma``), and projects the weighted payload to ``out_dim``.

    Two query paths:
    * precomputed k-NN (``knn_idx``/``knn_dist``) — for recorded neurons whose xyz
      is fixed, cache the k-NN once (h5) and just gather here (train hot path);
    * on-the-fly (``query_xyz``) — for virtual/probe coordinates, chunked top-k.

    Fineness (large ``K``) is free: cost is ``O(Q·k)``, never ``O(K²)`` and never
    in deep attention.

    Two things carried by an anchor, summed before the interpolation:
    * ``payload(feat)`` — the static MERFISH⊕ephys atlas features.  Rank-limited by
      construction: measured participation ratio 6.47 across the 33,652 atlas
      anchors, and only **1.52** after the k-NN pooling, i.e. the location channel
      the readout actually sees carried ~1.5 usable dimensions.
    * ``code_proj(code)`` — an optional LEARNED per-anchor embedding
      (``code_dim > 0``).  Its rank is bounded by the number of distinct
      neighbourhoods the recordings touch (1,708 on the 6 IBL sessions), not by the
      82 atlas features, which is the only way past that ceiling.  It is
      interpolated by the same Gaussian kernel, so it stays spatially smooth and a
      neuron near known anchors still reads a sensible code.

    ``normalize_knn_dist`` divides the k-NN distances by the k-th one before the
    kernel, which is what makes ``log_sigma`` trainable — see the config note.
    """

    # Small enough that the code starts as a perturbation of the atlas payload
    # (so step 0 ≈ the atlas-only field) and grows only where it earns gradient.
    CODE_INIT_STD = 0.02

    def __init__(self, feat_dim: int, out_dim: int, hidden_dim: int = 64,
                 k: int = 16, sigma_init_m: float = 3e-4,
                 normalize_knn_dist: bool = True, sigma_rel_init: float = 0.4,
                 code_dim: int = 0):
        super().__init__()
        self.k = int(k)
        self.normalize_knn_dist = bool(normalize_knn_dist)
        # Bandwidth is a FRACTION of the k-th-NN distance when normalized (unitless,
        # density-adaptive) and absolute metres otherwise.  Global scalar either way
        # (per-anchor anisotropy is the option-B upgrade).
        sigma_init = sigma_rel_init if self.normalize_knn_dist else sigma_init_m
        self.log_sigma = nn.Parameter(torch.tensor(math.log(float(sigma_init))))
        # Small payload MLP keeps params low (anti-overfit): F -> hidden -> out.
        self.payload = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim),
        )
        # Learned per-anchor codebook, sized at register_anchors() time (K belongs
        # to the atlas, not the config).  Declared here so `self.code` is always a
        # valid attribute and the parameter slot exists before any state-dict load.
        self.code_dim = int(code_dim)
        self.register_parameter("code", None)
        self.code_proj = nn.Linear(self.code_dim, out_dim, bias=False) if self.code_dim > 0 else None
        self._has_anchors = False

    def register_anchors(self, xyz: Tensor, feat: Tensor) -> None:
        """Register the static anchor cloud (non-persistent, like calibration).

        The learned codebook is (re)allocated here, since only now is ``K`` known.
        It is a real parameter and IS checkpointed, so both train and eval must
        register the same atlas before loading a state dict — which they do, via
        ``build.register_calibration_from_train``."""
        assert xyz.ndim == 2 and xyz.shape[1] == 3, f"xyz must be (K,3), got {tuple(xyz.shape)}"
        assert feat.ndim == 2 and feat.shape[0] == xyz.shape[0], "feat must be (K,F) aligned to xyz"
        self.register_buffer("anchor_xyz", xyz.float().contiguous(), persistent=False)
        self.register_buffer("anchor_feat", feat.float().contiguous(), persistent=False)
        if self.code_dim > 0 and (self.code is None or self.code.shape[0] != xyz.shape[0]):
            code = torch.empty(xyz.shape[0], self.code_dim, device=xyz.device)
            nn.init.normal_(code, std=self.CODE_INIT_STD)
            self.code = nn.Parameter(code)
        self._has_anchors = True

    def _knn(self, q: Tensor, chunk: int = 4096) -> tuple[Tensor, Tensor]:
        """Brute-force k-NN of ``q (Q,3)`` against anchors, chunked over Q.
        Returns ``(idx (Q,k), dist (Q,k))``."""
        idx_out, dist_out = [], []
        a = self.anchor_xyz                                    # (K,3)
        k = min(self.k, a.shape[0])
        for s in range(0, q.shape[0], chunk):
            d = torch.cdist(q[s:s + chunk], a)                 # (chunk, K)
            dist, idx = torch.topk(d, k, dim=1, largest=False)
            idx_out.append(idx); dist_out.append(dist)
        return torch.cat(idx_out, 0), torch.cat(dist_out, 0)

    def forward(self, query_xyz: Tensor | None = None,
                knn_idx: Tensor | None = None, knn_dist: Tensor | None = None) -> Tensor:
        """Return the GS term ``(..., out_dim)``.

        Provide either ``query_xyz (..., 3)`` (on-the-fly k-NN) OR precomputed
        ``knn_idx (..., k)`` + ``knn_dist (..., k)`` (gather)."""
        if not self._has_anchors:
            raise RuntimeError("GSField.register_anchors() must be called before forward().")
        if knn_idx is None:
            assert query_xyz is not None, "GSField.forward needs query_xyz or knn_idx."
            lead = query_xyz.shape[:-1]
            idx, dist = self._knn(query_xyz.reshape(-1, 3))
        else:
            assert knn_dist is not None, "knn_idx requires knn_dist."
            lead = knn_idx.shape[:-1]
            idx, dist = knn_idx.reshape(-1, self.k), knn_dist.reshape(-1, self.k)
        payload = self.payload(self.anchor_feat[idx])          # (Q, k, out)
        if self.code is not None:
            # Learned per-anchor code, interpolated by the SAME kernel as the atlas
            # payload (so it inherits the spatial smoothness rather than becoming a
            # per-site lookup table).
            payload = payload + self.code_proj(self.code[idx].to(payload.dtype))
        if self.normalize_knn_dist:
            # Unitless, density-adaptive: the k-th neighbour always lands at 1.0, so
            # the kernel never drifts into its flat tail and log_sigma keeps a real
            # gradient regardless of local anchor spacing.
            dist = dist / dist.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        sigma = self.log_sigma.exp()
        w = F.softmax(-(dist ** 2) / (2 * sigma ** 2 + 1e-12), dim=-1)   # (Q, k)
        out = (w.unsqueeze(-1) * payload).sum(dim=1)           # (Q, out)
        return out.reshape(*lead, out.shape[-1])


# ---------------------------------------------------------------------------
# Two cross-attention reads over the shared field: locate (gs) + identify (calib)
# ---------------------------------------------------------------------------

class GlobalSpikeDetokenizer(nn.Module):
    """``z_field (B,M,T,D)`` + per-neuron ``q_id`` (calib) & ``gs`` (location) -> ``(B,T,N)`` log rates.

    Two query types read the SAME M brain-field latents (per timestep), mirroring
    the per-region cross-attn detokenizer but keyed continuously:

    * **Locate** — ``gs`` (the fine atlas interpolation, per-location) cross-attends
      over the field → ``read``; ``z_loc = read + gs`` (the ``+ gs`` skip is the fine
      spatial tier the M coarse latents can't represent).  ``mu_loc = loc_head(z_loc)``
      is the location-shared baseline (identical for site-mates by construction).
    * **Identify** — ``q_id`` (= the per-neuron calibration signature, static like
      the per-region detokenizer's neuron-ID query) cross-attends over the field →
      ``delta = id_proj(read_id)``, the per-neuron term.  Time-variation comes from
      the field KV (not the static query), so no ``z_loc`` is needed here — this is
      the ONLY channel that separates site-mates, and it depends solely on calib.

    ``log_rate = mu_loc + delta``.  Kept shallow (``locate_layers`` 1–2) — if it
    needs depth, fix the field, don't deepen the readout.

    **Identity tokens** (``id_kv``, mirroring ``RegionSpikeDetokenizer``).  Both
    arms optionally take the model's projected ``[subject, session]`` prefix as
    extra K/V.  Both, not just identify: ``gs`` is keyed on CCF coordinates, so the
    same location in two sessions produces a byte-identical ``gs`` — without this,
    ``mu_loc`` is session-blind, which is unsatisfiable the moment
    ``aux_parcel_mean`` pins it to a *session's* region PSTH.
    """

    def __init__(self, model_dim: int, hidden_dim: int, locate_layers: int = 1,
                 identify_layers: int = 1, num_heads: int = 4, dropout: float = 0.1,
                 zero_init: bool = False):
        super().__init__()
        H = hidden_dim
        self.in_proj = nn.Linear(model_dim, H)                # shared field read-in
        self.locate = _MultiLayerCrossAttention(              # gs-query -> mu_loc
            num_layers=locate_layers, d_model=H, nhead=num_heads,
            dim_feedforward=H * 4, dropout=dropout,
        )
        self.identify = _MultiLayerCrossAttention(            # calib-query -> delta
            num_layers=identify_layers, d_model=H, nhead=num_heads,
            dim_feedforward=H * 4, dropout=dropout,
        )
        self.loc_head = nn.Linear(H, 1)                       # mu_loc (location baseline)
        self.id_proj = nn.Linear(H, 1)                        # delta (per-neuron)
        if zero_init:
            # Paired with model.objective="mse" (region_tokenizer.zero_init_readout):
            # zeroing BOTH heads makes log_rate = mu_loc + delta = 0, i.e. the emitted
            # z-score is 0, which de-standardizes to exactly the per-neuron train mean
            # rate — the null model (BPS 0 at step 0) instead of starting below it.
            # Both must be zeroed: mu_loc alone would leave delta's O(1) noise, which
            # `sd` rescales into a badly wrong rate.  Gradients still flow, since each
            # neuron's query/KV inputs differ (no symmetry to break).
            for head in (self.loc_head, self.id_proj):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, z_field: Tensor, q_id: Tensor, gs: Tensor,
                id_kv: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``z_field (B,M,T,D), q_id/gs (N,H) -> log_rate/mu_loc (B,T,N)``.

        ``id_kv: (B, n_id, H)`` (optional) — identity tokens already projected to
        the readout hidden dim; constant over time, so broadcast across T and
        appended to the field K/V that BOTH arms read."""
        B, M, T, _ = z_field.shape
        N, H = gs.shape
        kv = self.in_proj(z_field).permute(0, 2, 1, 3).reshape(B * T, M, H)   # (B*T, M, H)
        if id_kv is not None:
            n_id = id_kv.shape[1]
            id_kv = id_kv.unsqueeze(1).expand(B, T, n_id, -1).reshape(B * T, n_id, -1)
            kv = torch.cat([kv, id_kv.to(kv.dtype)], dim=1)                   # (B*T, M+n_id, H)
        # locate: gs queries the field, + gs skip (fine spatial tier)
        gq = gs.unsqueeze(0).expand(B * T, -1, -1)                            # (B*T, N, H)
        loc_read, _ = self.locate(gq, kv)                                     # (B*T, N, H)
        z_loc = loc_read + gs.unsqueeze(0)                                    # (B*T, N, H)
        mu = self.loc_head(z_loc).squeeze(-1)                                 # (B*T, N)
        # identify: calib queries the SAME field (time-varying KV) -> per-neuron delta
        iq = q_id.unsqueeze(0).expand(B * T, -1, -1)                          # (B*T, N, H)
        id_read, _ = self.identify(iq, kv)                                    # (B*T, N, H)
        delta = self.id_proj(id_read).squeeze(-1)                             # (B*T, N)
        log_rate = (mu + delta).reshape(B, T, N)
        return log_rate, mu.reshape(B, T, N)


# ---------------------------------------------------------------------------
# Global spike tokenizer: context neurons' spikes -> encoder context tokens
# ---------------------------------------------------------------------------

class _KVCrossAttnLayer(nn.Module):
    """Cross-attn + FFN with SEPARATE key and value tensors (unlike
    ``_CrossAttentionLayer``, which ties K=V).  Used by the tokenizer so location
    (``gs``) drives the key while identity+activity drives the value."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.nq = nn.LayerNorm(d_model)
        self.nk = nn.LayerNorm(d_model)
        self.nv = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        out, _ = self.attn(query=self.nq(query), key=self.nk(key), value=self.nv(value))
        x = query + self.dropout(out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class GlobalSpikeTokenizer(nn.Module):
    """Compress CONTEXT neurons' spikes into ``num_ctx_tokens`` encoder groups.

    The transpose of the detokenizer's read: the detokenizer READS the field with a
    per-neuron ``gs`` (location) query; this WRITES the population into a set of
    location-anchor query tokens, routed by the SAME ``gs`` key.  So location
    (``gs``) routes in both directions, identity (``calib``) distinguishes the
    neuron in both directions:

    * **query** — ``num_ctx_tokens`` learnable location-anchor tokens (mirror of the
      field's M anchors; set ``num_ctx_tokens = num_anchors`` for the strict
      basis-tied form).
    * **key** — ``gs`` (per-neuron location / atlas), so anchors pool neurons by
      location — the transpose of a target reading the field by its ``gs``.
    * **value** — ``spike_in(count) + calib`` (per-neuron activity tagged by
      identity).  Location is NOT in the value; identity is NOT in the key.

    Population-size-agnostic (cost/output independent of ``Nc``).  Target neurons'
    spikes never enter here, so cross-region prediction has no shortcut.
    """

    def __init__(self, model_dim: int, hidden_dim: int, num_layers: int,
                 num_heads: int, num_ctx_tokens: int, dropout: float = 0.1):
        super().__init__()
        self.num_ctx_tokens = int(num_ctx_tokens)
        self.spike_in = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        # Learnable location-anchor queries (mirror of the field's M anchor tokens).
        self.anchor_q = nn.Parameter(torch.randn(1, self.num_ctx_tokens, hidden_dim))
        self.layers = nn.ModuleList([
            _KVCrossAttnLayer(hidden_dim, num_heads, hidden_dim * 4, dropout)
            for _ in range(num_layers)
        ])
        self.out_proj = nn.Linear(hidden_dim, model_dim)
        # Set by GlobalSpikeReadout.set_use_gradient_checkpointing.  These layers
        # live in a plain ModuleList (they need separate K and V, so they are not
        # _MultiLayerCrossAttention), which is exactly why they were missed by the
        # checkpointing sweep for so long — and they are the single largest
        # activation store in the spatial path: the K/V LayerNorms materialize the
        # broadcast (B*T, N_c, H) context, several tensors per layer, over ALL
        # context neurons.  That is what OOMs the backward, not the detokenizer.
        self.use_checkpointing = False

    def forward(self, spikes_ctx: Tensor, gs: Tensor, calib: Tensor) -> Tensor:
        """``spikes_ctx (B,T,Nc), gs/calib (Nc,H) -> (B,T,num_ctx_tokens,D)``.

        key = ``gs`` (location); value = ``spike_in(count) + calib`` (activity+identity);
        query = location anchors.  K/V are fixed context neurons across layers; only
        the anchor queries refine — the exact transpose of the detokenizer."""
        b, t, n = spikes_ctx.shape
        act = self.spike_in(spikes_ctx.float().reshape(b * t, n, 1))     # (B*T, Nc, H)
        value = act + calib.unsqueeze(0)                                # activity + identity
        key = gs.unsqueeze(0).expand(b * t, -1, -1)                     # location (routing)
        q = self.anchor_q.expand(b * t, -1, -1)                         # (B*T, C, H)
        ckpt = self.use_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if ckpt:
                q = checkpoint(layer, q, key, value, use_reentrant=False)
            else:
                q = layer(q, key, value)                                # (B*T, C, H)
        out = self.out_proj(q)                                          # (B*T, C, D)
        return out.reshape(b, t, self.num_ctx_tokens, -1)


# ---------------------------------------------------------------------------
# Global readout: NeuronIDEmbedder (calib identity) + GSField (location) + detokenizer over ALL neurons
# ---------------------------------------------------------------------------

class GlobalSpikeReadout(nn.Module):
    """Session-global spike readout (drop-in ``region_embedding`` for the spatial path).

    Replaces the per-region tokenizer/detokenizer with ONE shared pair over all of a
    session's neurons.  Two per-neuron queries read the shared field: ``gs`` (fine
    atlas interpolation at xyz → location) and ``q_id`` (the ``signature_source``
    identity signature).  Session identity — which ``gs`` cannot carry, being
    CCF-keyed and therefore shared across sessions — enters through the
    ``[subject, session]`` identity tokens appended to the readout's K/V.  Regions
    survive only as ``region_list`` + eval-time bucketing.
    Duck-types the pieces
    ``build.py`` / ``trainer`` / ``inference`` need from ``RegionSpikeEmbedding``
    (``region_list``, ``get_region_to_indices``, ``register_calibration``,
    ``calibrated_eids``, ``set_use_gradient_checkpointing``, ``supports_region_context``).
    """

    def __init__(self, region_list: list[str], output_dim: int, cfg):
        super().__init__()
        self.output_dim = output_dim
        self.region_list = sorted(region_list)
        self.calibrated_eids: set[str] = set()
        H = int(cfg.hidden_dim)
        self.num_anchors = int(getattr(cfg, "num_anchors", 32))   # M — small on purpose

        # Identity = the per-neuron signature the identify arm queries with, built
        # from the SAME `signature_source` token set the per-region path uses
        # (`_`-joined subset of {calibration, merfish, ephys, waveform, stats}).
        #
        # The original design kept merfish/ephys OUT of identity, on the grounds
        # that location lives entirely in `gs`.  That separation is preserved in
        # spirit but no longer enforced: `gs` is location-POOLED (byte-identical for
        # co-located site-mates), so with `calibration` alone the identify arm has a
        # single, measurably collinear channel doing all the work.  Adding the atlas
        # branches gives it a biological prior to regularise against; the per-neuron
        # tie-breaking still comes only from `calibration` (and `waveform`/`stats`).
        # Default here is `calibration_merfish_ephys` (scripts/train.sh --spatial_field).
        self.signature_source = str(getattr(cfg, "signature_source", "calibration"))
        _valid = {"calibration", "merfish", "ephys", "waveform", "stats"}
        _tokens = set(self.signature_source.split("_"))
        assert _tokens and not (_tokens - _valid), (
            f"Unknown signature_source {self.signature_source!r} "
            f"(tokens must be a non-empty subset of {sorted(_valid)})"
        )
        self.uses_calibration = "calibration" in _tokens
        self._needs_merfish = "merfish" in _tokens
        self._needs_ephys = "ephys" in _tokens
        self._needs_waveform = "waveform" in _tokens
        self._needs_stats = "stats" in _tokens
        self.uses_features = bool(_tokens & {"merfish", "ephys", "waveform", "stats"})
        # Computed fingerprint width (see embedder.compute_neuron_stats_signature).
        # NOTE: unlike the per-region path, which computes it per (session, region),
        # here it is computed over the session's WHOLE population — so its
        # population-coupling block references the full recording, not one region.
        self.stats_acf_lags = int(getattr(cfg, "stats_acf_lags", 20))
        self.stats_fft_bands = int(getattr(cfg, "stats_fft_bands", 16))
        self.stats_use_corr = bool(getattr(cfg, "stats_use_corr", True))
        self.stats_corr_dims = int(getattr(cfg, "stats_corr_dims", 16))
        self.stats_dim = stats_signature_dim(
            self.stats_acf_lags, self.stats_fft_bands,
            self.stats_use_corr, self.stats_corr_dims,
        ) if self._needs_stats else 0
        # Built only when the source needs it: a calibration-only source keeps the
        # historical raw-NeuronIDEmbedder path with no extra parameters.
        self.neuron_id = (
            NeuronIDEmbedder(hidden_dim=H, window_len=cfg.window_len)
            if self.uses_calibration else None
        )
        self.signature_field = FeatureNeuronSignature(
            out_dim=H, hidden_dim=H,
            merfish_dim=MERFISH_N_FEATURES if self._needs_merfish else 0,
            ephys_dim=EPHYS_N_FEATURES if self._needs_ephys else 0,
            waveform_dim=WAVEFORM_N_FEATURES if self._needs_waveform else 0,
            calib_dim=H if self.uses_calibration else 0,
            stats_dim=self.stats_dim,
            dropout=cfg.tf_drop_rate,
        ) if self.uses_features else None
        # Learned "identity absent" vector for optional identity dropout (probe /
        # atlas-only fallback); default off (drop_identity=0).
        self.drop_identity = float(getattr(cfg, "drop_identity", 0.0))
        self.null_id = nn.Parameter(torch.zeros(1, H))
        self.gs = GSField(
            feat_dim=MERFISH_N_FEATURES + EPHYS_N_FEATURES, out_dim=H,
            hidden_dim=int(getattr(cfg, "gs_hidden", 64)),
            k=int(getattr(cfg, "gs_k", 16)),
            sigma_init_m=float(getattr(cfg, "gs_sigma_init_um", 300.0)) * 1e-6,
            normalize_knn_dist=bool(getattr(cfg, "gs_normalize_knn_dist", True)),
            sigma_rel_init=float(getattr(cfg, "gs_sigma_rel_init", 0.4)),
            code_dim=int(getattr(cfg, "gs_code_dim", 32)),
        )
        locate_layers = int(getattr(cfg, "locate_layers", 1))
        identify_layers = getattr(cfg, "identify_layers", None)
        self.detok = GlobalSpikeDetokenizer(
            model_dim=output_dim, hidden_dim=H,
            locate_layers=locate_layers,
            identify_layers=locate_layers if identify_layers is None else int(identify_layers),
            num_heads=cfg.num_heads, dropout=cfg.tf_drop_rate,
            zero_init=bool(getattr(cfg, "zero_init_readout", False)),
        )
        # Cross-region spike context (Phase 5): compress OTHER neurons' spikes into
        # a fixed set of encoder tokens (neuron key = gs [location] + calib [identity]).
        self.num_ctx_tokens = int(getattr(cfg, "num_ctx_tokens", 8))
        self.tokenizer = GlobalSpikeTokenizer(
            model_dim=output_dim, hidden_dim=H,
            num_layers=int(getattr(cfg, "num_layers", 1)),
            num_heads=cfg.num_heads, num_ctx_tokens=self.num_ctx_tokens,
            dropout=cfg.tf_drop_rate,
        )
        # Feed the model's [subject, session] prefix into the readout as extra
        # cross-attention K/V (same contract as RegionSpikeEmbedding.id_proj).  The
        # per-region path has had this since the identity-token change; the global
        # readout had NO session channel at all — `gs` is CCF-keyed and therefore
        # identical across sessions, so every session-specific signal had to squeeze
        # through the calibration signature alone.
        self.use_identity_tokens = bool(getattr(cfg, "use_identity_tokens", True))
        self.id_proj = nn.Linear(output_dim, H) if self.use_identity_tokens else None
        # Learned marker added to context groups (like BehaviorEmbedder.mod_emb).
        self.ctx_emb = nn.Parameter(torch.zeros(1, 1, output_dim))
        # Coarse M anchor identity codes for the decoder's field query tokens.
        # FIXED and orthogonal, not learned: see orthogonal_anchor_code().  Buffer,
        # non-persistent — it is closed-form, so it is rebuilt identically wherever
        # the model is constructed and never has to travel in a checkpoint.
        self.anchor_code_scale = float(getattr(cfg, "anchor_code_scale", 1.0))
        self.register_buffer(
            "anchor_code",
            orthogonal_anchor_code(self.num_anchors, output_dim, self.anchor_code_scale),
            persistent=False,
        )
        self._regions_by_eid: dict[str, list[str]] = {}
        self._knn_cache: dict[str, tuple[Tensor, Tensor]] = {}
        self._has_anchors = False

    # --- duck-typed helpers -------------------------------------------------
    @staticmethod
    def _key(region: str) -> str:
        return str(region).replace(".", "_").replace("-", "_").replace("/", "_")

    def get_region_to_indices(self, cluster_regions) -> dict[str, list[int]]:
        if (isinstance(cluster_regions, list) and cluster_regions
                and not isinstance(cluster_regions[0], str)):
            cluster_regions = cluster_regions[0]
        if isinstance(cluster_regions, np.ndarray):
            cluster_regions = cluster_regions.tolist()
        r2i: dict[str, list[int]] = {}
        for i, r in enumerate(cluster_regions):
            r2i.setdefault(str(r), []).append(i)
        return r2i

    def supports_region_context(self) -> bool:
        return True    # GlobalSpikeTokenizer (Phase 5) wired

    def set_use_gradient_checkpointing(self, flag: bool) -> None:
        # Both readout stacks, not just the detokenizer's: GlobalSpikeTokenizer's
        # _KVCrossAttnLayers are a plain ModuleList (separate K and V), so an
        # isinstance sweep for _MultiLayerCrossAttention alone silently left the
        # context read-in unchecked — the largest activation store on this path.
        for m in self.modules():
            if isinstance(m, (_MultiLayerCrossAttention, GlobalSpikeTokenizer)):
                m.use_checkpointing = bool(flag)

    # --- registration -------------------------------------------------------
    def register_gs_anchors(self, xyz: Tensor, feat: Tensor) -> None:
        self.gs.register_anchors(xyz, feat)
        self._has_anchors = True
        self._knn_cache.clear()

    def _buf(self, eid: str, kind: str) -> Tensor:
        name = f"_g_{kind}__{self._key(eid)}"
        if not hasattr(self, name):
            raise RuntimeError(f"GlobalSpikeReadout: no {kind} for session {eid!r}; "
                               f"register_calibration must run first.")
        return getattr(self, name)

    def register_calibration(self, eid: str, spikes: Tensor,
                             cluster_regions: list[str],
                             features: dict[str, Tensor] | None = None) -> None:
        """Store this session's ALL-neuron calibration spikes + atlas features.

        Same signature as ``RegionSpikeEmbedding.register_calibration`` so
        ``build.register_calibration_from_train`` calls it unchanged.  ``spikes``
        (M,T,N) and ``features`` (cluster_xyz/merfish/ephys/waveform, each (N,·))
        are in the session's fixed neuron order (== the batch spike order)."""
        eid = str(eid)
        if features is None or not all(
                k in features for k in ("cluster_xyz", "cluster_merfish",
                                        "cluster_ephys", "cluster_waveform")):
            raise RuntimeError(
                "GlobalSpikeReadout needs cluster_{xyz,merfish,ephys,waveform} in the h5 "
                "metadata (run datasets/ephys/precompute_*.py + add_cluster_xyz.py).")
        self.register_buffer(f"_g_calib__{self._key(eid)}",
                             spikes.detach().contiguous().float(), persistent=False)
        if self._needs_stats:
            # Closed-form fingerprint over the SAME fixed train-split trials, frozen
            # here so the forward only runs the trained `stats_in` read-in.
            self.register_buffer(
                f"_g_stats__{self._key(eid)}",
                compute_neuron_stats_signature(
                    spikes.detach().float(),
                    acf_lags=self.stats_acf_lags, fft_bands=self.stats_fft_bands,
                    use_corr=self.stats_use_corr, corr_dims=self.stats_corr_dims,
                ).contiguous(),
                persistent=False,
            )
        for kind, key in (("xyz", "cluster_xyz"), ("merfish", "cluster_merfish"),
                          ("ephys", "cluster_ephys"), ("waveform", "cluster_waveform")):
            self.register_buffer(f"_g_{kind}__{self._key(eid)}",
                                 features[key].detach().contiguous().float(), persistent=False)
        self._regions_by_eid[eid] = [str(r) for r in cluster_regions]
        self._knn_cache.pop(eid, None)
        self.calibrated_eids.add(eid)

    def _ensure_anchors(self) -> None:
        """Bootstrap: if no brain-wide atlas anchors were registered, use the
        union of all registered sessions' neurons (xyz + merfish⊕ephys) as the
        GS anchor cloud.  Replace with a real ``precompute_gs_anchors.py`` atlas
        for finer parcellation (Phase 0)."""
        if self._has_anchors:
            return
        xyzs, feats = [], []
        for eid in sorted(self.calibrated_eids):
            xyzs.append(self._buf(eid, "xyz"))
            feats.append(torch.cat([self._buf(eid, "merfish"), self._buf(eid, "ephys")], dim=-1))
        if not xyzs:
            raise RuntimeError("GlobalSpikeReadout: no anchors and no registered sessions.")
        self.gs.register_anchors(torch.cat(xyzs, 0), torch.cat(feats, 0))
        self._has_anchors = True

    def _get_knn(self, eid: str, xyz: Tensor) -> tuple[Tensor, Tensor]:
        if eid not in self._knn_cache:
            self._ensure_anchors()
            idx, dist = self.gs._knn(xyz)
            self._knn_cache[eid] = (idx, dist)
        return self._knn_cache[eid]

    def _apply_id_drop(self, calib: Tensor, force: bool | None) -> Tensor:
        """Optionally replace the calib identity with a learned null (per neuron).

        ``force=True`` = unconditional null (atlas-only probe / held-out neurons);
        else Bernoulli with prob ``drop_identity`` at train time (off by default)."""
        N = calib.shape[0]
        null = self.null_id.expand(N, -1)
        if force:
            return null
        if not self.training or self.drop_identity <= 0.0:
            return calib
        keep = (torch.rand(N, 1, device=calib.device) >= self.drop_identity).to(calib.dtype)
        return keep * calib + (1.0 - keep) * null

    # --- readout ------------------------------------------------------------
    def neuron_queries(self, eid: str, drop_identity: bool | None = None
                       ) -> tuple[Tensor, Tensor]:
        """All-neuron ``(q_id, gs)`` for session ``eid`` (each ``(N,H)``).

        ``q_id`` = per-neuron identity signature (per ``signature_source``);
        ``gs`` = fine atlas interpolation at the neuron's xyz (location).  Computed
        once per forward; the same queries key BOTH the context tokenizer
        (context-neuron slice) and the detokenizer (target-neuron slice)."""
        eid = str(eid)
        calib = (
            self.neuron_id.infer_neuron_ids(self._buf(eid, "calib"))          # (N,H)
            if self.uses_calibration else None
        )
        if self.signature_field is not None:
            calib = self.signature_field(
                merfish=self._buf(eid, "merfish") if self._needs_merfish else None,
                ephys=self._buf(eid, "ephys") if self._needs_ephys else None,
                waveform=self._buf(eid, "waveform") if self._needs_waveform else None,
                calib=calib,
                stats=self._buf(eid, "stats") if self._needs_stats else None,
            )                                                                 # (N,H)
        q_id = self._apply_id_drop(calib, drop_identity)
        xyz = self._buf(eid, "xyz")
        knn_idx, knn_dist = self._get_knn(eid, xyz)
        gs = self.gs(knn_idx=knn_idx, knn_dist=knn_dist)                      # (N,H)
        return q_id, gs

    def tokenize_context(self, spikes_ctx: Tensor, gs_ctx: Tensor,
                         q_id_ctx: Tensor) -> Tensor:
        """``spikes_ctx (B,T,Nc) -> (B,T,num_ctx_tokens,D)`` encoder context groups.

        Mirrors the detokenizer: ``gs`` (location) is the attention key, ``calib``
        (identity) rides the value — pooled by location-anchor queries."""
        return self.tokenizer(spikes_ctx, gs_ctx, q_id_ctx)

    def detokenize(self, z_field: Tensor, q_id: Tensor, gs: Tensor,
                   id_tokens: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``z_field (B,M,T,D) + q_id/gs (Nt,H) -> log_rate/mu_loc (B,T,Nt)``.

        ``id_tokens: (B, n_id, D)`` — the model's ``[subject, session]`` prefix;
        projected to the readout hidden dim and appended to the field K/V when
        identity tokens are enabled."""
        id_kv = self.id_proj(id_tokens) if (self.id_proj is not None and id_tokens is not None) else None
        return self.detok(z_field, q_id, gs, id_kv=id_kv)

    def decode_all(self, z_field: Tensor, eid: str,
                   drop_identity: bool | None = None,
                   id_tokens: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Convenience: all neurons as targets, no context (encoding path)."""
        q_id, gs = self.neuron_queries(eid, drop_identity=drop_identity)
        return self.detokenize(z_field, q_id, gs, id_tokens=id_tokens)
