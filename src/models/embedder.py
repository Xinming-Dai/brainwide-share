"""Input-side embedders for the BrainWide model.

Two kinds, with very different shapes:

* `BehaviorEmbedder` — per-timestep MLP projection for any non-spike modality
  (behaviors, ``video_latents``).  One input tensor of shape ``(B, T, D_in)``
  ⟶ one token per time step of shape ``(B, T, token_dim)``.
* `NeuronIDEmbedder` / `RegionSpikeDetokenizer` / `RegionSpikeEmbedding` —
  the spike *output* path.  Spikes are never fed to the model as input
  (behavior/video → spikes only), so there is no spike encoder; all that
  survives is the per-region neuron-ID embedding (``NeuronIDEmbedder``) used
  to query the per-region cross-attention ``RegionSpikeDetokenizer`` that maps
  the decoder's region tokens back to per-neuron log spike rates.
"""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from src.constants import (
    EPHYS_N_FEATURES,
    MERFISH_N_FEATURES,
    MODALITY_INFO,
    WAVEFORM_N_FEATURES,
)


# ---------------------------------------------------------------------------
# Per-timestep MLP embedder for non-spike inputs (behaviors, video_latents)
# ---------------------------------------------------------------------------

class BehaviorEmbedder(nn.Module):
    """Per-timestep encoder for any non-spike input modality.

    Pipeline: ``Conv1d(D_in -> smoothed_dim, k=1)`` (per-timestep channel
    projection) -> ``MLP(smoothed_dim -> mlp_scale*token_dim -> token_dim)`` with
    SiLU.  A per-modality embedding (``mod_emb``) is returned alongside so the
    caller can add it to the projected tokens.  Time information comes from RoPE
    inside attention, not from the input residual.  Behaviors and
    ``video_latents`` differ only in ``D_in`` (read from
    ``MODALITY_INFO[mod_key]["dim"]``).
    """

    def __init__(
        self,
        mod_key: str,
        token_dim: int,
        dropout: float = 0.1,
        smoothed_dim: int | None = None,
        mlp_scale: int = 4,
        with_mod_emb: bool = True,
    ):
        super().__init__()
        self.mod_key = mod_key
        in_dim = MODALITY_INFO[mod_key]["dim"]
        smoothed_dim = smoothed_dim if smoothed_dim is not None else in_dim

        self.patch_embed = nn.Conv1d(in_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * token_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * token_dim, token_dim),
        )
        # One learned modality vector per BehaviorEmbedder instance (each
        # modality has its own; nothing is shared across instances).  No row
        # lookup needed — broadcast at use.  ``with_mod_emb=False`` is for a trunk
        # shared by several streams that each carry their own (ProbeEmbedder).
        self.mod_emb = nn.Parameter(torch.zeros(1, 1, token_dim)) if with_mod_emb else None

    def project(self, x: Tensor) -> Tensor:
        """``(B, T, D_in)`` -> ``(B, T, token_dim)`` per-timestep projection."""
        x = x.float().permute(0, 2, 1)                           # (B, D_in, T)
        x = self.patch_embed(x)                                  # (B, smoothed_dim, T)
        x = x.permute(0, 2, 1)                                   # (B, T, smoothed_dim)
        return self.embed(x)                                     # (B, T, token_dim)

    def forward(self, mod_batch: dict[str, Tensor]) -> dict[str, Tensor]:
        x = self.project(mod_batch[self.mod_key])                # (B, T, token_dim)
        B, T, _ = x.shape
        emb = self.mod_emb.expand(B, T, -1)                      # (B, T, token_dim)
        return {"x": x, "emb": emb}


class ProbeEmbedder(nn.Module):
    """One LFP probe's stream: a projection trunk SHARED across probes + its own
    learned probe identity (``mod_emb``).

    Probe indices carry no anatomy (probe0 of one session sits somewhere else than
    probe0 of the next), so the per-channel read-in is shared and only the identity
    vector separates the two probes' token groups.  The first probe OWNS the trunk
    (registered as ``proj``); later probes hold it in a plain tuple, so its weights
    appear exactly once in ``parameters()`` / the state dict — a doubly-registered
    module would write each shared tensor twice, which safetensors refuses.
    """

    def __init__(self, mod_key: str, token_dim: int, dropout: float = 0.1,
                 shared: "BehaviorEmbedder | None" = None):
        super().__init__()
        self.mod_key = mod_key
        if shared is None:
            self.proj = BehaviorEmbedder(mod_key, token_dim, dropout=dropout, with_mod_emb=False)
            shared = self.proj
        self._trunk = (shared,)          # tuple => not registered as a submodule
        self.mod_emb = nn.Parameter(torch.zeros(1, 1, token_dim))

    @property
    def trunk(self) -> BehaviorEmbedder:
        return self._trunk[0]

    def forward(self, mod_batch: dict[str, Tensor]) -> dict[str, Tensor]:
        x = self.trunk.project(mod_batch[self.mod_key])          # (B, T, token_dim)
        B, T, _ = x.shape
        return {"x": x, "emb": self.mod_emb.expand(B, T, -1)}


# ---------------------------------------------------------------------------
# Per-region cross-attention spike tokenizer
# ---------------------------------------------------------------------------

class _CrossAttentionLayer(nn.Module):
    """Single cross-attention + FFN block."""

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value, attn_mask=None, key_padding_mask=None):
        q_norm = self.norm1(query)
        kv_norm = self.norm1(key_value)
        attn_out, attn_score = self.cross_attn(
            query=q_norm, key=kv_norm, value=kv_norm,
            attn_mask=attn_mask, key_padding_mask=key_padding_mask,
        )
        x = query + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x, attn_score


class _MultiLayerCrossAttention(nn.Module):
    """Stack of ``_CrossAttentionLayer``s sharing the same query/key/value contract."""

    def __init__(self, num_layers, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            _CrossAttentionLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        # Toggled by RegionSpikeEmbedding when the parent BrainWide has
        # use_gradient_checkpointing on.  Per-region detokenizer cross-attention
        # activations dominate memory with many neuron-ID queries, so
        # checkpointing these is usually the difference between OOM and not.
        self.use_checkpointing = False

    def forward(self, query, key_value, attn_mask=None, key_padding_mask=None):
        x = query
        scores = []
        ckpt = self.use_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if ckpt:
                # nn.MultiheadAttention's attn-weight return is not a Tensor,
                # so wrap in a closure that drops it from the autograd graph.
                def _run(q, kv, _layer=layer):
                    out, _s = _layer(q, kv, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
                    return out
                x_new = checkpoint(_run, x, key_value, use_reentrant=False)
                scores.append(None)
                x = x_new
            else:
                x, s = layer(x, key_value, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
                scores.append(s)
        return x, scores


class NeuronIDEmbedder(nn.Module):
    """Per-region neuron-ID embedding via a window-pooled MLP over calibration spikes.

    This is all that survives of the old ``RegionSpikeTokenizer``.  Spikes are
    never fed to the model as input (behavior/video → spikes only), so the spike
    cross-attention encoder is gone; but the ``RegionSpikeDetokenizer`` still
    needs a per-neuron query embedding, which ``infer_neuron_ids`` provides from
    the region's fixed calibration buffer.
    """

    def __init__(self, hidden_dim: int, window_len: int):
        super().__init__()
        self.window_len = window_len
        self.neuron_id_in = nn.Sequential(
            nn.Linear(window_len, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def infer_neuron_ids(self, calib_spikes: Tensor) -> Tensor:
        """``calib_spikes: (M, T_calib, N) -> (N, H)`` via window-pooled MLP."""
        ids = rearrange(calib_spikes, "m t n -> (m t) n")
        seq_len = len(ids) - len(ids) % self.window_len
        ids = ids[:seq_len].T                                  # (N, seq_len)
        ids = ids.reshape(len(ids), -1, self.window_len)       # (N, chunks, window_len)
        return torch.mean(self.neuron_id_in(ids), dim=1)       # (N, H)


def stats_signature_dim(acf_lags: int, fft_bands: int, use_corr: bool, corr_dims: int) -> int:
    """Width of :func:`compute_neuron_stats_signature`'s output (blocks A+B+C[+D])."""
    return 5 + int(acf_lags) + int(fft_bands) + (int(corr_dims) if use_corr else 0)


@torch.no_grad()
def compute_neuron_stats_signature(
    calib: Tensor,
    acf_lags: int = 20,
    fft_bands: int = 16,
    use_corr: bool = True,
    corr_dims: int = 16,
) -> Tensor:
    """COMPUTED per-neuron fingerprint from calibration spikes -> ``(N, sig_dim)``.

    Port of the LATTE ``StitcherEncoder._compute_signature`` fingerprint.  Unlike
    ``NeuronIDEmbedder`` — which *learns* an MLP over the raw calibration window and
    must discover "what identifies a neuron" from the reconstruction loss alone —
    this is a closed-form descriptor computed once and frozen; only the small
    read-in that maps it into the signature space is trained.

    ``calib``: ``(M, T, N)`` (or ``(T, N)``) fixed calibration trials.  Blocks:

    * **A** rate statistics (5): ``log1p`` mean and std, Fano factor, coefficient of
      variation, active-bin fraction — computed per trial, then trial-averaged.
    * **B** temporal autocorrelation at lags ``1..acf_lags`` (intrinsic timescale /
      bursting).
    * **C** spectral magnitude, ``log1p|rfft|``, DC dropped (it duplicates block A's
      rate), adaptive-average-pooled to ``fft_bands``.
    * **D** *population coupling* (``use_corr``): cross-correlation of each neuron
      with the LEAVE-ONE-OUT population aggregate at lags ``0..corr_dims-1``.  It
      references the network aggregate rather than specific neuron identities, so it
      is permutation- and population-size-invariant and transfers to unseen
      populations; lag > 0 captures directed (lead/lag) coupling.

    Features are finally z-scored **across neurons** so no block dominates the
    read-in.  Two scope notes, both inherited from computing this per
    ``(session, region)`` (the unit the calibration buffers are keyed by): the
    population in block D is that region's neurons, and the z-score is relative to
    that region's neurons — so the signature says where a neuron sits *within its
    own region*, not on an absolute scale shared across regions.

    Leakage-free: reads only the fixed train-split calibration trials, exactly the
    same source ``NeuronIDEmbedder`` reads, never the window being predicted.
    """
    eps = 1e-6
    calib = calib.float()
    if calib.dim() == 2:                                       # (T, N) -> (1, T, N)
        calib = calib.unsqueeze(0)
    m, t, n = calib.shape

    # A — rate statistics (per trial, trial-averaged below).
    mean_t = calib.mean(1)                                     # (M, N)
    std_t = calib.std(1)
    rate = torch.stack([
        torch.log1p(mean_t),
        torch.log1p(std_t),
        calib.var(1) / (mean_t + eps),                         # Fano factor
        std_t / (mean_t + eps),                                # coefficient of variation
        (calib > 0).float().mean(1),                           # active-bin fraction
    ], dim=-1)                                                 # (M, N, 5)

    # B — temporal autocorrelation at lags 1..K.
    x = calib - mean_t.unsqueeze(1)                            # (M, T, N) centered
    var0 = (x * x).mean(1) + eps                               # (M, N)
    acf = torch.stack(
        [((x[:, :-k] * x[:, k:]).mean(1) / var0) if k < t else torch.zeros_like(var0)
         for k in range(1, int(acf_lags) + 1)],
        dim=-1,
    )                                                          # (M, N, K)

    # C — spectral magnitude, DC dropped, pooled to fft_bands.
    mag = torch.log1p(torch.fft.rfft(calib, dim=1).abs())      # (M, F, N)
    mag = mag[:, 1:, :].permute(0, 2, 1)                       # (M, N, F-1)
    spec = F.adaptive_avg_pool1d(mag.reshape(m * n, 1, -1), int(fft_bands))
    spec = spec.reshape(m, n, int(fft_bands))                  # (M, N, B)

    feat = torch.cat([rate, acf, spec], dim=-1).mean(0)        # (N, 5+K+B) trial-averaged

    # D — population coupling (leave-one-out aggregate, lags 0..corr_dims-1).
    if use_corr:
        xz = x / (std_t.unsqueeze(1) + eps)                    # (M, T, N) z-scored per neuron
        pop = xz.sum(2, keepdim=True) - xz                     # (M, T, N) leave-one-out pop sum
        pop = pop / (pop.std(1, keepdim=True) + eps)
        coup = [((xz[:, :t - k] * pop[:, k:]).mean(1) if k < t
                 else torch.zeros(m, n, device=calib.device))
                for k in range(int(corr_dims))]
        fp = torch.stack(coup, dim=-1).mean(0)                 # (N, corr_dims) trial-averaged
        feat = torch.cat([feat, fp], dim=-1)

    # z-score each feature across neurons.  torch.std is unbiased, so a 1-neuron
    # region would give NaN — fall back to zeros there (regions are >50 neurons in
    # practice, so this is purely defensive).
    std = feat.std(0) if feat.shape[0] > 1 else torch.zeros_like(feat[0])
    return torch.nan_to_num((feat - feat.mean(0)) / (std + eps))    # (N, sig_dim)


class FeatureNeuronSignature(nn.Module):
    """Atlas-feature neuron signature ``(N, hidden_dim)``.

    Maps a neuron's **static** atlas features — its local Allen MERFISH cell-type
    composition and/or IBL ephys-atlas features — to the same ``(N_r, hidden_dim)``
    contract the spike encoder / detokenizer consume.  NO coordinate (xyz)
    information enters the model: xyz is used OFFLINE only, to look up each neuron's
    merfish / ephys features (KDTree in ``datasets/ephys/precompute_*.py``).

    Two regimes share this module:

    * **Feature-only** (``calib_dim == 0``): a drop-in replacement for the
      calibration-derived ``NeuronIDEmbedder`` signature — pure function of the
      static atlas features, so it carries no spike content and is leakage-free
      even for target regions.  Used by the ``merfish`` / ``ephys`` ablations.
      NOTE: these features are a pure function of CCF location, and most neurons
      share an exact location with a site-mate, so this signature **cannot
      distinguish co-located neurons** — expect it to underperform the per-neuron
      calibration signature on its own.

    * **Fused** (``calib_dim > 0``): an extra branch ingests the region's
      calibration-derived per-neuron embedding ``(N, calib_dim)`` (used RAW)
      alongside the atlas branches, so the signature combines the calibration
      path's per-neuron discriminability + functional tuning with the atlas path's
      biological prior (cell type / local electrophysiology).  Used by
      ``calibration_merfish_ephys``.  The calibration branch is the per-neuron
      signal that breaks co-location ties; merfish/ephys regularise it and aid
      few-trial / cross-session transfer.  Still leakage-free: calibration uses
      only fixed train-split spikes (same regime as the default model).

    Present branches are concatenated and fused by a 2-layer MLP to ``out_dim``.
    """

    def __init__(self, out_dim: int, hidden_dim: int, merfish_dim: int = 0,
                 ephys_dim: int = 0, waveform_dim: int = 0, calib_dim: int = 0,
                 stats_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        self.merfish_dim = int(merfish_dim)
        self.ephys_dim = int(ephys_dim)
        self.waveform_dim = int(waveform_dim)
        self.calib_dim = int(calib_dim)
        self.stats_dim = int(stats_dim)
        in_dim = 0
        # The calibration embedding enters RAW (it is already a per-neuron
        # (N, hidden_dim) signature); merfish / ephys / waveform / stats each get a
        # read-in.  The stats read-in is the only trained part of the COMPUTED
        # fingerprint (the features themselves are frozen buffers).
        if self.calib_dim > 0:
            in_dim += self.calib_dim
        if self.stats_dim > 0:
            self.stats_in = nn.Sequential(nn.Linear(self.stats_dim, hidden_dim), nn.SiLU())
            in_dim += hidden_dim
        if self.merfish_dim > 0:
            self.merfish_in = nn.Sequential(nn.Linear(self.merfish_dim, hidden_dim), nn.SiLU())
            in_dim += hidden_dim
        if self.ephys_dim > 0:
            self.ephys_in = nn.Sequential(nn.Linear(self.ephys_dim, hidden_dim), nn.SiLU())
            in_dim += hidden_dim
        if self.waveform_dim > 0:
            self.waveform_in = nn.Sequential(nn.Linear(self.waveform_dim, hidden_dim), nn.SiLU())
            in_dim += hidden_dim
        # 2-layer MLP fusing the concatenated branches to the (N, out_dim) signature.
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, merfish: Tensor | None = None, ephys: Tensor | None = None,
                waveform: Tensor | None = None, calib: Tensor | None = None,
                stats: Tensor | None = None) -> Tensor:
        """``merfish:(N,C), ephys:(N,F), waveform:(N,W), calib:(N,calib_dim),
        stats:(N,S) -> (N, out_dim)``.

        Branches present are concatenated and fused by the 2-layer MLP.  The
        calibration embedding is used RAW (no read-in); merfish / ephys / waveform /
        stats each pass a Linear+SiLU.  No xyz / coordinate input."""
        parts: list[Tensor] = []
        if self.calib_dim > 0:
            if calib is None:
                raise ValueError("signature_source needs a calibration embedding but none was given.")
            parts.append(calib)
        if self.stats_dim > 0:
            if stats is None:
                raise ValueError("signature_source needs a computed stats signature but none was given.")
            parts.append(self.stats_in(stats))
        if self.merfish_dim > 0:
            if merfish is None:
                raise ValueError("signature_source needs cluster_merfish but none was registered.")
            parts.append(self.merfish_in(merfish))
        if self.ephys_dim > 0:
            if ephys is None:
                raise ValueError("signature_source needs cluster_ephys but none was registered.")
            parts.append(self.ephys_in(ephys))
        if self.waveform_dim > 0:
            if waveform is None:
                raise ValueError("signature_source needs cluster_waveform but none was registered.")
            parts.append(self.waveform_in(waveform))
        ref = parts[0].dtype
        feats = torch.cat([p.to(ref) for p in parts], dim=-1)
        return self.fuse(feats)


class RegionSpikeEncoder(nn.Module):
    """Per-region cross-attention spike *encoder*: ``(B, T, N_r)`` -> ``(B, T, D)`` region token.

    The mirror image of ``RegionSpikeDetokenizer`` for the cross-region task.  Each
    neuron's per-timestep spike count is read in by ``spike_in`` and tagged with the
    region's neuron-ID embedding — the **same** ``(N_r, H)`` signature the detokenizer
    queries, derived from the fixed calibration buffer, so neuron identity and
    calibration are *shared*, not duplicated.  Learnable query tokens cross-attend
    over the region's neurons independently at each time step, and the pooled queries
    are projected to one model-dim token per time step.

    Spikes enter the model ONLY through this encoder, and only for regions that are
    NOT the current prediction target — so cross-region prediction has no shortcut.
    """

    def __init__(self, output_dim: int, hidden_dim: int, num_layers: int,
                 num_heads: int, num_queries: int, dropout: float = 0.1,
                 dynamic_dropout_low: float = 0.0, dynamic_dropout_high: float = 0.0):
        super().__init__()
        self.dynamic_dropout_low = dynamic_dropout_low
        self.dynamic_dropout_high = dynamic_dropout_high
        # Per-(neuron, timestep) read-in (scalar spike -> H), kept separate from the
        # decoder's in_proj so the two directions don't share a projection.
        self.spike_in = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.rep = nn.Parameter(torch.randn(1, num_queries, hidden_dim))
        self.transformer = _MultiLayerCrossAttention(
            num_layers=num_layers, d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4, dropout=dropout,
        )
        self.out_proj = nn.Linear(num_queries * hidden_dim, output_dim)

    def forward(self, spikes_r: Tensor, neuron_ids: Tensor) -> Tensor:
        """``spikes_r: (B, T, N_r), neuron_ids: (N_r, H) -> (B, T, D)``."""
        b, t, n = spikes_r.shape
        spikes_r = spikes_r.float()
        # Optional dynamic neuron dropout (per-sample ratio) for population
        # robustness — drops whole neurons for the whole window, like the input
        # extras-dropout but on the neuron axis.  Off when high == 0.
        if self.training and self.dynamic_dropout_high > 0.0:
            p = random.uniform(self.dynamic_dropout_low, self.dynamic_dropout_high)
            keep = F.dropout(torch.ones(b, n, device=spikes_r.device, dtype=spikes_r.dtype),
                             p=p, training=True)
            spikes_r = spikes_r * keep.unsqueeze(1)                  # (B, T, N_r)
        x = rearrange(spikes_r, "b t n -> (b t) n").unsqueeze(-1)    # (B*T, N_r, 1)
        x = self.spike_in(x) + neuron_ids.unsqueeze(0)               # (B*T, N_r, H)
        q = self.rep.expand(b * t, -1, -1)                           # (B*T, Q, H)
        out, _ = self.transformer(q, x)                              # (B*T, Q, H)
        out = self.out_proj(rearrange(out, "bt q h -> bt (q h)"))    # (B*T, D)
        return rearrange(out, "(b t) d -> b t d", b=b)               # (B, T, D)


class RegionSpikeDetokenizer(nn.Module):
    """Per-region decoder: ``(B, T, D)`` region token -> ``(B, T, N_r)`` log spike rates.

    Neuron IDs are passed in from the region's ``NeuronIDEmbedder.infer_neuron_ids()``
    and used as cross-attention queries over the decoder's region token.  When
    ``id_kv`` is given (the projected ``[subject, session]`` prefix), it is
    appended to the K/V set so each neuron query can also read session/subject
    identity directly, not only the calibration-derived neuron signature.
    """

    def __init__(self, output_dim: int, hidden_dim: int, num_layers: int,
                 num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(output_dim, hidden_dim)
        self.transformer = _MultiLayerCrossAttention(
            num_layers=num_layers, d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4, dropout=dropout,
        )
        self.out_proj = nn.Linear(hidden_dim, 1)

    def forward(self, z_r: Tensor, neuron_ids: Tensor, id_kv: Tensor | None = None) -> Tensor:
        """``z_r: (B, T, D), neuron_ids: (N_r, H) -> (B, T, N_r)`` log spike rates.

        ``id_kv: (B, n_id, H)`` (optional) — per-sample identity tokens already
        projected to the detokenizer's hidden dim; constant over time, so they
        are broadcast across T and concatenated onto the region-content K/V."""
        b, t, _ = z_r.shape
        n = neuron_ids.shape[0]
        kv = self.in_proj(z_r).reshape(b * t, 1, -1)            # (B*T, 1, H)
        if id_kv is not None:
            n_id = id_kv.shape[1]
            id_kv = id_kv.unsqueeze(1).expand(b, t, n_id, -1).reshape(b * t, n_id, -1)
            kv = torch.cat([kv, id_kv.to(kv.dtype)], dim=1)      # (B*T, 1 + n_id, H)
        q = neuron_ids.unsqueeze(0).expand(b * t, -1, -1)        # (B*T, N_r, H)
        out, _ = self.transformer(q, kv)                         # (B*T, N_r, H)
        out = self.out_proj(out).squeeze(-1)                     # (B*T, N_r)
        return out.reshape(b, t, n)                              # (B, T, N_r)


# ---------------------------------------------------------------------------
# Ablation readouts (removable): per-(session, region) linear / MLP heads
# ---------------------------------------------------------------------------
# These replace the cross-attention RegionSpikeDetokenizer for the readout
# ablation.  Unlike the cross-attn detokenizer (population-size-agnostic via
# neuron-ID queries), they map the region token straight to N_r outputs, so
# they are sized per (session, region) and are NOT cross-session shareable.

class _LinearRegionReadout(nn.Module):
    """``(B, T, D) -> (B, T, N_r)`` log spike rates via a single linear layer."""

    def __init__(self, output_dim: int, n_neurons: int):
        super().__init__()
        self.net = nn.Linear(output_dim, n_neurons)

    def forward(self, z_r: Tensor) -> Tensor:
        return self.net(z_r)


class _MLPRegionReadout(nn.Module):
    """``(B, T, D) -> Linear -> SiLU -> Linear -> (B, T, N_r)`` log spike rates."""

    def __init__(self, output_dim: int, hidden_dim: int, n_neurons: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_neurons),
        )

    def forward(self, z_r: Tensor) -> Tensor:
        return self.net(z_r)


class RegionSpikeEmbedding(nn.Module):
    """Wrap one ``NeuronIDEmbedder`` + one ``RegionSpikeDetokenizer`` per region.

    Spikes are an *output* only.  This module owns per-region positional
    embeddings (added to every region query token so the decoder can tell
    region identity apart at the residual level), per-region **fixed
    calibration buffers** used to derive neuron-ID embeddings, and the
    per-region detokenizers.  Exposes:

    * ``register_calibration(eid, spikes, cluster_regions)`` -> register a fixed
      per-``(session, region)`` calibration buffer (``(M, T, N_r)`` non-persistent
      buffer) so neuron IDs never depend on the current batch's GT spikes.  Keyed
      by session because each session has its own neurons per region.
    * ``decode(z_r, region, eid)`` -> per-region log spike rates for that session
      (for loss / preds).
    * ``pe(region)`` -> per-region ``(1, 1, D)`` positional embedding to add
      to that region's query tokens in the residual stream.
    """

    def __init__(self, region_list: list[str], output_dim: int, cfg):
        super().__init__()
        self.output_dim = output_dim
        self.region_list = sorted(region_list)
        # Sessions for which calibration buffers have been registered (plain set,
        # not module state — calibration is non-persistent and re-registered each run).
        self.calibrated_eids: set[str] = set()

        # Readout ablation: "cross_attn" (default) | "linear" | "mlp".  The
        # linear/mlp heads are per-(session, region) and built lazily at
        # calibration time (when N_r is known); only cross_attn uses the
        # neuron-ID + cross-attention + identity-token machinery below.
        self.readout_type = str(getattr(cfg, "readout_type", "cross_attn"))
        assert self.readout_type in ("cross_attn", "linear", "mlp"), \
            f"Unknown readout_type {self.readout_type!r}"
        self.readout_mlp_hidden_scale = float(getattr(cfg, "readout_mlp_hidden_scale", 2.0))
        # Zero the readout's final projection so heads start at exactly 0 — see
        # RegionTokenizerConfig.zero_init_readout (matters under objective="mse",
        # where head_out = 0 makes the untrained model the mean-rate null model).
        self.zero_init_readout = bool(getattr(cfg, "zero_init_readout", False))

        # Neuron-signature source (ablation).  Parsed as an ``_``-joined SET of
        # tokens from {calibration, merfish, ephys, waveform, stats}, so any
        # combination composes (order-independent).  "calibration" LEARNS the
        # per-neuron (N_r, hidden_dim) signature from fixed train-split spikes with
        # an MLP (per-region NeuronIDEmbedder); "stats" COMPUTES a closed-form
        # fingerprint from those same spikes; the "merfish" / "ephys" / "waveform"
        # feature tokens derive it from STATIC atlas features.  All non-calibration
        # tokens run through one shared FeatureNeuronSignature.
        # When calibration is combined with feature tokens (e.g.
        # "calibration_merfish_ephys" or "calibration_waveform") the (raw)
        # calibration embedding feeds in as an extra FeatureNeuronSignature branch,
        # so the signature keeps per-neuron discriminability while gaining the
        # biological prior.  merfish/ephys are per-LOCATION (identical for
        # site-mates); WAVEFORM is per-NEURON, so it — unlike the others — can help
        # break co-location ties on its own.  NO coordinate (xyz) input in any
        # source — xyz is used offline only, to look up the features (precompute_*.py).
        # uses_calibration ⇒ build NeuronIDEmbedder + register the calibration
        # buffer; uses_features ⇒ build the FeatureNeuronSignature + register atlas
        # features; a fused source sets both.
        self.signature_source = str(getattr(cfg, "signature_source", "calibration"))
        _valid = {"calibration", "merfish", "ephys", "waveform", "stats"}
        _tokens = set(self.signature_source.split("_"))
        _unknown = _tokens - _valid
        assert not _unknown and _tokens, (
            f"Unknown signature_source {self.signature_source!r} "
            f"(tokens must be a non-empty subset of {sorted(_valid)})"
        )
        self.uses_calibration = "calibration" in _tokens
        self._needs_merfish = "merfish" in _tokens
        self._needs_ephys = "ephys" in _tokens
        self._needs_waveform = "waveform" in _tokens
        # "stats" — the COMPUTED fingerprint (rate stats + autocorrelation +
        # spectrum + population coupling) over the same fixed calibration trials the
        # learned NeuronIDEmbedder reads.  It is a feature branch (frozen buffer +
        # trained read-in), so it composes with every other token; used ALONE it
        # replaces the learned MLP entirely and no NeuronIDEmbedder is built.
        self._needs_stats = "stats" in _tokens
        self.stats_acf_lags = int(getattr(cfg, "stats_acf_lags", 20))
        self.stats_fft_bands = int(getattr(cfg, "stats_fft_bands", 16))
        self.stats_use_corr = bool(getattr(cfg, "stats_use_corr", True))
        self.stats_corr_dims = int(getattr(cfg, "stats_corr_dims", 16))
        self.stats_dim = stats_signature_dim(
            self.stats_acf_lags, self.stats_fft_bands,
            self.stats_use_corr, self.stats_corr_dims,
        ) if self._needs_stats else 0
        self.uses_features = bool(_tokens & {"merfish", "ephys", "waveform", "stats"})
        self.signature_field = None
        if self.uses_features and self.readout_type == "cross_attn":
            self.signature_field = FeatureNeuronSignature(
                out_dim=cfg.hidden_dim,
                hidden_dim=cfg.hidden_dim,
                merfish_dim=MERFISH_N_FEATURES if self._needs_merfish else 0,
                ephys_dim=EPHYS_N_FEATURES if self._needs_ephys else 0,
                waveform_dim=WAVEFORM_N_FEATURES if self._needs_waveform else 0,
                calib_dim=cfg.hidden_dim if self.uses_calibration else 0,
                stats_dim=self.stats_dim,
                dropout=cfg.tf_drop_rate,
            )

        # Optionally feed the [subject, session] prefix embeddings into every
        # region detokenizer as extra K/V tokens.  Identity is global (not
        # region-specific), so one shared projection maps the prefix (model_dim)
        # into the detokenizers' hidden dim; each region's cross-attention reads
        # the same projected tokens in its own way.  (cross_attn only.)
        self.use_identity_tokens = bool(getattr(cfg, "use_identity_tokens", True)) \
            and self.readout_type == "cross_attn"
        self.id_proj = nn.Linear(output_dim, cfg.hidden_dim) if self.use_identity_tokens else None

        # cross_attn submodules (keyed by region, shared across sessions).  Left
        # empty for linear/mlp, whose heads live in self.readouts (keyed by
        # (session, region)) and are populated by register_calibration().
        self.neuron_id = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        # Per-region spike *encoders* for the cross-region task; share each region's
        # NeuronIDEmbedder with the decoder (same calibration-derived signature).
        self.encoders = nn.ModuleDict()
        self.readouts = nn.ModuleDict()
        if self.readout_type == "cross_attn":
            for region in self.region_list:
                key = self._key(region)
                if self.uses_calibration:
                    self.neuron_id[key] = NeuronIDEmbedder(
                        hidden_dim=cfg.hidden_dim, window_len=cfg.window_len,
                    )
                self.decoders[key] = RegionSpikeDetokenizer(
                    output_dim=output_dim,
                    hidden_dim=cfg.hidden_dim,
                    num_layers=cfg.num_layers,
                    num_heads=cfg.num_heads,
                    dropout=cfg.tf_drop_rate,
                )
                self._maybe_zero_init(self.decoders[key].out_proj)
                self.encoders[key] = RegionSpikeEncoder(
                    output_dim=output_dim,
                    hidden_dim=cfg.hidden_dim,
                    num_layers=cfg.num_layers,
                    num_heads=cfg.num_heads,
                    num_queries=int(getattr(cfg, "num_queries", 64)),
                    dropout=cfg.tf_drop_rate,
                    dynamic_dropout_low=float(getattr(cfg, "dynamic_dropout_low", 0.0)),
                    dynamic_dropout_high=float(getattr(cfg, "dynamic_dropout_high", 0.0)),
                )
        # Per-region positional embedding — added to every region token (GT
        # or masked) so the model can distinguish region identity at every
        # position.  Replaces the per-region BOS in the old NTP design.
        self.region_pe = nn.ParameterDict({
            self._key(r): nn.Parameter(torch.zeros(1, 1, output_dim))
            for r in self.region_list
        })

    def pe(self, region: str) -> Tensor:
        """Per-region ``(1, 1, D)`` positional embedding."""
        return self.region_pe[self._key(region)]

    def set_use_gradient_checkpointing(self, flag: bool) -> None:
        """Toggle gradient checkpointing on every per-region cross-attention
        stack (encoder + decoder).  Called by ``build_model`` so the model's
        global ``use_gradient_checkpointing`` flag covers tokenizers too."""
        for m in self.modules():
            if isinstance(m, _MultiLayerCrossAttention):
                m.use_checkpointing = bool(flag)

    @staticmethod
    def _key(region: str) -> str:
        """Sanitize a region name for use as an ``nn.ModuleDict`` key."""
        return region.replace(".", "_").replace("-", "_").replace("/", "_")

    def _maybe_zero_init(self, layer: nn.Linear) -> None:
        """Zero a readout's final ``nn.Linear`` when ``zero_init_readout`` is on."""
        if not self.zero_init_readout:
            return
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    def get_region_to_indices(self, cluster_regions) -> dict[str, list[int]]:
        """Region name -> list of neuron indices in the original ``(B, T, N)`` order."""
        import numpy as _np
        if (isinstance(cluster_regions, list) and cluster_regions
                and not isinstance(cluster_regions[0], str)):
            cluster_regions = cluster_regions[0]
        if isinstance(cluster_regions, _np.ndarray):
            cluster_regions = cluster_regions.tolist()
        r2i: dict[str, list[int]] = {}
        for i, r in enumerate(cluster_regions):
            r2i.setdefault(str(r), []).append(i)
        return r2i

    def _calib_name(self, eid: str, region: str) -> str:
        return f"_calib__{self._key(str(eid))}__{self._key(region)}"

    def _readout_key(self, eid: str, region: str) -> str:
        """ModuleDict key for a per-(session, region) linear/mlp readout head."""
        return f"{self._key(str(eid))}__{self._key(region)}"

    def _calib_buffer(self, eid: str, region: str) -> Tensor:
        name = self._calib_name(eid, region)
        if not hasattr(self, name):
            raise RuntimeError(
                f"No calibration buffer for session {eid!r} region {region!r}. "
                f"register_calibration() must be called with this session's train "
                f"spikes covering this region before decode/eval."
            )
        return getattr(self, name)

    def _feat_name(self, eid: str, region: str, kind: str) -> str:
        """Buffer name for a per-neuron feature block.

        ``kind ∈ {xyz, merfish, ephys, waveform}`` are STATIC atlas features read
        from the h5 metadata; ``stats`` is the COMPUTED calibration fingerprint
        (see :func:`compute_neuron_stats_signature`), derived at registration time
        rather than loaded."""
        return f"_feat_{kind}__{self._key(str(eid))}__{self._key(region)}"

    def _feat_buffer(self, eid: str, region: str, kind: str) -> Tensor:
        name = self._feat_name(eid, region, kind)
        if not hasattr(self, name):
            source = ("computed from the train-split calibration trials — "
                      "register_calibration() must run for this session first"
                      if kind == "stats" else
                      f"needs cluster_{kind} in the h5 metadata "
                      f"(run datasets/ephys/precompute_*.py)")
            raise RuntimeError(
                f"No {kind} feature buffer for session {eid!r} region {region!r}; "
                f"signature_source={self.signature_source!r} {source}."
            )
        return getattr(self, name)

    def register_calibration(
        self,
        eid: str,
        spikes: Tensor,
        cluster_regions: list[str],
        features: dict[str, Tensor] | None = None,
    ) -> None:
        """Register per-``(session, region)`` readout state from train spikes.

        ``spikes`` has shape ``(M, T, N)`` for session ``eid`` (typically
        M = ``cfg.calib_batch_size`` trials from that session's train split).  Only
        regions in ``self.region_list`` are handled; others are silently skipped.

        * cross_attn + calibration source: registers a fixed non-persistent
          calibration buffer (keyed by session, since each session has its own
          neuron set per region) used to infer neuron-ID queries.
        * cross_attn + feature source (merfish / ephys / calibration_merfish_ephys):
          registers the static per-``(session, region)`` atlas features from
          ``features`` (a dict with ``cluster_merfish`` (N, C) and/or
          ``cluster_ephys`` (N, F), in the session's neuron order) — no spike
          content, so leakage-free.  xyz is not used by the model.
        * linear/mlp: lazily builds that session-region's readout head, sized to
          ``N_r`` (only ``len(indices)`` is needed — the spikes are unused).  Runs
          before the optimizer (train) and before checkpoint load (eval), so the
          heads are picked up by both.  Idempotent.
        """
        known = {self._key(r) for r in self.region_list}
        r2i = self.get_region_to_indices(cluster_regions)
        for region, indices in r2i.items():
            if self._key(region) not in known:
                continue
            if self.readout_type != "cross_attn":
                rkey = self._readout_key(eid, region)
                if rkey not in self.readouts:
                    n_r = len(indices)
                    if self.readout_type == "linear":
                        self.readouts[rkey] = _LinearRegionReadout(self.output_dim, n_r)
                        self._maybe_zero_init(self.readouts[rkey].net)
                    else:  # "mlp"
                        h = max(1, round(self.readout_mlp_hidden_scale * n_r))
                        self.readouts[rkey] = _MLPRegionReadout(self.output_dim, h, n_r)
                        self._maybe_zero_init(self.readouts[rkey].net[-1])
                continue
            # cross_attn: the calibration and feature signature paths are no longer
            # mutually exclusive — the fused source registers BOTH.
            if self.uses_calibration:
                sp_r = spikes[:, :, indices].detach().contiguous().float()
                self.register_buffer(self._calib_name(eid, region), sp_r, persistent=False)
            if self.uses_features:
                def _feat(name: str) -> Tensor:
                    if features is None or name not in features:
                        raise RuntimeError(
                            f"signature_source={self.signature_source!r} needs {name} but it "
                            f"was not provided for session {eid!r}."
                        )
                    return features[name][indices].detach().contiguous().float()
                if self._needs_stats:
                    # Computed once here from the SAME fixed train-split trials the
                    # calibration buffer holds, then frozen — no spikes from the
                    # predicted window ever enter it.  Stored as a small (N_r, S)
                    # buffer instead of the full (M, T, N_r) calibration window.
                    self.register_buffer(
                        self._feat_name(eid, region, "stats"),
                        compute_neuron_stats_signature(
                            spikes[:, :, indices].detach().float(),
                            acf_lags=self.stats_acf_lags,
                            fft_bands=self.stats_fft_bands,
                            use_corr=self.stats_use_corr,
                            corr_dims=self.stats_corr_dims,
                        ).contiguous(),
                        persistent=False,
                    )
                if self._needs_merfish:
                    self.register_buffer(self._feat_name(eid, region, "merfish"),
                                         _feat("cluster_merfish"), persistent=False)
                if self._needs_ephys:
                    self.register_buffer(self._feat_name(eid, region, "ephys"),
                                         _feat("cluster_ephys"), persistent=False)
                if self._needs_waveform:
                    self.register_buffer(self._feat_name(eid, region, "waveform"),
                                         _feat("cluster_waveform"), persistent=False)
        self.calibrated_eids.add(str(eid))

    def supports_region_context(self) -> bool:
        """True iff the cross-region spike encoder path is available (cross_attn only)."""
        return self.readout_type == "cross_attn"

    def _neuron_signature(self, eid: str, region: str) -> Tensor:
        """Per-neuron ``(N_r, hidden_dim)`` signature for this ``(session, region)``.

        Dispatches on ``signature_source``: the calibration source pools the fixed
        train-split calibration buffer through the region's ``NeuronIDEmbedder``;
        the feature sources run the shared ``FeatureNeuronSignature`` over the
        region's static atlas features; the fused source feeds the calibration
        embedding into the FeatureNeuronSignature as an extra branch alongside the
        atlas features.  All feed the SAME cross-attn spike encoder/detokenizer, so
        swapping the source is the only difference."""
        if self.uses_calibration and not self.uses_features:
            key = self._key(region)
            return self.neuron_id[key].infer_neuron_ids(self._calib_buffer(eid, region))
        merfish = self._feat_buffer(eid, region, "merfish") if self._needs_merfish else None
        ephys = self._feat_buffer(eid, region, "ephys") if self._needs_ephys else None
        waveform = self._feat_buffer(eid, region, "waveform") if self._needs_waveform else None
        stats = self._feat_buffer(eid, region, "stats") if self._needs_stats else None
        calib = None
        if self.uses_calibration:
            key = self._key(region)
            calib = self.neuron_id[key].infer_neuron_ids(self._calib_buffer(eid, region))
        return self.signature_field(
            merfish=merfish, ephys=ephys, waveform=waveform, calib=calib, stats=stats,
        )

    def encode(self, spikes_r: Tensor, region: str, eid: str) -> Tensor:
        """``(B, T, N_r) spikes -> (B, T, D)`` region context token for session ``eid``.

        Uses the SAME neuron signature as ``decode`` (calibration- or feature-
        derived per ``signature_source``), so the encoder and decoder share neuron
        identity.  Only valid for the cross_attn readout."""
        if self.readout_type != "cross_attn":
            raise RuntimeError("Region spike encoder requires readout_type='cross_attn'.")
        key = self._key(region)
        neuron_ids = self._neuron_signature(eid, region)
        return self.encoders[key](spikes_r, neuron_ids)

    def decode(self, z_r: Tensor, region: str, eid: str, id_tokens: Tensor | None = None) -> Tensor:
        """``(B, T, D) -> (B, T, N_r)`` log spike rates for session ``eid``.

        ``id_tokens: (B, n_id, D)`` (optional) — the model's ``[subject, session]``
        prefix; when identity tokens are enabled it is projected to the
        detokenizer hidden dim and appended to that region's cross-attention K/V.
        Ignored by the linear/mlp ablation readouts."""
        if self.readout_type != "cross_attn":
            return self.readouts[self._readout_key(eid, region)](z_r)
        key = self._key(region)
        neuron_ids = self._neuron_signature(eid, region)
        id_kv = self.id_proj(id_tokens) if (self.id_proj is not None and id_tokens is not None) else None
        return self.decoders[key](z_r, neuron_ids, id_kv=id_kv)
