"""Per-region LFP tokens: one token per (probe, region) channel group per time bin.

The per-probe ``ProbeEmbedder`` mixes all 96 channels of a probe into one token,
so a region's LFP cannot be taken out without feeding a fake value in its place.
Here each probe's channels are split by the Beryl region lfpack assigns them
(``chan_region_probe<k>`` in the LFP h5), and each group is pooled into its own
token by a single learned query attending over that group's channels only.
Withholding a region is then exact: its channels are masked out of the attention
keys (zero weight, not a substitute value), and a group with no channel left is
dropped as a token.  There is no cross-channel mixing before that attention, so a
withheld channel cannot influence any token.

Exclusion zone for a target region r (``exclusion_mask``): channels labelled r,
plus every channel within ``buffer_um`` (3-D) of r's channels or r's neurons —
LFP spreads hundreds of µm through tissue, so a label-only cut still leaks.
Neuron positions matter for regions recorded by neurons but labelled on few or
no channels.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn


def beryl_vocab() -> list[str]:
    """Sorted Beryl acronyms (+ ``root``/``void``), fixed by the atlas rather than
    by which sessions are loaded, so the region-embedding table has the same shape
    at train and eval."""
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    names = set(br.acronym[br.mappings["Beryl"]].tolist()) | {"root", "void"}
    return sorted(str(n) for n in names)


def _depth_features(depth_um: Tensor, n_freq: int = 8) -> Tensor:
    """Sinusoidal features of a depth offset (µm) at wavelengths 40 µm–5 mm."""
    wl = torch.logspace(math.log10(40.0), math.log10(5000.0), n_freq,
                        device=depth_um.device, dtype=torch.float32)
    ang = 2 * math.pi * depth_um.float().unsqueeze(-1) / wl          # (C, n_freq)
    return torch.cat([ang.sin(), ang.cos()], dim=-1)                 # (C, 2*n_freq)


class RegionLFPTokenizer(nn.Module):
    """LFP voltage ``(B, T, C)`` -> ``(B, T, G, D)`` region-group tokens.

    Args:
        mods: LFP stream names in probe order (``constants.LFP_MODS`` subset).
        token_dim: Trunk width D.
        hidden_dim: Per-channel embedding width.
        num_heads: Heads of the pooling attention.
        dropout: Attention dropout.
        buffer_um: Exclusion buffer around a withheld region (see module doc).
    """

    def __init__(self, mods: list[str], token_dim: int, hidden_dim: int = 64,
                 num_heads: int = 4, dropout: float = 0.1, buffer_um: float = 200.0):
        super().__init__()
        self.mods = list(mods)
        self.buffer_m = float(buffer_um) * 1e-6
        self.vocab = beryl_vocab()
        self._vocab_idx = {r: i + 1 for i, r in enumerate(self.vocab)}   # 0 = unknown

        self.val_in = nn.Linear(1, hidden_dim)
        self.depth_in = nn.Linear(16, hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, token_dim), nn.SiLU(), nn.Linear(token_dim, token_dim),
        )
        # Group identity = region + probe, both learned (small init so the content
        # term dominates at step 0).
        self.region_emb = nn.Embedding(len(self.vocab) + 1, token_dim)
        nn.init.normal_(self.region_emb.weight, std=0.02)
        self.probe_emb = nn.Parameter(torch.randn(len(self.mods), token_dim) * 0.02)

        # eid -> python-side layout (group names, region->exclusion row).  The
        # tensors live in non-persistent buffers so they follow .to(device); they
        # are rebuilt from the h5 at train AND eval by build.register_lfp_layout.
        self._layouts: dict[str, dict] = {}

    @staticmethod
    def _safe(eid: str) -> str:
        return str(eid).replace("-", "_")

    def register_layout(self, eid: str, probes: list[dict[str, np.ndarray]],
                        neuron_xyz: dict[str, np.ndarray]) -> None:
        """Register one session's channel layout.

        Args:
            eid: Session id.
            probes: One dict per stream in ``self.mods`` order (None for a probe the
                session lacks) with ``region`` (C_p,) str, ``xyz`` (C_p, 3) metres,
                ``axial_um`` (C_p,), ``valid`` (C_p,) bool.
            neuron_xyz: Beryl region -> (N_r, 3) neuron positions (metres).
        """
        if eid in self._layouts:
            return
        regions, xyz, axial, valid, probe_of, present = [], [], [], [], [], []
        for k, p in enumerate(probes):
            n = len(p["region"]) if p is not None else 0
            if p is None:
                continue
            regions += [str(r) for r in p["region"]]
            xyz.append(np.asarray(p["xyz"], dtype=np.float64))
            axial.append(np.asarray(p["axial_um"], dtype=np.float32))
            valid.append(np.asarray(p["valid"], dtype=bool))
            probe_of += [k] * n
            present.append(k)
        xyz = np.concatenate(xyz); axial = np.concatenate(axial)
        valid = np.concatenate(valid); probe_of = np.asarray(probe_of)
        C = len(regions)

        # Groups = (probe, region) over valid channels, ordered deterministically.
        keys = sorted({(int(probe_of[c]), regions[c]) for c in range(C) if valid[c]})
        group_mask = np.zeros((len(keys), C), dtype=bool)
        for g, (k, r) in enumerate(keys):
            group_mask[g] = valid & (probe_of == k) & (np.asarray(regions) == r)
        rel_depth = np.zeros(C, dtype=np.float32)
        for g in range(len(keys)):
            m = group_mask[g]
            rel_depth[m] = axial[m] - axial[m].mean()

        # One exclusion row per region the session has channels or neurons in.
        names = sorted(set(regions) | set(neuron_xyz))
        excl = np.zeros((len(names), C), dtype=bool)
        for i, r in enumerate(names):
            pts = [xyz[np.asarray(regions) == r]]
            if r in neuron_xyz and len(neuron_xyz[r]):
                pts.append(np.asarray(neuron_xyz[r], dtype=np.float64))
            pts = np.concatenate(pts)
            excl[i] = np.asarray(regions) == r
            if len(pts) and self.buffer_m > 0:
                d = np.sqrt(((xyz[:, None, :] - pts[None]) ** 2).sum(-1)).min(1)
                excl[i] |= d <= self.buffer_m

        s = self._safe(eid)
        self.register_buffer(f"_lfp_gmask_{s}", torch.from_numpy(group_mask), persistent=False)
        self.register_buffer(f"_lfp_excl_{s}", torch.from_numpy(excl), persistent=False)
        self.register_buffer(f"_lfp_depth_{s}", torch.from_numpy(rel_depth), persistent=False)
        self.register_buffer(f"_lfp_gregion_{s}", torch.tensor(
            [self._vocab_idx.get(r, 0) for _, r in keys], dtype=torch.long), persistent=False)
        self.register_buffer(f"_lfp_gprobe_{s}", torch.tensor(
            [k for k, _ in keys], dtype=torch.long), persistent=False)
        self._layouts[eid] = {
            "groups": keys, "excl_row": {r: i for i, r in enumerate(names)},
            "present": present, "n_channels": C,
            "probe_slices": self._probe_slices(probes),
        }

    @staticmethod
    def _probe_slices(probes) -> dict[int, tuple[int, int]]:
        out, off = {}, 0
        for k, p in enumerate(probes):
            if p is None:
                continue
            out[k] = (off, off + len(p["region"]))
            off += len(p["region"])
        return out

    def has_layout(self, eid: str) -> bool:
        return eid in self._layouts

    def exclusion_mask(self, eid: str, regions: list[str]) -> Tensor:
        """(C,) bool: channels withheld when ``regions`` are the targets."""
        lay = self._layouts[eid]
        excl = getattr(self, f"_lfp_excl_{self._safe(eid)}")
        rows = [lay["excl_row"][r] for r in regions if r in lay["excl_row"]]
        if not rows:
            return torch.zeros(lay["n_channels"], dtype=torch.bool, device=excl.device)
        return excl[rows].any(0)

    def group_names(self, eid: str) -> list[tuple[int, str]]:
        return list(self._layouts[eid]["groups"])

    def forward(self, voltages: dict[str, Tensor], eid: str,
                exclude: list[str] | None = None) -> tuple[Tensor | None, list[tuple[int, str]]]:
        """Tokens for the groups that keep ≥1 channel.

        Args:
            voltages: stream name -> (B, T, C_p) normalized voltage; a missing probe
                stream simply contributes no channels.
            eid: Session id (layout key).
            exclude: Regions whose exclusion zone is withheld.

        Returns:
            ``(B, T, G_kept, D)`` tokens (None if no group survives) and the kept
            groups' ``(probe, region)`` keys, in order.
        """
        lay = self._layouts[eid]
        s = self._safe(eid)
        gmask = getattr(self, f"_lfp_gmask_{s}")                      # (G, C)
        C = lay["n_channels"]
        ref = next(iter(voltages.values()))
        B, T = ref.shape[:2]
        x = ref.new_zeros(B, T, C)
        ch_ok = torch.zeros(C, dtype=torch.bool, device=gmask.device)
        for k, (a, b) in lay["probe_slices"].items():
            mod = self.mods[k]
            if mod in voltages:
                x[:, :, a:b] = voltages[mod]
                ch_ok[a:b] = True
        if exclude:
            ch_ok &= ~self.exclusion_mask(eid, exclude)
        gm = gmask & ch_ok.unsqueeze(0)                                # (G, C)
        keep = gm.any(1)
        if not bool(keep.any()):
            return None, []
        gm = gm[keep]
        kept = [g for g, k in zip(lay["groups"], keep.tolist()) if k]
        Gk = gm.shape[0]

        h = self.val_in(x.float().unsqueeze(-1))                       # (B, T, C, H)
        h = h + self.depth_in(_depth_features(getattr(self, f"_lfp_depth_{s}")))
        kv = self.kv_norm(h).reshape(B * T, C, -1)
        q = self.query.expand(B * T, Gk, -1)
        pooled, _ = self.attn(q, kv, kv, attn_mask=~gm, need_weights=False)   # (B*T, Gk, H)
        tok = self.out(pooled).reshape(B, T, Gk, -1)
        ident = (self.region_emb(getattr(self, f"_lfp_gregion_{s}")[keep])
                 + self.probe_emb[getattr(self, f"_lfp_gprobe_{s}")[keep]])  # (Gk, D)
        return tok + ident, kept
