"""Shared target/input normalization for the BrainWide and TCN trunks.

Both trunks can be trained under the upstream ``mse`` objective instead of the
Poisson NLL: the target is Gaussian-smoothed in time and per-neuron z-scored with
TRAIN statistics, the head regresses that, and predictions are de-standardized
back to a rate so BPS is still computed against raw counts.  The smoothing kernel
and the per-``(session, region)`` statistics live here so ``src/models/tcn.py``
(where they originated, ported from Tianshu Tan's ``run_tcn_global_chronic.py``)
and ``src/models/brainwide.py`` share ONE implementation and one set of buffer
names — a model trained under ``mse`` differs only in trunk, not in how its
target was built.

Why this matters beyond faithfulness to upstream: the de-standardization
``rate = y_hat * sd + mu`` bakes each neuron's train-split mean rate in as an
additive offset, so an untrained head (``y_hat ~ 0``) already predicts the null
model and starts at BPS ~ 0 rather than several bits BELOW it.  The Poisson path
has to learn that offset through the readout, which costs tens of epochs.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def gaussian_kernel1d(sigma: float, truncate: float = 4.0, dtype: torch.dtype = torch.float32) -> np.ndarray:
    """Match ``scipy.ndimage.gaussian_filter1d``'s kernel (radius = 4σ, normalized)."""
    radius = int(float(truncate) * float(sigma) + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2.0 * sigma * sigma))
    return (k / k.sum()).astype(torch.empty(0, dtype=dtype).numpy().dtype)


class TargetNormalizer(nn.Module):
    """Per-``(session, region)`` smoothing + z-scoring stats for the ``mse`` objective.

    Upstream computes these from the FULL train split; here they come from the same
    fixed calibration trials the rest of the codebase already samples from the train
    split (``model.region_tokenizer.calib_batch_size``, default 64 trials).  Raise
    that if you want the stats to converge to upstream's — they are only mean/std,
    so 64 trials is usually plenty, but it IS a difference worth knowing about.

    Buffers are non-persistent (like the calibration buffers) and re-registered from
    the train split at both train and eval time, so checkpoints stay portable and the
    test split is never touched.
    """

    def __init__(self, smooth_sigma: float, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.smooth_sigma = float(smooth_sigma)
        self.dtype = dtype              # kernel + (mu, sd) precision; fp32 for every arch but fp64 RRR
        k = gaussian_kernel1d(self.smooth_sigma, dtype=dtype)
        self.register_buffer("_kernel", torch.from_numpy(k).view(1, 1, -1), persistent=False)
        self._registered: set[str] = set()

    @staticmethod
    def _name(eid: str, region: str, what: str) -> str:
        safe = f"{eid}_{region}".replace(".", "_").replace("-", "_").replace("/", "_")
        return f"_tgt{what}_{safe}"

    def smooth(self, spikes: Tensor) -> Tensor:
        """Gaussian-smooth ``(B, T, N)`` along time, matching ``gaussian_filter1d``.

        scipy's default ``mode='reflect'`` is *symmetric* padding — ``(d c b a | a b
        c d)``, edge sample INCLUDED.  ``F.pad(mode='reflect')`` is the other
        convention (``(d c b | a b c d)``, edge excluded), which leaves a visible
        boundary error, so the padding is built explicitly from flipped edge slices.
        """
        if self.smooth_sigma <= 0:
            return spikes
        B, T, N = spikes.shape
        k = self._kernel.to(dtype=spikes.dtype)
        pad = k.shape[-1] // 2
        if pad > T:
            raise ValueError(
                f"smooth_sigma={self.smooth_sigma} needs {pad} pad bins but trials are only "
                f"{T} bins long; lower the smoothing sigma."
            )
        x = spikes.permute(0, 2, 1).reshape(B * N, 1, T)
        x = torch.cat([x[..., :pad].flip(-1), x, x[..., -pad:].flip(-1)], dim=-1)
        x = F.conv1d(x, k)                          # length back to exactly T
        return x.reshape(B, N, T).permute(0, 2, 1)

    def register(self, eid: str, region: str, spikes_r: Tensor) -> None:
        """Register mean/std of the smoothed train spikes for one (session, region)."""
        key = self._name(eid, region, "mu")
        if key in self._registered:
            return
        sm = self.smooth(spikes_r.to(self.dtype))                # (M, T, N_r)
        flat = sm.reshape(-1, sm.shape[-1])
        mu = flat.mean(0)
        sd = flat.std(0).clamp_min(1e-8)
        # PERSISTENT for the same reason as the input stats: these de-standardize
        # the model's output into the rate BPS is computed from, so eval must use
        # the values training used, not a re-derivation from its own config.
        self.register_buffer(key, mu.detach().contiguous(), persistent=True)
        self.register_buffer(self._name(eid, region, "sd"), sd.detach().contiguous(), persistent=True)
        self._registered.add(key)

    def stats(self, eid: str, region: str) -> tuple[Tensor, Tensor]:
        mu_name = self._name(eid, region, "mu")
        if not hasattr(self, mu_name):
            raise RuntimeError(
                f"objective='mse' needs train-split target stats for ({eid}, {region}) but none "
                "were registered. Ensure register_calibration_from_train() ran before training."
            )
        return getattr(self, mu_name), getattr(self, self._name(eid, region, "sd"))
