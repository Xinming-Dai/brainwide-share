"""Poisson-GLM behavior/video → spikes baseline (validation reference).

A per-neuron Poisson GLM ``rate = exp(Xβ)`` where ``X`` is every behavior/video
modality concatenated along the feature dimension at each time step.  Fitting
maximizes the Poisson likelihood directly (the objective BPS is measured
against), so it's a stronger reference than a squared-error ridge.  Fit on the
train split and evaluated on val — the same train-fit / val-eval protocol as the
model — so its per-region BPS is directly comparable.

Single-session assumption: the GLM's neuron columns (and the ``r2i`` region →
neuron-index map) come from the session's fixed spike ordering, which the
train/val/test splits share.  A multi-session setup would need per-session fits.
"""

import torch
from torch import Tensor


def build_baseline_features(mod_dict: dict[str, dict[str, Tensor]], extras: list[str]) -> Tensor:
    """Concatenate the given behavior/video modalities along the feature dim.

    ``extras`` must be a fixed (sorted) ordering used identically at fit and
    predict time.  Returns ``(B, T, F)`` with ``F = Σ D_in`` over ``extras``.

    Every modality in ``extras`` must be present in ``mod_dict``: sessions expose
    different behavior/video subsets (e.g. no body camera), so ``extras`` is the
    per-session list this GLM was fit on.  Silently dropping a missing modality
    would change ``F`` and mismatch the fitted weights, so a clear error is raised
    instead — the caller must pass a list matching the session's modalities.
    """
    missing = [m for m in extras if m not in mod_dict]
    if missing:
        raise KeyError(
            f"build_baseline_features: modalities {missing} not in this batch "
            f"(present: {sorted(mod_dict)}). Pass the per-session extras the GLM was fit on."
        )
    feats = [mod_dict[m][m].float() for m in extras]                  # each (B, T, D_in)
    return torch.cat(feats, dim=-1)                                   # (B, T, F)


class PoissonGLMBaseline:
    """Multi-output Poisson GLM fit by full-batch L-BFGS on the Poisson NLL.

    Shares one design matrix across all neurons; ``W`` has shape ``(F+1, N)``
    (row 0 = intercept).  Convex objective, so L-BFGS with strong-Wolfe line
    search converges in a handful of iterations.
    """

    def __init__(self, ridge: float = 1e-2, max_iter: int = 100,
                 eta_clamp: float = 30.0, device: torch.device | str = "cpu") -> None:
        self.ridge = float(ridge)
        self.max_iter = int(max_iter)
        self.eta_clamp = float(eta_clamp)
        self.device = torch.device(device)
        self.W: Tensor | None = None

    @staticmethod
    def _design(X: Tensor) -> Tensor:
        """Prepend an intercept column: ``(n, F) -> (n, F+1)``."""
        ones = torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)
        return torch.cat([ones, X], dim=1)

    def fit(self, X: Tensor, Y: Tensor) -> "PoissonGLMBaseline":
        """``X: (n, F)`` features, ``Y: (n, N)`` non-negative spike counts."""
        X = X.to(self.device, torch.float32)
        # Spike counts are non-negative; clamp guards against any pad sentinel.
        Y = Y.to(self.device, torch.float32).clamp(min=0.0)
        Xb = self._design(X)                                          # (n, F+1)
        n = Xb.shape[0]
        W = torch.zeros(Xb.shape[1], Y.shape[1], device=self.device, dtype=torch.float32)
        # Warm-start the intercept at the per-neuron log mean rate.
        with torch.no_grad():
            W[0] = torch.log(Y.mean(dim=0).clamp(min=1e-6))
        W.requires_grad_(True)

        opt = torch.optim.LBFGS(
            [W], lr=1.0, max_iter=self.max_iter, line_search_fn="strong_wolfe",
        )
        ridge = self.ridge

        def closure():
            opt.zero_grad()
            eta = (Xb @ W).clamp(max=self.eta_clamp)                  # (n, N)
            nll = (torch.exp(eta) - Y * eta).sum()
            reg = ridge * (W[1:] ** 2).sum()                         # don't penalize intercept
            loss = (nll + reg) / n
            loss.backward()
            return loss

        opt.step(closure)
        self.W = W.detach()
        return self

    @torch.no_grad()
    def predict(self, X: Tensor) -> Tensor:
        """``X: (..., F) -> rates (..., N)`` (non-log spike rates)."""
        if self.W is None:
            raise RuntimeError("PoissonGLMBaseline.predict() called before fit().")
        shape = X.shape
        Xf = X.reshape(-1, shape[-1]).to(self.W.device, torch.float32)
        eta = (self._design(Xf) @ self.W).clamp(max=self.eta_clamp)
        rates = torch.exp(eta)
        return rates.reshape(*shape[:-1], self.W.shape[1])
