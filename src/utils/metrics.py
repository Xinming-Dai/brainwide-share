import numpy as np
from scipy.special import gammaln
from sklearn.metrics import r2_score


def _poisson_nll(rates: np.ndarray, spikes: np.ndarray) -> float:
    if np.any(np.isnan(spikes)):
        mask = np.isnan(spikes)
        rates, spikes = rates[~mask], spikes[~mask]
    rates = np.clip(rates, 1e-9, None)
    return float(np.sum(rates - spikes * np.log(rates) + gammaln(spikes + 1.0)))


def bits_per_spike(rates: np.ndarray, spikes: np.ndarray) -> float:
    """Bits-per-spike for a single unit (rates and spikes both ``(B, T, 1)``)."""
    nll_model = _poisson_nll(rates, spikes)
    null_rates = np.tile(
        np.nanmean(spikes, axis=tuple(range(spikes.ndim - 1)), keepdims=True),
        spikes.shape[:-1] + (1,),
    )
    nll_null = _poisson_nll(null_rates, spikes)
    denom = np.nansum(spikes)
    if denom <= 0:
        return float("nan")
    return float((nll_null - nll_model) / denom / np.log(2))


def compute_bps_metrics(rates: np.ndarray, spikes: np.ndarray, population: bool = False) -> float:
    """Mean (per-unit) or population bits-per-spike."""
    if population:
        bps = bits_per_spike(rates, spikes)
        return float("nan") if np.isinf(bps) else bps
    n_units = spikes.shape[-1]
    out = np.full(n_units, np.nan)
    for u in range(n_units):
        b = bits_per_spike(rates[..., [u]], spikes[..., [u]])
        if not np.isinf(b):
            out[u] = b
    return float(np.nanmean(out))


def compute_r2_metrics(targets: np.ndarray, predictions: np.ndarray) -> float:
    """Mean R^2 across the last dimension."""
    n_dim = targets.shape[-1]
    out = np.full(n_dim, np.nan)
    for d in range(n_dim):
        r2 = r2_score(targets[..., d].flatten(), predictions[..., d].flatten())
        if not np.isinf(r2):
            out[d] = r2
    return float(np.nanmean(out))
