"""Confidence gating of Lightning Pose keypoint features (``--kp_gate``).

Per keypoint k and time bin t, with the RAW Lightning Pose likelihood ``c`` in [0, 1]::

    [ c_t * z(x_t),  c_t * z(y_t),  min(c_{t-1}, c_t) * z(s_t) ]

``z(.)`` is the per-column train-split z-score ``align_litpose.py`` already applied to the
stored positions and speeds, so this is "normalize first, then multiply by c".  ``c``
itself is never normalized, thresholded or calibrated: c=1 gives the ordinary z-scored
coordinate / speed, c=0 gives exactly 0 (zero evidence; the z-score mean).

The speed of bin t comes from frame differences, so it is only trustworthy when both
frames behind it were: ``min(c_{t-1}, c_t)``.  Speed is computed at frame rate before
binning, so the bin-level min is an approximation of that.  The first bin of a row has no
previous bin and uses ``c_0``.

Numpy only (no h5 / torch) so it is unit-testable on synthetic arrays.
"""
import numpy as np


def gate_keypoints(speed_z: np.ndarray, pos_z: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Confidence-gate one group's keypoint features.

    Args:
        speed_z: ``(T, K)`` z-scored keypoint speeds.
        pos_z: ``(T, 2K)`` z-scored positions, x / y interleaved per keypoint.
        conf: ``(T, K)`` raw likelihoods in [0, 1].

    Returns:
        ``(T, 3K)`` float32, per keypoint ``[c*x, c*y, min(c_prev, c)*s]`` (column
        ``3*k + {0: x, 1: y, 2: s}``).  NaNs in any input are zeroed first, so c=0 is
        exactly 0 even where a z-value was missing.
    """
    speed_z = np.nan_to_num(np.asarray(speed_z, dtype=np.float32))
    pos_z = np.nan_to_num(np.asarray(pos_z, dtype=np.float32))
    c = np.nan_to_num(np.asarray(conf, dtype=np.float32))
    T, K = c.shape
    if speed_z.shape != (T, K) or pos_z.shape != (T, 2 * K):
        raise ValueError(f"shape mismatch: speed {speed_z.shape}, pos {pos_z.shape}, conf {c.shape} "
                         f"(need (T,K), (T,2K), (T,K))")
    c_speed = np.minimum(np.concatenate([c[:1], c[:-1]], axis=0), c)
    pos = pos_z.reshape(T, K, 2) * c[..., None]
    spd = (speed_z * c_speed)[..., None]
    return np.concatenate([pos, spd], axis=-1).reshape(T, 3 * K)
