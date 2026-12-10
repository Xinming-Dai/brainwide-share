"""Per-session camera-clock corrections shared by every consumer of camera times.

A handful of IBL sessions ship an ``alf/_ibl_<view>Camera.times.npy`` whose values
are offset from the session clock the neural h5's ``start``/``end`` live on.  The
frame stamped ``t`` then actually shows session time ``t - lag``, so anything that
maps neural bin centres onto frames must apply ``frame_times -= lag`` first or it
silently pairs spikes with video from seconds away.

The corrections live in ``camera_time_lag.json`` next to this module (which also
records how each was measured).  Sessions absent from that file get 0.0, so the
default path is a no-op for every session but the ones explicitly listed.

Consumers: ``align_latents.py`` (video latents) and ``align_keypoints.py``
(cheese3d keypoints, whose views BOTH sample leftCamera.times -- see
``_TIMES_VIEW_FOR_KP`` there, and pass that resolved view here, not the keypoint
view).  Anything else that reads times.npy directly should call this too.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

LAG_FILE = Path(__file__).with_name("camera_time_lag.json")


@lru_cache(maxsize=1)
def _table() -> dict[str, dict[str, float]]:
    if not LAG_FILE.exists():
        return {}
    with open(LAG_FILE) as f:
        raw = json.load(f)
    return {
        eid: {str(view): float(v) for view, v in views.items()}
        for eid, views in raw.items()
        if not eid.startswith("_") and isinstance(views, dict)
    }


def camera_time_lag(eid: str, view: str) -> float:
    """Measured lag in seconds for ``(eid, view)``; 0.0 when none is recorded.

    Apply as ``frame_times -= camera_time_lag(eid, view)``.
    """
    return float(_table().get(str(eid), {}).get(str(view), 0.0))


def describe(eid: str) -> str:
    """One-line summary of the corrections on file for ``eid`` (for startup logs)."""
    lags = _table().get(str(eid), {})
    if not lags:
        return f"no camera-time correction on file for {eid} (using times.npy as-is)"
    return (f"camera-time correction for {eid}: "
            + ", ".join(f"{v} -= {l:.3f}s" for v, l in sorted(lags.items()))
            + f"  [source: {LAG_FILE.name}]")
