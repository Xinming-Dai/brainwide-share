"""Reconstruct the on-screen stimulus from the wheel + trial events and bin it to the neural grid.

The IBL task moves the Gabor patch with the wheel in closed loop; the position is not in the
ALF trials table.  Schartner's physics model (``constants.py``, "On-screen stimulus") recovers it:

    x(t) = x0 + clip_{+-35 deg}( G * [ w(min(t - tau, t_resp)) - w(t_on - tau) ] )

    w        signed wheel position (rad), linearly interpolated
    t_on     trials.stimOn_times (photodiode), t_resp = trials.response_times (NaN = no-go: never frozen)
    G        -124 deg/rad,  tau = display lag (``--lag``, default 65 ms)
    x0       -35 deg if contrastLeft is defined, else +35 deg

The stimulus is on screen from ``stimOn`` to ``stimOff``; outside that interval it is off.  It is
evaluated at every BIN CENTRE of every row of ``<neural_dir>/{split}_<eid>.h5`` straight from
session time, so trial AND inter-trial rows are handled the same way (the stimulus stays up
~1-2 s after feedback and so can fall inside an ITI window) with no row -> trial bookkeeping.

Writes ``<output_dir>/{split}_<eid>.h5``, row-for-row against the neural h5 (same order, same
``n_bins``), with datasets (float32, NOT z-scored; ``model.input_norm`` does that at train time):

    stim_pos        (rows, n_bins, 2)   [azimuth / STIM_START_DEG, on-screen flag]
    stim_contrast   (rows, n_bins, 2)   [contrastLeft, contrastRight]   (NaN -> 0, and 0 while off)

All of it is 0 while no stimulus is shown.  The h5 attrs record the lag / gain / eid.

Validity: the report validated iblrig-6 sessions only (8 labs, 5,141 trials).  Gain and
threshold come from the task settings, so a newer rig version needs them re-read.  A wrong lag
costs <= 0.22 deg before the response on most rigs (0.6 deg on the one session with tau = 110 ms).

Wheel and trials are read with ONE's ``SessionLoader`` (as ``neural/preprocess.py`` does): from the
local alyx cache under ``--raw_dir`` first (compute nodes cannot reach alyx), then online.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from src.constants import (
    STIM_DISPLAY_LAG_S,
    STIM_GAIN_DEG_PER_RAD,
    STIM_START_DEG,
)

SPLITS = ("train", "val", "test")


def stim_at(t: np.ndarray, trials: dict[str, np.ndarray], wheel_t: np.ndarray, wheel_x: np.ndarray,
            lag: float = STIM_DISPLAY_LAG_S, gain: float = STIM_GAIN_DEG_PER_RAD,
            start_deg: float = STIM_START_DEG) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stimulus at session times ``t``: ``(azimuth_deg, on, contrast)`` with shapes ``(n,)``,
    ``(n,)`` bool and ``(n, 2)`` = [contrastLeft, contrastRight].  Azimuth and contrast are 0 where ``on`` is False.

    ``trials`` needs ``stimOn_times``, ``stimOff_times``, ``response_times``, ``contrastLeft`` and
    ``contrastRight`` (1-D, same length; NaN allowed).  Trials without a finite stimOn / stimOff
    are ignored."""
    on_t = np.asarray(trials["stimOn_times"], dtype=np.float64)
    off_t = np.asarray(trials["stimOff_times"], dtype=np.float64)
    resp_t = np.asarray(trials["response_times"], dtype=np.float64)
    c_left = np.asarray(trials["contrastLeft"], dtype=np.float64)
    c_right = np.asarray(trials["contrastRight"], dtype=np.float64)

    ok = np.isfinite(on_t) & np.isfinite(off_t) & (off_t > on_t)
    order = np.flatnonzero(ok)
    order = order[np.argsort(on_t[order], kind="stable")]
    on_t, off_t, resp_t, c_left, c_right = (a[order] for a in (on_t, off_t, resp_t, c_left, c_right))

    t = np.asarray(t, dtype=np.float64)
    azimuth = np.zeros(t.shape, dtype=np.float64)
    contrast = np.zeros(t.shape + (2,), dtype=np.float64)
    if on_t.size == 0:
        return azimuth, np.zeros(t.shape, dtype=bool), contrast

    k = np.searchsorted(on_t, t, side="right") - 1            # last trial whose stimOn <= t
    kc = np.clip(k, 0, None)
    on = (k >= 0) & (t < off_t[kc])
    if on.any():
        kk = kc[on]
        tt = t[on]
        # NaN response (no-go) never freezes the stimulus; the +-35 clip still caps the excursion.
        frozen_at = np.where(np.isfinite(resp_t[kk]), resp_t[kk], np.inf)
        w_now = np.interp(np.minimum(tt - lag, frozen_at), wheel_t, wheel_x)
        w_on = np.interp(on_t[kk] - lag, wheel_t, wheel_x)
        disp = np.clip(gain * (w_now - w_on), -start_deg, start_deg)
        x0 = np.where(np.isfinite(c_left[kk]), -start_deg, start_deg)
        azimuth[on] = x0 + disp
        contrast[on, 0] = np.nan_to_num(c_left[kk], nan=0.0)
        contrast[on, 1] = np.nan_to_num(c_right[kk], nan=0.0)
    return azimuth, on, contrast


def bin_centers(start: np.ndarray, end: np.ndarray, n_bins: int) -> np.ndarray:
    """``(rows, n_bins)`` session times of each bin centre (same convention as ``align_to_bins``)."""
    offsets = (np.arange(n_bins) + 0.5) / n_bins
    return start[:, None] + offsets[None, :] * (end - start)[:, None]


def load_session(eid: str, raw_dir: Path):
    """``(trials DataFrame, wheel DataFrame)`` via ONE: local alyx cache first, then online."""
    from brainbox.io.one import SessionLoader
    from one.api import ONE

    last: Exception | None = None
    for mode in ("local", "remote"):
        try:
            one = ONE(base_url="https://openalyx.internationalbrainlab.org", username="intbrainlab",
                      password="international", silent=True, cache_dir=str(raw_dir), mode=mode)
            sl = SessionLoader(one=one, eid=eid)
            sl.load_trials()
            sl.load_wheel()
            if sl.trials.empty or sl.wheel is None or len(sl.wheel) == 0:
                raise RuntimeError("empty trials or wheel")
            print(f"[stim] {eid}: trials + wheel loaded (ONE mode={mode})")
            return sl.trials, sl.wheel
        except Exception as e:      # noqa: BLE001 -- try the next mode, report the last error
            last = e
            print(f"[stim] {eid}: ONE mode={mode} failed ({type(e).__name__}: {e})")
    raise RuntimeError(f"could not load trials + wheel for {eid}") from last


def align(eid: str, raw_dir: Path, neural_dir: Path, output_dir: Path, lag: float) -> None:
    trials, wheel = load_session(eid, raw_dir)
    wheel_t = wheel["times"].to_numpy(dtype=np.float64)
    wheel_x = wheel["position"].to_numpy(dtype=np.float64)
    if np.any(np.diff(wheel_t) <= 0):
        raise ValueError(f"{eid}: wheel timestamps are not strictly increasing")
    cols = {c: trials[c].to_numpy() for c in
            ("stimOn_times", "stimOff_times", "response_times", "contrastLeft", "contrastRight")}
    n_ok = int((np.isfinite(cols["stimOn_times"]) & np.isfinite(cols["stimOff_times"])).sum())
    print(f"[stim] {eid}: {len(trials)} trials, {n_ok} with a finite stimOn and stimOff; "
          f"lag={lag * 1000:.0f} ms")

    output_dir.mkdir(parents=True, exist_ok=True)
    wrote = 0
    for split in SPLITS:
        neural_h5 = neural_dir / f"{split}_{eid}.h5"
        if not neural_h5.exists():
            print(f"[stim/{split}] skip: {neural_h5} not found")
            continue
        with h5py.File(neural_h5, "r") as f:
            start, end = f["start"][:], f["end"][:]
            is_trial = f["is_trial"][:].astype(bool) if "is_trial" in f else np.ones(len(start), bool)
            n_bins = f["spikes"].shape[1] if "spikes" in f else 60
        t = bin_centers(start, end, n_bins)
        az, on, contrast = stim_at(t.ravel(), cols, wheel_t, wheel_x, lag=lag)
        shape = (len(start), n_bins)
        pos = np.stack([az.reshape(shape) / STIM_START_DEG, on.reshape(shape).astype(np.float64)], axis=-1)
        con = contrast.reshape(shape + (2,))
        out = output_dir / f"{split}_{eid}.h5"
        with h5py.File(out, "w") as f:
            f.create_dataset("stim_pos", data=pos.astype(np.float32))
            f.create_dataset("stim_contrast", data=con.astype(np.float32))
            f.attrs["eid"] = eid
            f.attrs["lag_s"] = lag
            f.attrs["gain_deg_per_rad"] = STIM_GAIN_DEG_PER_RAD
            f.attrs["start_deg"] = STIM_START_DEG
        on_frac_trial = float(on.reshape(shape)[is_trial].mean()) if is_trial.any() else float("nan")
        on_frac_iti = float(on.reshape(shape)[~is_trial].mean()) if (~is_trial).any() else float("nan")
        print(f"[stim/{split}] {len(start)} rows ({int(is_trial.sum())} trial) -> {pos.shape}; "
              f"stimulus on in {on_frac_trial:.0%} of trial bins, {on_frac_iti:.0%} of ITI bins "
              f"-> {out}")
        wrote += 1
    if not wrote:
        raise FileNotFoundError(f"no neural h5 for {eid} under {neural_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Reconstruct the on-screen stimulus and bin it to the neural grid.")
    p.add_argument("--eid", required=True, help="IBL session id")
    p.add_argument("--raw_dir", type=Path, required=True, help="ONE alyx cache root (neural/raw)")
    p.add_argument("--neural_dir", type=Path, required=True, help="dir with <split>_<eid>.h5 (read-only here)")
    p.add_argument("--output_dir", type=Path, required=True, help="writes {split}_<eid>.h5 here")
    p.add_argument("--lag", type=float, default=STIM_DISPLAY_LAG_S, help="display lag tau in seconds")
    a = p.parse_args()
    align(a.eid, a.raw_dir, a.neural_dir, a.output_dir, a.lag)


if __name__ == "__main__":
    main()
