"""Health check and test table for the Allen TCN runs (arms A, C, A', C').

Per (session, arm) it prints: licks in the inputs, first training loss (from the train log), the smallest input std stored in the
checkpoint (`_insd_<id>`; a value below 1e-2 means a constant column, see SKILL.md pitfall 2), the best validation BPS (from the
early-stop line of the log) and the test region-mean BPS from `best/results/in_all/<id>/per_region_bps.json`.

    python skills/mighty_mouse_encoding/scripts/check_runs.py --root $CLEAN --logs ~/brainwide_share [--eids 1093864136 1093638203]
    python skills/mighty_mouse_encoding/scripts/check_runs.py --root $CLEAN --compare_dir $CLEAN/checkpoints_flawed_nolick_ibljson

Reads files only (a few small json files and one tensor per run); safe on a login node.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

ARMS = {  # label -> checkpoint tag prefix
    "A": "mm_none_tcn_trial_interp_conf",
    "C": "mm_dense_tcn_trial_interp_conf",
    "A'": "mm_eye_tcn_trial_interp_conf_eye",
    "C'": "mm_dense_tcn_trial_interp_conf_eye",
}
LOSS_RE = re.compile(r"train/loss': ([0-9.e+-]+)")
ES_RE = re.compile(r"Early stop: .*best mean BPS (-?[0-9.]+)")


def first_loss_and_best(logs: Path, tag: str):
    """Newest train log that mentions `<tag>`: (first train loss, best validation BPS from the early-stop line)."""
    hits = [p for p in sorted(logs.glob("train.*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
            if tag in p.read_text(errors="ignore")[:20000]]
    if not hits:
        return None, None
    txt = hits[0].read_text(errors="ignore")
    m, e = LOSS_RE.search(txt), ES_RE.search(txt)
    return (float(m.group(1)) if m else None), (float(e.group(1)) if e else None)


def min_input_std(ckpt: Path, eid: str):
    try:
        from safetensors import safe_open
        with safe_open(str(ckpt / "best" / "model.safetensors"), "pt") as f:
            return float(f.get_tensor(f"_insd_{eid}").float().min())
    except Exception:
        return None


def test_mean(ckpt: Path):
    fs = glob.glob(str(ckpt / "best" / "results" / "in_all" / "*" / "per_region_bps.json"))
    return json.load(open(fs[0]))["mean"] if fs else None


def fmt(x, spec):
    return "   -   " if x is None else format(x, spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="clean data root (has checkpoints/)")
    ap.add_argument("--logs", default=str(Path.home() / "brainwide_share"), help="folder with train.<jobid>.out")
    ap.add_argument("--eids", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--compare_dir", default=None, help="a second checkpoints folder (e.g. checkpoints_flawed_nolick_ibljson), shown as extra columns")
    a = ap.parse_args()
    ck, logs = Path(a.root) / "checkpoints", Path(a.logs)
    eids = a.eids or sorted({p.name.split(".")[-1] for arm in a.arms for p in ck.glob(ARMS[arm] + ".*")})

    print(f"{'session':11s} {'arm':3s} {'licks':5s} {'first_loss':>10s} {'min_in_std':>10s} {'val_best':>8s} {'test_BPS':>8s}"
          + ("   flawed_test" if a.compare_dir else ""))
    for eid in eids:
        for arm in a.arms:
            tag = f"{ARMS[arm]}.{eid}"
            d = ck / tag
            if not d.is_dir():
                continue
            try:
                streams = json.load(open(d / "best" / "run_config.json"))["data_streams"]
                licks = "yes" if "licks" in streams else "NO"
            except Exception:
                licks = "?"
            fl, vb = first_loss_and_best(logs, tag)
            row = f"{eid:11s} {arm:3s} {licks:5s} {fmt(fl, '10.3g'):>10s} {fmt(min_input_std(d, eid), '10.1e'):>10s} {fmt(vb, '8.3f'):>8s} {fmt(test_mean(d), '8.3f'):>8s}"
            if a.compare_dir:
                row += f"   {fmt(test_mean(Path(a.compare_dir) / tag), '.3f')}"
            print(row)
    print("\nGood run: first_loss about 1.3, min_in_std above 1e-2, licks yes, test_BPS above 0.")


if __name__ == "__main__":
    main()
