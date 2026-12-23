"""Mean test BPS per arm and session, from the eval results of run_sessions.sh.

    python -I skills/mighty_mouse_encoding/scripts/summarize.py --ckpt_root $BRAINWIDE_DATA/checkpoints \
        --eids_file <eids> --arm "TCN sparse=mm_sparse_tcn_trial_nolick_conf" --arm "TCN dense=mm_dense_tcn_trial_nolick_conf"

An arm is `label=tag_prefix` or `label=tag_prefix@ckpt_root` (when its runs live in another data root); run <tag_prefix>.<eid> is read from
<ckpt_root>/<tag_prefix>.<eid>/best/results/in_all/<eid>/per_region_bps.json  (key "mean" = mean over regions).
Login-node safe (reads a few small json files).
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_root", required=True)
    ap.add_argument("--eids_file", required=True)
    ap.add_argument("--arm", action="append", required=True, metavar="LABEL=TAG_PREFIX")
    a = ap.parse_args()

    eids = [l.strip() for l in Path(a.eids_file).read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    arms = []                                   # (label, tag prefix, ckpt root)
    for x in a.arm:
        label, spec = x.split("=", 1)
        prefix, _, root = spec.partition("@")
        arms.append((label, prefix, Path(root or a.ckpt_root)))

    print("session".ljust(10) + "".join(label.rjust(16) for label, _, _ in arms))
    sums = {label: [] for label, _, _ in arms}
    for eid in eids:
        row = eid[:8].ljust(10)
        for label, prefix, root in arms:
            f = root / f"{prefix}.{eid}" / "best" / "results" / "in_all" / eid / "per_region_bps.json"
            if f.exists():
                v = json.loads(f.read_text())["mean"]
                sums[label].append(v)
                row += f"{v:16.4f}"
            else:
                row += "missing".rjust(16)
        print(row)
    print("mean".ljust(10) + "".join(
        (f"{sum(sums[l]) / len(sums[l]):16.4f}" if sums[l] else "-".rjust(16)) for l, _, _ in arms))
    print("n".ljust(10) + "".join(str(len(sums[l])).rjust(16) for l, _, _ in arms))


if __name__ == "__main__":
    main()
