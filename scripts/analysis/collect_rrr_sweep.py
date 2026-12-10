"""Collect the staged RRR sweep (scripts/sweep_rrr.sh) and pick the winner per input set.

Selection uses ONLY validation: ``best_mean_bps`` in each run's ``best/custom_checkpoint_0.pkl``
is the best validation region-mean BPS (``Trainer._update_best`` averages the per-region
``val/{region}_metric``), recorded at the step ``best/`` was saved.  No test numbers are read.

Run names understood (``<set>`` e.g. ``sparse`` / ``dense``):
    <set>_rrr_lr<LR>                          stage 1: LR sweep (n_comp=3, l2=100)
    <set>_rrr_nc<K>_l2<L>_lr<LR>              stage 2: n_comp x l2 grid at that LR
    <set>_rrr_nc<K>_l2<L>_lr<LR>_sig<S>       stage 3: smooth_sigma
    <set>_rrr_nc<K>_l2<L>                     pre-sweep runs (lr 1e-4, 30k steps, wd 0.05) -> "legacy"

After the tables it prints a CLEANUP REPORT: which run dirs are safe-to-delete candidates and which
to keep, with the reason.  It NEVER deletes anything; the ``rm -rf`` lines are for you to review.

    python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CK
    python scripts/analysis/collect_rrr_sweep.py --ckpt_root $CK --cleanup_report sweep_cleanup.txt
"""
import argparse
import re
import shlex
from pathlib import Path

import torch

NUM = r"\d+(?:\.\d+)?(?:e-?\d+)?"
LR_PAT = re.compile(rf"^(?P<set>.+)_rrr_lr(?P<lr>{NUM})$")
GRID_PAT = re.compile(
    rf"^(?P<set>.+)_rrr_nc(?P<k>\d+)_l2(?P<l>\d+(?:\.\d+)?)"
    rf"(?:_lr(?P<lr>{NUM}))?(?:_sig(?P<sig>\d+(?:\.\d+)?))?$")

STAGE_NAME = {"lr": "stage-1", "grid": "stage-2", "sigma": "stage-3"}
STAGE_ORDER = {"lr": 1, "grid": 2, "sigma": 3}


def load_best(d: Path) -> tuple[float, int] | None:
    pkl = d / "best" / "custom_checkpoint_0.pkl"
    if not pkl.is_file():
        return None
    st = torch.load(pkl, map_location="cpu", weights_only=False)
    return float(st["best_mean_bps"]), int(st["step"])


def scan(root: Path) -> list[dict]:
    """One record per run dir: sweep runs get a stage ('lr'/'grid'/'sigma'), pre-sweep untagged
    grid runs 'legacy', other ``*_rrr_*`` dirs (reference runs, smoke jobs, ...) 'other'."""
    records = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        m_lr, m_grid = LR_PAT.match(d.name), GRID_PAT.match(d.name)
        if m_lr:
            rec = dict(kind="lr", set=m_lr["set"], lr=m_lr["lr"])
        elif m_grid and m_grid["lr"] is not None:
            rec = dict(kind="sigma" if m_grid["sig"] is not None else "grid", set=m_grid["set"],
                       lr=m_grid["lr"], k=int(m_grid["k"]), l=float(m_grid["l"]),
                       sig=None if m_grid["sig"] is None else float(m_grid["sig"]))
        elif m_grid:
            rec = dict(kind="legacy", set=m_grid["set"], lr="legacy", k=int(m_grid["k"]),
                       l=float(m_grid["l"]), sig=None)
        elif "_rrr_" in d.name:
            rec = dict(kind="other", set=None, lr=None)
        else:
            continue
        rec.update(name=d.name, dir=d, res=load_best(d) if rec["kind"] != "other" else None)
        records.append(rec)
    return records


def print_lr_table(lr_runs: dict[str, dict[float, tuple[float, int]]]) -> None:
    for name, by_lr in lr_runs.items():
        lrs = sorted(by_lr)
        print(f"\n== {name}: LR sweep, best validation region-mean BPS (n_comp=3, l2=100) ==")
        print("lr     " + "".join(f"{lr:>10g}" for lr in lrs))
        print("val    " + "".join(f"{by_lr[lr][0]:>10.4f}" for lr in lrs))
        print("step   " + "".join(f"{by_lr[lr][1]:>10d}" for lr in lrs))
        best = max(by_lr, key=lambda lr: by_lr[lr][0])
        print(f"winner: lr={best:g}  val={by_lr[best][0]:.4f} (best at step {by_lr[best][1]})")
        if len(lrs) > 1 and best in (lrs[0], lrs[-1]):
            print("  note: winner is on the LR grid edge — extend by ~3x and rerun stage 1.")


def print_grid(name: str, lr: str, grid: dict[tuple[int, float], tuple[float, int]]) -> None:
    ks = sorted({k for k, _ in grid})
    ls = sorted({l for _, l in grid})
    print(f"\n== {name} @ lr={lr}: best validation region-mean BPS (rows n_comp, cols l2) ==")
    print("n_comp " + "".join(f"{l:>10g}" for l in ls))
    for k in ks:
        print(f"{k:>6d} " + "".join(
            f"{grid[(k, l)][0]:>10.4f}" if (k, l) in grid else f"{'-':>10}" for l in ls))
    (bk, bl), (bv, bs) = max(grid.items(), key=lambda kv: kv[1][0])
    edge = [w for w, on in (("n_comp", bk in (ks[0], ks[-1]) and len(ks) > 1),
                            ("l2", bl in (ls[0], ls[-1]) and len(ls) > 1)) if on]
    suffix = "" if lr == "legacy" else f"_lr{lr}"
    print(f"winner: n_comp={bk} l2={bl:g}  val={bv:.4f} (best at step {bs})  "
          f"ckpt={name}_rrr_nc{bk}_l2{bl:g}{suffix}/best")
    if edge:
        print(f"  note: winner is on the grid edge for {', '.join(edge)} — consider extending the grid.")
    n_missing = len(ks) * len(ls) - len(grid)
    if n_missing:
        print(f"  note: {n_missing} grid cell(s) missing or unfinished.")


def cleanup_report(records: list[dict]) -> list[str]:
    """Plain-text keep/delete classification of every run dir.  Pure reporting — deletes nothing.

    Per input set, over FINISHED sweep runs (have a ``best/``):
      * the best run overall is kept;
      * each stage's winner is kept until a later stage has finished for that set, after which it
        is a delete candidate (superseded) unless it is the best overall;
      * every other finished sweep run is a delete candidate;
      * runs without a ``best/`` are never listed for deletion (may still be running);
      * reference runs and pre-sweep untagged runs are never touched.
    Kept sweep runs also get an optional trim line: ``last/`` and ``epoch_*`` snapshots go, while
    ``best/`` (which holds run_config.json) stays.
    """
    rows: list[tuple[str, str, str, Path]] = []      # (verdict, name, reason, dir)
    trims: list[Path] = []
    unfinished = []
    sweep = [r for r in records if r["kind"] in STAGE_ORDER]

    for rec in records:
        if rec["kind"] == "legacy":
            rows.append(("KEEP", rec["name"], "pre-sweep run (not touched)", rec["dir"]))
        elif rec["kind"] == "other":
            rows.append(("KEEP", rec["name"], "reference / other run (not part of the sweep)", rec["dir"]))

    for s in sorted({r["set"] for r in sweep}):
        mine = [r for r in sweep if r["set"] == s]
        done = [r for r in mine if r["res"] is not None]
        for r in mine:
            if r["res"] is None:
                unfinished.append(r)
                rows.append(("SKIP", r["name"], "unfinished (no best/ yet), left alone", r["dir"]))
        if not done:
            continue
        val = lambda r: r["res"][0]
        overall = max(done, key=val)
        latest_stage = max(STAGE_ORDER[r["kind"]] for r in done)
        # Per-stage winners, over the axis each stage varies: stage 1 compares all LRs; stage 2
        # compares the n_comp x l2 grid within one LR; stage 3 compares sigmas within one (lr, k, l2).
        group_key = {"lr": lambda r: None, "grid": lambda r: r["lr"],
                     "sigma": lambda r: (r["lr"], r["k"], r["l"])}
        winners: dict[int, list[dict]] = {}
        for stage in {r["kind"] for r in done}:
            groups: dict = {}
            for r in done:
                if r["kind"] == stage:
                    groups.setdefault(group_key[stage](r), []).append(r)
            winners[STAGE_ORDER[stage]] = [max(g, key=val) for g in groups.values()]

        for r in done:
            tag = STAGE_NAME[r["kind"]]
            v = f"val {val(r):.4f}"
            stage_no = STAGE_ORDER[r["kind"]]
            if r is overall:
                rows.append(("KEEP", r["name"], f"best overall for {s} ({v})", r["dir"]))
                trims.append(r["dir"])
            elif any(r is w for w in winners[stage_no]) and stage_no >= latest_stage:
                rows.append(("KEEP", r["name"], f"{tag} winner ({v})", r["dir"]))
                trims.append(r["dir"])
            elif any(r is w for w in winners[stage_no]):
                rows.append(("delete", r["name"], f"{tag} winner, superseded by a later stage ({v})", r["dir"]))
            else:
                rows.append(("delete", r["name"], f"{tag} loser ({v})", r["dir"]))

    order = {"KEEP": 0, "SKIP": 1, "delete": 2}
    rows.sort(key=lambda x: (order[x[0]], x[1]))
    w = max((len(r[1]) for r in rows), default=0)
    out = ["", "== CLEANUP REPORT (nothing is deleted by this script) =="]
    out += [f"{verdict:<7} {name:<{w}}  {reason}" for verdict, name, reason, _ in rows]
    if unfinished:
        out += ["", f"warning: {len(unfinished)} unfinished run(s) — rerun this after they finish "
                    f"before deleting anything, the winners may change."]
    dels = [d for v, _, _, d in rows if v == "delete"]
    if dels:
        out += ["", "# delete candidates — review, then paste:"]
        out += [f"rm -rf {shlex.quote(str(d))}" for d in dels]
    if trims:
        out += ["", "# optional: trim kept sweep runs (drops last/ + epoch_* snapshots, keeps best/):"]
        out += [f"rm -rf {shlex.quote(str(d / 'last'))} {shlex.quote(str(d))}/epoch_*" for d in trims]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_root", required=True)
    ap.add_argument("--cleanup_report", default=None,
                    help="also write the cleanup report to this file (it is always printed)")
    args = ap.parse_args()

    records = scan(Path(args.ckpt_root))
    lr_runs: dict[str, dict[float, tuple[float, int]]] = {}
    # (set, lr string or "legacy") -> {(k, l2): (val, step)}
    grids: dict[tuple[str, str], dict[tuple[int, float], tuple[float, int]]] = {}
    # (set, lr) -> {(k, l2, sigma): (val, step)}
    sigmas: dict[tuple[str, str], dict[tuple[int, float, float], tuple[float, int]]] = {}
    for r in records:
        if r["res"] is None:
            continue
        if r["kind"] == "lr":
            lr_runs.setdefault(r["set"], {})[float(r["lr"])] = r["res"]
        elif r["kind"] == "sigma":
            sigmas.setdefault((r["set"], r["lr"]), {})[(r["k"], r["l"], r["sig"])] = r["res"]
        elif r["kind"] in ("grid", "legacy"):
            grids.setdefault((r["set"], r["lr"]), {})[(r["k"], r["l"])] = r["res"]

    if not (lr_runs or grids or sigmas):
        raise SystemExit(f"no sweep runs with a best/ checkpoint under {args.ckpt_root}")

    print_lr_table(lr_runs)
    for (name, lr), grid in sorted(grids.items()):
        print_grid(name, lr, grid)
    for (name, lr), by_cfg in sorted(sigmas.items()):
        print(f"\n== {name} @ lr={lr}: smooth_sigma sweep (n_comp, l2, sigma -> val BPS) ==")
        for (k, l, s), (v, step) in sorted(by_cfg.items()):
            print(f"  n_comp={k} l2={l:g} sigma={s:g}  val={v:.4f} (step {step})")

    report = cleanup_report(records)
    print("\n".join(report))
    if args.cleanup_report:
        Path(args.cleanup_report).write_text("\n".join(report).lstrip("\n") + "\n")
        print(f"\n(cleanup report also written to {args.cleanup_report})")


if __name__ == "__main__":
    main()
