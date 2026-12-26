"""Summarize an EKS run made by fit_eks_allen.py: per-keypoint tables over sessions and example traces (raw seeds vs EKS).

    python -I summarize_eks_allen.py --out_root $LOCAL_DATA/allen_vbn_mm_eks --tag eks_default --preds_root $ALLEN_LOCAL_MM_PREDS \\
        --report_dir skills/mighty_mouse_encoding/Allen/eks_analysis/report

Writes into --report_dir: ``summary_<tag>.md`` (tables), ``per_keypoint_<tag>.csv`` (every session x camera x keypoint row) and,
with --preds_root, ``traces_<tag>_<camera>_<session>.png`` (the keypoints with the largest seed disagreement, three seeds and EKS).
Needs matplotlib for the figures only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["s", "lik_mean", "jitter_draw0_px", "jitter_eks_px", "seed_spread_med_px", "seed_spread_p99_px", "frac_spread_gt2px",
        "eks_minus_median_med_px", "eks_minus_median_p99_px"]


def load_rows(root: Path, tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, runs = [], []
    for jp in sorted((root / tag).glob("*/*.json")):
        m = json.loads(jp.read_text())
        runs.append({k: m[k] for k in ("camera", "session", "n_frames", "seconds_fit", "start_frame")} | {"n_keypoints": len(m["keypoints"])})
        for kp, d in m["per_keypoint"].items():
            rows.append({"camera": m["camera"], "session": m["session"], "keypoint": kp, **d})
    return pd.DataFrame(rows), pd.DataFrame(runs)


def md(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = ""
    for _, r in df.iterrows():
        body += "| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return head + body


def traces(root: Path, preds_root: Path, tag: str, cam: str, eid: str, report: Path, n_kp: int = 4, win: int = 600) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads((root / tag / cam / f"{eid}.json").read_text())
    start = meta["start_frame"]
    out = pd.read_parquet(root / tag / cam / f"{eid}.pqt")
    kps = sorted(meta["per_keypoint"], key=lambda k: -meta["per_keypoint"][k]["seed_spread_p99_px"] * meta["per_keypoint"][k]["lik_mean"])[:n_kp]
    seeds = [pd.read_parquet(preds_root / "merged" / cam / f"draw{d}" / f"{eid}.pqt", columns=[f"{k}_x" for k in kps]).iloc[start: start + len(out)]
             for d in meta["draws"]]
    fig, axes = plt.subplots(n_kp, 1, figsize=(11, 2.4 * n_kp), sharex=False)
    for ax, k in zip(np.atleast_1d(axes), kps):
        sx = np.stack([s[f"{k}_x"].to_numpy() for s in seeds])
        spread = np.abs(sx - np.median(sx, 0)).max(0)
        c = int(np.argmax(np.convolve(spread, np.ones(win), "valid"))) + win // 2          # window with the most seed disagreement
        a, b = max(c - win // 2, 0), min(c + win // 2, len(out))
        t = np.arange(a, b) + start
        for i, row in enumerate(sx):
            ax.plot(t, row[a:b], lw=0.7, alpha=0.7, label=f"draw{meta['draws'][i]}")
        ax.plot(t, out[f"{k}_x"].to_numpy()[a:b], "k", lw=1.4, label="EKS")
        ax.set_ylabel(f"{k}  x (px)", fontsize=8)
        ax.set_title(f"s={meta['per_keypoint'][k]['s']:.3g}   seed spread p99 {meta['per_keypoint'][k]['seed_spread_p99_px']:.1f} px", fontsize=8, loc="left")
    np.atleast_1d(axes)[0].legend(ncol=4, fontsize=7, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("frame")
    fig.suptitle(f"{tag}  {cam}  {eid}: window with the largest seed disagreement", fontsize=9)
    fig.tight_layout()
    p = report / f"traces_{tag}_{cam}_{eid}.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--tag", default="eks_default")
    ap.add_argument("--preds_root", help="needed for the trace figures")
    ap.add_argument("--report_dir", required=True)
    ap.add_argument("--trace_sessions", nargs="*", default=None, help="sessions to draw (default: the first finished one per camera)")
    args = ap.parse_args()
    root, report = Path(args.out_root), Path(args.report_dir)
    report.mkdir(parents=True, exist_ok=True)
    df, runs = load_rows(root, args.tag)
    if df.empty:
        raise SystemExit(f"no finished tasks under {root / args.tag}")
    df.to_csv(report / f"per_keypoint_{args.tag}.csv", index=False)

    txt = [f"# EKS run `{args.tag}`\n", f"{len(runs)} finished (camera, session) tasks.\n", md(runs.sort_values(["camera", "session"])), "\n"]
    for cam, g in df.groupby("camera"):
        agg = g.groupby("keypoint", sort=False)[COLS].median()
        agg["jitter_ratio"] = agg["jitter_eks_px"] / agg["jitter_draw0_px"]
        txt += [f"\n## {cam}: median over {g.session.nunique()} sessions, per keypoint\n",
                "`jitter_*` = median frame-to-frame displacement (px); `jitter_ratio` = EKS / single seed; `seed_spread_*` = worst seed vs the ensemble "
                "median (px); `frac_spread_gt2px` = fraction of frames where a seed is > 2 px from the median; `eks_minus_median_*` = how far the "
                "EKS track is from the ensemble median (px).\n", md(agg.reset_index())]
    (report / f"summary_{args.tag}.md").write_text("".join(txt))
    print("wrote", report / f"summary_{args.tag}.md")

    if args.preds_root:
        for cam in sorted(runs.camera.unique()):
            sess = args.trace_sessions or [runs[runs.camera == cam].session.iloc[0]]
            for eid in sess:
                if (root / args.tag / cam / f"{eid}.json").is_file():
                    print("wrote", traces(root, Path(args.preds_root), args.tag, cam, eid, report))


if __name__ == "__main__":
    main()
