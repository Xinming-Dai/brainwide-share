"""Per-neuron comparison of the encoding arms: how many neurons are better than the base model?

Reads `neuron_metric` (test BPS per neuron) of every run, pooled over the 10 sessions, and counts neurons whose BPS is
higher (better), lower (worse) or within +-TOL (tie) for each contrast. Writes `neuron_better_counts.json` next to this file.
Also gives the session-level paired numbers (mean BPS diff, sessions better, exact Wilcoxon p) and prints the README table rows.
Run: python -I neuron_better_counts.py   (numpy + scipy)
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

DATA = Path("/Users/dai/Documents/Phd/Research/brainwide_project/code/data")
ARMS = DATA / "allen_vbn_eks_arms"
ROOT = {"C'": DATA / "allen_vbn_brainwide_clean", **{a: ARMS / a for a in
        ["ens_median_thr", "eks_smooth_thr", "ens_median_raw", "eks_smooth_raw", "ens_median_thr_drop2"]}}
TAG = "mm_dense_rrr_trial_interp_conf_eye"
EIDS = ["1048189115", "1062755779", "1071300149", "1087720624", "1093638203",
        "1093864136", "1095138995", "1112302803", "1116941914", "1118512505"]
TOL = 0.005          # BPS: differences inside +-TOL count as a tie
CONTRASTS = [        # (name, test arm, base arm)
    ("ensembling (median of 3 seeds vs draw0), threshold", "ens_median_thr", "C'"),
    ("EKS smoothing on the median, threshold", "eks_smooth_thr", "ens_median_thr"),
    ("EKS in total vs C', threshold", "eks_smooth_thr", "C'"),
    ("EKS smoothing on the median, no threshold", "eks_smooth_raw", "ens_median_raw"),
    ("threshold on the median", "ens_median_thr", "ens_median_raw"),
    ("threshold on the smoothed track", "eks_smooth_thr", "eks_smooth_raw"),
    ("dropping mouth + lowerlip from ens_median thr", "ens_median_thr_drop2", "ens_median_thr"),
    ("EKS smoothing vs the dropped baseline", "eks_smooth_thr", "ens_median_thr_drop2"),
]


def load(arm, eid):
    z = np.load(ROOT[arm] / "checkpoints" / f"{TAG}.{eid}" / "best/results/in_all" / eid / "results.npz", allow_pickle=True)
    return z["neuron_uuid"].astype(str), z["neuron_metric"].astype(float)


def sess_mean(arm, e):
    f = ROOT[arm] / "checkpoints" / f"{TAG}.{e}" / "best/results/in_all/summary.json"
    return json.load(open(f))["region_mean"]


out = {"tol": TOL, "contrasts": []}
cache = {(a, e): load(a, e) for a in ROOT for e in EIDS}
for name, a, b in CONTRASTS:
    d_all, per_sess = [], []
    for e in EIDS:
        ua, ma = cache[(a, e)]; ub, mb = cache[(b, e)]
        assert (ua == ub).all(), f"neuron order differs {a} vs {b} {e}"
        d = ma - mb; d = d[np.isfinite(d)]
        d_all.append(d); per_sess.append(float((d > TOL).mean()))
    sd = np.array([sess_mean(a, e) - sess_mean(b, e) for e in EIDS])
    d = np.concatenate(d_all)
    n = len(d)
    rec = dict(contrast=name, test=a, base=b, n=int(n),
               better=int((d > TOL).sum()), worse=int((d < -TOL).sum()), tie=int((np.abs(d) <= TOL).sum()),
               any_better=int((d > 0).sum()), median_diff=float(np.median(d)), mean_diff=float(d.mean()),
               sessions_majority_better=int(sum(np.concatenate([[x] for x in per_sess]) > 0.5)),
               frac_better_by_session=per_sess,
               session_diffs=[float(x) for x in sd], session_mean_diff=float(sd.mean()), session_better=int((sd > 0).sum()),
               session_min=float(sd.min()), session_max=float(sd.max()), session_p=float(wilcoxon(sd).pvalue))
    out["contrasts"].append(rec)
    r = rec
    print(f"| {name} | {r['session_mean_diff']:+.4f} | {r['session_better']} / 10 | {r['session_p']:.3f} | "
          f"{r['better']:,} ({r['better']/n:.1%}) | {r['worse']:,} ({r['worse']/n:.1%}) | {r['tie']:,} ({r['tie']/n:.1%}) | {r['median_diff']:+.4f} |")
    print(f"{name:55s} n={n}  better {rec['better']:4d} ({rec['better']/n:5.1%})  worse {rec['worse']:4d} ({rec['worse']/n:5.1%})  "
          f"tie {rec['tie']:4d}  >0: {rec['any_better']/n:5.1%}  median {rec['median_diff']:+.4f}  mean {rec['mean_diff']:+.4f}")
Path(__file__).with_name("neuron_better_counts.json").write_text(json.dumps(out, indent=1))
