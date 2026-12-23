# Allen VBN results

RRR, 10 sessions, one run per session and arm. Instructions are in `SKILL.md` next to this file; the numbers here are results, not settings.

Arms: **A** = behaviors (`wheel reward licks`); **A′** = A + Allen pupil and eye; **C** = A + Mighty Mouse keypoints; **C′** = A′ + Mighty Mouse keypoints (the arms the instructions run are A′ and C′; A and C are kept here as comparisons).

Test BPS (mean over regions inside a session). Trial rows, `group` regions, weight decay 0.05, up to 30,000 steps, early stop patience 8.

| session | A behaviors | A′ + Allen eye | C dense | C′ dense + Allen eye |
|---|---|---|---|---|
| 1048189115 | 0.1874 | 0.2284 | 0.2424 | 0.2482 |
| 1062755779 | 0.2572 | 0.3535 | 0.3707 | 0.3837 |
| 1071300149 | 0.1830 | 0.1769 | 0.2373 | 0.2407 |
| 1087720624 | 0.0832 | 0.1352 | 0.1665 | 0.1749 |
| 1093638203 | 0.2011 | 0.2427 | 0.2790 | 0.2872 |
| 1093864136 | 0.1718 | 0.1806 | 0.2409 | 0.2456 |
| 1095138995 | 0.2097 | 0.2699 | 0.2904 | 0.2977 |
| 1112302803 | 0.1908 | 0.2651 | 0.2692 | 0.2779 |
| 1116941914 | 0.1729 | 0.2440 | 0.2669 | 0.2735 |
| 1118512505 | 0.1244 | 0.2122 | 0.2235 | 0.2270 |
| **mean** | **0.1782** | **0.2308** | **0.2587** | **0.2656** |

RRR hyperparameters, each arm tuned on session `1062755779` only and reused for the other nine (lr 3e-4): A `n_comp 9, l2 75`; A′ `n_comp 3, l2 20`; C `n_comp 9, l2 600`; C′ `n_comp 9, l2 600`. The A and C values sat on the edge of their grid and were used as they are; the A′ and C′ winners are interior (neighbouring cells outside the grid were checked and scored lower).

Paired differences (exact two-sided Wilcoxon signed-rank, n = 10):
- **C′ - A′ = +0.035** (10 of 10 sessions, p = 0.002): the Mighty Mouse keypoints add a clear gain on top of everything Allen provides.
- **A′ - A = +0.053** (9 of 10, p = 0.004): Allen's own pupil and eye tracking helps, but less than the keypoints do (**C - A = +0.081**, 10 of 10, p = 0.002).
- **C′ - C = +0.007** (10 of 10, p = 0.002): the Allen eye data adds a small but consistent gain on top of the keypoints.
- C′ - A = +0.088 (10 of 10): everything vs behaviors alone.

Caveats:
- One run per session and arm, so run-to-run variation is not measured. Each arm was tuned on one session and reused for the other nine; on that tuning session A′ looked almost as good as C (validation 0.345 vs 0.353), but on test across 10 sessions A′ is 0.028 below C, so a one-session sweep is not an effect size.
- Runs stopped at 10,000 to 30,000 steps (`last/` is saved every 10,000 steps, so 10,000 is a lower bound for the C and C′ runs).
- A′ and C′ widen A and C by 13 input columns (the five eye streams); C and C′ have far more inputs than A and A′ (C has 226 input columns on `1062755779`).
- The three p-values for the headline differences are not corrected for multiple comparisons (the smallest possible exact p for n = 10 is 0.002).
- TCN was not run for this table.
