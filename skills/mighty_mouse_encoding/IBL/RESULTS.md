# IBL results (sparse vs dense Mighty Mouse keypoints)

Record of what was measured. Instructions are in `SKILL.md` next to this file; do not treat numbers here as settings.

## Finding (10 sessions, 1 seed per session and arm)
**Use `interp + conf`.** Test BPS, mean of the 10 session means (mean over regions inside a session):

| input set | TCN sparse | TCN dense | RRR sparse | RRR dense |
|---|---|---|---|---|
| `speed pos tongue` (raw keypoints) | 0.195 | 0.221 | 0.171 | 0.195 |
| + `conf` (raw likelihood) | 0.205 | 0.232 | 0.176 | 0.193 |
| **+ `interp` + `conf`** | **0.205** | **0.256** | **0.182** | **0.205** |

- **dense > sparse with interp + conf: +0.051 (TCN) and +0.023 (RRR), higher in 10 of 10 sessions** for both models (exact Wilcoxon p = 0.002, Holm-corrected 0.012 for TCN). With raw keypoints and no `conf` the same contrast is only +0.026 (TCN: 8 of 10 sessions, Wilcoxon p = 0.08) and +0.024 (RRR), so the interpolation and `conf` are what make it clear.
- interp + conf is the best (or tied-best) arm for every (model, keypoint set) pair, but the gain comes mostly from the **dense** set: dense interp + conf vs dense + conf is +0.024 TCN (9 of 10 sessions) and +0.011 RRR (10 of 10). For **sparse** TCN, interp adds nothing beyond `conf` (+0.000 +- 0.010); sparse RRR +0.006.
- `conf` alone helps the TCN (+0.010 sparse, +0.011 dense, 9 of 10 sessions each) but not RRR dense (-0.002).
- One session (`687017d4`) has tracker glitches that make raw dense worse than raw sparse (mean BPS of the kept neurons there: dense -0.04, sparse +0.09); interpolation is what repairs it. Check your own data for the same.
- Caveats: one training run per session and arm (the tests do not include run-to-run variation), 10 sessions of one dataset, and the dense arm has about 3x the inputs of the sparse one.
