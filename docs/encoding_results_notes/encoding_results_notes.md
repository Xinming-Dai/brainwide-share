# Encoding results notes

Running notes on the encoding comparison (behavior/video → spikes, trial-only
eval, 6 sessions, 6,986 neurons, 19 regions). Evidence is embedded here so the
note does not depend on any local analysis folder.

Arms: Transformer sparse kp + video, Transformer dense gate+conf + video,
Transformer dense pos+conf + video, TCN sparse kp + video, TCN dense gate+conf + video.
Baseline for paired differences is Transformer sparse kp + video.

## Overall (mean test BPS pooled over neurons, ± SE)

| model | mean BPS | SE | d vs baseline | SE(d) paired |
|---|---|---|---|---|
| Transformer sparse kp + video | 0.2390 | 0.0055 | (baseline) | |
| Transformer dense gate+conf + video | 0.2345 | 0.0046 | -0.0046 | 0.0027 |
| Transformer dense pos+conf + video | 0.2377 | 0.0048 | -0.0013 | 0.0026 |
| TCN sparse kp + video | 0.1968 | 0.0072 | -0.0422 | 0.0041 |
| TCN dense gate+conf + video | 0.2217 | 0.0084 | -0.0174 | 0.0050 |

## VISpm is an outlier — do not over-read it

![Per-region mean BPS](figures/encoding_per_region_mean_bps_bar.png)

In the per-region bar chart the transformer arms are far above everything else
in VISpm:

| arm | VISpm mean BPS ± SE (n = 122 neurons) |
|---|---|
| Transformer sparse kp + video | 0.828 ± 0.127 |
| Transformer dense pos+conf + video | 0.776 ± 0.102 |
| Transformer dense gate+conf + video | 0.549 ± 0.067 |
| TCN dense gate+conf + video | 0.392 ± 0.365 |
| TCN sparse kp + video | 0.345 ± 0.307 |

For comparison, the other 18 regions top out at about 0.5 for any arm.

VISpm is also the sparsest region we record (all 19 regions, same neurons):

| region | n neurons | sessions | median rate Hz [p10, p90] | % neurons < 2 Hz | empty bins (median) |
|---|---|---|---|---|---|
| **VISpm** | 122 | **1** | **2.6 [1.2, 5.6]** | **31%** | **0.961** |
| DG (next lowest median) | 694 | 5 | 4.7 [1.8, 13.2] | 12% | 0.930 |
| VISa | 524 | 5 | 5.9 [1.5, 18.3] | 19% | 0.911 |
| CA1 | 762 | 6 | 6.2 [1.9, 15.1] | 11% | 0.905 |
| APN (higher-rate reference) | 1394 | 4 | 8.0 [2.3, 32.6] | 8% | 0.878 |
| VPM (higher-rate reference) | 538 | 2 | 12.2 [3.6, 26.1] | 4% | 0.828 |

Across regions the median rate runs 2.6–20.1 Hz and VISpm sits at the bottom of
that range. Within the transformer arm the Spearman correlation between a
neuron's BPS and its rate is negative in every region (VISpm −0.34), i.e.
lower-rate neurons tend to score higher BPS.

**Interpretation (Yizi):** don't read much into VISpm's strong result. These
neurons fire much less than the rest, and the working guess is that their
activity is relatively flat, which makes it easy for the model to predict.
Keep VISpm in training and evaluation (it should not hurt fitting), but treat
it as an outlier when interpreting results.

Caveats:
- "Relatively flat" is a hypothesis; the table above shows sparsity, not
  flatness. Nothing here has tested it directly.
- VISpm comes from a single session, 239dd3c9-35f3-4462-95ee-91b822a22e6b, so region and session effects are not
  separable.
- The gap is large between transformer and TCN arms but the SEs are wide
  (the TCN arms' SE is 0.3+), so VISpm adds noise to any per-region comparison.
