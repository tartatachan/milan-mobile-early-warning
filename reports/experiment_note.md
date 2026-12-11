# Forecasting mobile activity peaks in Milan

Can nearby cells give advance warning of a local peak? We tested spatial inputs, first-crossing prediction and alert thresholds on Telecom Italia’s ten-minute Internet activity index. The strongest result was a change in the prediction target. With the same near-neighbor temporal convolutional network (TCN), modeling the time to first crossing increased development average precision (AP) by **0.0165** (95% paired interval 0.0066 to 0.0246). [Paired estimates](paired_intervals.csv)

## Event and evaluation

We evaluated 24 target cells in nine sampled patches. A peak started when activity rose above the cell’s 95th percentile, estimated on November 1–16, 2013. After a low bin closed, an early warning earned credit if the first crossing fell in future bin 3–6, giving 20–50 minutes of lead. The six future observations had to be complete. Overlapping windows could refer to the same peak, which counted once. A cell cooled down for one hour after an alert. Each alert reserved one of 12 daily fleet-wide slots, refunded when all six bins had been observed and a crossing confirmed.

December 3–23 comprised three seven-day development folds. Each started with an empty alert ledger and used earlier dates for calibration. December 24–31 was a holiday stress period previously examined in the original pilot. Early-positive windows fell from 4.13% (2,851 of 69,088) to 0.94% (255 of 27,098). We estimated intervals using 4,000 paired two-day circular block draws within each fold, retaining all cells on a sampled date.

The original TCN missed 80 of 83 holiday peaks at the required lead time. For 46, every eligible early score fell below the cell’s own 90th percentile over the previous seven days. Another 19 reached that percentile but missed the fixed threshold. Fourteen had no eligible early window and one was blocked by cooldown. No miss was attributed to the daily quota. We therefore tested changes to the prediction target and the alert threshold separately. [Miss attribution](../research/scripts/stage1_attribution.py)

## Forecast and alert performance

| Model and threshold | Development AP | Early hits / 1,103 | False / cell-day | Holiday AP | Early hits / 83 | False / cell-day |
|---|---:|---:|---:|---:|---:|---:|
| V0 · single-cell TCN, fixed | .1541 | 68 | .379 | .0599 | 3 | .156 |
| V1 · near-neighbor TCN, binary target | .1361 | 49 | .246 | .0558 | 2 | .021 |
| V2 · six-step hazard TCN, fixed | .1526 | 58 | .317 | .0685 | 4 | .094 |
| V3 · hazard score, hourly quantile | .1526 | 48 | .310 | .0685 | 7 | .297 |
| V3 · hazard score, quantile and daily feedback | .1526 | 43 | .315 | .0685 | 6 | .333 |

AP is computed across all evaluable windows. The false-alert denominators are 504 and 192 cell-days. V0 uses its original trained weights and threshold, replayed with the same fold starts and quota. V0 and V1 differ in training history as well as inputs. [Absolute estimates and intervals](ablation.csv)

**Spatial inputs.** The prespecified LightGBM comparison replaced physical neighbors with equally many distant cells matched on past activity. The near model’s development log-loss gain was −0.49 bits per 1,000 windows (95% interval −1.18 to +0.17), below the study’s criterion. Repeating the comparison in the binary TCN gave +14.04 bits (6.71 to 22.38). Its absolute near-model loss remained higher than the tree’s, 0.261 versus 0.205 bits/window. [Spatial comparisons](../research/stage2/results/development/contrasts.csv)

**Timing.** V2 estimated six conditional first-crossing hazards. Survival through two bins minus survival through six gives the probability of the early target. Against V1, development log loss fell by 46.44 bits per 1,000 windows (16.61 to 82.58). Nine additional early hits came with 36 additional false alerts. The paired interval on the change in hits was −10 to +28. [Paired estimates](paired_intervals.csv)

**Thresholds.** The V3 policies share V2’s probabilities. Both reset the threshold hourly using negative outcomes from the previous 72 hours. The feedback policy also adjusted its tail probability daily using settled false alerts. In the holiday period it produced 64 false alerts for six early hits, compared with 18 for four under the fixed rule. Two hits were shared. At 20:20 on December 24 in cell 2551, feedback gave 50 minutes of warning and the fixed cutoff screened out every early window. The next day at 18:20 in cell 5224, fixed gave 30 minutes of warning while feedback first warned at onset after a cooldown. [Event-level scores and decisions](../research/stage3/results/event_turnover.csv)

The dataset measures aggregate activity and contains no capacity, service-quality or operator-cost labels. The eight holiday dates limit precision for comparing alert policies. All intervals condition on the fitted models.
