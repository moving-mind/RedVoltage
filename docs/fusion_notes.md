# REDVOLTAGE SDA — Person B Fusion & Risk Notes

## 1. Scope

This document records Person B's Fusion & Risk implementation and
validation using the available sample dataset.

The current validation uses:
- 20 objects
- 2-hour simulation window
- 30-second catalogue timestamps
- Simulated radar, optical and LiDAR measurements

The results below must not be interpreted as validation on the
full 980-object dataset or on live sensor feeds.

## 2. Tracking Modes

Three tracking modes were evaluated:

- CAT_ONLY: catalogue prediction baseline.
- FUSED_NO_LIDAR: catalogue combined with associated radar and
  optical observations.
- FUSED_LIDAR: catalogue and LiDAR-related tracking output.

The evaluation compared the same 85 object/timestamp records
across all three modes.

| Mode | RMS error (km) |
|---|---:|
| CAT_ONLY | 1.14600555 |
| FUSED_NO_LIDAR | 0.00099976 |
| FUSED_LIDAR | 0.00099984 |

All three output datasets contained 4,820 records.

Validation checks confirmed:
- Correct mode labels.
- No missing values.
- No duplicate object/timestamp pairs.
- 85 common records used for the RMS comparison.

Important: FUSED_NO_LIDAR was marginally better than FUSED_LIDAR
in this particular evaluation. Therefore, these results do not
demonstrate that adding LiDAR improves the final estimate.

The RMS values above apply to the common 85-record evaluation
subset, not all 4,820 output records.

## 3. LiDAR Timestamp Evaluation

The sample LiDAR dataset contained:
- 285 total candidate measurements.
- 252 detected measurements.
- 33 undetected measurements.
- 10 objects with detected measurements.
- 220 unique detected timestamps.
- 167 detected measurements at off-grid timestamps.

LiDAR measurements were evaluated at their original timestamps.

| Measurement source | RMS error (km) |
|---|---:|
| Interpolated catalogue | 1.13043548 |
| Raw LiDAR | 0.00100038 |
| Weighted catalogue + LiDAR | 0.00100038 |

The weighted result was marginally worse than raw LiDAR in this
evaluation. The measurements were simulated with a documented
LiDAR uncertainty of 0.001 km.

This timestamp-level evaluation should not be confused with
proof of improved operational sensor fusion.

## 4. Conjunction Screening

The reusable module is located at:

`fusion/conjunction.py`

It provides:
- `calculate_closest_approach()`
- `screen_conjunctions()`

The screening function:
1. Groups catalogue states by timestamp.
2. Compares each unique pair of objects.
3. Calculates relative position and velocity.
4. Estimates closest approach within the next 30-second interval.
5. Records estimated miss distance, TCA and relative speed.

For the 20-object sample:
- 241 timestamps were processed.
- 190 unique object pairs were evaluated per timestamp.
- 45,790 pair evaluations were produced.

Four local-minimum candidates with estimated miss distance
at or below 10 km were retained.

| Object pair | Estimated miss (km) | Estimated TCA (s) |
|---|---:|---:|
| 0–17 | 1.023785 | 3600.005631 |
| 2–18 | 2.212263 | 2699.878500 |
| 2–18 | 4.091256 | 5570.921524 |
| 13–19 | 5.547928 | 5400.172302 |

The output CSV is generated locally at:

`data/out/conjunctions.csv`

Its columns are:

`conj_id, mode, decision, t_sec, obj_a, obj_b, tca_sec,
miss_km_est, rel_speed_kms, sigma_km, p_within_1km`

The current screening used catalogue-only states, so its mode
is labelled `CAT_ONLY`.

## 5. Planted Event Validation

The sample event data was used only for evaluation after screening.

Three planted conjunction/decoy object pairs were checked:
- Hero pair: objects 0 and 17.
- Decoy pair: objects 2 and 18.
- Decoy pair: objects 13 and 19.

All three planted pairs were detected by the pair-level screening
check. This is a sample pair-detection result, not a general
detection-rate guarantee.

The manoeuvre event is a separate event type and is not detected
by this pairwise close-approach screening function.

## 6. Uncertainty and Probability Assumptions

The current conjunction output uses an assumed relative
uncertainty of approximately 1.414 km, derived from two
independent 1 km per-axis catalogue uncertainties.

The probability estimate uses a simplified isotropic
two-dimensional Gaussian model:

- Estimated miss distance is treated as the encounter-plane offset.
- Relative uncertainty is treated as isotropic.
- A 1 km screening radius is used.

These values are provisional model-based estimates, not
probabilities derived from a validated encounter-plane covariance.

A more realistic operational collision probability requires
proper encounter-plane covariance, a defined hard-body radius,
and validated state uncertainty propagation.

## 7. Limitations and Pending Integration

- The current conjunction screening uses catalogue-only states.
- Closest approach is estimated using a linear relative-motion
  approximation over a 30-second interval.
- The current probability model is simplified and should not be
  presented as operational collision probability.
- The sample dataset is not the full 980-object dataset.
- `schedule.csv` was not available in the sample folder.
- Therefore, schedule-compliant LiDAR selection has not been
  verified.
- The simulated observations are not live radar, optical or
  LiDAR feeds.
- Truth data, including `true_object_id`, must remain excluded
  from estimation and association. It is used only for evaluation.

## 8. Reproducibility and Output Files

Relevant implementation and output locations:

- `fusion/tracking.py`
- `fusion/conjunction.py`
- `data/out/conjunctions.csv`
- `data/out/metrics_tracking.json`
- `data/out/lidar_timestamp_metrics.json`

Generated files under `data/out/` are ignored by Git. They must
be regenerated or shared separately when required.

## 9. Summary

The sample pipeline demonstrates catalogue, radar/optical
association, LiDAR timestamp evaluation and pairwise conjunction
screening.

The measured results and assumptions are documented above.
Further work is needed to validate schedule-based LiDAR fusion,
improve uncertainty propagation, and test the pipeline against
the full dataset.
