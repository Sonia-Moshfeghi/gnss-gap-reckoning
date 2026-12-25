# Simulated GNSS outages and natural positioning gaps: analysis code

Code for the manuscript "How Well Do Simulated GNSS Outages Represent Natural Positioning Gaps? Evidence from Dead
Reckoning on Consumer Vehicle Telematics".

The scripts reconstruct vehicle position by dead reckoning (gyroscope, accelerometer, OBD-II speed) during intervals
without GNSS fixes, compare natural gaps in the position record with matched artificial gaps, and construct and
evaluate conformal error bounds.

## Data

The recordings are not included. The study protocol does not permit public release of positions or other identifying
information. De-identified data supporting the findings are available from the corresponding author upon reasonable
request, subject to institutional approval.

The scripts expect one folder per participant and device, with one JSON-lines file per stream and trip
(`*_gps.jsonl`, `*_acc.jsonl`, `*_obd.jsonl`). No script writes coordinates: every output file holds error statistics,
counts and diagnostics only.

## Requirements

Python 3.9 or later with `numpy`, `pandas`, `scipy` and `matplotlib`.

## Order of use

| Step | Script | Purpose | Main outputs |
|---|---|---|---|
| 1 | `scan_gyro_cohort.py <data root>` | Lists the trips that contain all three streams with a gyroscope | `gyro_cohort_trips.csv` |
| 2 | `batch_outage_test_v3b.py` | Dead reckoning on masked outages, natural gaps and matched artificial gaps under three calibration configurations | `outage_trips_v3b.csv`, `outage_windows_v3b.csv`, `outage_gaps_v3b.csv` |
| 3 | `analyze_v3.py` | Error by configuration, matched comparison, error bounds and baselines, per-participant coverage, screening grid | `v3b_summary.txt`, `v3b_matched.csv`, `v3b_bounds_splits.csv`, `v3b_participant_cov.csv`, `v3b_gate_grid.csv`, `v3b_ablation.csv` |
| 4 | `analyze_matched_coverage.py` | Coverage of the bounds on a common population of matched gaps, with equal weight per natural gap | `v3b_bounds_splits_matched.csv` |
| 5 | `gap_sensitivity.py` | Matched and unmatched natural gaps; reference-quality subsets; added reference error | `gap_sensitivity_summary.txt`, `reference_quality_subsets.csv`, `reference_sensitivity.csv` |
| 6 | `check_bias_stability.py`, `confirm_bias_stability.py` | Gyroscope offset-stability criterion and its test on held-out trips | printed summaries |
| 7 | `reference_quality.py` | Distance of fixes to OpenStreetMap road centerlines, stationary scatter, step consistency around gaps | `reference_summary.txt`, `reference_by_participant.csv` |
| 8 | `after_gap_road_check.py` | Road-centerline distance of the fixes that follow natural gaps against control instants of the same trip | `after_gap_road_summary.txt`, `after_gap_road_by_gap.csv` |
| 9 | `make_figures.py` | The four figures of the manuscript | `fig1_...pdf` to `fig4_...pdf` |

Steps 3 to 6 and 9 run in the folder that holds the outputs of step 2 (or with `--dir`). Each script documents its
options in its header.

## Notes

- Random draws are seeded; steps 3 and 4 use the same participant splits.
- Steps 7 and 8 download road geometry for fixed map squares inside a rectangle given by `--box` from the OpenStreetMap
  Overpass service and cache it in `osm_cache/`. The requests contain the squares only, never a recorded position.
  Road data (c) OpenStreetMap contributors, available under the Open Database License.
- `confirm_bias_stability.py` needs the window file of an earlier run over the complete records
  (`outage_windows_full.csv`) in addition to the outputs of step 2.
