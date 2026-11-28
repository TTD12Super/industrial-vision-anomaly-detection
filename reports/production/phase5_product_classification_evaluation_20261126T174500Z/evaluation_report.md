# Phase 5 — Formal Product Classification and Router Evaluation

- Run ID: `phase5_product_classification_evaluation_20261126T174500Z`
- Protocol was frozen before scoring; see `evaluation_protocol.json`.
- Candidate: `[local path omitted]/industrial-vision-anomaly-detection/artifacts/production/mvtec_ad_candidate_20261126T153603Z` (complete, 43 manifest files verified).
- Device: CPU; batch size: 1.
- Dataset: full processed MVTec test split; no masks, banks, anomaly scores, API or MongoDB were used.
- Historical provenance: MVTec test data were used by prior anomaly-score evaluation/reproduction; this classifier result is therefore not described as historically untouched.

## A. Environment and protocol

- Python `3.13.15 (tags/v3.13.15:4061bc4, Aug  5 2026, 13:05:39) [MSC v.1944 64 bit (AMD64)]`; PyTorch `2.14.0+cpu`; torchvision `0.29.0+cpu`; NumPy `2.5.3`; scikit-learn `1.8.0`.
- DINOv2 `dinov2_vitb14` revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, global feature `x_norm_clstoken`, input 256×256 RGB.
- Router confidence threshold: `0.5` from candidate calibration/config. Global-distance remains a non-rejecting flag.
- Exact-content SHA-256 test/train-validation overlap: `0` matching unique hashes across `1725` test files and `3629` train/validation paths.

## B. Dataset and completion

- Discovered/attempted/successful/failed: **1725 / 1725 / 1725 / 0**; completion `100.00%`.
| Category | Normal | Defective | Total |
|---|---:|---:|---:|
| bottle | 20 | 63 | 83 |
| cable | 58 | 92 | 150 |
| capsule | 23 | 109 | 132 |
| carpet | 28 | 89 | 117 |
| grid | 21 | 57 | 78 |
| hazelnut | 40 | 70 | 110 |
| leather | 32 | 92 | 124 |
| metal_nut | 22 | 93 | 115 |
| pill | 26 | 141 | 167 |
| screw | 41 | 119 | 160 |
| tile | 33 | 84 | 117 |
| toothbrush | 12 | 30 | 42 |
| transistor | 60 | 40 | 100 |
| wood | 19 | 60 | 79 |
| zipper | 32 | 119 | 151 |

## C. Overall closed-set classification

- Accuracy: **1.0000**; 95% Wilson CI `[0.9978, 1.0000]`.
- Macro precision/recall/F1: `1.0000` / `1.0000` / **`1.0000`**.
- Weighted precision/recall/F1: `1.0000` / `1.0000` / `1.0000`.
- Micro F1: `1.0000`; balanced accuracy: `1.0000`.

## D. Per-category metrics

| Category | Precision | Recall | F1 | Support | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | 1.0000 | 1.0000 | 1.0000 | 83 | 83 | 0 | 1.0000 |
| cable | 1.0000 | 1.0000 | 1.0000 | 150 | 150 | 0 | 1.0000 |
| capsule | 1.0000 | 1.0000 | 1.0000 | 132 | 132 | 0 | 1.0000 |
| carpet | 1.0000 | 1.0000 | 1.0000 | 117 | 117 | 0 | 1.0000 |
| grid | 1.0000 | 1.0000 | 1.0000 | 78 | 78 | 0 | 1.0000 |
| hazelnut | 1.0000 | 1.0000 | 1.0000 | 110 | 110 | 0 | 1.0000 |
| leather | 1.0000 | 1.0000 | 1.0000 | 124 | 124 | 0 | 1.0000 |
| metal_nut | 1.0000 | 1.0000 | 1.0000 | 115 | 115 | 0 | 1.0000 |
| pill | 1.0000 | 1.0000 | 1.0000 | 167 | 167 | 0 | 1.0000 |
| screw | 1.0000 | 1.0000 | 1.0000 | 160 | 160 | 0 | 1.0000 |
| tile | 1.0000 | 1.0000 | 1.0000 | 117 | 117 | 0 | 1.0000 |
| toothbrush | 1.0000 | 1.0000 | 1.0000 | 42 | 42 | 0 | 1.0000 |
| transistor | 1.0000 | 1.0000 | 1.0000 | 100 | 100 | 0 | 1.0000 |
| wood | 1.0000 | 1.0000 | 1.0000 | 79 | 79 | 0 | 1.0000 |
| zipper | 1.0000 | 1.0000 | 1.0000 | 151 | 151 | 0 | 1.0000 |

## E. Confusion matrix

- Strongest non-diagonal category confusions: none.

## F. Router

- Accepted/rejected: 1725 / 0.
- Coverage: `1.0000` (95% CI `[0.9978, 1.0000]`); rejection rate `0.0000`.
- Accepted accuracy: `1.0000`; correct routing rate: `1.0000` (95% CI `[0.9978, 1.0000]`).
- Incorrectly accepted category routes: 0; known-category images rejected UNKNOWN: 0.
- Known-category benchmark results do not establish real-world OOD rejection.

## G. Normal vs. defective

| Group | N | Raw accuracy | Macro F1 | Coverage | Rejection | Accepted accuracy | Correct route | Mean confidence | Median confidence | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 467 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.9998 | 0.9998 | 316.7300 |
| defective | 1258 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.9968 | 0.9997 | 308.4695 |

Defect subtype and category breakdowns are in `defect_subtype_metrics.csv` and `per_category_metrics.csv`.

## H. Confidence

- All confidence: mean `0.9976`, median `0.9998`, range `0.6059–1.0000`, SD `0.0160`, P5/P25/P75/P95 `0.9931/0.9994/0.9998/1.0000`.
- Correct-prediction mean confidence `0.9976`; incorrect `undefined`; rejected `undefined`.
- Fixed-bin top-label ECE (15 equal-width bins): `0.0024`; no recalibration was performed.

## I. Performance

- Model/artifact initialization: `1.360s`; synthetic warm-up `0.473s` excluded.
- Total scoring loop: `537.023s`; throughput `3.212` successful images/s.
- End-to-end image timing (ms): mean `310.706`, median `301.308`, min/max `231.325/528.484`, P90/P95/P99 `350.189/379.350/445.964`.
- Stage-specific timing distributions are in `runtime_metrics.json`; memory snapshots are point-in-time, not continuous peak measurements.

## J. Failures and limitations

- Raw misclassifications: `0`; rejected images: `0`; inference failures: `0`.
- Per-image results and failure messages are in `predictions.csv`; rejected and misclassified subsets are separate CSV files.
- Test results were not used to alter classifier, mapping, calibration, thresholds, or dataset. No anomaly detection quality was evaluated.
- Exact-byte hashes do not detect semantically duplicated/re-encoded images. Historical test use and the frozen candidate's split provenance are distinct facts.

## K. Files

- `evaluation_protocol.json`, `test_inventory.csv`, `split_overlap_report.json`
- `predictions.csv`, `evaluation_summary.json`, `classification_report.csv`, `per_category_metrics.csv`, `per_category_normal_vs_defective_metrics.csv`, `normal_vs_defective_metrics.csv`, `defect_subtype_metrics.csv`
- `misclassified_samples.csv`, `rejected_samples.csv`, `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `router_confusion_matrix.csv`, `confidence_reliability_bins.csv`
- `runtime_metrics.json`, `memory_snapshots.json`, `validation_checks.json`, `integrity_audit.json`, `evaluation_status.json`
- `confusion_matrix.png`, `confusion_matrix_normalized.png`, `router_confusion_matrix.png`, `per_category_precision_recall_f1.png`, `per_category_accuracy.png`, `confidence_distribution.png`, `normal_vs_defective_accuracy.png`, `inference_time_distribution.png`, `reliability_diagram.png`
- `run_evaluation.py`, `evaluation_report.md`

## L. Integrity and verification

- Candidate: 43 files checked before and after; manifest SHA-256 `3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d`.
- Test image SHA-256 file-content check after run: `1725` images; dataset inventory unchanged.
- No masks read, no banks/anomaly detector used, no model fit/calibration, no API/MongoDB, and no code outside this report directory modified by the evaluation runner.
- Git/diff/test results are recorded in the final session report; working tree had pre-existing changes before the phase.

## M. Conclusion

- Formal closed-set top-1 accuracy: **1.0000**; macro F1: **1.0000**.
- All 15 categories are tied at 1.0000 accuracy and macro F1; there is no unique best or lowest category.
- Router accepted wrong category: 0; known image rejected UNKNOWN: 0.
- This report establishes classification/router behavior on this known-category MVTec test split only. It does not establish OOD, anomaly detection, or end-to-end backend integration readiness.
- Backend integration testing is a separate phase; classification results alone do not verify API behavior.

### Per-category confusion matrix

```text
true\pred | bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper
bottle | 83 0 0 0 0 0 0 0 0 0 0 0 0 0 0
cable | 0 150 0 0 0 0 0 0 0 0 0 0 0 0 0
capsule | 0 0 132 0 0 0 0 0 0 0 0 0 0 0 0
carpet | 0 0 0 117 0 0 0 0 0 0 0 0 0 0 0
grid | 0 0 0 0 78 0 0 0 0 0 0 0 0 0 0
hazelnut | 0 0 0 0 0 110 0 0 0 0 0 0 0 0 0
leather | 0 0 0 0 0 0 124 0 0 0 0 0 0 0 0
metal_nut | 0 0 0 0 0 0 0 115 0 0 0 0 0 0 0
pill | 0 0 0 0 0 0 0 0 167 0 0 0 0 0 0
screw | 0 0 0 0 0 0 0 0 0 160 0 0 0 0 0
tile | 0 0 0 0 0 0 0 0 0 0 117 0 0 0 0
toothbrush | 0 0 0 0 0 0 0 0 0 0 0 42 0 0 0
transistor | 0 0 0 0 0 0 0 0 0 0 0 0 100 0 0
wood | 0 0 0 0 0 0 0 0 0 0 0 0 0 79 0
zipper | 0 0 0 0 0 0 0 0 0 0 0 0 0 0 151
```
