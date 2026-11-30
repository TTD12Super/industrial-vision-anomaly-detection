# Evaluation Results and Evidence Status

This page summarizes existing reports. It does not rerun inference or
evaluation and does not upgrade any evidence status. Classification,
anomaly-detection quality, backend integration, and browser E2E are separate
claims.

## Upgrade 1 frozen-artifact evaluation (Task 1.5 / 1.5.1)

The authoritative consolidated results are included in the compact
[`Upgrade 1 benchmark summary`](../reports/production/upgrade1_benchmark_summary/README.md).
The original machine-readable evidence remains in the team's local Task 1.5
and Task 1.5.1 report directories and is not copied into this repository.
Task 1.5's historical report status remains PARTIAL; its exit gate was later
accepted after Task 1.5.1 completed the exact pooled metrics. Historical
reports were not rewritten.

The frozen evaluation scored 1,725 images from 15 MVTec AD categories: 467
GOOD, 1,258 DEFECT, and 1,258 masks. Product classification was 1,725/1,725
correct (top-1 accuracy, macro precision/recall/F1, and weighted F1 all
1.000; ECE 0.0023605484); routing accepted 1,725 and returned UNKNOWN for
zero. This is closed-set product classification, not defect-detection
accuracy.

| Localization method (full inventory) | Macro Pixel AP | Micro Pixel AP | Macro Pixel AUROC | Micro Pixel AUROC | Map coverage |
|---|---:|---:|---:|---:|---:|
| Exact-kNN baseline | 0.5132286668 | 0.3997490868 | 0.9604352788 | 0.9411644926 | 1725/1725 |
| Standalone Raw PatchCore | 0.6127922674 | 0.5537590152 | 0.9758541193 | 0.9626459763 | 1725/1725 |
| Production Exact-first Raw PatchCore | 0.5682556443 | 0.5175336012 | 0.9002815791 | 0.8914538050 | 1047/1725 |

Each pooled micro result contains 176,640,000 pixels (5,652,702 positive;
170,987,298 negative). Production Exact-first retains all 678 images without
a localization map in the denominator using a metric-only score sentinel of
-1.0; these comprise 453 GOOD and 225 missed DEFECT images. The sentinel is
not a generated map. Exact-kNN's image decision confusion matrix was TN 453,
FP 14, FN 225, TP 1,033 (accuracy 0.8614492754, balanced accuracy
0.8955830437, precision 0.9866284623, recall 0.8211446741, F1 0.8963123644;
specificity 0.9700214133). Pooled image AUROC/AP were 0.9567564163 /
0.9848928943; macro image AUROC/AP were 0.9792859270 / 0.9864855839.
The disabled and enabled paths matched category, routing, and decisions for
all 1,725 images; maximum observed Exact-kNN score difference was zero.

| Pixel operating metric | Exact-kNN | Standalone Raw PatchCore | Production Exact-first |
|---|---:|---:|---:|
| Precision | 0.1896 | 0.2011 | 0.1981 |
| Recall | 0.8979 | 0.9533 | 0.8672 |
| Dice | 0.3130 | 0.3321 | 0.3225 |
| IoU | 0.1856 | 0.1991 | 0.1922 |

The per-category appendix in the compact summary includes the weak Screw
results; do not select a method by category using this exposed test set.

### Mandatory interpretation limits

- The official MVTec test split was historically exposed during earlier
  research and is not a fresh independent production holdout.
- Historical full-raw and mask byte identity remains unverified under the
  owner-approved, specifically scoped preservation exception. No incompatible
  current dataset difference was established.
- Perceptual and acquisition-session duplicates have not been ruled out.
- Exact-kNN uses 256px maps and Raw PatchCore uses 320px maps; this comparison
  does not isolate only the localization algorithm's causal effect.
- Standalone and production protocols differ. Conditional-success metrics do
  not replace full-inventory production metrics.
- Exact-kNN missed 225 true DEFECT images. Pixel precision is low, and Screw is
  weak for both detection and localization.
- Raw PatchCore heatmap colors are display-scaled scores, not calibrated defect
  probabilities. Direct AI-service latency is not HTTP application latency.
- The 256 MiB metric workspace limit describes the algorithm's workspace, not
  total process RSS.
- No claim of 100% defect-detection accuracy follows from perfect product
  classification. PatchCore does not improve every reported metric.

## Phase 5 — Product classification and routing

Primary evidence:
`reports/production/phase5_product_classification_evaluation_20261126T174500Z/`
(`evaluation_protocol.json`, `evaluation_summary.json`,
`evaluation_report.md`, `predictions.csv`, `runtime_metrics.json`, and
`integrity_audit.json`).

The protocol was frozen before test scoring. It evaluated all supported image
files in the 15 processed MVTec category test folders, batch size 1, on CPU.
The classifier evaluation did not read masks, use feature banks, calculate
anomaly scores, or call the API/MongoDB. It attempted and successfully scored
all 1,725 images with no failures.

| Metric | Result |
|---|---:|
| Test images / successful predictions | 1,725 / 1,725 |
| Correct category predictions | 1,725 |
| Accuracy | 100.00% |
| 95% Wilson interval for accuracy | 99.7778%–100.00% |
| Macro precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |
| Weighted precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |
| Micro F1 / balanced accuracy | 1.0000 / 1.0000 |
| Router accepted / rejected | 1,725 / 0 |
| Known-category coverage / correct routing | 100.00% / 100.00% |
| Mean / median top-label confidence | 0.997639 / 0.999764 |
| Confidence standard deviation; min–max | 0.0160; 0.6059–1.0000 |
| 15-bin expected calibration error (no recalibration) | 0.0024 |

Every category had precision, recall, F1, and accuracy 1.0000; the confusion
matrix is diagonal. Per-category test support was:

| Category | Normal | Defective | Total | Correct | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | 20 | 63 | 83 | 83 | 1.0000 | 1.0000 | 1.0000 |
| cable | 58 | 92 | 150 | 150 | 1.0000 | 1.0000 | 1.0000 |
| capsule | 23 | 109 | 132 | 132 | 1.0000 | 1.0000 | 1.0000 |
| carpet | 28 | 89 | 117 | 117 | 1.0000 | 1.0000 | 1.0000 |
| grid | 21 | 57 | 78 | 78 | 1.0000 | 1.0000 | 1.0000 |
| hazelnut | 40 | 70 | 110 | 110 | 1.0000 | 1.0000 | 1.0000 |
| leather | 32 | 92 | 124 | 124 | 1.0000 | 1.0000 | 1.0000 |
| metal_nut | 22 | 93 | 115 | 115 | 1.0000 | 1.0000 | 1.0000 |
| pill | 26 | 141 | 167 | 167 | 1.0000 | 1.0000 | 1.0000 |
| screw | 41 | 119 | 160 | 160 | 1.0000 | 1.0000 | 1.0000 |
| tile | 33 | 84 | 117 | 117 | 1.0000 | 1.0000 | 1.0000 |
| toothbrush | 12 | 30 | 42 | 42 | 1.0000 | 1.0000 | 1.0000 |
| transistor | 60 | 40 | 100 | 100 | 1.0000 | 1.0000 | 1.0000 |
| wood | 19 | 60 | 79 | 79 | 1.0000 | 1.0000 | 1.0000 |
| zipper | 32 | 119 | 151 | 151 | 1.0000 | 1.0000 | 1.0000 |
| **Total** | **467** | **1,258** | **1,725** | **1,725** |  |  |  |

### Normal and defective category recognition

These rows measure whether category recognition/routing was correct within
each test subset. They are not normal/defect classification or anomaly
detection metrics.

| Group | N | Category accuracy / macro F1 | Coverage | Mean confidence | Median confidence | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 467 | 1.0000 / 1.0000 | 100% | 0.999807 | 0.999818 | 316.730 ms |
| Defective | 1,258 | 1.0000 / 1.0000 | 100% | 0.996835 | 0.999693 | 308.470 ms |

### Runtime and evaluation environment

The recorded environment was Windows 11, Python 3.13.15, PyTorch 2.14.0+cpu,
torchvision 0.29.0+cpu, NumPy 2.5.3, scikit-learn 1.8.0, CPU device, and batch
size 1. Model/artifact initialization was 1.360 seconds; one synthetic warm-up
was excluded. Total evaluation runtime was 537.84 seconds for 1,725 images.

| Stage / measure | Mean | Median | P95 | P99 |
|---|---:|---:|---:|---:|
| Decode and preprocessing | 4.075 ms | 3.918 ms | 5.341 ms | 6.674 ms |
| DINOv2 feature extraction | 304.427 ms | 295.513 ms | 371.636 ms | 438.585 ms |
| Classifier prediction | 0.124 ms | 0.101 ms | 0.164 ms | 0.228 ms |
| Router | 2.079 ms | 1.825 ms | 3.353 ms | 5.284 ms |
| Combined classification and routing | 310.706 ms | 301.308 ms | 379.350 ms | 445.964 ms |

Combined timing includes image decoding/preprocessing, feature extraction,
classification, and routing. It excludes anomaly kNN, artifact generation,
MongoDB, HTTP, and browser time. It is not a full inspection request
benchmark. Memory snapshots are point-in-time samples, not continuous peak
measurements.

### Interpretation boundaries

- The result applies to known-category images in this MVTec test split. It
  does not measure anomaly detection or localization quality.
- The active router confidence threshold is 0.50. All known test examples
  were accepted; this does not validate rejection of real-world unsupported
  products.
- The frozen classifier fit and calibration use train/validation split data,
  not test labels. However, MVTec test data had historical use in separate
  anomaly experiments, so the test corpus is not claimed historically
  untouched.
- Exact-byte hash separation does not prove absence of re-encoded, resized,
  cropped, or semantic duplicates.
- No threshold was selected or tuned from these classification test results.

## Phase 6 and Phase 6.1 — Backend integration evidence

The original Phase 6 report records six live HTTP detections across bottle,
carpet, and hazelnut, all HTTP 200 in its isolated local MongoDB and prediction
storage. It also records 18 successful image-artifact requests, history/detail
reads, and controlled error cases. Its initial bank-cache category reporting
had a known instrumentation defect and its TestClient subset stalled; the
report remains as written and is not relabeled as a full regression pass.

Phase 6.1 directly instrumented the real category-bank loader and verified
the resolved category path, metadata, tensor, and one-entry cache behavior. It
reported five live requests, five records in a separate isolated database,
health/history checks, and a full backend regression run of 41 passed, 0
failed, 0 skipped. Candidate integrity was 43/43. These are historical
integration runs in named isolated environments, not current live-service
verification. No conclusion about production database state follows.

These paragraphs are self-contained summaries of the historical Phase 6 and Phase 6.1 reports. Those source reports are local-only and are not included in this repository snapshot; this summary does not establish current live-service status.

## Phase 7 and Phase 7.1 — Frontend E2E evidence

Keep the separate evidence statuses distinct:

- The browser-automation Phase 7 report is **BLOCKED**: automation did not
  reach the UI and did not submit a detection.
- The later manual Phase 7 report is **PARTIAL**. The user reports all 25/25
  checklist items passed. Four prediction metadata files and twelve readable
  prediction images were independently verified in a later reconciliation.
- Phase 7.1 is **PARTIAL**: the manual-session database records, browser
  screenshots, and live API/browser correlation could not be independently
  verified. User-reported results remain user-reported, not independent
  passes.

Do not describe the full browser E2E or manual-session database verification
as independently passed. The Phase 7 manual report and blocked browser-automation
report are local-only and are not included in this repository snapshot. The
tracked Phase 7.1 reconciliation report is
`reports/production/phase7_1_evidence_reconciliation_20261127T074017Z_a0943d72/phase7_1_evidence_reconciliation_report.md`.

## Phase 9.2 — Startup/configuration verification

The Phase 9.2 report records 8/8 runtime safety tests and 18/18 frontend tests
passing, successful Windows PowerShell preflight for both startup wrappers,
and candidate integrity 43/43. POSIX execution was blocked by the sandbox;
live backend, MongoDB, and inference were not run. The full test suite results
were generated before this documentation phase and are not rerun here.

This paragraph is a self-contained summary of the local-only Phase 9.2 report,
which is not included in this repository snapshot. It records historical checks,
not a current live regression status.

## Separate offline research results added on `develop`

These reports describe experimental workflows and must not be read as changes
to the current FastAPI decision path. In the offline `exact_first` workflow,
exact kNN remains the decision authority; separate PatchCore and PaDiM
localization branches run only after an exact-first DEFECT result. Optional
refiners have configuration-specific threshold directories. The backend
serving adapter continues to call the exact-kNN `infer_image` path and does
not require PatchCore, PaDiM, or refiner artifacts.

| Evidence | Scope and reported result | Interpretation limit |
|---|---|---|
| [Nested GOOD-only classification CV](../reports/experiments/goal_15_category_classification_nested_cv/README.md) | 2,540 MVTec train/good embeddings; five outer folds; fixed classifier and nested model selection both reported 100% out-of-fold accuracy/macro F1. | No defective images, unknown products, camera shift, or physical/session grouping; exploratory in-domain evidence. Production weights were not changed. |
| [MVTec heatmap comparison](../reports/experiments/goal_15_category_heatmap_methods_320/README.md) | Raw PatchCore, DINO affinity, open5, and exact-kNN localization compared on 1,725 MVTec test images; raw PatchCore retained as the comparison baseline. Exact kNN reported lower pixel AP and only 1,722/1,725 maps. | The official test had informed earlier method/resolution choices; comparison is exploratory, not an untouched final estimate. Exact decoded-pixel audit found no cross-split exact matches but does not exclude perceptual/session leakage. |
| [AnomalyCLIP relation-map benchmark](../reports/experiments/goal_15_category_screw_heatmap_transfers_anomalyclip_336_mps_run2/REPORT.md) | MVTec 15-category exploratory maps; three variants reported macro Pixel AP 31.68% (raw), 21.65% (relation map), and 33.83% (fusion). | Thresholded precision/recall/F1 use category-specific thresholds. The official test split had previously been inspected; this is exploratory, not production evidence. Per-image score tensors were not retained for recalculating alternative metrics. |
| [VisA capsules benchmark](../reports/experiments/goal_heatmap_external_visa/README.md) | Separate capsules-only transfer benchmark; raw PatchCore reported Pixel AP 30.104% and AUROC 97.636% in its report. | A separate external-data experiment, not MVTec or Inspectra production validation; the benchmark used its public test set and is exploratory. No VisA data is included in the runtime candidate. |
| [Dinomaly feasibility pilot protocol](../reports/experiments/goal_15_category_dinomaly_pilot/README.md) | Documents a pinned original Dinomaly ViTill-Small feasibility-pilot protocol and its train/validation/test safeguards. | The repository path contains the protocol README, not completed pilot score outputs. Do not infer a completed or accepted production result; the README says a 5,000-step run would be a feasibility check, not convergence. |

The MVTec decoded-pixel audit found zero exact pixel-array duplicates across
its train, validation, and test partitions, but it cannot establish
independence by physical item or capture session and does not detect
perceptual near-duplicates. Earlier test-informed method selection remains a
limitation even with that audit. None of these studies replaces, recalibrates,
or updates the frozen Phase 5 classifier evaluation, production thresholds,
or candidate. The cancelled Phase 8 OOD evaluation remains out of scope; the
VisA research benchmark above is a distinct historical experiment and must not
be described as completion of that cancelled phase.
