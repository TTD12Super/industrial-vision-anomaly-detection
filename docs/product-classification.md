# Product Classification Methodology

This page documents the frozen production candidate and its Phase 5 closed-set
evaluation. It describes the current implementation; it does not prescribe a
new training run.

## Scope and categories

The product classifier recognizes these 15 MVTec AD categories: bottle, cable,
capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile,
toothbrush, transistor, wood, and zipper. The label order is alphabetical and
maps to class indices 0–14 in `classifier/class_mapping.json`.

This describes the published frozen candidate, not a general category-count
limit in the production runner. The runner validates a non-empty, safe category
mapping with unique contiguous indexes and derives per-category requirements
from that mapping. The frozen default production profile remains the published
15-category candidate, and its existing classifier policy requires at least
three categories. The separate managed-training path supports binary Logistic
Regression for two categories and can build and verify Exact-kNN/Raw PatchCore
candidate pairs. That path does not make a candidate deployable: registration
does not authorize activation, and activation still requires verified paired
artifacts, required evaluation evidence, and an exact model/version/hash
allowlist. Dataset profile discovery and the distinction between classifier
capability and deployment eligibility are described in
[`dataset-validation.md`](dataset-validation.md).

## Dataset and split

The local dataset layout is:

```text
datasets/mvtec_ad/<category>/train/good/       # raw normal training images
datasets/mvtec_ad/<category>/test/<defect>/    # raw test images
datasets/mvtec_ad/<category>/ground_truth/<defect>/  # raw masks where supplied
datasets/mvtec_ad_processed/<category>/...     # processed PNG images/masks
```

The Phase 9.1 inventory recorded 3,629 raw training-good images, 1,725 test
images, and 1,258 ground-truth masks across 15 categories. Processed images
were validated as 256×256 RGB PNGs. These are inventory counts, not a new
dataset scan in this documentation phase.

The frozen candidate's `classification_split.csv` contains all 3,629 train/good
image paths: 2,540 classifier training references and 1,089 validation images.
The split is deterministic with a 30% validation fraction and seed 42; the
implementation adds the sum of the category-name character code points to the
seed for each category before shuffling. The exact category counts are:

| Category | Train | Validation | Test normal | Test defective | Test total |
|---|---:|---:|---:|---:|---:|
| bottle | 146 | 63 | 20 | 63 | 83 |
| cable | 157 | 67 | 58 | 92 | 150 |
| capsule | 153 | 66 | 23 | 109 | 132 |
| carpet | 196 | 84 | 28 | 89 | 117 |
| grid | 185 | 79 | 21 | 57 | 78 |
| hazelnut | 274 | 117 | 40 | 70 | 110 |
| leather | 171 | 74 | 32 | 92 | 124 |
| metal_nut | 154 | 66 | 22 | 93 | 115 |
| pill | 187 | 80 | 26 | 141 | 167 |
| screw | 224 | 96 | 41 | 119 | 160 |
| tile | 161 | 69 | 33 | 84 | 117 |
| toothbrush | 42 | 18 | 12 | 30 | 42 |
| transistor | 149 | 64 | 60 | 40 | 100 |
| wood | 173 | 74 | 19 | 60 | 79 |
| zipper | 168 | 72 | 32 | 119 | 151 |
| **Total** | **2,540** | **1,089** | **467** | **1,258** | **1,725** |

All classifier training and validation paths come from `train/good`. Validation
is used for calibration and held-out checks. The frozen candidate manifest
records that the classifier candidate did not use test data for fitting or
calibration. The Phase 5 protocol separately checked 1,725 test files against
the 3,629 candidate split paths by exact-byte SHA-256 and found zero identical
file hashes. Exact-byte checks do not detect resized, re-encoded, cropped, or
semantic duplicates.

The MVTec test split had previously been used in separate anomaly-score
experiments. Therefore the classifier's test result is not described as a
historically untouched test set, even though this candidate's classifier fit
and calibration used train/validation data only.

## Preprocessing and DINOv2 features

Raw color images are converted to RGB, resized to 256×256 with PIL Lanczos, and
saved as PNG. Masks use nearest-neighbor resizing. Inference expects a 256×256
RGB image; it converts uint8 pixels to float32 CHW in `[0,1]` and normalizes
with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation
`[0.229, 0.224, 0.225]`.

The shared frozen encoder is `dinov2_vitb14`, repository revision
`7764ea0f912e53c92e82eb78a2a1631e92725fc8`, with a ViT-B/14 backbone. One
forward pass yields:

| Representation | Source key | Use | Shape/dimension |
|---|---|---|---|
| Global class-token embedding | `x_norm_clstoken` | Product classifier and nearest-global reference distance | 768 values per image; stored global embeddings are not L2-normalized |
| Patch-token embeddings | `x_norm_patchtokens` | Category anomaly feature bank and exact kNN | 361 vectors on a 19×19 grid, 768 values each; each patch vector is L2-normalized |

Because 256 is not divisible by the 14-pixel patch size, the encoder replicate-
pads the bottom and right by 10 pixels (to 266×266) before the forward pass.
The shared encoder is frozen; classifier training does not fine-tune DINOv2.

## Linear classifier

`src/mvtec_system/classification/classifier.py` fits scikit-learn multinomial
logistic regression on the frozen global embeddings. The artifact stores
coefficients, intercept, class indices, feature dimension, and class count as
tensors/metadata; prediction computes linear logits and a softmax. The frozen
training record specifies `C=1.0`, `solver=lbfgs`, `max_iter=2000`, and
`random_state=42`. The stored fit completed in 9 iterations.

The class mapping is stored alongside the classifier and is also checked
against training labels, calibration, and runtime artifacts. Category
selection is the index with the highest softmax probability. Confidence is the
maximum softmax probability.

## Calibration and product router

The router's active classification rejection threshold is **0.50**. It returns
`unknown_product_category` if `max_softmax_confidence < 0.50`; equality is
accepted. A rejected result does not resolve or load a category feature bank.

`calibration.json` contains additional validation-derived values. The stored
`confidence_threshold` (`0.9996544`) is calibration metadata and is **not** the
active production rejection threshold. The router reads
`classification_confidence_threshold` (`0.50`). It also computes a nearest
global-reference distance and a `global_distance_ood` flag. That distance flag
does not reject the category in the current router. The stored distance
thresholds are not interchangeable with the active 0.50 confidence gate.

This is confidence-based UNKNOWN handling for a closed set. The Phase 5 test
contained known MVTec categories only, accepted all 1,725 examples, and did not
include unsupported real-world products. Do not interpret the 100% known-class
acceptance as evidence that every unknown product will be rejected.

## Separate nested cross-validation research

A later exploratory study evaluated the frozen DINOv2 global embeddings from
2,540 MVTec `train/good` images using five outer stratified group folds and four
inner model-selection folds. The fixed logistic-regression baseline (`C=0.1`)
and nested model selection both reported 100% out-of-fold top-1 accuracy,
macro accuracy, and macro F1; nested selection chose logistic regression with
`C=0.01` in each outer fold. This was a training-partition, GOOD-only study;
it does not assess defective-image recognition, UNKNOWN rejection, or camera
shift, and it did not change production classifier weights. The dataset has no
physical-object or acquisition-session IDs, so decoded-pixel grouping cannot
rule out those dependencies. See
[`reports/experiments/goal_15_category_classification_nested_cv/README.md`](../reports/experiments/goal_15_category_classification_nested_cv/README.md)
and its `summary.json` for the protocol and per-image evidence. Keep this result
separate from the frozen Phase 5 test result above.

## Anomaly detection after routing

Classification and anomaly detection use different representations and
metrics. Once a category is accepted, the router selects that category's
compatible patch feature bank. The pipeline computes exact Euclidean kNN
distance for each query patch (default `k=1`), converts patch distances to an
image score using the maximum patch distance, and produces an anomaly map.
The category-specific image threshold applies `score >= threshold → DEFECT`,
otherwise `GOOD`. Thresholds were calibrated from known-normal validation
images at the configured 99th percentile. They were not fitted from the
classifier test predictions.

The API's classification score describes category recognition; the anomaly
score and decision describe similarity to the selected category's normal patch
bank. Classification accuracy is not anomaly-detection accuracy. The Phase 5
formal classifier/router evaluation did not load feature banks, calculate
anomaly scores, or evaluate anomaly maps.

## Reproduction references

- Candidate mapping and fit parameters:
  `artifacts/production/mvtec_ad_candidate_20261126T153603Z/classifier/`
- Split and feature metadata:
  `artifacts/production/mvtec_ad_candidate_20261126T153603Z/classification_split.csv`
  and `.../embeddings/embedding_metadata.json`
- Frozen evaluation: `reports/production/phase5_product_classification_evaluation_20261126T174500Z/evaluation_protocol.json`, `evaluation_summary.json`, `evaluation_report.md`, and `predictions.csv`
- DINOv2/preprocessing source: `src/mvtec_system/core/dinov2.py` and `src/mvtec_system/data/preprocessing.py`
- [Evaluation results and limitations](evaluation-results.md)

## Generalized training modes

`mvtec_system.training` consumes a validated `DatasetSpec` and derives the classifier mode from its validated mapping: one category uses selected-category inspection metadata, two use binary Logistic Regression, and three or more use the existing multiclass Logistic Regression. New binary classifier payloads use one sklearn log-odds row and explicitly record the two class indexes; inference converts that logit to the corresponding two class probabilities. Legacy frozen multiclass weights continue to use the existing matrix logits and softmax calculation.

Single-category preparation does not fit a classifier and does not report a classifier confidence. The category can be assigned only when trusted station context explicitly names that intended category. The mode does not reject arbitrary out-of-distribution products and is not automatically routable. Generic candidate construction remains separate from activation and deployment authorization.

Training preparation uses only `train/good` images for deterministic training and validation. It rechecks source hashes and decodes those images before preprocessing. Labeled test images and masks are retained as inventory metadata only and are not used for fitting or calibration. Exact duplicates crossing the generated train/validation split are rejected. The synchronous managed orchestrator can build and independently verify generic Exact-kNN and Raw PatchCore candidate bundles; generic candidates remain unauthorized for deployment. See [managed training orchestration](training-orchestration.md) for its receipt gate, resource checks, output contract, and limitations.
