# Inspectra Upgrade 1 benchmark summary

Compact, sanitized handover evidence derived from the frozen Task 1.5 evaluation and exact pooled Task 1.5.1 post-processing. Full original reports, maps, masks, and prediction records remain external and were not copied into this repository. Machine-readable results are in `benchmark_summary.json` and `per_category_localization.csv`.

## Scope and results

The historically exposed MVTec AD test split contains 1,725 images (15 categories; 467 GOOD, 1,258 DEFECT) and 1,258 masks. Product top-1 classification was 1,725/1,725; router accepted 1,725, UNKNOWN 0; ECE 0.0023605484. This is closed-set product classification, not defect-detection accuracy.

| Localization method | Macro Pixel AP | Micro Pixel AP | Macro Pixel AUROC | Micro Pixel AUROC | Coverage |
|---|---:|---:|---:|---:|---:|
| Exact-kNN | 0.5132286668 | 0.3997490868 | 0.9604352788 | 0.9411644926 | 1725/1725 |
| Standalone Raw PatchCore | 0.6127922674 | 0.5537590152 | 0.9758541193 | 0.9626459763 | 1725/1725 |
| Production Exact-first Raw PatchCore | 0.5682556443 | 0.5175336012 | 0.9002815791 | 0.8914538050 | 1047/1725 |

Each micro metric pools 176,640,000 pixels: 5,652,702 positive and 170,987,298 negative. Production includes 678 no-map images with metric-only sentinel -1.0, never represented as generated maps. Exact-kNN defect confusion counts: TN 453, FP 14, FN 225, TP 1,033. Enabled/disabled decision comparison: 1,725/1,725 matching, zero route/decision differences, zero Exact-kNN score difference.

Per-category classification and full-inventory localization metrics are retained in the JSON and CSV. Screw is weak: Exact-kNN defect recall 0.2773 (86 FN of 119 defects), pixel AP/AUROC 0.3029/0.9157; standalone PatchCore pixel AP/AUROC 0.1023/0.9213; production coverage 33/160 and pixel AP/AUROC 0.0395/0.5840. These test results must not be used for category-specific method selection.

## Provenance and limitations

Source report inventories: Task 1.5 `251ce9e0567ca6299c6c58023041b4e377d63d33d38041fb86c99e9f03fe0b6d`; Task 1.5.1 `85b91f154030c8a8366b61095cbb18fb6b5bc63f14ebac05490a8669cc8b43bf`. Authoritative manifest identities are recorded in the JSON. Original metric artifacts and detailed provenance stay in the team's approved local evidence store.

The official test split was historically exposed and is not an untouched production holdout. Historical full-raw/mask byte identity remains unverified under the owner's scoped exception; perceptual/session duplicates are not ruled out. Exact-kNN uses 256px maps and PatchCore uses 320px, so this is not a causal comparison of localization algorithms alone. Standalone and production protocols differ; conditional-success metrics do not replace full-inventory production metrics. Exact-kNN missed 225 true defects, pixel precision remains low, heatmap colors are not calibrated probabilities, and the 256 MiB workspace limit is not total process RSS. No model, threshold, or inference result was changed in this summary task.

## Reproduction

Use the approved local Task 1.5 evidence and Task 1.5.1 completed pooled-metric outputs. The full pixel ranking computation is deliberately not rerun from this compact summary. To reproduce source verification after authorized artifacts are available, run the repository's candidate and PatchCore manifest verifiers, then the versioned Task 1.5.1 metric tool against preserved source evidence with its recorded inventory/provenance fingerprints.
