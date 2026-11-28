# Phase 5 interpretation addendum

This addendum records post-run interpretation checks. It does not change the frozen protocol, predictions, labels, model, threshold, or calculated metrics.

## Tied per-category results

All 15 categories have identical closed-set accuracy, precision, recall, and F1 of `1.0000`. Therefore there is **no unique best-performing or worst-performing category**, and no category pair is confused. The report generator initially used a deterministic alphabetical tie-break to populate its “best” and “lowest” fields. After verifying the full tie, I corrected that sentence in `evaluation_report.md`; the prediction data and calculated metrics are unchanged.

All 30 category-by-normal/defective rows also have raw accuracy `1.0000`. Test support by category/status is at least 12. All 48 defective subtypes are included; support ranges from 9 to 93.

## Runtime warning interpretation

During subtype summaries, scikit-learn emitted warnings that balanced accuracy was being computed on a single-label group. The generic helper calculates that field internally, but per-subtype output does not include balanced accuracy. Reported subtype precision/recall/F1 and raw accuracy use the fixed 15-class label set and are unaffected by that warning. The focused test suite passes.

DINOv2 also emitted the expected xFormers-unavailable warnings and used the local CPU/PyTorch path. No package was installed, no remote model load was attempted, and the frozen model revision and input contract were unchanged.

## Scope and provenance

The candidate artifact manifest records `test_data_used: false`, train/good classifier references, and validation calibration. Exact-byte SHA-256 comparison found no shared image content between the candidate train/validation split and the 1,725 test images. Earlier project documentation records MVTec test-split use for anomaly-score reproduction, so this evaluation must not be described as a historically untouched test set. Exact hashes do not rule out re-encoded or semantic duplicates.

The confidence floor was `0.6059`, above the unchanged router threshold `0.50`; all 1,725 known-category samples were accepted. The results do not establish real-world unknown-product rejection or anomaly detection quality.

## Preflight interruption

One initial `--run` invocation halted at an internal candidate-integrity guard before model initialization, test-image decoding, or scoring. The manifest and all 43 candidate file hashes were independently confirmed unchanged. Protocol Amendment 02 records the guard-key correction; scoring began only after that amendment and a fresh pre-inference hash verification of all test images.
