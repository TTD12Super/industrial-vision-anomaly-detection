# Dataset discovery and validation

Inspectra's generic dataset inspection supports two explicit directory profiles. Validation is read-only and does not train a model or make an existing production builder accept every profile.

## Profiles

`train_only_anomaly` requires one or more category directories containing nonempty `train/good/` image inventories. Optional `test/` and `ground_truth/` entries are reported separately and never become training inputs. Incomplete optional evaluation structures are warnings; unsafe links still fail path validation.

`labeled_evaluation` additionally requires `test/` and `ground_truth/` directories. GOOD test images do not have masks. Each defect image must have exactly one same-subtype mask named `<image_stem>_mask.png`. Extra, missing, or ambiguous masks fail validation.

Categories are direct child directories, validated as portable path components, sorted alphabetically, and assigned contiguous indexes from zero for a new mapping. Existing persisted mappings are validated in their stored index order. Dataset roots do not need a particular name or category count.

## Validation levels and identity

`structural` inventories supported extensions, file sizes and SHA-256 hashes without decoding images. `full` additionally decodes one file at a time, checks extension/content compatibility, single-frame behavior, mask representation, binary mask values, and paired image/mask dimensions. A structural pass is not proof that every image can be decoded.

The content fingerprint is derived from deterministically sorted relative image/mask paths, byte sizes and file hashes. It excludes the absolute dataset location, display name, and ignored documentation files, so moving an unchanged dataset does not change its content fingerprint. Exact duplicate image content is reported: same-label/same-split duplicates remain in the inventory with a warning; cross-split or conflicting-label duplicates are errors. Perceptual and acquisition-session duplicates are not detected.

Input symlinks, junctions and reparse points are rejected rather than followed. Hidden/system directories are excluded with a warning. Recognized `README` and `LICENSE` files outside image-label folders are ignored and reported. Images and masks must be direct children of their label directory. Unsupported layouts, archives and nested category roots are not inferred.

## Eligibility boundaries

Structural validity, normal-sample split eligibility, evaluation eligibility, current frozen-production classifier policy, artifact readiness and application deployment readiness are separate outcomes. A category with one normal image is structurally valid but cannot produce both sides of Inspectra's existing deterministic train/validation split. One- and two-category mappings remain structurally valid. Training preparation supports binary Logistic Regression for two categories; DatasetSpec still reports the default frozen production policy as classifier-ineligible below three categories. This policy flag does not block training preparation, and passing validation does not authorize deployment. Candidate publication remains deployment-ineligible; later activation requires verified paired artifacts, required evaluation evidence, and exact-version authorization.

The existing frozen MVTec workflow and its split algorithm remain unchanged. Generic validation does not embed the frozen MVTec category count or sample counts.

## Managed imports and validation receipts

`mvtec_system.data.managed_validation.validate_managed_dataset` accepts a generated managed `import_id` and trusted managed-storage root. It independently parses the completed `inspectra-dataset-import-v1` manifest, rejects duplicate JSON keys and unsafe paths, rehashes every file in the import content directory using the importer's canonical inventory/fingerprint rules, and then calls this module's `validate_dataset(..., validation_level="full")` for the selected relative dataset root. Folder and ZIP imports use the same validation path. A selected root must be a contained relative directory; arbitrary absolute dataset paths are not accepted by the managed service.

The service writes unique portable receipts under `imports/<import_id>/validation_receipts/` and attempt-state records beside them, outside the imported `content/` tree. Receipts bind the import manifest hash, import-content fingerprint, DatasetSpec fingerprint, profile, validator/policy identity, resource limits, category mapping/counts, structured issues, eligibility outcomes, and duration. `verify_validation_current` rechecks the import receipt and all imported bytes, then verifies the current DatasetSpec fingerprint and policy. `require_current_training_dataset` returns a DatasetSpec only when the receipt is current and the existing split policy says training is eligible. A caller must pass the same policy configuration used for validation; changing limits or profile makes an older receipt stale.

Validation states are `VALIDATING` (attempt record only), `VALIDATED`, `INVALID`, `STALE`, and `FAILED`. Incomplete or interrupted attempts never produce a completed validation receipt. A later unsuccessful attempt prevents silently reusing an older successful receipt. Receipts are unique and are not overwritten. Windows same-volume rename and a per-import OS file lock are used for publication/concurrency control; POSIX validation publication/locking is fail-closed and has not been runtime verified. Atomic visibility does not establish power-loss durability.

Full decoding is sequential. Defaults bound inventory size to 80,000 supported files / 50 GiB / 8 GiB per file; the header limit is 40 million pixels, and the estimated 160 MB decode/conversion working-set limit is stricter for large images (the conservative estimate is 8 bytes per pixel). The total decoded-pixel work budget is 500 million. These are configurable validation limits, not an application-wide concurrent reservation. Pillow decompression-bomb protections remain enabled. Validation is read-only and never repairs or resizes source data.

Example local validation:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
python scripts/validate_managed_dataset.py `
  --managed-root <managed-storage-root> `
  --import-id <generated-import-id> `
  --profile train_only_anomaly `
  --output-json <new-report-path-outside-managed-storage>
```

Use `--profile labeled_evaluation` to request labeled checks. `--selected-relative-root` selects a contained path within imported content when the import did not establish a unique root. `--verify-current --validation-id <id>` checks a prior receipt without creating a new validation attempt. The CLI refuses an existing output path and returns distinct exit codes for invalid data, stale identity, and execution failure.

Dataset validation, training eligibility, evaluation eligibility, and deployment authorization are separate. The service consults the existing `TrainingSpec` contract to report classifier mode and split eligibility but does not call `prepare_training`, fit a classifier, extract features, or run inference. The local synchronous training orchestrator is documented in [managed training orchestration](training-orchestration.md) and requires a current eligible managed-validation receipt. Evaluation validation reports metric capabilities and missing class/mask conditions; it does not compute model metrics. Exact-content hashes detect byte-identical duplicates, not perceptual/acquisition-session duplicates or statistical dependence.

The managed importer and validator assume a trusted local operator and operating-system ACLs that protect managed storage. Per-import quotas and locks do not provide application-wide upload scheduling or aggregate reservations across imports. This is not a public upload endpoint, unrestricted hostile-filesystem guarantee, or POSIX support claim. A future training caller must independently call `require_current_training_dataset` (or equivalent currentness verification), use the returned DatasetSpec rather than a caller-supplied path/eligibility flag, and reject stale, invalid, unsupported-profile, or ineligible imports before any training stage.

## CLI

Run from the repository root with the supported Python environment:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
python scripts/validate_dataset.py `
  --dataset-root <dataset-path> `
  --profile train_only_anomaly `
  --validation-level full `
  --output-json <report-path-outside-dataset>
```

Use `--profile labeled_evaluation` for the labeled profile. Alternatively, use `--datasets-root <container>` when it has exactly one immediate dataset directory; multiple candidates require explicit `--dataset-root`. The command exits zero for a structurally valid dataset and nonzero for invalid input. Reports use relative paths and do not serialize the local root.

The `prepare_mvtec.py` CLI retains its default raw dataset and strict preprocessing behavior. When `--raw-root` is selected explicitly and `--processed-root` is omitted, the processed directory is derived as a sibling named `<raw-root-name>_processed`; an explicit `--processed-root` always takes precedence. The reusable training-preparation API consumes `DatasetSpec` and supports explicit single-category preparation plus binary and multiclass classifier modes. A valid dataset is not necessarily training-eligible or deployment-ready.
