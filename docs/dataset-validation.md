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

Structural validity, normal-sample split eligibility, evaluation eligibility, current classifier capability, artifact readiness and application deployment readiness are separate outcomes. A category with one normal image is structurally valid but cannot produce both sides of Inspectra's existing deterministic train/validation split. One- and two-category mappings remain structurally valid; the current production classifier capability guard continues to reject them pending Task 2.4. Passing this validator does not imply generalized training or deployment support.

The existing frozen MVTec workflow and its split algorithm remain unchanged. Generic validation does not embed the frozen MVTec category count or sample counts.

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
