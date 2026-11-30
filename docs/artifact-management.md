# Production Artifact Management

## Frozen candidate

The reviewed production candidate is:

```text
artifacts/production/mvtec_ad_candidate_20261126T153603Z/
```

Expected `artifact_manifest.json` SHA-256:
`3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d`.
It declares **43 files** totaling **2,828,849,670 bytes** (about 2.63 GiB).
The full Phase 9.2 SHA-256 verification passed for all 43 files. This is a
versioned candidate; it has not been copied/promoted to the absent canonical
`artifacts/production/mvtec_ad/` directory.

No shared storage or download location has been approved. This guide does not
provide a URL or imply that the candidate has been uploaded. Obtain it through
a team-approved transfer path after the owner confirms that path.

## Candidate contents and purpose

The candidate includes:

| Path | Role |
|---|---|
| `artifact_manifest.json`, `run_status.json` | Completion, file inventory, sizes, hashes, and run metadata |
| `classifier/classifier.pt` | Frozen linear classifier coefficients/intercept and class labels |
| `classifier/class_mapping.json`, `classifier/classifier_training_config.json` | Class-index mapping and fit/encoder metadata |
| `embeddings/train_embeddings.pt` | Global train-reference embeddings used by router distance calculation |
| `embeddings/validation_embeddings.pt` | Validation embeddings retained for calibration/reproducibility; not loaded by the serving adapter |
| `embeddings/class_mapping.json`, `embeddings/embedding_metadata.json` | Split and encoder metadata |
| `calibration.json` | Confidence/distance calibration values and active confidence setting |
| `feature_banks/<category>/feature_bank.pt` | Patch embeddings for each of the 15 category banks |
| `feature_banks/<category>/bank_metadata.json` | Category, encoder, preprocessing, patch-grid and dimension compatibility metadata |
| `image_thresholds.json`, `thresholds/exact_first/image_thresholds.json` | Category image-score thresholds; serving searches the exact-first threshold path first |
| `pixel_thresholds.json`, `thresholds/exact_first/pixel_thresholds.json` | Pixel-level thresholds for mask/evaluation use; current API does not return a binary mask |
| `classification_split.csv` | Frozen train/validation path assignment used to produce classification artifacts |

The serving adapter loads classifier, mapping, train embeddings, calibration,
image thresholds, and bank metadata. It loads the selected feature-bank
tensor on demand. Validation embeddings and pixel thresholds support
reproducibility and evaluation but are not needed for the current completed
API response. Do not prune any file from the frozen candidate based on this
short summary; the manifest is the authoritative inventory.

This candidate is for the existing FastAPI exact-kNN serving path. Offline
PatchCore, PaDiM, refiner, Dinomaly, and AnomalyCLIP experiments have separate
inputs and outputs; their artifacts are not automatically loaded by the API
and are not a reason to alter this candidate.

## Raw PatchCore localization bundle

The optional production localizer consumes a distinct versioned bundle:

```text
artifacts/production/patchcore_localization/
```

Expected manifest SHA-256:
`a943425d5b6cdeea2228f8a2f6dfe04544b0be337680050dc1c241992e8042f3`.
It declares schema `inspectra-raw-patchcore-localization-v1`, 15 category
coresets and pixel thresholds, 52 files, and 1,239,486,082 bytes. Obtain this
bundle separately through the authorized transfer process. Do not use the
earlier bundle with stale category-status metadata. Configure its portable
path with `PATCHCORE_LOCALIZATION_ARTIFACT_DIR`, independently from
`MVTEC_PIPELINE_ARTIFACT_DIR` for the Exact-kNN candidate.

The verifier checks manifest identity and file hashes without modifying the
bundle. Example:

```powershell
python -B scripts/verify_patchcore_localization_artifacts.py --artifact-dir <patchcore-bundle>
```

The builder `scripts/build_patchcore_localization_artifacts.py` is for the
approved artifact-production workflow; startup never runs it. Preserve
manifests and checksums. Runtime validates category membership and
manifest-relative path containment, verifies a category artifact before use,
and keeps a bounded one-category coreset cache. Missing or incompatible
PatchCore files degrade localization readiness only; Exact-kNN remains the
decision authority.

Successful predictions may store the float32 continuous 320×320 score map as
`localization_map.npy` with pickle disabled. It is a prediction output, not a
model bundle file, and is not serialized into ordinary JSON or MongoDB.

## DINOv2 offline cache

The serving pipeline uses `dinov2_vitb14`, revision
`7764ea0f912e53c92e82eb78a2a1631e92725fc8`. Before initialization, the
Torch Hub cache must contain:

```text
facebookresearch_dinov2_7764ea0f912e53c92e82eb78a2a1631e92725fc8/
checkpoints/dinov2_vitb14_pretrain.pth
```

The root is Torch Hub's configured cache directory (`TORCH_HOME` when set,
otherwise its platform default). The verification utility checks local
presence only; it does not download, load the model, inspect checkpoint
tensors, or prove model behavior. No model URL or transfer location is
specified here.

## Verification utility

`scripts/verify_production_artifacts.py` is read-only and requires an explicit
directory:

```powershell
$candidate = 'artifacts/production/mvtec_ad_candidate_20261126T153603Z'
python -B scripts/verify_production_artifacts.py --artifact-dir $candidate --preflight
```

This checks manifest structure/status, expected identity for the frozen
candidate name, safe relative paths, required files and exact file sizes. It
does **not** hash the large payload. Include a local DINOv2 cache check with:

```powershell
python -B scripts/verify_production_artifacts.py --artifact-dir $candidate --preflight --check-dinov2-cache
```

For full cryptographic verification, which streams each declared file through
SHA-256:

```powershell
python -B scripts/verify_production_artifacts.py --artifact-dir $candidate --full
python -B scripts/verify_production_artifacts.py --artifact-dir $candidate --full --check-dinov2-cache
```

The CLI also accepts `--expected-manifest-sha256 <hex>` when verifying a
transferred copy under another directory name. It returns a nonzero status on
failure. It does not load Torch tensors or initialize DINOv2.

The backend wrapper performs lightweight preflight at normal startup. To
request full hash verification before a no-start check:

```powershell
.\scripts\start_backend.ps1 -CheckOnly -FullVerify
```

Explicit artifact directory overrides are honored by the wrapper. For
PowerShell, set the process variable before starting:

```powershell
$env:MVTEC_PIPELINE_ARTIFACT_DIR = 'artifacts/production/mvtec_ad_candidate_20261126T153603Z'
.\scripts\start_backend.ps1 -CheckOnly
```

Alternatively place a repository-relative path in the local `.env`. Relative
paths are resolved from the repository root. If the configured candidate is
missing or invalid, startup fails; it does not fall back to another candidate
or legacy feature banks.

## Transfer and verification workflow

1. Agree on an approved artifact handoff location with the artifact owner; no
   shared location is established by this repository documentation.
2. Transfer the complete candidate directory without renaming individual
   files or changing their bytes. Keep the DINOv2 cache separate unless its
   approved handoff explicitly includes it.
3. On the receiving machine, run the full verifier against the transferred
   path, supplying `--expected-manifest-sha256` if the directory name differs.
4. Run the cache check separately after placing the pinned Torch Hub repo and
   checkpoint in the local cache.
5. Configure `MVTEC_PIPELINE_ARTIFACT_DIR` explicitly or use the wrapper's
   versioned default only when the candidate is in that expected repository
   path. Run startup preflight before starting services.
6. Retain the manifest and verification output with the team's transfer
   record. Do not copy or promote the candidate to the canonical path without
   a separate reviewed decision.

## Artifact classes for future owners

- **Required at serving runtime:** classifier weights/mapping, train
  reference embeddings, calibration, compatible category patch banks and
  metadata, category image thresholds, complete manifest/run status, and the
  pinned DINOv2 cache/checkpoint.
- **Calibration/reproducibility:** validation embeddings, split manifest,
  training config, calibration metadata, and threshold metadata.
- **Evaluation/reporting only:** evaluation predictions, CSVs, reports, plots,
  and historical score outputs outside the candidate.

These categories explain current observed dependencies; they do not authorize
removing or rewriting any frozen candidate file.
