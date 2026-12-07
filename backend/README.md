# Backend — Industrial Vision Anomaly Detection API

FastAPI exposes the upload, health, category, history, and artifact APIs. The
production detection service uses the unified pipeline in `src/mvtec_system`:
the shared frozen DINOv2 encoder feeds the classifier/router and the selected
category's exact kNN detector. The legacy `model/inference` service remains
available to injected callers, but production does not fall back to it when
the new pipeline is unavailable.

## Architecture

```text
Frontend → FastAPI → DetectionService → ActiveRuntimeService
                                  ├→ shared DINOv2 + classifier/router + exact kNN
                                  ├→ FileStorage (input/heatmap/overlay)
                                  └→ DetectionRepository → MongoDB history
```

The encoder and compatible production artifacts are initialized once during
FastAPI lifespan startup. Category feature banks are validated at startup and
the active bank tensor is cached for reuse. Requests are serialized around
shared model/bank access.

## Installation

```bash
py -m pip install -r requirements.txt
```

Adds over Phase 1: `fastapi`, `uvicorn`, `python-multipart`, `pymongo`.

## Environment variables

| Name | Default | Meaning |
|---|---|---|
| `APP_HOST` | `127.0.0.1` | Bind host; trusted-local mode requires loopback. Containers must explicitly bind internally in `protected_cloud` mode. |
| `APP_PORT` | `8000` | Bind port |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed origins |
| `MAX_UPLOAD_SIZE_MB` | `10` | Upload limit |
| `INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB` | `MAX_UPLOAD_SIZE_MB` | Maximum compressed dataset archive size, MiB (maximum 1024) |
| `INSPECTRA_DATASET_IMPORT_MAX_FILE_MB` | `MAX_UPLOAD_SIZE_MB` | Maximum extracted regular-file size, MiB (maximum 8192) |
| `INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB` | `MAX_UPLOAD_SIZE_MB` | Maximum extracted dataset bytes, MiB (maximum 51200) |
| `BANK_DIR` | `artifacts/dinov2_knn/banks` | Legacy per-category banks |
| `MVTEC_PIPELINE_ARTIFACT_DIR` | `artifacts/production/mvtec_ad` | New classifier, routing, calibration, banks, and thresholds |
| `INSPECTRA_LOCALIZATION_METHOD` | `disabled` | `disabled` keeps the Exact-kNN display map; `raw_patchcore` localizes DEFECT results without changing decisions |
| `PATCHCORE_LOCALIZATION_ARTIFACT_DIR` | `artifacts/production/patchcore_localization` | Optional Raw PatchCore artifact bundle; unavailability degrades localization only |
| `PREDICTIONS_DIR` | `artifacts/predictions` | Stored detection artifacts |
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection string |
| `MONGODB_DATABASE` | `industrial_anomaly_detection` | Database name |
| `MONGODB_COLLECTION` | `detections` | History collection |
| `MONGODB_TIMEOUT_MS` | `2000` | MongoDB server-selection timeout |
| `INSPECTRA_PYTHON` | auto-detected | Startup-script-only Python executable override (3.13+) |

Copy `.env.example` to `.env` for local development (never commit `.env`). Only
the repository startup scripts load `.env`; they parse simple `KEY=value`
lines and never execute shell content. Existing process environment variables
take precedence. Direct Uvicorn launches do not load `.env` automatically.

The new pipeline does not train, build banks, create thresholds, or download
model weights at startup. Its artifact directory must contain compatible
classifier weights/mapping, train embeddings, routing calibration, category
feature banks with metadata sidecars, and image-level thresholds. The pinned
DINOv2 repository and checkpoint must already exist in the local Torch Hub
cache. `/api/health` reports degraded unless both AI and MongoDB are ready.

## MongoDB setup

Local development (no credentials needed):

```text
MONGODB_URI=mongodb://localhost:27017
MONGODB_DATABASE=industrial_anomaly_detection
MONGODB_COLLECTION=detections
```

Indexes are ensured at startup (`prediction_id` unique, plus `created_at`,
`category`, `anomaly_score`, `dataset_id`, and `model_id`). Without MongoDB the API starts in degraded
mode and history/persistence endpoints return 503. MongoDB stores metadata and
paths only — images stay in `FileStorage`, no GridFS.

## Run

From any current directory, use the repository startup wrapper:

```powershell
.\scripts\start_backend.ps1
```

The wrapper resolves the repository root, preserves existing `PYTHONPATH`,
adds `src`, sets `PYTHONDONTWRITEBYTECODE=1`, selects Python 3.13+, and uses
the frozen versioned candidate unless `MVTEC_PIPELINE_ARTIFACT_DIR` is
explicitly supplied. Its script-only default bind is `localhost`; `APP_HOST`
and `APP_PORT` overrides are respected. It does not enable reload or start
MongoDB. In POSIX shells use `sh scripts/start_backend.sh` from any directory.

Before normal startup the wrapper performs a lightweight, read-only preflight
of manifest structure, file paths/sizes, required local model-cache files and
required serving artifacts. It does not hash the 2.63 GiB payload. For explicit
full verification, run:

```powershell
.\scripts\start_backend.ps1 -CheckOnly -FullVerify
```

The standalone verifier can also be called with the selected Python 3.13
executable: `python scripts/verify_production_artifacts.py --artifact-dir
artifacts/production/mvtec_ad_candidate_20261126T153603Z --full`. Full mode
streams SHA-256 across all manifest files. No model tensors are loaded by the
verifier. POSIX wrapper equivalent is `sh scripts/start_backend.sh
--check-only --full-verify`. `-CheckOnly` / `--check-only` exits without
starting Uvicorn.

Swagger: `http://localhost:8000/docs` · OpenAPI: `http://localhost:8000/openapi.json`

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | API, MongoDB, and AI pipeline readiness |
| GET | `/api/categories` | 15 MVTec categories |
| POST | `/api/detect` | Multipart `file` → auto-routed score, calibrated decision, artifact URLs, and history record; optional legacy category hint |
| GET | `/api/detections` | History (pagination, category/score filters, asc/desc sort) |
| GET | `/api/detections/{id}` | One detection (no `_id`/paths exposed) |
| DELETE | `/api/detections/{id}` | Delete history record + artifacts |
| GET | `/api/detections/{id}/input` | Stored input image (PNG) |
| GET | `/api/detections/{id}/heatmap` | Anomaly heatmap (PNG) |
| GET | `/api/detections/{id}/overlay` | Heatmap overlay (PNG) |

Completed pipeline responses include identified category, classifier
confidence, GOOD/DEFECT decision, Exact-kNN image score and threshold,
decision method, processing time, prediction ID, and optional artifact URLs.
When Raw PatchCore is enabled, responses include localization method/status,
pixel threshold, 320px geometry, duration, and bundle identity. The raw
float32 map is kept as a local `.npy` file, not in MongoDB or JSON. GOOD skips
localization; unavailable/failed localization preserves the Exact-kNN result
and returns no map URLs. Low-confidence category
results are explicit unknown responses and are not saved as completed history.
Legacy history records remain readable; fields they do not contain are null.

The active category list comes from the initialized, strictly verified runtime
manifest; `/api/categories` keeps the existing `{"categories": [...]}` shape
and returns 503 when the mandatory model is unavailable. History category
filters accept stored category names across model versions. Optional
`dataset_id` and `model_id` filters distinguish records with matching category
names from different sources. New records include verified decision-bundle
identity, classifier mode, category-selection source, and available dataset
fingerprint metadata. Localization identity is recorded as used only when a
Raw PatchCore map was successfully produced. Legacy records remain readable
with unknown provenance. Synthetic and unapproved generic bundles cannot be
selected by application configuration; Task 2.7 does not implement model
activation or a model registry.

Single-category runtimes require application-owned trusted context and return
an assigned category with unavailable classifier confidence. A client-supplied
category hint is never trusted context. Binary-v2 and multiclass runtimes
report their verified classifier mode and probability confidence. Exact-kNN
remains the decision authority; Raw PatchCore is optional DEFECT localization.

## Feature bank requirement

The production service reads the new pipeline's `<artifact root>/feature_banks/<category>/feature_bank.pt`
and compatible `bank_metadata.json`. It also requires classifier, mapping,
train reference embeddings, calibration, and image-level threshold artifacts.
Missing or incompatible artifacts produce degraded health and HTTP 503; the API
does not create or rebuild them. The old `<BANK_DIR>` is used only by the legacy
detector service and is not a production fallback.

## Error cases

| Case | Status |
|---|---|
| Unsupported legacy category hint | 400 |
| Empty / undecodable / wrong-type file | 400 |
| File over size limit | 413 |
| Missing multipart file | 422 |
| New pipeline artifacts/model not ready | 503 |
| MongoDB unavailable (persistence/history) | 503 |
| Inference failure | 500 (no traceback leaked) |
| Unknown prediction/artifact | 404 |

## Tests

Mocked inference and fake history tests require no model downloads or MongoDB.
The real unified-pipeline E2E and Mongo integration tests are skipped unless
they are explicitly opted in with `INSPECTRA_ENABLE_DESTRUCTIVE_MONGO_TESTS=1`,
`INSPECTRA_TEST_MONGODB_URI`, and
`INSPECTRA_TEST_MONGODB_DISPOSABLE=I_CONFIRM_THIS_MONGODB_TARGET_IS_DISPOSABLE`.
They create a unique `inspectra_test_<uuid>` database and drop only that run's
database. Remote endpoints additionally require
`INSPECTRA_ALLOW_REMOTE_TEST_MONGODB=1`. These are process-only test controls;
they are intentionally absent from `.env.example`. The E2E test also uses a
temporary prediction directory. Test DB-name isolation is not proof that an
endpoint is disposable: only opt in when the URI targets a database service
explicitly dedicated for destructive testing. No test suite should inherit a
shared `MONGODB_URI` as its integration target.

No auth, no Redis/Celery (synchronous inference occupies the request worker),
and no Docker are currently configured.

## Detailed technical references

- [System architecture and exact API schemas](../docs/architecture.md)
- [Runtime setup and MongoDB test safety](../docs/environment.md)
- [Frozen production artifacts](../docs/artifact-management.md)
- [Troubleshooting](../docs/troubleshooting.md)
- [Team handover checklist](../docs/team-handover.md)
