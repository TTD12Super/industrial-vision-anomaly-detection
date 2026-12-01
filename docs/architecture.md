# Inspectra Architecture and API

This document describes the current FastAPI serving path from source code in
`backend/` and `src/mvtec_system/`. The main AI implementation is the unified
pipeline under `src/mvtec_system`; `model/inference/` is retained legacy code
and is not an automatic fallback when the new pipeline is unavailable.

## Request flow

```mermaid
sequenceDiagram
  actor User
  participant UI as Static frontend
  participant API as FastAPI
  participant DET as DetectionService
  participant M as ActiveRuntimeService
  participant ENC as Shared DINOv2
  participant DB as MongoDB
  participant FS as Local prediction files

  User->>UI: Select and submit image
  UI->>API: POST /api/detect (multipart file)
  API->>DET: Validate bytes, type, size
  DET->>FS: Save normalized input PNG
  DET->>M: Predict from temporary preprocessed image
  M->>ENC: One frozen forward pass
  ENC-->>M: Global token and normalized patch tokens
  M->>M: Classify and apply confidence gate
  alt confidence below 0.50
    M-->>DET: unknown_product_category
    DET-->>API: UNKNOWN response; no completed record
  else category accepted
    M->>M: Resolve and load matching category bank
    M->>M: Exact patch kNN, max-patch image score, image threshold
    M->>FS: Save heatmap, overlay and result metadata
    M->>DB: Insert history metadata and artifact paths
    M-->>API: Category, confidence, decision, score and artifact URLs
    API-->>UI: Detection response
  end
  UI->>API: GET history/detail/artifacts as needed
```

## Component responsibilities

### Frontend

`frontend/` is a static HTML/CSS/JavaScript application. It provides Dashboard,
Inspect Product, Inspection History, Product Categories, and System Status.
The browser validates image type/size, previews files, calls the API, renders
scores and returned images, and reads history. The Inspect Product batch flow
supports up to 10 selected files and submits them sequentially as individual
`POST /api/detect` calls; there is no backend batch endpoint. The frontend does
not run the model or choose a category.

The API base defaults to `http://localhost:8000`; a browser's configured value
is stored under `industrialVisionApiBaseUrl`. See [frontend/README.md](../frontend/README.md).

### FastAPI backend

`backend/main.py` creates the application, CORS middleware, routes and startup
lifespan. Startup attempts MongoDB connection and index creation, then
initializes the unified AI service. A database failure is tolerated as
degraded startup; AI readiness is checked separately. `/api/health` is healthy
only when both database and AI are ready, and otherwise returns HTTP 503 with
the public health structure.

`backend/api/detection.py` validates the upload and delegates orchestration to
`DetectionService`. `backend/services/mvtec_pipeline_service.py` adapts
`src/mvtec_system` to the API. `backend/schemas/` defines public response
models. The API does not train a model, rebuild a bank, or create a threshold.

### AI pipeline

1. Upload validation accepts JPEG, PNG, or WEBP with non-empty data and a size
   no greater than `MAX_UPLOAD_SIZE_MB` (default 10 MiB). The API also accepts
   an optional legacy `category` form field. If present on the new pipeline,
   it must match the automatically predicted category.
2. `FileStorage.save_upload()` stores an RGB-normalized `input.png`. The
   service's temporary preprocessing step resizes to 256×256 RGB using PIL
   Lanczos. Source preprocessing uses ImageNet channel means/stds.
3. `SharedDINOv2` runs the pinned frozen `dinov2_vitb14` model once and returns
   both global `x_norm_clstoken` and patch `x_norm_patchtokens`. The encoder is
   shared across classification and anomaly scoring. Its implementation pads
   256×256 inputs by replication to 266×266 for a 14-pixel patch size, yielding
   a 19×19 patch grid (361 patches), each 768-dimensional. Patch vectors are
   L2-normalized; the global classifier embedding is not.
4. The verified manifest supplies the ordered category mapping and classifier
   mode. Supported modes are multiclass, binary-v2, and single-category with
   application-owned trusted context. Probability classifiers report their
   actual confidence; single-category assignment has no fabricated confidence.
   Rejected routes return `unknown_product_category` before bank loading.
5. The router computes nearest-global-reference distance for an informational
   distance flag. Current rejection uses confidence only; global distance does
   not reject a category. For an accepted prediction, router metadata must
   match the selected category bank and encoder contract.
6. `infer_image()` loads the selected category's patch bank and computes exact
   Euclidean kNN scores (`k=1` by default) with chunked distance evaluation.
   The image score is the maximum patch score. The continuous patch scores are
   upsampled into a 256×256 anomaly map.
7. The category's image-level threshold yields `DEFECT` when `score >=
   threshold`, otherwise `GOOD`. The backend uses the stored image thresholds.
   Pixel thresholds are included in the candidate for pixel-level mask use,
   but the current detection response does not return a binary mask.
8. With `INSPECTRA_LOCALIZATION_METHOD=disabled` (default), the adapter keeps
   the existing Exact-kNN heatmap and 45%-alpha overlay. With
   `raw_patchcore`, GOOD results skip localization; DEFECT results run Raw
   PatchCore on the original stored RGB input at 320×320. The continuous map is
   rendered using per-map min/max display normalization, Matplotlib `inferno`,
   Lanczos-resized aligned input, and 45%-alpha overlay. Colors are not
   calibrated probabilities. The original float32 map is stored separately as
   `localization_map.npy` without pickle; no morphology or alternate detector
   is applied. Failed/unavailable localization produces no map images and
   does not change the Exact-kNN decision.
9. Local storage persists the input, any available visualization, and
   `result.json` under `<PREDICTIONS_DIR>/<prediction_id>/`. MongoDB contains
   only decision/localization metadata, URLs, and artifact references.
10. Only after inference and available artifact generation succeed does the repository
   insert detection metadata into MongoDB. If persistence fails, the
   prediction artifact directory is removed and the API reports an error.

### Initialization, caching, and concurrency

The backend initializes one `ActiveRuntimeService` over the manifest-dispatched
runtime at application startup. Ordinary application construction accepts
only the approved named frozen Upgrade 1 profile. Generic and synthetic bundles
remain unauthorized and cannot be activated through normal configuration. The
service validates classifier/mapping/calibration/reference artifacts, checks
category bank metadata, and requires the pinned Torch Hub repository and
checkpoint locally. It does not rebuild artifacts. The classifier,
reference embeddings, calibration, image thresholds, and shared encoder are
held by the service. A bank tensor is loaded on demand and the service retains
at most one category bank in its cache. A re-entrant lock serializes shared
model and cache access.

Readiness is advisory: healthy `/api/health` reports API service, database
status, and AI `ready`/message/category fields. HTTP 200 requires connected
MongoDB and ready AI. HTTP 503 means degraded readiness; inspect the returned
database and AI fields. A successful health request is not a measurement of
classification or anomaly quality. The active verified manifest is the only
category catalog source; there is no filesystem discovery or fallback catalog.
Health metadata distinguishes artifact integrity, pair compatibility,
authorization, classifier mode, model identity, dataset identity when recorded,
category count, and optional localization readiness.

## Separate offline research pipeline

`scripts/run_production.py` invokes `mvtec_system.production.run_production`;
it is a dataset-driven artifact-generation/evaluation command, not the FastAPI
request handler. Its CLI supports independent exact-kNN, PatchCore, and PaDiM
runs plus `exact_first` orchestration. In exact-first mode, exact kNN owns the
GOOD/DEFECT decision and thresholds. If the exact result is DEFECT, the offline
workflow may run separate PatchCore heatmap and PaDiM mask branches for
localization; those outputs do not replace the exact decision. The offline
workflow also exposes optional heatmap refiners and stores thresholds in
configuration-specific paths. The FastAPI adapter does not import or require
these detector/refiner artifacts and continues to use the frozen exact-kNN
serving candidate. Artifact-only and artifact-finalization modes are also
provided by this offline command; they do not run as part of backend startup.

Research reports and benchmarks—including nested GOOD-only classifier CV,
PatchCore/PaDiM comparisons, heatmap-refiner transfers, Dinomaly, AnomalyCLIP,
and the separate VisA capsules benchmark—are experimental evidence with their
own datasets, splits, configurations, and limitations. They are not
interchangeable with the frozen Phase 5 classifier evaluation or evidence of
current FastAPI deployment behavior.

## MongoDB and filesystem storage

MongoDB stores detection metadata, UTC creation time, score, decision,
confidence, model/dataset provenance when available, separate image and pixel
thresholds, and artifact URL/path references in the configured collection.
Images are not stored in MongoDB/GridFS. `FileStorage` writes local PNGs and a
`result.json` into a per-prediction directory. Back up MongoDB metadata and the
corresponding prediction directory tree together if records and images must
remain correlated. Retention/deletion policy is an operator responsibility.

`DELETE /api/detections/{prediction_id}` deletes the database record and its
local artifact directory. It is destructive. No authentication is configured
in the current API; do not expose the service to an untrusted network without
separate security review.

## API reference

OpenAPI is exposed at `/openapi.json` and Swagger UI at `/docs` while the
backend runs. These are the current routes in source:

| Method and path | Request | Successful response |
|---|---|---|
| `GET /api/health` | None | `status`, `service`, `database`, `ai` (`status`, core `ready`, `message`, `categories`, optional localization readiness); HTTP 503 only for unavailable database/core pipeline; optional localization degradation is HTTP 200 with `status=degraded` |
| `GET /api/categories` | None | `categories` array in active manifest order; 503 if mandatory runtime unavailable |
| `POST /api/detect` | Multipart `file`; optional legacy category hint | Completed fields include status, category, classifier mode, category source, verified model/dataset provenance when available, Exact-kNN decision/score/image threshold, and result links. Localization method/status and pixel threshold are separate; the raw map is never JSON-serialized. |
| `POST /api/detect` (UNKNOWN) | Same upload | `status=unknown_product_category`, `predicted_category`, confidence, reason, processing time; no prediction ID/history; configured localization is `not_run`; HTTP 200 |
| `GET /api/detections` | `page` (1-based, default 1), `page_size` (1–100, default 20), optional stored `category`, `dataset_id`, `model_id`, score bounds, and sort order | `items`, `total`, `page`, `page_size`; unfiltered results retain legacy records without provenance |
| `GET /api/detections/{prediction_id}` | Prediction ID | One public history record, including ISO-8601 `created_at` and result links |
| `DELETE /api/detections/{prediction_id}` | Prediction ID | `message`, `prediction_id`; deletes metadata and files |
| `GET /api/detections/{prediction_id}/input` | Prediction ID | Stored PNG input |
| `GET /api/detections/{prediction_id}/heatmap` | Prediction ID | Stored PNG heatmap |
| `GET /api/detections/{prediction_id}/overlay` | Prediction ID | Stored PNG overlay |

History and detail responses do not expose MongoDB `_id` or filesystem paths.
Older records remain readable with absent/null localization metadata; their
visualizations are not retroactively labeled Raw PatchCore. New provenance is
optional and old records remain explicitly unknown. `localization`
contains `method`, `status`, `pixel_threshold`, `image_size`, `duration_ms`,
`artifact_bundle_id`, and optional safe `failure_code`. The PatchCore pixel
threshold is separate from the Exact-kNN image threshold. In legacy-disabled
mode, the historical response shape and Exact-kNN visualization path remain.

Relevant error responses are: 400 invalid/unsupported upload or legacy hint;
413 upload too large; 422 missing required multipart file; 404 unknown
prediction/artifact; 503 unavailable AI pipeline, persistence, or history; 500
inference failure. History query validation rejects invalid score ranges and
sort order with 400; a category with no stored matches returns an empty page.

## Related source and evidence

- Backend routes/schemas: `backend/api/`, `backend/schemas/`
- Runtime adapter/storage: `backend/services/mvtec_pipeline_service.py`, `backend/services/detection_service.py`, `backend/storage/file_storage.py`
- AI implementation: `src/mvtec_system/core/dinov2.py`, `classification/`, `anomaly/`
- [Product classification methodology](product-classification.md)
- [Environment and startup](environment.md)
- [Evaluation evidence](evaluation-results.md)
