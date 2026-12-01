# Inspectra frontend

This dependency-free static application uses the existing FastAPI backend. It
uploads images without requiring a category; the backend classifier routes each
image using the active verified category inventory. The frontend displays the
classifier confidence, calibrated category decision, anomaly score, and stored
visual artifacts when the production pipeline is ready.

## Run locally

Copy `.env.example` to `.env` once if local settings are needed. From any
working directory, start the backend in one terminal:

```powershell
.\scripts\start_backend.ps1
```

Start the frontend static server in another terminal:

```powershell
.\scripts\start_frontend.ps1
```

On POSIX shells use `sh scripts/start_backend.sh` and `sh
scripts/start_frontend.sh`. Both wrappers resolve the repository root, select
Python 3.13+, and default to loopback; `INSPECTRA_PYTHON` can override the
interpreter. The static server binds to `localhost:5173` by default; set
`INSPECTRA_FRONTEND_HOST` and `INSPECTRA_FRONTEND_PORT` to change its address.
Backend host/port use `APP_HOST` and
`APP_PORT`.

Open `http://localhost:5173`. The frontend expects the API at
`http://localhost:8000` by default. If `APP_PORT` changes, set the matching
backend address in **System status → Backend API address** (for example
`http://localhost:8001`). The configured URL is stored in this browser's
localStorage key `industrialVisionApiBaseUrl`. The frontend script does not
introduce another API URL configuration source.

The API reports degraded health until the new pipeline's compatible production
artifacts and pinned DINOv2 model are available. The API does not create these
artifacts at runtime.

## API contract used

- `GET /api/health` (including MongoDB and AI pipeline readiness)
- `GET /api/categories`
- `POST /api/detect` with multipart `file` (optional deprecated `category` hint)
- `GET /api/detections` with pagination and filter query parameters
- `GET /api/detections/{prediction_id}`
- `DELETE /api/detections/{prediction_id}`
- `GET /api/detections/{prediction_id}/{input|heatmap|overlay}` for stored artifacts

The categories endpoint is the sole source for the active category catalog. The
frontend has explicit loading, empty, and unavailable states; it does not show a
built-in MVTec list when the API fails. History category filtering accepts any
stored category, including historical categories outside the current model, and
the dataset and model filters send the backend's `dataset_id` and `model_id`
query parameters. These are exact filters; no complete model catalog endpoint
is currently provided.

Unknown-category results return explicitly without creating a successful
inspection history record. Older records remain readable and may not contain
classifier confidence, a calibrated decision, or model/dataset provenance.
Single-category mode labels the category as an assignment and reports
classifier confidence as not applicable. Multiclass and binary modes display
the confidence returned by the API without recalculating it.

Health display distinguishes API reachability, decision-runtime readiness, and
optional localization readiness. A healthy HTTP endpoint alone does not mean
the decision model is ready. Localization may be disabled or degraded while the
core decision runtime remains usable. Provenance comes only from backend
metadata; legacy records are not assigned a guessed model identity.

When the backend reports Raw PatchCore localization, the UI labels the
Exact-kNN decision separately from the localization method and pixel
threshold. GOOD results show the original image and state that localization
was not run. Failed or unavailable localization leaves the valid decision
visible without empty/broken map panels. A response without PatchCore metadata
uses explicitly legacy visualization labels; historical records are never
retroactively identified as Raw PatchCore.

## Detailed references

- [System architecture, API paths, and response fields](../docs/architecture.md)
- [Environment variables and startup configuration](../docs/environment.md)
- [Troubleshooting](../docs/troubleshooting.md)
- [Project entry point](../README.md)
