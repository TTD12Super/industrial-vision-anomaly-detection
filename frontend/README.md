# Inspectra frontend

This dependency-free static application uses the existing FastAPI backend. The
workspace supports single-image inspection, history, managed datasets, training
jobs, registered models, and settings. Inspection uploads do not require a
category; the backend routes each image using the active verified inventory.
Decision confidence, anomaly score, and localization evidence are shown as
separate values.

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
backend address in **Settings → Backend connection** (for example
`http://localhost:8001`). The API URL is stored in this browser's localStorage
key `industrialVisionApiBaseUrl`. A management Bearer token is held in page
memory only and is cleared on disconnect or page close; never paste a token in a
URL, source file, screenshot, or shared log. Management routes require the
backend's existing management configuration and local authorization policy.

The frontend reads the static `inspectra-api-mode` meta setting in
`index.html`. In `auto` mode (the default), a non-loopback HTTPS site uses its
own origin for API calls, independent of old browser-specific API URL values.
Loopback development continues to use the saved URL or defaults to
`http://localhost:8000`, so a separate frontend/backend port still works. Set
the meta value to `same-origin` in a local reverse-proxy deployment to route API
calls back through that local origin. This deployment-controlled setting takes
precedence over localStorage; production same-origin resolution takes
precedence over saved values. Automatic mode does not erase old settings.

Use **New inspection** for one image at a time. Product category assignment is
automatic. **Inspection history** can be filtered by category, dataset, and
model, and retains older records independently of the currently active model.
**Datasets** imports a supported ZIP and reports validation separately from
training eligibility. **Training** submits a managed job and shows its attempts,
progress, logs, and verified result. **Models** shows registered versions and
their evaluation receipts; registration does not activate a model. Activation
requires the backend's exact-version authorization and a separate confirmation.
Rollback uses the active identity reported by the backend and its stale-state
check.

Appearance can follow the operating-system preference or be set to light/dark.
The application provides a responsive compact navigation, visible keyboard
focus, live status announcements, and reduced-motion-aware transitions. Verify
screen-reader behavior and target-device breakpoints with the actual deployment.

The health response may include the configured single-image `upload_max_bytes`
and the active model/version IDs; it never returns tokens or local paths.
Dataset ZIP limits remain governed by the management importer configuration.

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
