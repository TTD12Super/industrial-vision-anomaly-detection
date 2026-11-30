# Inspectra frontend

This dependency-free static application uses the existing FastAPI backend. It
uploads images without requiring a category; the backend classifier routes each
image to the corresponding anomaly feature bank. The frontend displays the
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

Unknown-category results return explicitly without creating a successful
inspection history record. Older records remain readable and may not contain
classifier confidence or a calibrated decision.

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
