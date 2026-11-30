# Troubleshooting

Use the read-only checks first. Do not repair a missing/corrupt candidate by
rebuilding it or silently switching to legacy banks. Do not delete database
records or prediction files as a diagnostic step.

## `ModuleNotFoundError: No module named 'mvtec_system'`

The AI package lives under `src/`, not at the repository root. Start the
backend using `scripts/start_backend.ps1` or `scripts/start_backend.sh`; the
wrapper resolves repository root and adds `src/` to `PYTHONPATH`. For a
source-only import diagnosis from the repo root, set `PYTHONPATH` to `src/` in
the current process. Do not add an ad hoc `sys.path` edit to application code.

## Candidate directory missing or incomplete

The wrapper defaults to the frozen versioned candidate. It fails if the
configured path is missing; it does not choose a different candidate or the
legacy feature-bank directory. Confirm `MVTEC_PIPELINE_ARTIFACT_DIR` is set as
intended, then inspect without loading tensors:

```powershell
python -B scripts/verify_production_artifacts.py --artifact-dir artifacts/production/mvtec_ad_candidate_20261126T153603Z --preflight
```

For full file hashes, use `--full`. A manifest identity/hash, missing file,
size mismatch, or unexpected file should be reviewed with the artifact owner.
Do not overwrite, regenerate, prune, or promote a candidate as a troubleshooting
shortcut.

## Pinned DINOv2 cache/checkpoint missing

Check the installed Torch Hub cache root and whether it contains the pinned
revision folder and `checkpoints/dinov2_vitb14_pretrain.pth`:

```powershell
python -B scripts/verify_production_artifacts.py --artifact-dir artifacts/production/mvtec_ad_candidate_20261126T153603Z --preflight --check-dinov2-cache
```

The check does not download a model. Obtain the cache through an approved team
method; do not rely on startup to fetch a model or use a different revision.

## xFormers-unavailable warnings

The recorded CPU environment ran without xFormers. Its unavailable warnings
are not by themselves proof of a pipeline failure. Check the actual startup
readiness and inference result before diagnosing; do not install xFormers or
change PyTorch solely to suppress those warnings.

## MongoDB connection failure or degraded health

`GET /api/health` reports the public `database` status and AI readiness. HTTP
503 means one or both are degraded. Confirm MongoDB is running through the
team's normal procedure and that `MONGODB_URI`, `MONGODB_DATABASE`, and
`MONGODB_COLLECTION` point to the intended development database. Do not print
credentials or full URIs in logs or reports. `.env` is loaded only by the
startup wrappers; a direct Uvicorn launch requires process environment values.
No database name change migrates old records.

## AI pipeline not READY

Review the health response's AI message, then run artifact preflight and cache
checks. Common conditions include missing classifier/mapping/calibration,
missing train references or thresholds, mismatched bank metadata, missing
candidate files, or absent pinned model cache. The startup preflight is
lightweight and not equivalent to full artifact hashing; use `--full` if
integrity is in question. Do not run inference as a readiness probe.

## Frontend cannot connect to backend or shows an incorrect endpoint

The static UI defaults to `http://localhost:8000`. In **System status →
Backend API address**, confirm the configured base URL; the browser stores it
under `industrialVisionApiBaseUrl`. If the backend uses another port, update
that address and ensure `CORS_ORIGINS` contains the frontend origin. Check the
backend read-only endpoints in a browser or with GET requests:

```text
http://localhost:8000/api/health
http://localhost:8000/api/categories
```

Do not use POST `/api/detect` merely to test connectivity; it may create a
history record and prediction files.

## Wrong API path or unexpected response

Use `/api/health`, `/api/categories`, `/api/detect`, `/api/detections`, and
the documented `/api/detections/{prediction_id}` artifact paths. Detection is
`POST` multipart with `file`; category is recognized automatically. See
[architecture/API reference](architecture.md) and the live OpenAPI page at
`/docs`. A GET health result does not prove the inference path works.

## Browser favicon returns 404

Some browsers request `/favicon.ico` automatically. A missing optional icon
can produce a 404 unrelated to the inspection workflow. Check the page, API
health, and browser console for actual application errors separately; do not
interpret only the favicon request as a backend failure.

## Raw PatchCore localization unavailable or degraded

The Exact-kNN AI service can be ready while optional localization is degraded.
Check `ai.localization` readiness in `GET /api/health`, confirm
`INSPECTRA_LOCALIZATION_METHOD=raw_patchcore`, and verify that
`PATCHCORE_LOCALIZATION_ARTIFACT_DIR` names the intended bundle. Run
`scripts/verify_patchcore_localization_artifacts.py --artifact-dir <bundle>`
to check manifest and files. Startup does not build or download this bundle.
Unavailable or failed localization should return no PatchCore map while
preserving a valid Exact-kNN decision. Do not interpret an absent map as GOOD,
or label the legacy Exact-kNN visualization as Raw PatchCore. Setting the
method to `disabled` and restarting the backend restores the legacy display
path.

## Windows TestClient or asyncio socket-pair stall

On some Windows setups, Starlette TestClient can block during AnyIO portal
creation (`socket.socketpair`). Do not repeatedly retry an identical hanging
request. The historical equivalent regression used the unchanged test
methods/assertions with HTTPX AsyncClient and ASGITransport against the actual
FastAPI application. See the versioned Task 1.4.1 and Task 1.6 local evidence
for the specific execution result. Do not describe this as an original
TestClient pass.

## Port conflict

The defaults are backend `localhost:8000` and frontend `localhost:5173`. Check
the local listener before starting another instance. The scripts do not
terminate a process that already owns a port. Set `APP_PORT` for the backend
or `INSPECTRA_FRONTEND_PORT` for the static server, then align the browser API
address and CORS origin as needed.

## PowerShell execution restrictions

Follow the machine's and organization's script policy. Inspect current policy
with `Get-ExecutionPolicy -List` and ask the environment owner to approve a
supported invocation if necessary. Do not disable system-wide policy or
download an unreviewed replacement script. The POSIX wrappers exist, but
runtime execution has not yet been verified on a POSIX host.

## Historical records disappear after changing database name

History queries read only the configured database and collection. The direct
backend default is `industrial_anomaly_detection`; `.env.example` uses the
separate development database `industrial_anomaly_detection_dev`. Changing
names switches which records are visible; it does not migrate or delete the
old database. Verify the intended target without querying or altering the
wrong database. Preserve both MongoDB and the matching prediction directory
tree.

## Test database safety guard skips integration tests

The MongoDB and real-inference integration tests skip until the dedicated
test URI, opt-in, and disposable-target acknowledgement are all set. This is
intentional. Ask a human owner to confirm that a dedicated target can be
destroyed; a unique generated DB name alone does not prove isolation. Never
point the test URI at a shared or production database. See
[environment and test safety](environment.md).
