# Environment, Startup, and Test Safety

## Verified platform and dependency limits

The observed working environment recorded by Phase 9.2 was:

| Component | Observed version |
|---|---|
| OS | Windows 11 `10.0.26200-SP0` |
| Python | 3.13.15 |
| PyTorch / torchvision | 2.14.0+cpu / 0.29.0+cpu |
| NumPy / Pillow | 2.5.3 / 12.3.0 |
| scikit-learn | 1.8.0 |
| FastAPI / Uvicorn | 0.141.1 / 0.54.0 |
| PyMongo / python-multipart | 4.18.2 / 0.0.32 |
| OpenCV / anomalib | 5.0.0.93 / 2.6.2 |
| pandas / matplotlib | 3.0.6 / 3.10.8 |

Python 3.13.15 with CPU PyTorch was exercised. The startup scripts require
Python 3.13 or newer, but newer versions have not automatically been verified
as compatible. Linux/macOS execution has not been runtime-verified. The
repository's `requirements.txt` is unpinned and not a portable lockfile.
Coordinate exact platform wheels with the team before building another
environment. xFormers is optional for the verified CPU setup; its unavailable
warnings did not prevent the recorded CPU runs. Do not install xFormers to
silence warnings.

## Dependency groups

The current `requirements.txt` lists packages in one file and does not encode
these groups as extras:

| Purpose | Relevant packages |
|---|---|
| FastAPI serving and persistence | `fastapi`, `uvicorn`, `python-multipart`, `pymongo` |
| AI serving/classification | `torch`, `torchvision`, `numpy`, `Pillow`, `scikit-learn`, `matplotlib` |
| Dataset/research/evaluation | `opencv-python`, `anomalib`, `pandas`, `matplotlib`, `scikit-learn` |
| Notebook work | `ipykernel` |
| Frontend runtime | None; static HTML/CSS/JavaScript |
| Frontend tests | Node.js built-in test runner; no project npm dependencies |

Some packages serve more than one path. `requirements.txt` should be treated as
the repository's current broad environment list, not a minimal serving-only
specification or verified cross-platform lock. No dependencies were installed
or changed for these docs.

## Python environment preparation

After aligning package sources and CPU PyTorch wheels with team policy, a local
Windows environment can be prepared with:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

These commands describe setup; they were not run during Phase 9.3. The wrappers
resolve Python using this order: `INSPECTRA_PYTHON`, active virtual environment,
repository `.venv`, then an available Python launcher/executable compatible
with Python 3.13+. A personal absolute path is not built into the scripts.

## Configuration and precedence

The root `.env.example` is a safe starting reference. Copy it locally to
`.env`; `.env` is ignored by Git. The startup wrappers explicitly parse an
allowlisted, single-line `KEY=value` format. They do not source/evaluate shell
code, perform variable expansion, or log configured secrets.

The backend and Windows wrappers use the same precedence:

1. Values already present in the wrapper process environment.
2. Values from the selected `.env` file for variables not already set.
3. Documented safe defaults for unset settings.

`INSPECTRA_ENV_FILE` selects a different file; relative paths are resolved
from the repository root. An explicitly selected empty, missing, or unreadable
file is an error. Duplicate keys and unknown keys are rejected. Direct
`uvicorn backend.main:app` loads the same selected `.env` file and validates
it before constructing the app. Environment-file values are literal: quotes
may wrap a value, but shell expansion and execution are not supported. Invalid
explicit values fail rather than falling back to defaults. Relative artifact,
dataset, prediction, and bank paths are resolved from the repository root.

Use `python -m backend.config` to print local effective-setting diagnostics.
The report shows value sources and artifact-directory presence, redacts the
MongoDB URI, and does not verify or authorize artifacts, initialize models, or
connect to MongoDB.

| Variable | Backend source default | Notes |
|---|---|---|
| `APP_HOST` | `0.0.0.0` | Wrapper default is `localhost`; direct source default is unchanged. |
| `APP_PORT` | `8000` | Wrapper validates 1–65535. |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated origins; must include the actual browser origin. |
| `MAX_UPLOAD_SIZE_MB` | `10` | Backend limit is this value × 1,048,576 bytes. |
| `INSPECTRA_EXACT_KNN_ARTIFACT_DIR` | `<repo>/artifacts/production/mvtec_ad_candidate_20261126T153603Z` | Canonical Exact-kNN bundle directory. Relative paths use the repository root. `MVTEC_PIPELINE_ARTIFACT_DIR` remains a compatible legacy alias; conflicting values at equal precedence fail. |
| `INSPECTRA_LOCALIZATION_METHOD` | `disabled` | Production should explicitly set `raw_patchcore` to enable the approved PatchCore maps for DEFECT results. It never affects image decisions. `disabled` retains legacy DEFECT visualization behavior for compatibility. |
| `PATCHCORE_LOCALIZATION_ARTIFACT_DIR` | `<repo>/artifacts/production/patchcore_localization` | Raw PatchCore bundle directory. Missing/incompatible bundle degrades localization only; Exact-kNN remains available. |
| `PREDICTIONS_DIR` | `<repo>/artifacts/predictions` | Local per-prediction files; Raw PatchCore successes retain a float32 score map. |

For the production Compose profile, set `INSPECTRA_LOCALIZATION_METHOD=raw_patchcore` in the protected runtime environment and set `INSPECTRA_PATCHCORE_HOST_PATH` to the verified frozen bundle on EBS. Compose mounts that host directory read-only at `/opt/inspectra/artifacts/raw-patchcore` and sets `PATCHCORE_LOCALIZATION_ARTIFACT_DIR` to that container path. Do not treat the sample value or a mounted directory alone as proof of readiness; the health payload must report `method=raw_patchcore`, `configured=true`, `pair_compatible=true`, and localization ready before production acceptance. A missing or incompatible bundle remains a degraded localization state and must never be relabeled as a successful Raw PatchCore map.
| `MONGODB_URI` | `mongodb://localhost:27017` | Never put shared/production credentials in committed files. |
| `MONGODB_DATABASE` | `industrial_anomaly_detection` | Direct backend default. `.env.example` uses `industrial_anomaly_detection_dev`. |
| `MONGODB_COLLECTION` | `detections` | Detection history collection. |
| `MONGODB_TIMEOUT_MS` | `2000` | Server selection timeout. |
| `BANK_DIR` | `<repo>/artifacts/dinov2_knn/banks` | Legacy detector setting only; not a fallback for the production pipeline. |
| `INSPECTRA_PYTHON` | Auto-detected | Wrapper override; Python 3.13+. |
| `INSPECTRA_FRONTEND_HOST` | `localhost` | Static server bind host. |
| `INSPECTRA_FRONTEND_PORT` | `5173` | Static server port. |

Changing from the direct default database to the `.env.example` development
database does not migrate or copy historical records. Prediction images remain
in the configured filesystem directory, so database and file retention must
be considered together.

## Startup and preflight

From PowerShell, run each command in its own terminal:

```powershell
.\scripts\start_backend.ps1
.\scripts\start_frontend.ps1
```

Preflight without starting services:

```powershell
.\scripts\start_backend.ps1 -CheckOnly
.\scripts\start_frontend.ps1 -CheckOnly
.\scripts\start_backend.ps1 -CheckOnly -FullVerify
```

For a non-default backend port, set `APP_PORT` before starting the backend and
then update **System status → Backend API address** in the frontend. The
browser API URL remains stored at localStorage key
`industrialVisionApiBaseUrl`; the frontend wrapper does not add another API
URL setting. Ensure CORS allows the browser's frontend origin.

The equivalent POSIX scripts are `scripts/start_backend.sh` and
`scripts/start_frontend.sh`, invoked using `sh`. They are implemented but were
not executed in the Phase 9.2 Windows sandbox because Git Bash failed at process
initialization. Treat POSIX runtime support as unverified.

The wrappers do not start or stop MongoDB. Stop services started in a terminal
with Ctrl+C. They do not enable Uvicorn reload by default.

## MongoDB and prediction storage

The backend connects with `MONGODB_URI`, `MONGODB_DATABASE`, and
`MONGODB_COLLECTION`; default database is `industrial_anomaly_detection`,
while `.env.example` proposes a separate local development database named
`industrial_anomaly_detection_dev`. `PREDICTIONS_DIR` stores one directory per
prediction. Legacy inspections may contain `input.png`, an Exact-kNN
`heatmap.png`, `overlay.png`, and `result.json`. In Raw PatchCore mode, GOOD
and unsuccessful-localization records contain no heatmap/overlay placeholders;
successful DEFECT results also retain the unnormalized float32 320×320 map as
`localization_map.npy` (`allow_pickle=False`) for quantitative use. MongoDB
stores only scalar localization metadata and artifact URLs/path references,
never image binaries or anomaly arrays. There is no GridFS integration.

The Raw PatchCore PNG uses per-map min/max normalization with the Matplotlib
`inferno` colormap for display only, Lanczos resizing of the stored RGB input
to 320×320, and 45% heatmap opacity. Display colors are not probabilities; the
raw float map is kept separately. PatchCore pixel threshold is distinct from
the Exact-kNN image threshold. With localization disabled, the existing
Exact-kNN heatmap remains the legacy visualization and is never labeled
PatchCore.

Back up the database and corresponding prediction directories together if
history must retain its images. No application-managed backup or migration is
provided. No MongoDB records were accessed or changed in Phase 9.3.

## Destructive integration-test safeguards

The Mongo integration and real-inference integration suites perform writes and
deletions, including dropping their unique test database during teardown. They
skip unless all local guards are set:

```text
INSPECTRA_ENABLE_DESTRUCTIVE_MONGO_TESTS=1
INSPECTRA_TEST_MONGODB_URI=<dedicated disposable MongoDB endpoint>
INSPECTRA_TEST_MONGODB_DISPOSABLE=I_CONFIRM_THIS_MONGODB_TARGET_IS_DISPOSABLE
```

Remote endpoints additionally require:

```text
INSPECTRA_ALLOW_REMOTE_TEST_MONGODB=1
```

Each test invocation generates a unique `inspectra_test_<uuid>` database and
the inference E2E suite uses temporary prediction storage. These guards do
not prove that a target is disposable: a human must independently confirm the
endpoint belongs to a database instance dedicated to destructive testing.
Never inherit the regular `MONGODB_URI` as the test URI or run against a
shared/production database. Phase 9.3 does not set these variables or run live
integration tests.

Mocked backend tests and the synthetic runtime-safety tests do not require a
live MongoDB target. Suggested commands, when review authorizes regression
testing, are in [team handover](team-handover.md).
