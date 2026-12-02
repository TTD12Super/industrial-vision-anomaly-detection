# Inspectra — Industrial Product Inspection

Inspectra's published demo uses the frozen 15-category MVTec AD candidate;
dataset discovery and training contracts support dynamic category inventories,
with model capability and deployment checks remaining separate. The serving
path combines a frozen DINOv2 encoder, a linear
product classifier and confidence router, exact patch k-nearest-neighbour
(kNN) scoring, a FastAPI service, local image artifacts, MongoDB history, and a
static browser interface.

## What it does

- Identifies a supported product category from an uploaded image; users do not
  need to select the category in the UI.
- Returns classifier confidence, an Exact-kNN anomaly score and calibrated
  GOOD/DEFECT decision, plus optional localization metadata and image links.
- Raw PatchCore localization is explicitly configurable for DEFECT results; it
  never changes classification, routing, or the Exact-kNN decision.
- Returns an explicit `unknown_product_category` result when classifier
  confidence falls below the configured 0.50 gate.
- Provides inspection history and category/score filtering.

The classifier evaluation is a closed-set MVTec result. It does not establish
reliable rejection of arbitrary real-world products or anomaly-detection
accuracy. See [evaluation results](docs/evaluation-results.md) for the exact
scope and evidence qualifiers.

## Frozen demo categories

`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`,
`metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, and
`zipper`.

## Architecture

```mermaid
flowchart LR
  U[Browser upload] --> API[FastAPI]
  API --> PRE[Preserve source; 256px decision path]
  PRE --> ENC[Shared frozen DINOv2]
  ENC --> CLS[Logistic Regression and confidence router]
  CLS -->|accepted category| BANK[Category feature bank]
  BANK --> KNN[Exact patch kNN; sole image decision]
  KNN -->|DEFECT and opt-in| PC[Independent 320px Raw PatchCore]
  KNN -->|GOOD, disabled, or UNKNOWN| STORE[Decision and available artifacts]
  PC --> STORE
  STORE --> DB[MongoDB history metadata]
  STORE --> UI[Browser result and history]
```

See [architecture](docs/architecture.md) for request order, storage behavior,
readiness, and error handling.

Raw PatchCore is disabled by default. Set `INSPECTRA_LOCALIZATION_METHOD` to
`raw_patchcore` to enable optional DEFECT localization; missing or failing
localization does not change a valid Exact-kNN decision. See
[environment](docs/environment.md), [artifact management](docs/artifact-management.md),
and the [consolidated evaluation](docs/evaluation-results.md).

## Repository map

| Path | Purpose |
|---|---|
| `backend/` | FastAPI routes, request schemas, MongoDB repository, local artifact storage, pipeline adapter |
| `frontend/` | Dependency-free HTML/CSS/JavaScript application |
| `src/mvtec_system/` | DINOv2, classification/router, exact-kNN anomaly pipeline, preprocessing and evaluation modules |
| `model/inference/` | Legacy single-category inference code; it is not a fallback for the unified production service |
| `scripts/` | Startup, artifact verification, dataset and research utilities |
| `artifacts/production/mvtec_ad_candidate_20261126T153603Z/` | Frozen versioned production candidate; large, local artifact files are not in ordinary Git history |
| `datasets/` | Local raw and preprocessed MVTec datasets; not committed |
| `reports/production/` | Phase reports and recorded evidence; historical reports are retained |
| `docs/` | Technical, environment, evaluation, artifact, troubleshooting and handover documentation |

## Prerequisites and setup

The observed working runtime is Windows 11, Python 3.13.15, CPU PyTorch
2.14.0, and the dependency versions listed in
[environment setup](docs/environment.md). The startup wrappers select Python
3.13 or newer, but only Python 3.13.15 on Windows was verified; a newer Python
version is not automatically known to be compatible. Linux and macOS startup
have not yet been runtime-verified.

The repository `requirements.txt` is unpinned and is not a portable lockfile.
Use the team's approved Python/PyTorch distribution and dependency source.
The existing environment can be reproduced conceptually as follows, after
confirming that environment policy and the project's CPU PyTorch build match:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

These setup commands were not run for the documentation phase. Do not commit
`.env`, credentials, datasets, model caches, production artifacts, or generated
prediction data.

## Production artifacts

The backend needs the complete, frozen candidate at
`artifacts/production/mvtec_ad_candidate_20261126T153603Z/` and the pinned
DINOv2 repository/checkpoint in the local Torch Hub cache. The candidate has
43 files, 2,828,849,670 bytes, and manifest SHA-256
`3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d`.
It has not been copied or promoted to the absent canonical directory. The
approved transfer location is still to be decided by the team; no download URL
is published here.

Use the explicit verification process in
[artifact management](docs/artifact-management.md) before operating a copy.
The regular startup check is lightweight metadata/size/cache preflight; it is
not a full SHA-256 check.

## Quick Start

1. Obtain the frozen candidate and pinned DINOv2 cache through a team-approved
   transfer method, then verify them.
2. Copy `.env.example` to `.env` and use a local development database name.
3. Start MongoDB using the team's approved local procedure.
4. In separate PowerShell terminals, run:

   ```powershell
   .\scripts\start_backend.ps1
   .\scripts\start_frontend.ps1
   ```

5. Open `http://localhost:5173`. The backend defaults to `http://localhost:8000`.
   Check `http://localhost:8000/api/health`; a ready service reports HTTP 200.

The backend script checks the versioned candidate, required model cache, and
runtime configuration before starting Uvicorn. It does not start MongoDB or
install packages. Startup and configuration details are in
[environment setup](docs/environment.md) and the
[backend guide](backend/README.md).

## API

The API exposes health, supported categories, single-image detection, history,
record details, deletion, and stored input/heatmap/overlay artifacts. Detection
uses multipart field `file`; an optional legacy `category` hint must agree with
the classifier result. A low-confidence result is returned as
`unknown_product_category` and is not saved as a completed detection.

The exact paths, parameters, fields, and status codes are documented in
[architecture and API behavior](docs/architecture.md). Interactive OpenAPI is
available at `http://localhost:8000/docs` while the backend is running.

## Evaluation summary

The frozen Phase 5 classifier/router evaluation correctly routed 1,725 of
1,725 known-category MVTec test images (100% accuracy, macro F1 1.0000).
Classification and routing averaged 310.71 ms per image on the recorded
Windows CPU environment; this is not full API anomaly-detection latency. The
test split had historical use in separate anomaly experiments. The Phase 7
manual E2E checklist is user-reported; independent database and screenshot
evidence remains partial. See [evaluation results](docs/evaluation-results.md)
before interpreting these numbers.

## Tests

Safe local source/unit checks (no live MongoDB target required):

```powershell
$env:PYTHONPATH = "src;$env:PYTHONPATH"
python -B -m unittest discover -s tests/unit -t .
python -B -m unittest discover -s backend/tests -t .
node --test frontend/tests/*.test.mjs
```

The Mongo integration and real-inference E2E tests are destructive to their
configured test database. They require the explicit safeguards documented in
[MongoDB and test safety](docs/environment.md); never target a shared or
production database. The live database suites were not run as part of Phase
9.3.

## Offline research and historical outputs

The repository also retains notebooks, `predict.py`, dataset preparation,
`scripts/run_production.py`, detector comparison tools, and historical
baseline/performance reports. These are offline workflows, separate from the
FastAPI serving path. The offline pipeline now includes exact-first
classification/anomaly orchestration, PatchCore and PaDiM localization
branches, and optional heatmap refinement; these options are not automatically
activated by FastAPI and do not replace its exact-kNN image decision. Dinomaly,
AnomalyCLIP, VisA, and nested-classifier results are separate exploratory
benchmarks, not production behavior or a new deployment guarantee. Some MVTec
anomaly comparisons used the official test split after it had informed earlier
method/resolution choices. See [evaluation evidence](docs/evaluation-results.md)
for their scope and limitations. Review each command before running it; research
commands may read datasets or write generated reports. The historical anomaly-
score report at `reports/final_report.md` is not the Phase 5
product-classification result.

Useful existing references include [`AI config/model.md`](<AI config/model.md>),
[`AI config/MULTI_DETECTOR_IMPLEMENTATION.md`](<AI config/MULTI_DETECTOR_IMPLEMENTATION.md>),
[`model/inference/README.md`](model/inference/README.md),
[`reports/baseline_reproduction/README.md`](reports/baseline_reproduction/README.md),
and [`reports/performance/README.md`](reports/performance/README.md).

## Known limitations

- The 0.50 confidence gate is part of the production router; real-world
  unsupported-product rejection has not been experimentally validated.
- The 100% Phase 5 result concerns category recognition of known MVTec test
  images, not defect detection or anomaly localization.
- Phase 7 automation remains BLOCKED; the separate manual evidence review is
  PARTIAL. Browser screenshots and manual-session MongoDB records lack
  independent verification.
- Windows CPU is the observed working environment. POSIX wrappers are present
  but were not runtime-verified; macOS is unverified.
- MongoDB and prediction PNG/JSON files are separate stores and require a
  coordinated backup/retention plan.
- The core inspection API has no general user authentication. An opt-in local
  training-management API is implemented, but its trusted service composition
  is not attached by the standard application startup and worker restart
  acceptance remains incomplete. Do not expose it as a public service.

## Technical documentation and team handover

- [Architecture and API](docs/architecture.md)
- [Product classification methodology](docs/product-classification.md)
- [Managed dataset validation](docs/dataset-validation.md)
- [Managed training orchestration](docs/training-orchestration.md)
- [Training management API and UI status](docs/training-management.md)
- [Evaluation evidence](docs/evaluation-results.md)
- [Environment and MongoDB test safety](docs/environment.md)
- [Artifacts and transfer](docs/artifact-management.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Team handover checklist](docs/team-handover.md)
- [Backend README](backend/README.md) · [Frontend README](frontend/README.md)

Current repository changes are not necessarily committed or pushed. Before a
new member clones this state, the team must review and publish the approved
changes and arrange artifact transfer separately.
