# Phase 7.1 — Manual E2E Evidence Reconciliation

**Conclusion: PARTIAL.** The user's manual checklist and terminal observations are recorded as **USER-REPORTED PASS**. Filesystem artifacts for the four supplied IDs and the frozen candidate integrity are independently verified. MongoDB records, live API responses, process-time configuration, and screenshots from the manual session remain unverified because the relevant runtime/evidence was unavailable. No phase was rerun and no inference request was made.

## A. User-reported manual checklist

The user reports that all 25/25 checklist items passed, covering startup, upload without category selection, bottle/carpet/hazelnut classification, confidence and score display, normal/defective outcomes, heatmaps/overlays, history/detail, invalid upload, batch, controlled UNKNOWN, and controlled backend-unavailable behavior. These remain **USER-REPORTED PASS**; no manual screenshots or browser network records were supplied for independent UI verification.

## B. User-provided backend terminal evidence

The pasted summary reports HTTP 200 for health, categories, docs, OpenAPI, five detect POSTs, history, detail, input, heatmap, and overlay requests. It provides four IDs:

- `61ec182f6e0049dfa802c73c21e4fca3`
- `42809e3d2a204b69a62154bcf2d2bfb1`
- `2751a4625c224285bfbfd889402e27aa`
- `94e40e47c3de457d91d59a6dbe5e4ecf`

No raw terminal log file was included; these HTTP results are **USER-REPORTED PASS**, not independently checked. Four IDs are supplied for five POSTs. I have not inferred a fifth ID.

## C. Database and storage configuration

Source inspection (`backend/config.py`, `backend/database/mongodb.py`, `backend/dependencies.py`, and `backend/storage/file_storage.py`) confirms:

- Mongo settings are read from process environment variables `MONGODB_URI`, `MONGODB_DATABASE`, and `MONGODB_COLLECTION`; defaults are `mongodb://localhost:27017`, `industrial_anomaly_detection`, and `detections`.
- `PREDICTIONS_DIR` overrides the prediction root; the default is `<repository>/artifacts/predictions`. Each prediction directory contains `input.png`, `heatmap.png`, `overlay.png`, and `result.json`.
- `MVTEC_PIPELINE_ARTIFACT_DIR` overrides the pipeline candidate path. The supplied manual command sets this to the frozen candidate and runs Uvicorn on `0.0.0.0:8000`, with `PYTHONPATH=src` and `PYTHONDONTWRITEBYTECODE=1`.
- The pasted startup command does not set `MONGODB_URI`, `MONGODB_DATABASE`, `MONGODB_COLLECTION`, or `PREDICTIONS_DIR`. If they were absent from the inherited PowerShell environment, the source defaults apply. The command alone does not establish that they were absent.
- Backend source contains no dotenv loader, and no `.env` file was found in the repository paths searched. No secrets or environment values were printed.

**Likely storage root:** all four supplied IDs have matching folders and `result.json` files directly under `artifacts/predictions/`, supporting that this default root was used for these outputs. This is **EVIDENCE-SUPPORTED**, not process-environment proof.

**Effective Mongo target during manual testing:** **NOT VERIFIED / BLOCKED**. The pasted command omits Mongo settings, but inherited environment values are unknown. The earlier Phase 7 runner's isolated database is a different run and is not attributed to the manual session.

At audit time no listener was present on ports 8000, 27017, 27018, or 27019. Accordingly, no API GET or Mongo query was attempted. I did not start MongoDB or another service. To finish the database portion, start or expose the same MongoDB instance used for the manual run using the user's normal procedure, then perform read-only record lookups; do not substitute a newly created database.

## D. Supplied detection IDs and record verification

For all four supplied IDs, local filesystem checks found a `result.json` whose `prediction_id` equals the directory/ID. The metadata provides category, confidence, anomaly score, threshold, decision, and processing time:

| ID (short) | Metadata category | Confidence | Score / threshold | Decision | Processing time | Local metadata/artifacts |
|---|---|---:|---:|---|---:|---|
| `61ec182f…e4fca3` | bottle | 0.993808 | 0.959830 / 0.687756 | DEFECT | 1309 ms | EVIDENCE-SUPPORTED PASS |
| `42809e3d…d2bfb1` | bottle | 0.999815 | 0.479759 / 0.687756 | GOOD | 1296 ms | EVIDENCE-SUPPORTED PASS |
| `2751a462…4027aa` | carpet | 0.999735 | 1.148521 / 0.766435 | DEFECT | 1433 ms | EVIDENCE-SUPPORTED PASS |
| `94e40e47…5e4ecf` | hazelnut | 0.999972 | 1.026663 / 0.852882 | DEFECT | 1911 ms | EVIDENCE-SUPPORTED PASS |

Local `result.json` does not contain a timestamp, database identifier, pipeline manifest identity, or filesystem-root setting. The detection API schema supports `created_at`, but the Mongo-backed detail response was unavailable. Thus database record existence, timestamp, DB/API metadata agreement, request-to-record correlation, and active candidate identity for the manual process are **NOT VERIFIED / BLOCKED**. No fifth request ID or record was guessed.

## E. Stored image artifacts

Under each of the four ID-specific directories, `input.png`, `heatmap.png`, and `overlay.png` exist. All 12 passed Pillow image verification as RGB PNGs and are colocated with the matching `result.json`:

- Inputs: two 900×900 and two 1024×1024 files.
- Heatmaps and overlays: all 256×256.

This is an **EVIDENCE-SUPPORTED PASS** for existence, file format/readability, and same-ID directory placement. The images were not displayed, so visual correspondence to the respective manual browser screen was not verified. API artifact URL responses were not independently fetched. File hashes are in `prediction_artifact_checks.json`.

## F. Screenshot evidence

**NOT AVAILABLE** for independent review. The prior Phase 7 report's screenshot directory contains zero files; no manual screenshots were attached in the materials accessible for this reconciliation. The user's statement that screenshots were captured remains USER-REPORTED.

## G. Candidate integrity

The current frozen candidate was checked against the expected manifest SHA-256 `3ad11213e92beaef35ab7d384dc2edb9cea4eb18732ce9b9a9255bd907f5218d`. Manifest status is `complete`; **43/43 files passed** existence, size, and SHA-256 checks. This independently verifies current candidate contents, including classifier, class mapping, calibration, image/pixel thresholds, and all feature banks. It does not independently prove which candidate path the manual backend process loaded. Full results are in `candidate_hash_verification.json`.

## H. Git and tracked bytecode

- Branch: `lam-khang`.
- HEAD: `8454a02e8e5a78f19201bc2bffb8a5e93e7ad91e`.
- Opening and closing status snapshots match; this audit made no source, artifact, dataset, or database changes. Only this new report directory was written.
- Current inventory: **17 modified tracked `.pyc` files**, all matching the `.gitignore` rule `**/__pycache__/`. Because they are tracked, the ignore rule does not remove them from Git status. They were already present when this reconciliation began and were not restored, deleted, or untracked.
- The previous Phase 7 Manual E2E report counted 16; this read-only inventory finds 17. The 17 paths and tracking/ignore results are in `tracked_bytecode_inventory.json`. Their provenance is unknown; no cleanup is proposed for this phase.

## I. Remaining limitations

1. No live API or MongoDB connection was available, so record lookup and public-detail/API correlation are blocked.
2. Manual terminal evidence is a pasted summary, not raw logs or saved request/response data.
3. Database name/host and process-time overrides cannot be established from the supplied launch command alone.
4. Storage root is strongly supported by the four ID-specific folders but not tied to the stopped backend process environment.
5. No screenshots were available; no UI visual verification was done here.
6. Four IDs were provided for five reported detect POSTs; the fifth remains unspecified.
7. The earlier automated Phase 7 report remains **BLOCKED** and is not replaced or relabeled by this manual reconciliation.

## J. Phase 7 conclusion

Manual test outcomes remain **USER-REPORTED PASS**. Independent filesystem evidence supports four prediction metadata files and all twelve readable image artifacts under the default storage root; current candidate integrity is independently verified. MongoDB record/API consistency and screenshot/UI claims remain unverified. Overall Phase 7 manual evidence reconciliation is **PARTIAL**, not a full independent PASS. No Phase 8 work was started.

## New files in this report directory

- `phase7_1_evidence_reconciliation_report.md`
- `candidate_hash_verification.json`
- `prediction_artifact_checks.json`
- `user_provided_terminal_claims.json`
- `screenshot_evidence_inventory.json`
- `tracked_bytecode_inventory.json`
- Git before/after snapshots and `git_integrity.json`
