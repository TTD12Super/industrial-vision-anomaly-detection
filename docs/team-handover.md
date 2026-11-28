# Inspectra Team Handover Checklist

This checklist is for an incoming developer after the owning team has reviewed,
committed, and pushed the intended project changes. At Phase 9.3, this
repository still contains substantial staged, unstaged, and untracked changes;
do not assume the current working tree has been published or that every change
belongs to the documentation author.

## New team member sequence

1. **Get the approved revision.** Clone the repository after the team has
   committed/pushed the approved source and documentation. Select the branch
   designated by the team. Do not base work on an uncommitted workstation
   snapshot.
2. **Prepare the environment.** Use the recorded Windows/Python 3.13 CPU
   environment as the verified reference. Select the team's approved Python
   and PyTorch wheel sources; `requirements.txt` is unpinned and Linux/macOS
   compatibility is unverified. See [environment setup](environment.md).
3. **Obtain the frozen candidate.** Request the complete
   `mvtec_ad_candidate_20261126T153603Z` directory from a team-approved
   transfer location. The repository does not publish an artifact URL.
4. **Prepare the offline model cache.** Obtain the exact DINOv2 repository
   revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` and the matching
   `dinov2_vitb14_pretrain.pth` checkpoint by an approved method. Do not assume
   startup downloads it.
5. **Verify the artifacts.** Run full manifest/file SHA-256 verification and a
   local cache presence check before serving. Keep the verification output
   with the team's handoff evidence.
6. **Configure local settings.** Copy `.env.example` to `.env`, review its
   MongoDB development database name, local prediction directory, ports and
   candidate path. Add credentials only to the ignored local file or a
   protected process environment; never commit them.
7. **Prepare MongoDB.** Start the MongoDB instance designated for local
   development using the team's approved procedure. The application does not
   launch or manage MongoDB. Do not point tests at a shared database.
8. **Run no-start preflight.** Run backend and frontend `-CheckOnly` commands.
   If the candidate was transferred, verify its explicit configured path.
9. **Start the backend.** In one terminal, run `scripts/start_backend.ps1`.
   Confirm `/api/health` reports HTTP 200, database connected, and AI ready.
   A 503 degraded response means at least one readiness dependency is not
   ready; inspect the public health fields.
10. **Start the frontend.** In another terminal, run
    `scripts/start_frontend.ps1` and open `http://localhost:5173`. The browser
    API base defaults to `http://localhost:8000`.
11. **Run source tests safely.** Execute frontend tests and the mocked/unit
    suites before considering any live integration tests. Mongo integration
    tests require a human-confirmed disposable database target and can drop
    that test database at teardown.
12. **Smoke test only with authorization.** A `POST /api/detect` creates
    prediction files and can create a MongoDB history record. Use a designated
    development environment and an approved sample only when creation of those
    records has been authorized. Correlate the response, history record, and
    PNG files; do not infer general model performance from a few examples.
13. **Stop services.** Send Ctrl+C in the terminals that started the backend
    and frontend. The startup wrappers do not stop MongoDB or any unrelated
    process.
14. **Record evidence.** Record candidate manifest identity, effective
    non-secret configuration, test results, and any user-visible issues.
    Never include credentials or a full private MongoDB URI.

## Startup and test commands

```powershell
.\scripts\start_backend.ps1 -CheckOnly
.\scripts\start_frontend.ps1 -CheckOnly
.\scripts\start_backend.ps1 -CheckOnly -FullVerify
.\scripts\start_backend.ps1
.\scripts\start_frontend.ps1
```

Source-level tests that do not require a live MongoDB test target:

```powershell
$env:PYTHONPATH = "src;$env:PYTHONPATH"
python -B -m unittest discover -s tests/unit -t .
python -B -m unittest discover -s backend/tests -t .
node --test frontend/tests/*.test.mjs
```

The following environment values enable destructive Mongo tests and must not
be copied into a shared `.env.example`:

```text
INSPECTRA_ENABLE_DESTRUCTIVE_MONGO_TESTS=1
INSPECTRA_TEST_MONGODB_URI=<dedicated disposable target>
INSPECTRA_TEST_MONGODB_DISPOSABLE=I_CONFIRM_THIS_MONGODB_TARGET_IS_DISPOSABLE
INSPECTRA_ALLOW_REMOTE_TEST_MONGODB=1  # only for an explicitly approved remote test instance
```

Enabling these values is an operator decision. The generated unique database
name is not proof that the server is disposable. Never point these tests at
shared or production data.

## Files not intended for ordinary Git commits

Review existing ignore rules and team policy before adding any generated or
local files. These are ordinarily local/large/sensitive:

- `.env`, credentials, tokens, private service addresses.
- Python bytecode and `__pycache__` directories.
- Raw/preprocessed datasets, masks, and dataset inventories containing local
  paths.
- Production candidates, feature banks, classifier/calibration/threshold
  artifacts, and DINOv2 model caches.
- Generated predictions, uploaded images, heatmaps, overlays, and MongoDB
  data/WiredTiger journals.
- Large temporary experiment outputs and local logs.

Do not infer from this list that a file currently in Git is safe to remove or
untrack. Review ownership/provenance and preserve user data before any future
Git-finalization work.

## Handover limitations

- Artifact transfer storage has not been selected or approved.
- Python 3.13.15 on Windows 11 with CPU PyTorch is the observed runtime;
  POSIX wrappers are implemented but runtime checks were blocked, and macOS is
  unverified.
- The classifier's 100% score is for known MVTec categories and is separate
  from anomaly detection. Real-world UNKNOWN rejection is not experimentally
  validated.
- The automated Phase 7 browser report remains BLOCKED; the manual E2E
  reconciliation remains PARTIAL.
- No authentication, public deployment, or service-level hardening is
  established by these docs.
