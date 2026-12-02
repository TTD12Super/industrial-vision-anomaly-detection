# Managed training orchestration

Inspectra's local synchronous orchestrator consumes only a completed managed import with a current full-validation receipt. It revalidates import bytes, DatasetSpec identity, category mapping, profile, validation policy and training eligibility before loading the frozen encoder. Callers cannot provide an arbitrary dataset path or grant eligibility with a Boolean.

## Execution flow

The orchestrator constructs the existing `TrainingSpec`, performs per-run RAM and disk preflight, loads the pinned CPU DINOv2 ViT-B/14 cache in offline mode, and calls the existing deterministic `prepare_training` implementation. Training and validation membership comes only from normal `train/good` files. For `labeled_evaluation`, test images and masks remain validation metadata and are excluded from classifier fitting, Exact-kNN bank construction, and threshold calibration.

It then builds the generic Exact-kNN bundle and Raw PatchCore bundle from the same preparation output, verifies both independently, checks their shared dataset, split, category and encoder identities, rechecks managed input currentness, writes a versioned candidate receipt, and promotes the completed directory on the same Windows filesystem. PatchCore reads original source images using its independent 320px preprocessing path; it does not resize the 256px decision image.

Single-category mode records trusted category assignment requirements and does not fit a classifier or report classifier confidence. Binary mode uses the explicit binary Logistic Regression representation. Multiclass mode retains the existing multiclass representation. The existing image decision and localization algorithms and calibration policies are reused unchanged.

## Candidate and authorization state

The candidate output contains separate `exact_knn/` and `raw_patchcore/` bundles, independent verifier receipts, pair-compatibility evidence, classifier serialization parity where a classifier exists, resource observations, normal train/validation membership with hashes, and `candidate_receipt.json`. A complete receipt means the technical candidate construction and verification finished. It does not claim model accuracy, evaluation completion, activation, or deployment readiness. Generic output bundles keep deployment authorization false.

Failed executions remain under the execution-specific `.staging/` directory with a failure receipt. The orchestrator does not delete unrelated or stale staging, overwrite completed candidates, activate models, or change the frozen runtime. A source mutation is caught by existing training source-hash checks and the final currentness gate; no successful candidate is promoted when currentness changes.

## Local CLI

Use the supported Python environment and explicit managed identifiers:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
python scripts/train_managed_dataset.py `
  --managed-root <managed-storage> `
  --import-id <completed-import-id> `
  --validation-id <current-validation-id> `
  --candidate-root <new-output-root-outside-repository> `
  --torch-hub-cache <pinned-dinov2-cache> `
  --protected-root <protected-dataset-or-artifact-root> `
  --protected-root <another-protected-root>
```

Repeat `--protected-root` for every protected dataset and artifact location. The CLI is offline and CPU-only, does not connect to MongoDB or start application services, and returns a nonzero exit code when validation, resource preflight, training, bundle verification, or promotion fails. `--output-json`, when used, must be a new path outside the repository, managed/candidate storage, and all protected roots.

The default validation policy is currently tied to the existing 0.30 category-local validation split and seed 42. An incompatible policy is rejected rather than silently treated as equivalent. Resource estimates and system-memory readings are per execution; they are not a host-wide reservation or a continuous peak-RSS measurement. Operators should run one training execution at a time on the supported Windows CPU environment and leave adequate memory and disk headroom.

The stage callback is synchronous and optional. It receives bounded stage-boundary events, not fabricated percentage progress. Callback exceptions are reported as warnings and do not abort training. The local worker described below runs this same orchestrator in a separate Windows process. Task 3.5 provides a separate SQLite-backed local job queue with idempotent submission, explicit retry, cancellation, and restart reconciliation; see `docs/training-jobs.md`. The orchestration layer remains responsible for one execution and candidate publication. Public training APIs, automatic retry scheduling and backoff, evaluation, model registry, activation, and rollback remain future tasks. This local orchestrator is not a public upload or training API.

## Isolated Windows worker

`mvtec_system.training_worker.WorkerSupervisor` launches one child process for a managed import and validation receipt. The parent performs request and resource checks, starts the child with the configured Python executable, assigns it to a kill-on-close Windows Job Object, and only then releases the child's start handshake. The parent does not initialize the encoder or fit a model. The child independently rechecks current validation identity and executes `TrainingOrchestrator`; a caller receives a handle before orchestration finishes.

The versioned JSON request contains generated import, validation, and worker IDs; input and validation fingerprints; the typed training configuration; a local-operator authorization marker; and `deployment_authorized: false`. Trusted filesystem roots and the worker mutex name are held in a separate local bootstrap record. Requests reject duplicate JSON keys, unexpected fields, path-bearing training output settings, unsupported encoder profiles, malformed IDs, and fingerprint mismatches.

Each configured worker root is a concurrency namespace. A Windows named mutex prevents two independent supervisors using that same root from running simultaneously. The child owns the mutex while executing; the parent retains an owned Job Object so unexpected parent termination closes the job and terminates the child. This is not a host-wide reservation across different worker roots or other programs. If old process identity or candidate state cannot be verified after restart, the run is marked `UNRESOLVED` and blocks a new launch until separately reconciled. The worker does not automatically retry or provide request idempotency.

Execution states are `STARTING`, `RUNNING`, `STOPPING`, `SUCCEEDED`, `FAILED`, `TIMED_OUT`, `INTERRUPTED`, and `UNRESOLVED`. The parent verifies the request-associated candidate receipt, both generic bundle manifests, pair compatibility, provenance identities, and false deployment authorization before it records success. A zero exit code alone does not establish success. Incomplete staging and ambiguous termination evidence are retained for review.

Stage events use bounded JSON Lines storage with monotonically increasing sequence numbers and worker identity. The parent samples Windows process working set, candidate output size, and system free resources. Working-set limits are sampled soft limits that request cooperative stop and may require forced termination after a grace period; they are not continuous peak-RSS measurements. An optional Job Object process-memory ceiling is an OS-enforced process limit. Disk usage is preflighted and polled; it is not a hard disk quota. The worker writes structured result diagnostics and discards ordinary child stdout/stderr, so console output is not treated as trusted stage progress.

Stop requests are observed by the orchestrator at completed stage boundaries. Candidate publication is non-interruptible once it begins. If cooperative stop does not finish within the grace period, the supervisor terminates the owned job and reports `UNRESOLVED` unless it independently verifies a completed candidate. A valid candidate published before the stop takes effect is retained.

The local CLI supports attached execution, receipt inspection, stop requests, and explicit stopped-worker reconciliation:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
python scripts/run_training_worker.py run `
  --worker-root <dedicated-worker-root> `
  --managed-root <managed-storage> `
  --torch-hub-cache <pinned-dinov2-cache> `
  --protected-root <protected-dataset-or-artifact-root> `
  --import-id <completed-import-id> `
  --validation-id <current-validation-id> `
  --python <explicit-python-executable> `
  --cpu-threads 2 `
  --batch-size 2
python scripts/run_training_worker.py inspect --worker-root <dedicated-worker-root> --execution-id <worker-id>
python scripts/run_training_worker.py events --worker-root <dedicated-worker-root> --execution-id <worker-id>
python scripts/run_training_worker.py stop --worker-root <dedicated-worker-root> --execution-id <worker-id>
python scripts/run_training_worker.py wait --worker-root <dedicated-worker-root> --execution-id <worker-id> --timeout 30
python scripts/run_training_worker.py reconcile --worker-root <dedicated-worker-root> --execution-id <worker-id>
```

`reconcile` takes the namespace mutex and refuses to act while the recorded worker or supervisor identity is alive or ambiguous. It validates the immutable request, result identity, historical final-input-currentness evidence, candidate receipt/provenance, both bundle manifests, and pair compatibility. It can persist a recovered terminal state without fabricating a child exit code, retrying work, deleting staging, or authorizing deployment. A recovered success records that current input identity was not rechecked at reconciliation time; any later use still requires current validation. Missing or malformed records and unverifiable candidate evidence remain unresolved for operator review. This is worker-level reconciliation, not a job queue or full restart policy.

`run` remains attached to its supervisor until terminal state and does not advertise detached execution. Keep the worker root separate from managed storage, the repository, dataset/artifact roots, and other worker namespaces; restrict it to a trusted local operator with operating-system ACLs. Missing memory or disk preflight fails before model loading. A candidate created by this worker is technically verified but remains unauthorized for deployment.

## Verification limits

Controlled Task 3.3 integration fixtures are derived from MVTec data and are software-integration evidence, not independent external benchmarks. Passing managed validation or building a candidate does not establish training quality or production deployment safety. Windows behavior is verified; POSIX candidate promotion is fail-closed and not verified. Managed storage assumes a trusted local operator and restrictive operating-system ACLs; no claim is made against a privileged concurrent filesystem actor.
