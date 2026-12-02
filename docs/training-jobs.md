# Persistent local training jobs

`mvtec_system.training_jobs` adds a local persistent queue around the existing `WorkerSupervisor`. It does not implement model construction, candidate verification, deployment, or remote authentication. The manager delegates those responsibilities to the accepted worker and orchestrator.

## Storage and scope

`TrainingJobRepository` stores jobs and attempt history in a dedicated SQLite file. It enables foreign keys, uses WAL journaling, `synchronous=FULL`, parameterized statements, `BEGIN IMMEDIATE` for queue claims, and a bounded busy timeout. Unsupported schema versions fail closed; the database is never silently reset. These settings provide SQLite's local transaction guarantees, not a claim of survival under every sudden power-loss or storage-controller failure. Keep the database, WAL and SHM files on trusted local storage protected by OS ACLs. Network shares and multi-host dispatch are unsupported.

The default policy permits 10 queued jobs, one active worker in a namespace, and at most 3 explicit attempts per job. These are conservative operating defaults, not measured capacity guarantees. FIFO is based on a durable namespace sequence and job ID tie-breaker. Separate manager processes use SQLite transactions to claim a queue item once; the existing worker namespace mutex remains the process-level execution boundary.

## Authorization, identity and idempotency

The service accepts a trusted `AuthorizationContext` minted by local service composition. The CLI uses `local_operator_context`, scoped to one principal and namespace. Principal identity is never read from the job payload. This boundary assumes the local operator can access the CLI and its configuration; it is not suitable as a public API authentication mechanism. Job reads, listing, cancellation and retry are principal-scoped.

Submission idempotency is unique by namespace, principal and idempotency key. An identical canonical request returns the existing job; a different request with that key returns `IDEMPOTENCY_CONFLICT`. A new key creates a separate intentional job. Retry is an explicit operation on an unsuccessful, resolved job; it retains earlier attempts and does not automatically retry after restart.

Canonical request identity includes the managed import and validation IDs, current import-content and manifest identities, DatasetSpec fingerprint, validation policy identity, and normalized training configuration. The request is checked at submission, checked again before dispatch, and checked again by the worker before model execution. No browser-provided filesystem path is accepted.

## Dispatch, state and recovery

Job states are `QUEUED`, `STARTING`, `RUNNING`, `CANCEL_REQUESTED`, `SUCCEEDED`, `FAILED`, `CANCELLED`, `TIMED_OUT`, `INTERRUPTED`, and `UNRESOLVED`. Each explicit execution creates a separate attempt with a generated worker execution ID. Before the supervisor is called, SQLite records the attempt, worker ID, canonical request identity and dispatcher process identity. The worker launch API accepts this preallocated ID, closing the association gap between launch and database update. If launch outcome cannot be established, the job is unresolved and is not relaunched automatically.

`SUCCEEDED` is recorded only after `WorkerSupervisor.inspect` verifies the request-bound result, candidate receipt, Exact-kNN and Raw PatchCore bundles, pair compatibility, and `deployment_authorized=false`. A database state flag or candidate directory alone is never accepted. A later integrity failure leaves historical job success intact and marks the attempt's `candidate_integrity` as `invalid_or_unavailable`.

Queued cancellation is a conditional database transition and prevents dispatch. Running cancellation persists `CANCEL_REQUESTED` and signals only the associated owned worker through the supervisor handle or its checked stop interface. A force-stopped worker may remain `UNRESOLVED`; explicit reconciliation is required before namespace reuse. Retry is operator initiated, limited to resolved unsuccessful terminal outcomes and configured attempt count. Stale inputs, successful jobs, and unresolved execution ownership are not retryable.

`TrainingJobManager.recover(context)` reconciles durable job attempts by calling `WorkerSupervisor.reconcile`. It does not retry training, delete staging, or infer success from exit status. A `LAUNCHING` record without a worker execution directory is only resolved as not-started after the recorded dispatcher process identity is confirmed stopped; otherwise it remains unresolved.

## Local CLI

Use the explicit supported interpreter and trusted local paths:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
$python = "<Python-3.13-interpreter>"
$common = @(
  "--database", "<local-job-storage>\jobs.sqlite",
  "--worker-root", "<local-worker-storage>",
  "--managed-root", "<managed-import-storage>",
  "--torch-hub-cache", "<pinned-DINOv2-cache>",
  "--python", $python,
  "--protected-root", "<protected-dataset-or-artifact-root>"
)
& $python scripts/manage_training_jobs.py @common submit `
  --import-id <managed-import-id> --validation-id <validation-id> `
  --idempotency-key <operator-generated-key>
& $python scripts/manage_training_jobs.py @common list
& $python scripts/manage_training_jobs.py @common dispatch
& $python scripts/manage_training_jobs.py @common status <job-id>
& $python scripts/manage_training_jobs.py @common cancel <job-id>
& $python scripts/manage_training_jobs.py @common retry <job-id>
& $python scripts/manage_training_jobs.py @common reconcile
```

`submit` persists and returns without starting training. `dispatch` is a bounded attached `run-next` operation; its supervisor remains alive while the child is owned and monitored. It requests cooperative stop at the configured wait bound and reports actual state. Use one trusted dispatcher per namespace. The CLI opens no network listener. Job database paths must be outside the repository, managed imports, worker storage and protected roots.

## Task 3.6 progress handoff

Attempt records expose the worker execution ID, latest verified stage (from the current worker receipt), UTC start/update/completion timestamps, terminal result or safe error code, and event sequence field. The worker's JSONL event stream has monotonically increasing per-execution sequence numbers; consumers can use that sequence as a cursor after reading and validating event identity. This task does not aggregate percentages, stream logs, or expose SSE/WebSocket endpoints. Task 3.6 should add bounded event polling and progress authorization without treating a stage name as a percentage.

The existing supervisor is verified on Windows only. The job manager does not add POSIX support, a distributed queue, public authentication, automatic retries, model registration, or deployment authorization.
