# Task 6.4.6 — Maintenance Quiescence Integration

## Authority boundary

The job and attempt remain `UNRESOLVED`. A maintenance certificate is a separate
disposition and does not prove that an execution was never launched, completed,
or succeeded. Training dispatch and retry continue to reject unresolved jobs.
Only the host safe-stop/release checks may use a certificate, and they must
revalidate it immediately before proceeding.

## Lock order

1. The host closes lifecycle admission and drains existing active leases.
2. Job observers and all `TrainingJobManager` operations use a shared
   `.inspectra-maintenance-writers.lock`; maintenance takes it exclusively.
3. Maintenance takes the worker namespace mutex.
4. It begins SQLite `BEGIN IMMEDIATE`, then snapshots job/attempt rows and
   collects process and storage evidence before committing the separate
   certificate row.

The order is lifecycle closure → observer/writer exclusion → namespace lock →
SQLite. Timeouts, lock failures and incomplete evidence refuse maintenance.
The host verifier runs only while the lifecycle is closed and active leases are
drained. It does not reopen admission.

## Evidence and invalidation

Linux issuance requires stable readable procfs, an unchanged boot ID, complete
process visibility, exact PID start identity, PID namespace, process group,
session and cgroup identity. A worker, descendant, unrecognized process in its
PID namespace (including one moved to another cgroup), or incomplete visibility
refuses issuance. Supervisor records are accepted only while the observer/writer
exclusion is held. Worker execution, request and candidate/result storage are
rechecked with no-follow path checks.

The certificate binds the job, attempt, worker execution, namespace, request
fingerprint, storage UUID and filesystem identity, process snapshot, and current
job/attempt state fingerprint. Revalidation rejects a changed boot, process
snapshot, filesystem snapshot, state fingerprint, identity, malformed digest,
or conflicting result/candidate data. Records and artifacts are never removed.

## Existing production limitations

Release G is not compatible with this maintenance path. Its Backend image does
not contain `verify_maintenance_quiescence.py`, and its safe-stop helper treats
every `UNRESOLVED` row as active. Historical process-owner records also lack the
new cgroup, PID-namespace, process-group and session identity fields; those
records cannot receive a certificate from this implementation and remain a
maintenance blocker. Case B is therefore still unresolved and cannot be made
safe through an absence check.

The new helper is included in the candidate Backend runtime image, and the
candidate host helper calls it through `docker exec`. Neither is installed on
production by this task. Task 6.4.7 must prepare the ordered host/source/image
bootstrap and rollback migration; it must keep the current helper and release
checkpoint until a compatible pair passes readiness. An older rollback image
cannot revalidate these certificates, so rollback must restore the prior
maintenance behavior and fail closed for unresolved records.

No production activation, Linux-host qualification, Release I publication, or
rollback qualification is claimed here.
