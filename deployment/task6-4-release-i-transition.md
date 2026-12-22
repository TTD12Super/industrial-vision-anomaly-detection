# Release G to Release I transition status

**Blocked before activation.** This procedure checks prerequisites and stops at
the first unsupported transition. It does not authorize a production change.

## Read-only operator preflight

Use an approved host session during the deployment window. Keep the Release G
services and schedules in their existing state. Run these checks without
printing the Compose environment, credentials, or process command lines.

```bash
src=/opt/inspectra/releases/task4-9-training-safe-shutdown
state=/mnt/inspectra/.inspectra-release-state
sudo bash "$src/deployment/storage-preflight.sh" check /mnt/inspectra 1d6ae6a8-a402-4ce7-b90b-6d8c732fe976
sudo timeout 5s bash -c 'exec 9</run/lock/inspectra-release.lock && flock -n 9 && test ! -e "$1" && test ! -L "$1"' _ "$state/transaction.json"
sudo sha256sum "$src/deployment/systemd/inspectra_safe_stop.py"
sudo docker inspect --format '{{.State.Running}}|{{.Config.Image}}' inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
sudo python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["current"]["backend"]); print(d["current"]["caddy"])' "$state/releases.json"
```

The mount check must pass, the one-time lock check must exit zero, the
installed helper hash must match the existing `HELPER_SHA256` in the approved
delivery entrypoint, and both running digest references must match the
checkpoint in order. These are snapshots. The deployment lock is released
after the check. An existing or redirected journal, unreadable storage,
different digest or unapproved helper is a stop condition.

The transition preflight requires both candidate and restoration images to
provide the maintenance certificate runtime. The image probe runs in a
separate container without production storage mounts. It checks packaged
capability and cannot prove current quiescence or recovery readiness. With
Release G as current, the candidate release script refuses the transition
before it creates a transaction or closes admission. The installed delivery
entrypoint also refuses a changed helper unless its hash has been independently
approved and pinned. Keep that pin in place. Do not run `maintenance-begin`,
`release.sh deploy`, or `release.sh rollback` to attempt the bootstrap now.

## Proof missing at the handoff

The Release G dispatcher retains its active-work lease while unresolved
executions exist. Both maintenance and the systemd application stop path
require the lease to drain. The Release G observer does not participate in the
new writer lock, and the existing stop path cannot retire it under these
conditions. Taking the new lock from an offline Release I process does not
exclude a running Release G writer. Running the verifier in a new container
also cannot establish visibility into the old container or host.

A complete present-day census could support legacy quiescence only under an
independently enforced fence covering every relevant execution domain and
writer. A future bootstrap must prove the exact Release G container and worker
scope, account for descendant cgroups and PID namespaces, and prevent new
tasks, container restart and outside writers through collection, persistence
and activation. An empty or inaccessible procfs view, missing cgroup, stale
observation, or uncertain writer ownership blocks the transition. Present-day
isolation evidence must be distinguished from historical process identity.

Case A (`6823ab48e0424db9ad3aa93d69308ed1`) retains its failure and child exit
code 1. Any later targeted reconciliation must satisfy the original identity,
owner, result and candidate checks under exclusive access. Case B
(`55075cd3acf540009c4f1e763d4a9e1b`) retains `UNRESOLVED`. Its missing
directory does not establish historical launch disposition. Even a future
maintenance certificate leaves dispatch and retry blocked while unresolved
attempts remain. Real training requires a supported resolution of those
attempts under the training policy.

## Backup, restart and restoration prerequisites

Before authorizing any future mutation, qualify a supported fence and
restoration target on isolated Linux infrastructure. With all writers fenced,
capture a consistent backup of management SQLite, worker records and artifacts,
the release checkpoint and journal, and the approved host helper and protected
configuration. Verify the backup is readable and restorable to an isolated
destination. An ordinary file copy during live WAL activity is insufficient.

The activation path must retain approved image-pair verification, the pinned
helper, the release lock and journal, image identity checks and authenticated
readiness. Revalidate evidence under the fenced lifecycle immediately before
the maintenance decision. After an interrupted transaction, retain admission
state and the journal. Compare current and candidate digests, checkpoint and
helper provenance under the release lock. Stop if any disagree or the active
pair cannot be established. Never clear the journal to retry an uncertain
activation. Restart invalidates any evidence tied to an obsolete process or
boot boundary.

Release G and H are not approved restoration targets. A future recovery must
use an independently qualified compatible pair or retain the maintenance
gate and recover forward through a reviewed transaction. No privileged
container stop, unpinned host helper, or manual state change is part of this
procedure.

## Isolated namespace authority qualification

`IsolatedNamespaceHandoff` accepts only a database marked with the isolated
recovery schema. It has no production fence provider or CLI. Synthetic tests
prepare that schema in temporary storage. The handoff commits the authority
row and incompatible schema marker together, without updating jobs or
attempts. It pins the verified fence epoch, storage and recovery checkpoint
identities, and the source and destination worker directories. Execution
qualification requires the same verified fence and an exclusive lease, and
only accepts the destination namespace and directory.

Current job-manager versions refuse the migrated schema. That guard covers
clients opening the job database. Standalone legacy workers, existing open
clients, and registry or activation paths still require an external source
fence and an authority-aware integration before any real cutover. A fresh
worker directory alone does not provide that fence. The isolated authority
lease is a testable admission boundary, not a production training entrypoint.
Restoration must preserve both the ledger and its exclusive writer fence.

The application now rechecks the ledger schema under the writer lock before
manager mutations. Read-only history access remains available after migration.
Managed-root worker launch, reconciliation and stop, plus registry writes
and activation changes, refuse a migrated ledger at their mutation boundary.
Restoring the already deployed model remains a separate read path.

These checks intentionally deny execution against the migrated schema. The
isolated handoff lease has no application adapter that can delegate authority
to a child process or validate candidate provenance in a destination namespace.
Standalone tools pointed outside the managed ledger layout and older binaries
also require infrastructure writer exclusion. Keep production activation
disabled until these paths are covered by the source fence and verified
restoration strategy.

The direct managed worker child entry also refuses the migrated ledger before
writing diagnostics or reading its bootstrap command. It checks the ledger
again after acquiring the worker namespace lock. These checks do not provide
a fence against existing workers or external writers.

### Isolated qualification order

1. Obtain separate approval for an isolated Ubuntu recovery host, an EBS
   snapshot copy, its encryption access, and the test budget. Keep the recovery
   host outside production routing and schedules, without production write
   credentials. Verify volume ID, filesystem UUID, attachment exclusivity, and
   process and service isolation before any write.
2. Verify the SQLite backup including committed WAL data, worker artifacts,
   release checkpoints and helper hash. Exercise failure and restart recovery
   on the clone with admission closed. Keep the original copy available for
   restoration. Require a compatible, independently approved restoration pair
   and helper before rehearsing activation.
3. Run the focused Linux inventory and reject missing or changing fence
   evidence. An authorized destination job and verified candidate through the
   application remain required before acceptance. The qualification API alone
   does not supply a worker or candidate execution grant.
4. Stop before production planning if the Release G drain, exclusive writer
   fence, or restoration cannot be demonstrated. A recovered clone does not
   establish that live Release G can stop safely.
