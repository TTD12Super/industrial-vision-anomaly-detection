# Inspectra training-safe shutdown and lifecycle coordination

## Safety contract

The application admission state is stored on EBS at
`/mnt/inspectra/state/management/lifecycle`. Inside Backend this is
`/var/lib/inspectra/management/lifecycle`. `state.json` is either `OPEN` or
`CLOSING`. Missing, redirected, malformed, or unreadable state fails closed.
Only the exact authenticated `GET /api/health` readiness endpoint bypasses the
maintenance gate; the existing Cloudflare Access authentication middleware
still runs first. All other `/api/` requests hold an active-work lease through
response completion. Dataset imports/validation, prediction persistence,
model registration/activation/rollback, and management mutations therefore
share one gate without changing their authorization.

Managed evaluation holds a second lease until its future completes. The
training dispatcher holds a lease while it observes active or unresolved
jobs. Before dispatching a queued job it drops any observation lease and
obtains a fresh admission lease, so a closed gate cannot authorize a later
dispatch. SQLite states `STARTING`, `RUNNING`, `CANCEL_REQUESTED`, and
`UNRESOLVED`, unknown statuses, missing state, and database errors block a
safe stop. `QUEUED` jobs are retained on EBS and are not started while the gate
is closed. No process is killed and no CPU heuristic is used.

The host uses the same two-lock protocol. Under the release/start lock it
serializes a short admission decision, atomically writes `CLOSING`, then waits
for an exclusive active-work lock. Releases close admission and drain leases
before replacing containers; successful release or verified rollback reopens
admission. Startup opens a stale/expired gate only in the operating window
after checking durable state. An incomplete or uncertain transition remains
closed for operator review.

The host reads `jobs.sqlite` through SQLite's read-only URI and drops the
reader to UID/GID 10001. In WAL mode SQLite may need to create or update
`jobs.sqlite-shm` when sidecars are absent. The safe-stop unit therefore keeps
`ProtectSystem=strict` and grants a write exception only for
`/mnt/inspectra/state/management`. The query still uses `mode=ro`; any WAL
or SHM files SQLite creates are owned by 10001, matching the Backend. Do not
remove live sidecars or use `immutable=1`. A failed or unreadable query is
logged with its stage, exception class, SQLite code/name when available, and
operation, then fails closed. No job rows or credentials are logged.

The observed failure was reproduced using a synthetic WAL database and a
transient systemd unit with the production filesystem hardening. With no WAL
or SHM sidecars and the management directory read-only, the query returned
`SQLITE_CANTOPEN`. With existing readable sidecars the read-only query could
proceed. Granting the management mount and running the query as UID/GID 10001
passed with sidecars absent and created owner-matched sidecars. The same
transient-unit test observed a committed RUNNING row from a live WAL. These
tests establish the sandbox/sidecar cause in the local Linux environment.
Production acceptance must still verify the installed systemd unit and real
database through the maintenance-window procedure.

`deployment/release.sh` holds `/run/lock/inspectra-release.lock` and invokes
`inspectra_safe_stop.py maintenance-begin` before pulling or replacing a pair.
The helper closes admission and waits up to five minutes for active leases and
durable work state; timeout leaves admission closed and the script exits
without forcing an operation. After a successful candidate or successful
rollback, `open-admission` verifies idle durable state before reopening. If
both deployment and rollback readiness fail, the gate stays closed.

The scheduled stop is a request, not a long SSM command. A five-minute local
systemd timer checks requests through 07:59 Vietnam time. At or after 08:00 it
cancels the request and restores service only when durable state is
reconcilable. The request expires at the next 08:00. No arbitrary timeout
forces a stop. During an approved stop, Cloudflared stops first, then the
application unit (Caddy then Backend), then MongoDB, and finally the host
requests poweroff. EBS and the release checkpoint are retained. This does not
add a watchdog or automated restart of an unhealthy Backend.

When a later valid night request arrives while an earlier scheduled request
is expired but still CLOSING, the admission lock atomically replaces the
expired scheduled request ID and expiry while keeping admission closed.
Unexpired requests remain idempotent. Release-maintenance and startup-failure
gate ownership cannot be replaced by a scheduled request.

This contract requires a new official Backend image containing the admission
middleware and dispatcher/evaluation leases. The published Task 3.1 images do
not contain this source revision. The release process requires matching
source labels, so a newly qualified Backend/Caddy pair is required before
installing or enabling scheduled stop. No image was built or published for
this task. Task 4.9 does not make training process recovery after an arbitrary
host crash safe; it coordinates planned stops. Training-safe scheduled
shutdown, dependency recovery, and any training-aware restart policy must be
validated together with Task 4.9 and later operational gates.

## Staged installation procedure (not executed)

The current staged tree is `/opt/inspectra/releases/task4-8-automatic-recovery`;
keep it intact during preparation. Stage the reviewed Task 4.9 commit in the
new directory `/opt/inspectra/releases/task4-9-training-safe-shutdown` and
verify its full Git SHA before installing any units. Keep
`/opt/inspectra/releases/task4-3-mongodb-network` unchanged as rollback
source. The Task 4.9 units, Docker storage guard, host helpers, and release
commands all use the new Task 4.9 path. Run the source transition in an
approved maintenance window only after the new image pair has been released
and its checkpoint installed by the existing release process. Never copy
over either existing worktree.

Use a new destination and stop if it already exists. The source checkout is
read-only during staging:

```sh
candidate=/opt/inspectra/releases/task4-9-training-safe-shutdown
test ! -e "$candidate" || { echo "Task 4.9 source destination already exists" >&2; exit 1; }
git clone --no-checkout https://github.com/TTD12Super/industrial-vision-anomaly-detection.git "$candidate"
git -C "$candidate" checkout --detach <OWNER_APPROVED_TASK4_9_COMMIT>
test "$(git -C "$candidate" rev-parse HEAD)" = "<OWNER_APPROVED_TASK4_9_COMMIT>"
test -z "$(git -C "$candidate" status --porcelain)"
```

### Safe image/source bootstrap order

The Task 4.9 safe-stop timer must stay disabled while the old Backend image is
active. Do not install or enable the Task 4.9 units until the immutable new
image pair is active in the release checkpoint:

1. In a maintenance window, verify workload idleness using the current
   Task 4.8 runbook and stage/validate the Task 4.9 source at the new path.
2. Before the new Backend starts, initialize the lifecycle state `OPEN` using
   the staged Task 4.9 helper. Leave the Task 4.9 timer and request service
   disabled. The old Backend ignores this new state file.
   Run only after confirming the EBS UUID and ensuring the destination state
   does not already exist:

   ```sh
   sudo /usr/bin/python3 /opt/inspectra/releases/task4-9-training-safe-shutdown/deployment/systemd/inspectra_safe_stop.py initialize-open
   ```
   When bootstrapping the first lifecycle-capable Backend through the Task 4.8
   Compose configuration, explicitly configure
   `INSPECTRA_LIFECYCLE_ROOT=/var/lib/inspectra/management/lifecycle` in the
   protected `/etc/inspectra/compose.env` before starting Backend. The current
   `deployment/compose.yaml` sets this same container path directly; verify the
   rendered Compose environment contains the exact value and that its bind
   mount maps to `/mnt/inspectra/state/management/lifecycle` on EBS. Do not
   rely on an implicit application default.
3. Use the currently active Task 4.8 `release.sh deploy` procedure with the
   new immutable Backend/Caddy digests. It writes the release checkpoint only
   after liveness and authenticated public readiness pass. If deployment
   fails, retain the old checkpoint and let that script restore the previous
   image pair. Do not install Task 4.9 units on a failed deploy.
4. Verify the checkpoint digests, running image IDs, and both
   `org.opencontainers.image.revision` labels match the qualified release
   commit. The Task 4.9 Backend must be running before the Task 4.9 lifecycle
   timer is enabled.
5. Close admission and drain using the Task 4.9 helper, then stop the current
   Task 4.8 app unit while its existing unit definition is still installed.
   This also stops Cloudflared through its existing `PartOf` relation. Install
   the Task 4.9 units and Docker storage guard, daemon-reload, and validate
   the complete unit graph. The bounded release lock coordinates this with
   release/start commands:

   ```sh
   source_root=/opt/inspectra/releases/task4-9-training-safe-shutdown
   sudo flock -x /run/lock/inspectra-release.lock \
     /usr/bin/python3 "$source_root/deployment/systemd/inspectra_safe_stop.py" maintenance-begin
   sudo systemctl stop inspectra-app.service
   sudo systemctl is-active --quiet inspectra-app.service && { echo "Old app unit is still active" >&2; exit 1; }
   ```

   Keep both old worktrees unchanged.
6. Reopen the `release_maintenance` gate under the release lock only after
   the old app unit is stopped and durable state is idle. Install and validate
   the new unit files, then atomically reopen and start the Task 4.9 app unit.
   It verifies storage, MongoDB, checkpoint, lifecycle-capable Backend image,
   local liveness, and uses `--no-build --pull never`. Confirm authenticated
   public readiness again. Enable the local safe-stop timer only after this
   passes; Scheduler remains disabled pending separate owner approval.

If any step fails, keep the gate closed when state is uncertain, restore the
backed-up Task 4.8 systemd files/drop-ins, daemon-reload, and use the unchanged
Task 4.8 source tree to recover the previous checkpoint pair. Never overwrite
the Task 4.8 or Task 4.3 source directories. Do not enable the Task 4.9 timer
while the old Backend image is active.

1. Verify the EBS mount and active digest pair; make a new, root-only backup
   directory for the current systemd units. The path must be new:

   ```sh
   backup=/var/backups/inspectra/task4-9-before
   sudo test ! -e "$backup" || { echo "Choose a new backup path" >&2; exit 1; }
   sudo install -d -o root -g root -m 0700 "$backup"
   for p in \
     systemd/system/inspectra-app.service \
     systemd/system/inspectra-safe-stop.service \
     systemd/system/inspectra-safe-stop-request.service \
     systemd/system/inspectra-safe-stop.timer \
     systemd/system/docker.service.d/inspectra-storage.conf \
     systemd/system/inspectra-mongodb.service.d/docker-order.conf \
     systemd/system/inspectra-cloudflared.service.d/app-order.conf; do
     if sudo test -e "/etc/$p"; then
       sudo install -D -o root -g root -m 0600 "/etc/$p" "$backup/$p"
     else
       sudo install -D -o root -g root -m 0600 /dev/null "$backup/$p.absent"
     fi
   done
   ```
2. Confirm the Task 4.9 checkout has the exact approved commit and a clean
   status. Keep the Task 4.8 tree and Task 4.3 rollback tree unchanged.
3. Validate executable paths and the complete candidate graph before
   installing/reloading. This temporary unit-path overlay does not install
   files or contact PID 1:

   ```sh
   set -eu
   source_root=/opt/inspectra/releases/task4-9-training-safe-shutdown
   for x in /usr/bin/python3 /usr/bin/systemd-analyze /usr/bin/systemctl /usr/bin/setpriv /bin/bash /bin/sh; do sudo test -x "$x"; done
   for f in deployment/systemd/inspectra_app.py deployment/systemd/inspectra_safe_stop.py deployment/systemd/storage-guard deployment/storage-preflight.sh; do sudo test -r "$source_root/$f"; done
   stage=$(sudo mktemp -d /run/inspectra-task4-9-verify.XXXXXX)
   trap 'sudo rm -rf -- "$stage"' EXIT
   sudo install -D -m 0644 "$source_root/deployment/systemd/inspectra-app.service" "$stage/inspectra-app.service"
   sudo install -D -m 0644 "$source_root/deployment/systemd/inspectra-safe-stop.service" "$stage/inspectra-safe-stop.service"
   sudo install -D -m 0644 "$source_root/deployment/systemd/inspectra-safe-stop-request.service" "$stage/inspectra-safe-stop-request.service"
   sudo install -D -m 0644 "$source_root/deployment/systemd/inspectra-safe-stop.timer" "$stage/inspectra-safe-stop.timer"
   sudo install -D -m 0644 "$source_root/deployment/systemd/docker.service.d/inspectra-storage.conf" "$stage/docker.service.d/inspectra-storage.conf"
   sudo install -D -m 0644 "$source_root/deployment/systemd/inspectra-mongodb.service.d/docker-order.conf" "$stage/inspectra-mongodb.service.d/docker-order.conf"
   sudo install -D -m 0644 "$source_root/deployment/systemd/inspectra-cloudflared.service.d/app-order.conf" "$stage/inspectra-cloudflared.service.d/app-order.conf"
   sudo env SYSTEMD_UNIT_PATH="$stage:/etc/systemd/system:/usr/local/lib/systemd/system:/usr/lib/systemd/system:/lib/systemd/system:/run/systemd/generator" \
     /usr/bin/systemd-analyze verify --recursive-errors=yes \
       inspectra-app.service inspectra-safe-stop.service inspectra-safe-stop-request.service \
       inspectra-safe-stop.timer docker.service inspectra-mongodb.service inspectra-cloudflared.service
   ```

4. After the staged validation and before the first new Backend starts, the
   bootstrap procedure above initializes the gate once. Verify that it is
   already `OPEN`; do not run initialization a second time:

   ```sh
   source_root=/opt/inspectra/releases/task4-9-training-safe-shutdown
   sudo env PYTHONPATH="$source_root" /usr/bin/python3 -c \
     'from pathlib import Path; from backend.services.lifecycle_admission import LifecycleGate; assert LifecycleGate(Path("/mnt/inspectra/state/management/lifecycle")).state()["status"] == "OPEN"'
   sudo stat -c '%u:%g:%a %n' /mnt/inspectra/state/management/lifecycle
   sudo cat /mnt/inspectra/state/management/lifecycle/state.json
   ```

   `initialize-open` verified the EBS UUID and refused to overwrite an
   existing state file. Do not use it as a repair/reset command. The
   lifecycle directory is `10001:10001` mode `2770`; its state/lock files are
   group-readable/writable `0660`, with no access for other users.

5. Install the reviewed Task 4.9 unit files and Docker storage-guard drop-in
   as root-owned mode `0644`. Retain the existing MongoDB and Cloudflared
   ordering drop-ins, which do not contain source paths:

   ```sh
   cd /opt/inspectra/releases/task4-9-training-safe-shutdown
   sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-app.service /etc/systemd/system/inspectra-app.service
   sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-safe-stop.service /etc/systemd/system/inspectra-safe-stop.service
   sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-safe-stop-request.service /etc/systemd/system/inspectra-safe-stop-request.service
   sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-safe-stop.timer /etc/systemd/system/inspectra-safe-stop.timer
   sudo install -D -o root -g root -m 0644 deployment/systemd/docker.service.d/inspectra-storage.conf /etc/systemd/system/docker.service.d/inspectra-storage.conf
   sudo systemctl daemon-reload
   sudo systemd-analyze verify --recursive-errors=yes \
     inspectra-app.service inspectra-safe-stop.service inspectra-safe-stop-request.service \
     inspectra-safe-stop.timer docker.service inspectra-mongodb.service inspectra-cloudflared.service
   sudo systemctl enable inspectra-app.service
   ```

   Leave the timer and EventBridge disabled. Compose restart policies remain
   `no`; do not change them while work is active.
6. Reopen the closed release gate only after the previous app unit is stopped,
   then start/reconcile the application using the Task 4.9 app unit:

   ```sh
   sudo flock -x /run/lock/inspectra-release.lock \
     /usr/bin/python3 /opt/inspectra/releases/task4-9-training-safe-shutdown/deployment/systemd/inspectra_safe_stop.py open-admission
   sudo systemctl start inspectra-app.service
   sudo systemctl --no-pager status inspectra-app.service
   ```

   Verify local
   liveness, protected authenticated MongoDB startup, image-pair checkpoint,
   and an external authenticated `/api/health` check with a currently valid
   approved identity. Do not put Access tokens in command arguments or logs.
   Only after those checks pass, enable the local timer:

   ```sh
   sudo systemctl enable --now inspectra-safe-stop.timer
   ```

7. Exercise the request in a maintenance window with Scheduler disabled. Use
   a synthetic request ID, verify that an active test lease defers stop, then
   release it and verify the timer stops Cloudflared, app, MongoDB, and powers
   off only after the gate and durable registry are idle. Separately verify a
   request expiring at 08:00 is cancelled and does not stop during 08:00–20:00.

   ```sh
   sudo systemctl start inspectra-safe-stop-request.service
   sudo systemctl --no-pager status inspectra-safe-stop.timer inspectra-safe-stop.service
   sudo journalctl -u inspectra-safe-stop-request.service -u inspectra-safe-stop.service --since today --no-pager
   ```

   This task does not authorize a controlled reboot. If separately approved,
   first verify the stop cases, then verify EBS UUID, Docker guard, MongoDB
   authenticated readiness, application liveness, OPEN gate, timer state, and
   authenticated public readiness after boot.

Any installation, daemon reload, service start/stop, Docker restart-policy
change, or controlled reboot can interrupt production. Do not run those steps
without a maintenance window and an operator-approved rollback path.

## Rollback

Disable the EventBridge schedule first and leave the local timer disabled
while inspecting. If the host is powered off, bring it up only through the
approved manual/previous start schedule. After confirming persistent storage
and MongoDB, copy the backed-up Task 4.8 units/drop-ins back without changing
the Task 4.3 rollback worktree, run `systemctl daemon-reload`, and validate
with `systemd-analyze verify`. Disable `inspectra-safe-stop.timer` and the
request service. Point the restored Task 4.8 units and helpers back to the
preserved `/opt/inspectra/releases/task4-8-automatic-recovery` tree; do not
copy over either that tree or the Task 4.3 rollback tree. Stop the Task 4.9
application unit before starting the restored Task 4.8 unit. Task 4.8 has no
Task 4.9 admission gate contract, so do not call Task 4.9 `open-admission`
after selecting a Backend image that lacks the lifecycle middleware. Keep the
Task 4.9 timer disabled and preserve its state directory for operator review.
Use the Task 4.8 recovery procedure to validate the previous image pair and
authenticated readiness. Never delete lifecycle state, EBS data, MongoDB
data, artifacts, or the release checkpoint as part of rollback.

If the Task 4.9 release procedure failed with the gate closed, first verify
the actual image pair and authenticated readiness. Only reopen admission when
the verified running Backend is the lifecycle-capable image and durable work
state is idle. If rolling back to Task 4.8, use its prior recovery controls
without invoking Task 4.9 gate commands; if the image pair or work state is
uncertain, keep the timer disabled and require operator reconciliation.

## EventBridge Scheduler, SSM, and IAM proposal (not created)

- Schedule: `inspectra-daily-stop`, group `inspectra-production`, expression
  `cron(0 20 * * ? *)`, timezone `Asia/Ho_Chi_Minh`, flexible time window
  `OFF`, enabled only after acceptance. Target the dedicated SSM document
  `InspectraSafeStopRequest` from `deployment/aws/ssm/InspectraSafeStopRequest.yaml`
  through the Scheduler universal target
  `arn:aws:scheduler:::aws-sdk:ssm:sendCommand`.
- Input: `{"DocumentName":"InspectraSafeStopRequest","InstanceIds":["i-05879fcaa394d15c4"],"Parameters":{}}`.
  The document accepts no shell or credential parameters and starts one local
  request unit. SSM completion means the request was accepted, not that EC2
  powered off.
- Scheduler execution role trust principal: `scheduler.amazonaws.com`,
  constrained by `aws:SourceAccount` and the exact schedule-group/schedule
  `aws:SourceArn`. Its policy grants only `ssm:SendCommand` on the exact
  document ARN and instance ARN. Do not grant `ec2:StopInstances`, arbitrary
  SSM documents, shell parameters, or wildcard instances.
- The EC2 instance profile must retain its narrowly approved SSM managed-node
  permissions. The host requests its own shutdown through systemd; configure
  and verify EC2 `InstanceInitiatedShutdownBehavior=stop` separately. This
  avoids giving the Scheduler role stop-instance permissions. Confirm that
  this behavior will stop, not terminate, the instance.
- Configure Scheduler retry limit 2 and maximum event age 1 hour. Failed
  delivery is visible in Scheduler/SSM status and can be retried manually;
  the local timer is idempotent and bounds its request at 08:00. Do not use a
  long-running SSM invocation to wait for workload completion.
- Review CloudWatch/Scheduler/SSM log retention and the instance journal.
  Host logs contain request IDs and pass/defer/fail outcomes only; never
  record compose environment values, MongoDB credentials, Access identities,
  or tokens. Restrict log-reader IAM separately.

## Focused acceptance scenarios

Run the isolated cross-process tests on Linux using the production runtime
lock and the test lock. They create temporary directories only; they do not
read production `jobs.sqlite`, lifecycle state, Compose containers, or invoke
systemd. The target queue-capacity test has previously timed out on Windows;
keep its assertions unchanged and use Linux results to determine whether the
failure reproduces.

On a disposable Linux amd64 runner or isolated Ubuntu staging host, from a
clean checkout of the exact Task 4.9 commit:

```sh
python3.13 -m venv /tmp/inspectra-task4-9-venv
. /tmp/inspectra-task4-9-venv/bin/activate
python -m pip install --require-hashes -r deployment/requirements.backend-test.lock
PYTHONPATH=src:. python -m pytest -vv -x --tb=short \
  tests/unit/training/test_training_jobs.py::test_queue_capacity_is_atomic_across_independent_processes
PYTHONPATH=src:. python -m pytest -vv -x --tb=short \
  backend/tests/test_lifecycle_admission_posix.py
```

Both commands use disposable test state under pytest's temporary directory.
For the hosted CI/release test image, the shared `deployment/ci/run_focused_tests.sh`
selection includes the queue-capacity test and both lifecycle coordination
modules, so the normal qualification runs the same assertions. Do not run
these application tests against production storage or containers. If they
must be executed on EC2, use only a task-owned disposable test image with
`--network none --read-only --user 10001:10001`, a bounded tmpfs mounted at
`/tmp`, and no production bind mounts; the Ubuntu staging runner is preferred.

Python dependencies are the exact CPython 3.13.15 Linux amd64 versions in
`deployment/requirements.backend-test.lock`, including the matching CPU
Torch/Torchvision runtime, pytest, and test dependencies. Do not install test
packages globally on EC2.

Before enabling the schedule, run the Linux/systemd scenario matrix in the
Task 4.9 report: idle stop; each active lease class; queued training; unresolved
or unreadable SQLite; duplicate request; admission race; deployment lock
collision; stale request at 08:00; aborted and failed service stop; no state
loss; and service-order verification. Confirm that direct stop/restart does
not silently bypass the gate. A failed test leaves the gate closed and the
schedule disabled. This repository change alone is not production acceptance.
