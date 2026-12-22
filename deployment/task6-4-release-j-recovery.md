# Release J forward recovery

Use this procedure first on a separately authorized isolated Linux amd64
Nitro host, source clone and recovery EBS volume. Production cutover stays
blocked until the owner verifies the graceful Release G drain and a durable
source fence. A stopped instance, missing worker directory, successful CI,
or copied snapshot is not that proof.

## Approval and evidence

1. Approve the host, same-AZ recovery volume, approved backup/snapshot,
   KMS access, one worker, and a cost and retention cap. Use the existing
   storage preflight and training resource estimates. Start with 4 vCPU and
   8 GiB only for a bounded fixture. Reserve space for WAL, the original
   recovery copy, two archive copies, images and candidate outputs.
2. Independently review the source drain and launch fence. A production
   drain must account for API work, worker and supervisor identities, their
   descendants within host/container PID and cgroup scope, and app shutdown.
   If Release G refuses its guarded stop or any workload is uncertain, stop
   here. Do not force a stop. Verify the source instance is stopped, prevent
   scheduled or direct restart under the approved account controls, and
   verify the source volume is detached and the recovery volume is exclusively
   attached to the intended Nitro host. Keep those controls in force through
   acceptance. The runtime has no AWS credentials and cannot attest remote
   source custody itself.
3. Store the independently reviewed, scoped evidence in
   `/etc/inspectra/recovery-evidence` (root:root, 0700). Each report is root:root
   mode 0600 and contains the same `source_instance`, `destination_instance`,
   `source_volume`, and `destination_volume` as the approved scope. The report
   also includes the corresponding verified facts:

   | File | Required true fields |
   |---|---|
   | `drain.json` | `inspection_drained`, `training_drained`, `legacy_processes_absent` |
   | `restart-fence.json` | `source_stopped`, `automatic_start_fenced`, `source_start_denied` |
   | `custody.json` | `source_volume_detached`, `destination_single_attachment`, `competing_writers_excluded` |

   Retain the read-only control plane outputs, source process census and
   evidence of the effective start deny with the reports. The fields are
   the independent reviewer's recorded conclusions, not inputs an app
   maintainer may assert. Store the exact pre-cutover checkpoint bytes as
   `source-checkpoint.json` (0600). A privileged source writer or restarted
   legacy image invalidates the fence. On the destination, exclude other host
   writers and app startup automation before establishing the ticket.
4. Preserve an application-consistent recovery point. On the fenced copy run
   `deployment/inspectra_state_backup.py backup --source "$MOUNT/state"
   --archive "$ARCHIVE" --confirm-quiesced`, then `verify --archive "$ARCHIVE"`
   and `restore --archive "$ARCHIVE" --destination "$EMPTY_DIR"` using Python
   3 on the isolated host. Keep original worker artifacts, checkpoints,
   transaction journals and helper/config backups separately. Require SQLite
   integrity and committed WAL data, matching job and attempt identities,
   and verified artifact hashes. Do not copy just a live SQLite base file.

## Stage the helper and authority

Stage the exact qualified source and complete immutable pair. Review the
release artifact, image labels, systemd units, dependencies, and the helper
hash from the Git blob:

```bash
set -euo pipefail
git show "${REVISION}:deployment/systemd/inspectra_safe_stop.py" | sha256sum
python3 -c 'from deployment.inspectra_deploy import QUALIFICATION_HELPER_SHA256; print(QUALIFICATION_HELPER_SHA256)'
```

The hashes must match. After separate approval record the exact JSON object
`{"source_revision": "...", "helper_sha256": "...", "readiness_origin": "..."}`
as `/etc/inspectra/recovery-evidence/helper-approval.json` (root:root, 0600).
The forward entrypoint checks this independently of the deployed SSM pin.
Keep the ordinary SSM production pin and its existing approval process.
Stage the complete reviewed checkout under the existing fixed host path on
the **recovery host**. This path is part of the unit and its helper
dependencies. Leave automatic application startup fenced until the forward
checkpoint is committed. Keep a verified backup of any existing checkout
and unit files. Run this on the recovery host only, with that path vacant.
The units are validated and installed without starting or enabling them.

```bash
HOST_ROOT=/opt/inspectra/releases/task4-9-training-safe-shutdown
sudo flock -n /run/lock/inspectra-release.lock bash -euc '
  set -o pipefail
  git --git-dir="$1/.git" cat-file -e "$2^{commit}"
  test ! -e "$3" && test ! -L "$3"
  install -d -o root -g root -m 0755 "$3"
  git --git-dir="$1/.git" archive "$2" | tar -xf - -C "$3"
  sha256sum "$3/deployment/systemd/inspectra_safe_stop.py"
  systemd-analyze verify "$3"/deployment/systemd/inspectra-app.service \
    "$3"/deployment/systemd/inspectra-safe-stop{,-request}.service \
    "$3"/deployment/systemd/inspectra-safe-stop.timer
  install -o root -g root -m 0644 "$3"/deployment/systemd/inspectra-app.service \
    "$3"/deployment/systemd/inspectra-safe-stop{,-request}.service \
    "$3"/deployment/systemd/inspectra-safe-stop.timer /etc/systemd/system/
  systemctl daemon-reload
' _ "$REVIEWED_REPOSITORY" "$REVISION" "$HOST_ROOT"
```

Use a regular reviewed clone for `REVIEWED_REPOSITORY`. Confirm the printed
helper hash equals the independently approved hash. Before activation the
isolated host also needs the existing mount and Docker guards, the private
MongoDB network and authenticated isolated database, Cloudflared with a
separate test origin, and the protected readiness configuration. Validate
the unit dependency tree for that host. Keep the production SSM registration
outside this rehearsal.

## Issue or renew recovery authority

The independent approver supplies root-owned mode 0600 `scope.json` in the
evidence directory. Its exact keys are `source_instance`, `destination_instance`,
`source_volume`, `destination_volume`, `source`, `destination`, and `epoch`.
Use a new random 64-character lowercase hexadecimal epoch for the initial
handoff. Configure the destination in protected Compose. On the mounted
recovery volume stage the empty destination worker directory owned by
10001:10001, mode 0700. Never replace it on renewal.

For every approval collect the observations again. Each of the three reports
must include all scope keys, the destination Linux `boot_id`, a new random
64-character hexadecimal `review_id`, an integer UTC Unix `observed_at`, and
its verified boolean fields. The approver records the following in a root-owned
0600 `fence-approval.json`:

- Every scope key, the same `review_id` and `boot_id`, and the SHA-256 of the
  preserved source checkpoint as `checkpoint_sha256`.
- Integer UTC Unix `reviewed_at` and `valid_until`. No observation may postdate
  the review. Expiry must be at most two hours after the oldest observation and
  at most two hours after review.
- `reports` with exactly `drain`, `restart-fence`, and `custody`. Each value
  has `sha256` for the exact report bytes and its matching `observed_at`.

The issuer validates the approved reports, current destination and storage
under the release lock. On the recovery host, from the installed source root:

```bash
sudo install -d -o root -g root -m 0755 /etc/inspectra/recovery-authority
sudo bash deployment/storage-preflight.sh check /mnt/inspectra "$STORAGE_UUID"
sudo python3 deployment/release_j_recovery.py issue /mnt/inspectra
```

The Backend receives only this root-owned, read-only directory. The issuer
atomically replaces `authorization.json`, which contains the approval and its
matching ticket. The ticket expires at that approval's deadline.
Renewal requires a later independent review with new observations. Replaying
the current review cannot extend its expiry. A new boot requires new evidence
bound to that boot. Keep the original epoch, checkpoint, volumes, namespaces
and file inodes. The relocated device number may change across boots.

If a fence fails, the approver must revoke authority immediately and independently
keep infrastructure startup and competing writers fenced:

```bash
sudo install -o root -g root -m 0444 /dev/null /etc/inspectra/recovery-authority/revoked
```

The mount is a directory so the marker is visible to running Backend and worker
processes. Leave it in place on any uncertain outcome. Approval withdrawal
or unreadability also denies training. The worker stops cooperatively at a
stage boundary and retains its existing ownership until it exits. Never
interrupt a workload solely to remove a blocker. Reinstating a revoked epoch
is outside the automatic issuer and requires separate reconciliation.

## Prepare cold authenticated readiness

Use a distinct **locally managed** recovery tunnel and HTTPS hostname with the
existing Access service identity contract. Approve the hostname, route it to
this tunnel, and use a Service Auth policy for the authorized machine identity
and the audience configured in the candidate Backend. Keep ordinary
`inspectra-app.service` and `inspectra-cloudflared.service` inactive during cold
recovery. Docker and the authenticated isolated MongoDB service must be available.
Install the reviewed `/usr/bin/cloudflared` binary and stage root-owned 0600
`readiness-tunnel.json` under the evidence directory with exact fields
`origin` and `tunnel_id`, and the tunnel credentials as
`readiness-tunnel-credentials.json`. The helper approval's `readiness_origin`
must match this dedicated origin. Keep tunnel and service credentials separate.

The release launcher starts the mounted candidate pair first, then runs a
bounded transient readiness service with no app-unit dependency. Its local
proxy accepts only exact `GET /api/health`, forwards the Access assertion to
the verified candidate's loopback Caddy listener, and returns a fresh proof
only on a healthy, authenticated response. The temporary connector is reaped
on exit. systemd bounds the lifetime of the entire transient service even if
the release launcher is interrupted. The ordinary systemd dependency and
startup checks remain in force.

## Execute and rehearse interruption

Confirm the source fence again, take the approved maintenance window, stage
the root-owned approved image pair and readiness files, and run from the
reviewed source root:

```bash
sudo env INSPECTRA_EXPECTED_IMAGE_REVISION="$REVISION" \
  bash deployment/release.sh recover-forward "$BACKEND_DIGEST_REF" "$CADDY_DIGEST_REF" \
  /etc/inspectra/compose.env /mnt/inspectra "$STORAGE_UUID" "$APPROVED_HTTPS_ORIGIN" \
  /etc/inspectra/access-readiness.curl
```

Expect an approved forward journal, a closed lifecycle gate, a transactional
one-way ledger handoff, healthy matching digests, and authenticated readiness.
Recovery then fsyncs the checkpoint and `forward-commit.json`, removes the
pending journal and fsyncs that removal before reopening. The commit receipt
remains on EBS. Reopening rechecks the exact epoch, checkpoint, running pair,
authority and durable idle state. Verify the existing
history and Case A's failure/exit code are unchanged and Case B retains its
original unresolved job/attempt disposition. The checkpoint's previous pair
is deliberately empty. Release G/H must never be resumed on migrated state.

On an uncertain failure preserve the journal and commit receipt, keep automation fenced, and
verify actual container identities and storage. After the same pair, boot
ticket and epoch are confirmed, rerun the **same** forward command. It checks
the exact approved identities. Before commit it can replay activation. After
commit it leaves a running matching pair alone and resumes reopening. On a
cold host it reruns the authenticated readiness path for that same pair and
verifies current approval. Repeating an already successful reopening does
not drain new work or reclose admission. If admission is already open and the
pair is missing or differs, stop cold replay and use the ordinary guarded
startup or operator reconciliation. No different pair may take over the
journal or receipt. If a different pair or volume is
necessary, stop for independent reconciliation and recover from the archived
checkpoint. Before hosting production, rehearse interruption before ledger
handoff and after checkpoint fsync, lost or expired ticket, restart with
renewed evidence, conflicting writer, and failed readiness. Require refusal
or verified same-pair recovery in each case. Include interruption after receipt
replacement, after pending-journal removal, during reopening, and after
reopening. The ordinary units can be started after forward recovery succeeds.
Verify the permanent connector serves the production origin before any public
acceptance, then decommission the temporary recovery hostname and credentials.

Final live acceptance needs separate owner and deployment approval. Require
authenticated HTTP 200 readiness with MongoDB and AI integrity, then import
and validate one approved real dataset and submit one job through the admin
path. Require SUCCEEDED, child exit 0, both independent manifests and pair
verification, matching production authority epoch, and unchanged legacy
history. Candidate promotion is a separate operation and remains blocked
for recovery candidates. Do not count a synthetic qualification as live
fencing, successful production training, or restoration.
