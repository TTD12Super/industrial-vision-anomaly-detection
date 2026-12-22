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

The independent approver supplies root-owned mode 0600 `scope.json` in the
evidence directory. Its exact keys are the four evidence scope keys above
and `source` (legacy training namespace), `destination` (a distinct reviewed
namespace), and `epoch` (a generated 64-character lowercase hex identifier).
Configure that destination in the protected Compose environment. Before
minting or renewing the ticket, recheck the independent source fence and
current Nitro instance and EBS custody. Mount the recovery volume at
`/mnt/inspectra` and check the expected filesystem UUID and NVMe volume ID.
The following issuer touches the ticket only. It does not edit SQLite.

```bash
sudo python3 - <<'PY'
import hashlib, json, os, re, stat, tempfile, time
from pathlib import Path
evidence = Path("/etc/inspectra/recovery-evidence")
state = Path("/mnt/inspectra/state")
def protected(name):
    path = evidence / name
    status = path.lstat()
    assert not path.is_symlink() and stat.S_ISREG(status.st_mode)
    assert status.st_uid == 0 and stat.S_IMODE(status.st_mode) == 0o600
    return path.read_bytes()
scope = json.loads(protected("scope.json"))
assert set(scope) == {"source_instance", "destination_instance", "source_volume", "destination_volume",
                      "source", "destination", "epoch"}
assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scope["destination"])
assert scope["source"] != scope["destination"] and re.fullmatch(r"[a-f0-9]{64}", scope["epoch"])
assert Path("/sys/devices/virtual/dmi/id/board_asset_tag").read_text().strip() == scope["destination_instance"]
db = state / "management/jobs.sqlite"
worker = state / "management/workers" / scope["destination"]
assert worker.parent.resolve(strict=True) == worker.parent
worker.mkdir(mode=0o700, exist_ok=True)
assert not worker.is_symlink() and worker.resolve(strict=True) == worker
assert db.is_file() and not db.is_symlink() and db.resolve(strict=True) == db
os.chown(worker, 10001, 10001)
def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino]
now = int(time.time())
ticket = scope | {
    "schema": "inspectra-production-recovery-v1", "issued_at": now, "expires_at": now + 7200,
    "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    "database_identity": identity(db), "worker_identity": identity(worker),
}
for file, key in (("source-checkpoint.json", "checkpoint_sha256"), ("drain.json", "drain_evidence_sha256"),
                  ("restart-fence.json", "restart_fence_sha256"), ("custody.json", "custody_evidence_sha256")):
    ticket[key] = hashlib.sha256(protected(file)).hexdigest()
fd, path = tempfile.mkstemp(prefix=".release-j-", dir=state)
with os.fdopen(fd, "w", encoding="utf-8") as stream:
    os.fchmod(stream.fileno(), 0o444)
    json.dump(ticket, stream, sort_keys=True)
    stream.flush()
    os.fsync(stream.fileno())
os.replace(path, state / ".release-j-authority.json")
directory = os.open(state, os.O_DIRECTORY)
try:
    os.fsync(directory)
finally:
    os.close(directory)
PY
```

Renew only after renewed independent review, using the same stable evidence,
epoch, EBS volume IDs and file inodes. The ticket records the current block
device number, which Linux can assign differently after reboot. Restart changes the Linux boot ID and
invalidates the old ticket. Ticket withdrawal or expiry denies further
mutations and triggers cooperative stop at the worker stage boundary. It
does not release a still-owned writer lock. An alternate recovery volume or
altered legacy records require a fresh reviewed recovery from the preserved
pre-cutover copy and verified reconciliation of any post-cutover operations.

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
one-way ledger handoff, healthy matching digests, and authenticated readiness
before writing the checkpoint and opening admission. Verify the existing
history and Case A's failure/exit code are unchanged and Case B retains its
original unresolved job/attempt disposition. The checkpoint's previous pair
is deliberately empty. Release G/H must never be resumed on migrated state.

On an uncertain failure preserve the journal, keep automation fenced, and
verify actual container identities and storage. After the same pair, boot
ticket and epoch are confirmed, rerun the **same** forward command. It checks
the original approvals and replays committed work without rewriting history.
No different pair may take over that journal. If a different pair or volume is
necessary, stop for independent reconciliation and recover from the archived
checkpoint. Before hosting production, rehearse interruption before ledger
handoff and after checkpoint fsync, lost or expired ticket, restart with
renewed evidence, conflicting writer, and failed readiness. Require refusal
or verified same-pair recovery in each case.

Final live acceptance needs separate owner and deployment approval. Require
authenticated HTTP 200 readiness with MongoDB and AI integrity, then import
and validate one approved real dataset and submit one job through the admin
path. Require SUCCEEDED, child exit 0, both independent manifests and pair
verification, matching production authority epoch, and unchanged legacy
history. Candidate promotion is a separate operation and remains blocked
for recovery candidates. Do not count a synthetic qualification as live
fencing, successful production training, or restoration.
