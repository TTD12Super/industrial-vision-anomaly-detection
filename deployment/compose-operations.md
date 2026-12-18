# Inspectra persistent storage and recovery

For process restart, liveness/readiness interpretation, MongoDB outage response, and graceful service recovery, see [recovery-operations.md](recovery-operations.md).
For the planned workload-aware EC2 shutdown gate and Scheduler/SSM handoff, see [training-safe-shutdown-operations.md](training-safe-shutdown-operations.md).

## Filesystem layout

For a single-volume EC2 layout, attach a dedicated EBS data volume and mount its ext4 or xfs filesystem at `/mnt/inspectra`. Do not format or mount a device until its EBS volume identity has been independently checked. Configure the mount by filesystem UUID in `/etc/fstab`; the Compose service must not start if that exact filesystem is absent.

```text
/mnt/inspectra/                       EBS filesystem (UUID in .env.compose)
├── state/                             UID/GID 10001; durable application state
│   ├── predictions/                   prediction images and their resource files
│   └── management/                    jobs.sqlite, registry.sqlite, activation.sqlite,
│       ├── managed/                   imported managed datasets
│       ├── upload-staging/            in-progress dataset imports
│       ├── workers/candidates/        generated candidate artifacts
│       └── evaluations/               evaluation receipts and outputs
├── cache/                             UID/GID 10001; rebuildable/persistent caches
│   ├── dinov2/                        managed-training DINO cache
│   └── torch/hub/                     pinned Torch Hub source and weights
├── tmp/                               UID/GID 10001; scratch, excluded from logical backups
└── artifacts/                         frozen source bundles; mounted read-only in Backend
    ├── exact-knn/
    └── raw-patchcore/
```

MongoDB is a separate service and has a separate logical backup. The mounted application storage root contains predictions, SQLite state, datasets, candidate files, caches and scratch. The Exact-kNN and Raw PatchCore source files remain frozen and are mounted read-only into the container. Docker read-only mounts prevent container writes; keep the host artifact directories protected as well.

The Backend runs as UID/GID `10001:10001`. Its persistent writable mounts are `/var/lib/inspectra`, `/var/cache/inspectra`, and `/var/tmp/inspectra`. The actual application paths are `PREDICTIONS_DIR=/var/lib/inspectra/predictions`, `INSPECTRA_TRAINING_MANAGEMENT_ROOT=/var/lib/inspectra/management`, `TORCH_HOME=/var/cache/inspectra/torch`, and `INSPECTRA_TRAINING_DINO_CACHE_DIR=/var/cache/inspectra/torch/hub`. Torch Hub resolves its cache under `TORCH_HOME/hub`; sharing that verified offline cache avoids maintaining a duplicate training cache. The management root also holds the jobs, model registry, and activation SQLite databases plus managed data, upload staging, worker candidates, and evaluation outputs. Temporary data is not an independent recovery source.

## Provision and preflight the mount

1. Create and mount the EBS filesystem through the separately reviewed EC2 procedure. Configure the host mount at `/mnt/inspectra` by UUID. The UUID used in `deployment/.env.compose` must be the UUID reported by `findmnt` for that exact mountpoint.
2. For local operation, copy `deployment/compose.env.example` to the ignored `deployment/.env.compose` and retain `INSPECTRA_RUNTIME_ENV_FILE=./.env.compose`. On EC2, use one protected file outside the checkout (for example `/etc/inspectra/compose.env`) and set `INSPECTRA_RUNTIME_ENV_FILE` inside it to that same absolute path. The release script passes that exact path both to Compose interpolation and to the Backend service `env_file`, preventing configuration drift. Set storage root/UUID, both digest-pinned image references (`INSPECTRA_BACKEND_IMAGE` and `INSPECTRA_CADDY_IMAGE`), artifact host paths, MongoDB settings and protected-cloud configuration through the approved secret process; never commit the completed file.
3. After checking the EBS volume and filesystem identity, initialize the directories and UUID markers:

   ```sh
   sudo bash deployment/storage-preflight.sh init /mnt/inspectra '<filesystem-uuid>'
   ```

   Populate the two frozen artifact directories from the independently verified bundles. Keep the original frozen artifact manifests unchanged.
4. Before every start or restart, run:

   ```sh
   sudo bash deployment/storage-preflight.sh check /mnt/inspectra '<filesystem-uuid>'
   INSPECTRA_RUNTIME_ENV_FILE="$PWD/deployment/.env.compose" docker compose --project-directory deployment --env-file deployment/.env.compose -f deployment/compose.yaml config --quiet
   INSPECTRA_RUNTIME_ENV_FILE="$PWD/deployment/.env.compose" docker compose --project-directory deployment --env-file deployment/.env.compose -f deployment/compose.yaml up -d --no-build
   ```

   For EC2, use the production overlay in both validation and startup. The overlay joins only Backend to the existing systemd-managed MongoDB network; it does not define or manage the MongoDB container:

   ```sh
   INSPECTRA_RUNTIME_ENV_FILE=/etc/inspectra/compose.env docker compose --project-directory deployment --env-file /etc/inspectra/compose.env -f deployment/compose.yaml -f deployment/compose.production.yaml config --quiet
   INSPECTRA_RUNTIME_ENV_FILE=/etc/inspectra/compose.env docker compose --project-directory deployment --env-file /etc/inspectra/compose.env -f deployment/compose.yaml -f deployment/compose.production.yaml up -d --no-build
   ```

   The release deploy and rollback commands always use this same production overlay. The standalone base file remains suitable for CI/local environments without `inspectra-db-net`. Before pulling or activating images, the release script requires the existing network to report exactly `inspectra-db-net|bridge|true`; do not let Compose create a replacement network.

## Production MongoDB network

The EC2 MongoDB service is an independent systemd-managed container named `inspectra-mongodb` on the internal Docker network `inspectra-db-net`. The production overlay attaches Backend to both `inspectra-task2-2` (application/Caddy routing) and `inspectra-db-net`; Caddy remains attached only to the application network. MongoDB has no published host port and is not part of the Compose project lifecycle.

Set `MONGODB_URI` only in the root-owned mode-0600 runtime environment file, using the documented shape `mongodb://inspectra:REPLACE_DATABASE_PASSWORD@inspectra-mongodb:27017/industrial_anomaly_detection?authSource=industrial_anomaly_detection`. Replace the placeholder via the approved secret process; URL-encode reserved characters in the password component. Keep database, collection, timeout, and URI consistent with the separately operated MongoDB service. Never print or pass the password as a command-line argument.

The current 30 GiB application EBS volume also holds frozen artifacts, caches, application state, and scratch. The example runtime limits cap one import archive at 1 GiB, one extracted file at 4 GiB, and total extracted import content at 4 GiB. This is a configuration example, not proof the volume has enough free space: before import, ensure free capacity covers the compressed upload, extraction/staging plus managed publication overhead, and the application's 1 GiB minimum-free guard. Pause imports if that headroom is unavailable; monitor volume use and configure host alerts before production use.

MongoDB currently has no TLS. Docker bridge isolation and no host-published port constrain reachability but do not encrypt traffic. A later reviewed change should issue a private service certificate for `inspectra-mongodb` (or its stable internal DNS name), configure MongoDB to require TLS, mount the CA/certificate material read-only, configure PyMongo to validate the CA and hostname, then test authenticated TLS connectivity and rotation in an isolated environment before scheduling a coordinated production change. Do not set `tlsAllowInvalidCertificates` or `tlsAllowInvalidHostnames`.

The preflight requires the mountpoint itself, an ext4/xfs filesystem, the expected UUID, UID/GID 10001 ownership for state/cache/tmp, non-group/world-writable directories, and both artifact directories. Compose uses required absolute source paths and `create_host_path: false`. A small container entrypoint also requires matching UUID marker files and writable mounts before it `exec`s the one-worker Uvicorn command. If a mount is missing or points at another filesystem, Backend exits before application startup; Caddy waits for Backend health. The UUID marker is a second guard, not a replacement for host mount verification.

For a local filesystem smoke test, use a disposable storage root and matching synthetic marker files. Do not call that EBS verification: the host preflight is designed to require a real Linux mountpoint and UUID.

## Consistent application-state backup

State backup must be coordinated across SQLite metadata and the filesystem artifacts to which that metadata refers. Before backup, an operator must confirm no training, evaluation, import, activation, or other state mutation is active; the current deployment tooling does not provide a race-free host lock against new application mutations. Stop Backend with its grace period, confirm all training workers have exited, and keep it stopped until the archive is complete. Do not use this procedure as a scheduled training-safe shutdown mechanism.

Store archives on a separate backup filesystem or protected object storage, not under `/mnt/inspectra/state`. The script needs room for a staging copy and the compressed archive. It uses Python's SQLite online backup API for every SQLite database it finds, runs `PRAGMA quick_check`, hashes the complete payload tree, rejects symlinks, and excludes volume markers and SQLite WAL/SHM/journal sidecars. The quiescence requirement keeps jobs, registry, activation records, candidate files, datasets, and predictions at one application checkpoint.

Run as UID/GID 10001 (or an equivalent account with write access to the backup destination):

```sh
python3 deployment/inspectra_state_backup.py backup \
  --source /mnt/inspectra/state \
  --archive /mnt/inspectra-backups/inspectra-state-UTC.tar.gz \
  --confirm-quiesced
python3 deployment/inspectra_state_backup.py verify \
  --archive /mnt/inspectra-backups/inspectra-state-UTC.tar.gz
```

Never overwrite an existing archive. Verify the archive before off-host transfer. The tool excludes DINOv2/Torch caches, frozen model artifacts, and `/mnt/inspectra/tmp`; caches can be restored from their own backup or repopulated using the separately approved model-cache procedure. Keep the UUID marker out of the archive because a restored volume has a new filesystem UUID.

## Isolated application-state restore

Restore only to a new, empty path on a separately mounted recovery filesystem. Do not point `--destination` at the live state directory; the tool refuses an existing destination and validates every payload hash and SQLite database before publishing the restored directory.

```sh
python3 deployment/inspectra_state_backup.py restore \
  --archive /mnt/inspectra-backups/inspectra-state-UTC.tar.gz \
  --destination /mnt/inspectra-recovery/state.restore
```

Review the recovered file inventory and database integrity while the recovery stack is isolated. For a later cutover, stop all writers, preserve the existing state directory, move the verified restored directory into place on the same filesystem, then run `storage-preflight.sh init` with the recovery filesystem UUID to create its new markers and enforce UID/GID 10001 ownership. Start the recovery stack only after the marker and mount preflight pass. Never merge a restore into a live state tree.

## Separate MongoDB backup and restore

MongoDB data is not included in the EBS application-state archive. Back it up separately with MongoDB Database Tools, a protected credential source, and a write-quiescence window. For a standalone MongoDB deployment, pause application writes, stop Backend after confirming workers are idle, then dump the one configured database. For replica sets, choose a separately reviewed point-in-time method; `--oplog` has whole-replica-set scope and must not be mixed casually with a single-database dump.

Example standalone logical backup (the tool prompts for the password; do not put it in shell history or process arguments):

```sh
mongodump --host '<private-mongo-host>' --port 27017 \
  --username '<backup-user>' --password --authenticationDatabase admin \
  --db '<configured-database>' --archive='/mnt/inspectra-backups/mongo-UTC.archive.gz' --gzip
```

Restore into a new, empty, separately named database on an isolated test/recovery MongoDB endpoint. Do not use `--drop`, do not target the production database, and verify collection counts and representative document checksums before any separately approved cutover.

```sh
mongorestore --host '<isolated-restore-host>' --port 27017 \
  --username '<restore-user>' --password --authenticationDatabase admin \
  --archive='/mnt/inspectra-backups/mongo-UTC.archive.gz' --gzip \
  --nsFrom='<source-database>.*' --nsTo='<new-empty-restore-database>.*' --stopOnError
```

## Later EBS snapshot procedure

No AWS resources were created for this task. For a later owner-approved AWS operation, verify the instance, EBS volume ID, mount UUID, and mountpoint; quiesce application writes and training; stop Backend; run `sync`; then freeze only the verified application-state mount around the authorized `CreateSnapshot` API call. Example for a reviewed volume ID (not executed here):

```sh
set -euo pipefail
mountpoint=/mnt/inspectra
volume_id='vol-REPLACE_AFTER_INDEPENDENT_VERIFICATION'
snapshot_id=''
frozen=0
unfreeze() {
  if [[ "$frozen" == 1 ]]; then
    sudo fsfreeze --unfreeze "$mountpoint" || true
    frozen=0
  fi
}
trap unfreeze EXIT INT TERM
sync
sudo fsfreeze --freeze "$mountpoint"
frozen=1
snapshot_id=$(aws ec2 create-snapshot \
  --volume-id "$volume_id" \
  --description "Inspectra quiesced application state" \
  --query SnapshotId --output text)
unfreeze
trap - EXIT INT TERM
printf 'snapshot=%s volume=%s\n' "$snapshot_id" "$volume_id"
```

Record snapshot ID, source volume ID, filesystem UUID, timestamp, and application checkpoint. Restore testing must create a separate EBS volume from the snapshot, attach it to an isolated instance, mount it read-only first, and validate expected files and SQLite integrity before any writable recovery. MongoDB must use its own consistent backup or coordinated snapshot plan.

This local Task 2.4 verifies bind-mount persistence and archive integrity only. It does not verify EBS provisioning, snapshot consistency, IAM, AWS restore, production MongoDB recovery, or EC2 performance.
