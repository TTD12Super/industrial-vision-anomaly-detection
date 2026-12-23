# Clean-host installation of Inspectra Release J

This procedure creates a separate protected-cloud installation. It does not migrate Release G or use a recovery ticket. Leave the existing EC2 instance, EBS, MongoDB, Cloudflare routes, schedules and SSM deployment workflow untouched.

## Independent approval and provisioning

Approve one Ubuntu 24.04 x86_64 Nitro EC2 instance in Sydney, a new uniquely formatted encrypted gp3 data volume in its AZ, the mount at /mnt/inspectra, an SSM role and outbound connectivity for SSM, GHCR and Cloudflare. Deny inbound app and MongoDB ports. Build the instance without old application containers, mounts, cached credentials or any connection to the old data plane. Keep the ordinary app, Cloudflared connector and shutdown timer disabled and inactive until acceptance. Allow only the dedicated host operators to control Docker and systemd. Reserve two dedicated Access origins, one for the transient health-only connector and one for the isolated ordinary application. Use a locally managed tunnel for the first and a separate tunnel for the second. Give the readiness service identity access only to health and use separately approved human operator/admin identities for the UI. Do not target the existing SSM deployment document at this host.

Start at 4 vCPU/8 GiB for one bounded CPU worker or select 8 vCPU/16 GiB if real-dataset resource preflight requires it. Allow at least 30 GiB root and a provisional 60 GiB data volume for immutable artifacts, cache, SQLite WAL, MongoDB and candidate outputs. Increase capacity using the real archive, expansion and candidate estimates. Use an initial approval cap of USD 6 for eight instance-hours, up to 90 GiB of baseline gp3 for one day and optional public IPv4 for egress with no inbound access. Approximate compute is USD 1.86 for eight hours on c7i.xlarge, or USD 3.73 on c7i.2xlarge. At USD 0.096–0.192/GiB-month, one day of 90 GiB adds roughly USD 0.29–0.58; one IPv4 adds USD 0.04. Approve transfer, snapshots, KMS, NAT or longer retention separately. Verify account rates before provisioning.

From a trusted clone, review the deployment checkpoint that contains this bootstrap and the approved GitHub [Release J publication](https://github.com/TTD12Super/industrial-vision-anomaly-detection/actions/runs/51124423986) and [pair artifact](https://github.com/TTD12Super/industrial-vision-anomaly-detection/actions/runs/51124423986/artifacts/17576430284). The application source remains ad14b06d37cc694fac3c875e47d3459665edc6b0. Export the reviewed host checkout to /opt/inspectra/releases/task4-9-training-safe-shutdown on the new host only, root-owned with directories 0755 and without group/world writes. Independently compare the installed helper hashes to the reviewed source. Using the protected directory /etc/inspectra (root:root 0700), approve these root-owned mode 0600 files:

- **clean-host.json** with exactly the keys shown below. The approver independently checks the real EC2 and attached EBS IDs, the new filesystem UUID, scope, exact protected Compose file and approved artifact inventory. Use the project mount path but never the old filesystem UUID.
- **approved-release-pairs.json** with the exact Release J SHA as the key and the approved Backend/Caddy digest values without the sha256 prefix, in the existing delivery schema.
- **compose.env** based on the reviewed deployment/compose.env.example. Use the new MongoDB credentials and private DNS target inspectra-mongodb:27017, explicit MONGODB_DATABASE and MONGODB_COLLECTION, the mounted state paths and the matching filesystem UUID. Set INSPECTRA_LOCALIZATION_METHOD=raw_patchcore and a new training namespace. Configure the scoped Cloudflare issuer, audience, readiness service ID, human identities and exact browser origins. Keep inference and training single-worker. The approved file hash is fixed for this first-install contract. Credential changes later require a reviewed replacement approval procedure.
- **access-readiness.curl** containing exactly the two Cloudflare service headers for the temporary health origin. Store separate root-owned 0600 readiness-tunnel.json and readiness-tunnel-credentials.json in root-owned /etc/inspectra/clean-readiness (0700). The first file contains only origin and tunnel_id. Match the approved origin and tunnel credentials TunnelID.
- **clean-artifacts.json** with a complete mapping of relative file paths under /mnt/inspectra/artifacts to their verified lowercase SHA-256 digests. Use the independent source inventory. It must include the frozen exact-knn and raw-patchcore bundles and the pinned Torch Hub repository and checkpoint beneath torch-hub. Keep all three trees root-owned without group/world-write permissions. The new host binds the encoder hub and both model directories read-only. Verify both frozen bundles independently before their approval. Never include a dataset, candidate or legacy mutable data in this inventory.

Clean-host approval schema, with placeholders requiring independent review:

```json
{
  "instance_id": "<new EC2 ID>",
  "volume_id": "<new encrypted EBS ID>",
  "filesystem_uuid": "<new filesystem UUID>",
  "mount": "/mnt/inspectra",
  "origin": "https://<dedicated-machine-health-origin>",
  "environment_sha256": "<approved compose.env SHA-256>",
  "inventory_sha256": "<approved clean-artifacts.json SHA-256>",
  "access_sha256": "<approved protected access-readiness.curl SHA-256>",
  "tunnel_sha256": "<approved clean-readiness/readiness-tunnel.json SHA-256>",
  "mongo_image": "mongo@sha256:<independently approved MongoDB image digest>",
  "helpers": {"<every path in clean_host.PINNED>": "<reviewed file SHA-256>"}
}
```

Obtain helper hashes in the trusted reviewed checkout with the following command. Release J's approved safe-stop controller remains byte-for-byte unchanged. The new clean-host approval covers the wrapper and other changed host inputs separately.

```bash
python3 -B - <<'PY'
import json
from pathlib import Path
from deployment.clean_host import PINNED, sha256
print(json.dumps({name: sha256(Path(name)) for name in PINNED}, indent=2, sort_keys=True))
PY
```

## Stage the dedicated host

1. Install Docker Engine and Compose v2, Python 3, util-linux, cloudflared, curl and SSM Agent. Mount the new encrypted volume by its new UUID via fstab. Run the reviewed storage-preflight initializer before starting Docker. Transfer the approved frozen bundles and cache from an independent verified package. Do not copy live MongoDB, SQLite, release checkpoints, data imports or training records. The only initial entry permitted under /mnt/inspectra/state is the generated storage marker.

   ```bash
   cd /opt/inspectra/releases/task4-9-training-safe-shutdown
   sudo bash deployment/storage-preflight.sh init /mnt/inspectra "$NEW_FILESYSTEM_UUID"
   sudo bash deployment/storage-preflight.sh check /mnt/inspectra "$NEW_FILESYSTEM_UUID"
   ```

2. Install the repository's existing app and safe-stop units, its MongoDB and Cloudflared ordering drop-ins and the six clean-host drop-ins in deployment/systemd/clean-host. Copy the latter to matching directories under /etc/systemd/system. The clean Docker storage drop-in replaces the old UUID-dependent file of the same name. Compare installed unit and drop-in bytes against the reviewed source before systemd-analyze verify and daemon-reload. Do not enable the app, Cloudflared or timer at this stage.

3. Create the internal Docker bridge inspectra-db-net and run only the dedicated systemd-managed inspectra-mongodb container, on that bridge only, with no published port and restart policy no. Use root-only /etc/inspectra/mongo.env with MONGO_INITDB_ROOT_USERNAME, MONGO_INITDB_ROOT_PASSWORD, MONGO_INITDB_DATABASE and approved APP_MONGO_USERNAME and APP_MONGO_PASSWORD containing distinct new application credentials. A root-managed, read-only /etc/inspectra/mongo-init.js can initialize the app user with this body:

   ```javascript
   const name = process.env.MONGO_INITDB_DATABASE;
   db.getSiblingDB(name).createUser({
     user: process.env.APP_MONGO_USERNAME,
     pwd: process.env.APP_MONGO_PASSWORD,
     roles: [{role: "readWrite", db: name}]
   });
   ```

   Create /mnt/inspectra/mongo and /mnt/inspectra/mongo-config on the dedicated volume. Let the reviewed official image's initialization own the directories. Install /etc/systemd/system/inspectra-mongodb.service with the independently approved exact digest from clean-host.json substituted below:

   ```ini
   [Unit]
   Description=Independent Inspectra MongoDB
   Requires=docker.service
   After=docker.service
   RequiresMountsFor=/mnt/inspectra

   [Service]
   Type=simple
   UMask=0077
   ExecStart=/usr/bin/docker run --rm --name inspectra-mongodb --restart=no --network inspectra-db-net --env-file /etc/inspectra/mongo.env --mount type=bind,source=/mnt/inspectra/mongo,target=/data/db --mount type=bind,source=/mnt/inspectra/mongo-config,target=/data/configdb --mount type=bind,source=/etc/inspectra/mongo-init.js,target=/docker-entrypoint-initdb.d/10-app.js,readonly mongo@sha256:<approved-digest> mongod --auth --bind_ip_all
   ExecStop=/usr/bin/docker stop --time 60 inspectra-mongodb
   TimeoutStopSec=75
   Restart=no
   ```

   Only the app account and its password go into compose.env, using the direct URI for inspectra-mongodb:27017 and the new database/authSource. The app database must be empty. No secrets belong in command arguments or logs. The bootstrap checks the direct local authenticated URI, rejects replica sets and mongos, and rejects existing documents.

   Use a separate root-only credential JSON for the ordinary application tunnel and a second Cloudflare Access application for its dedicated hostname. Install /etc/systemd/system/inspectra-cloudflared.service with the existing ordering and clean-host drop-ins. A minimal unit can run as a dedicated system user with systemd credentials:

   ```ini
   [Unit]
   Description=Independent Inspectra application tunnel

   [Service]
   User=cloudflared
   LoadCredential=tunnel.json:/etc/inspectra/app-tunnel-credentials.json
   LoadCredential=app-tunnel.yml:/etc/inspectra/app-tunnel.yml
   ExecStart=/usr/bin/cloudflared --no-autoupdate tunnel --config /run/credentials/inspectra-cloudflared.service/app-tunnel.yml run <approved-app-tunnel-id>
   NoNewPrivileges=yes
   ProtectSystem=strict
   PrivateTmp=yes
   Restart=on-failure
   ```

   Create the dedicated cloudflared system user. In root-owned app-tunnel.yml, use /run/credentials/inspectra-cloudflared.service/tunnel.json as credentials-file. Route only the dedicated application hostname to http://127.0.0.1:8080, with an http_status:404 catch-all. Keep this unit inactive during first-install.

   ```bash
   sudo systemd-analyze verify /etc/systemd/system/inspectra-app.service \
       /etc/systemd/system/inspectra-mongodb.service /etc/systemd/system/inspectra-cloudflared.service \
       /etc/systemd/system/inspectra-safe-stop.service /etc/systemd/system/inspectra-safe-stop-request.service \
       /etc/systemd/system/inspectra-safe-stop.timer
   sudo systemctl daemon-reload
   sudo systemctl start docker.service
   sudo docker network create --driver bridge --internal inspectra-db-net
   sudo systemctl start inspectra-mongodb.service
   ```

4. Pull the immutable published images on the new host. The installer does not pull or build and independently checks these digests, the OCI revision and the running identities. Prepare the dedicated health-only origin and service identity while ordinary routing remains fenced.

   ```bash
   sudo docker pull ghcr.io/ttd12super/inspectra-backend@sha256:01335c4ae0f2989f542ea83a2fa0a5c28570ff58132281d39f9c4b84629f1ef8
   sudo docker pull ghcr.io/ttd12super/inspectra-caddy@sha256:73e6b7e1cf4db1bad6049eaf8b3320a47c14b61ec96adbe1ffe92bfef6c29309
   sudo /usr/bin/python3 deployment/clean_host.py first-install
   ```

Expect a closed first-install gate and transaction journal before Compose starts. The short-lived HTTPS connector proxies only GET /api/health; it must show connected MongoDB, approved frozen AI and verified Raw PatchCore on the exact pair. Only then are releases.json with previous: null and first-install-commit.json durably committed. The installer verifies the standard empty ledger once more as UID 10001 while the active-work lock is exclusive, opens the exact owned gate, then removes the journal. Ordinary start, shutdown and connector helpers refuse while the journal exists. Ordinary legacy deploy, rollback and recovery are excluded on the clean host. The clean-host SSM deployment path and future upgrade/rollback qualification are separate work.

If the command fails, keep ordinary routing and the timer disabled. Record the error, checkpoint, receipt, gate and running container identities without printing protected files. Resolve the reported prerequisite and rerun the same command with the same files and image pair. During interruption the transient readiness unit is independently bounded. Wait for it to exit. A committed-but-interrupted activation resumes under the same release lock. Never delete a journal, create a previous release entry, force-open the gate, or change approval to make a pending transaction pass. If a marker, mount, image identity, external writer or state combination is uncertain, stop and obtain independent reconciliation.

## Acceptance before routing

After the command reports acceptance, start the ordinary app unit; the new drop-in delegates to the existing liveness and guarded stop protocol with separately approved storage identity. Only then start the dedicated **isolated application** Cloudflare connector and verify authenticated readiness, machine denial on non-health endpoints and human access. For a daylight app restart, first use the guarded restart preparation, then let systemd stop and start the unit:

```bash
sudo /usr/bin/python3 deployment/clean_host.py prepare-restart
sudo systemctl restart inspectra-app.service
```

Proceed with systemctl restart only if preparation exits zero. The restart gate denies new work, can be retried by the same command, and reopens only after both application containers have stopped and durable work is idle. Verify the same checkpoint, frozen artifacts, and authenticated readiness. Test an idle workload-aware shutdown in an approved window and normal restart, plus active and unresolved work refusal with isolated test data. For the isolated host's approved after-hours test, start the safe-stop request unit, observe the local recheck and gracefully start the instance during the next operating window. Do not enable a schedule until these checks pass.

Import one independently sourced real dataset via managed import; run full validation; submit one job using its new import and validation identifiers. Verify SUCCEEDED, one child exit with code 0, both candidate manifests and pairing using scripts/verify_generic_artifact_bundle.py --pair EXACT_DIR PATCH_DIR, and unchanged frozen serving inference. Leave the candidate deployment-unauthorized. No legacy history transfers with this acceptance.

Any production route change requires separate owner approval, a pre-cutover backup of the new state and a separately reviewed traffic rollback. Returning traffic to Release G does not migrate writes from the clean site. Preserve the old state and unresolved records for a separately approved recovery or archival procedure.

## Qualification scope

Run deployment/tests/test_clean_host.py on isolated Ubuntu and run deployment/ci/verify_clean_host_pair.sh on an Ubuntu Docker runner to inspect and execute the exact published images without publishing or rebuilding. The host test uses doubles for Nitro, Docker and Cloudflare. The pair smoke exercises the regular SQLite schema and an actual bounded worker subprocess with a cooperative stop; it does not provide a frozen-artifact training success claim. The isolated Nitro/EBS install, real Access, normal service restart and shutdown, and real dataset training remain mandatory operational acceptance.
