# Task 4.8 — EC2 startup and recovery operations

This configuration is a reviewed deployment candidate. It has not been installed on EC2, and no AWS resource was changed or rebooted.

## Lifecycle ownership and recovery boundary

Systemd owns host ordering. Docker is gated on `/mnt/inspectra` and its UUID preflight before the daemon can start. The existing `inspectra-mongodb.service` remains the MongoDB owner; its narrow drop-in requires Docker first and binds it to Docker's lifecycle. The app unit requires Docker and MongoDB, verifies storage again, validates the protected `releases.json` current image pair, confirms that both digest images are already local and have matching source-revision labels, performs a bounded authenticated MongoDB ping from a temporary non-root Backend-image container, then runs Compose with `--no-build --pull never` and waits for both configured liveness checks. Caddy starts after Backend health through Compose's existing dependency.

Compose sets Backend and Caddy restart policy to `no`. This is deliberate: Docker must not auto-start them ahead of the EBS and authenticated Mongo checks. MongoDB retains Docker policy `no` and stays systemd-managed. Cloudflared requires the app unit and starts last. **Tunnel startup does not perform a public authenticated readiness request.** The previously used `/etc/inspectra/access-readiness.curl` was deleted. The Backend accepts only `Cf-Access-Jwt-Assertion`, verifies its signature, issuer, audience, expiry, subject and email, then checks the email against the operator allowlist. Raw `CF-Access-Client-Id/Secret` headers are not application credentials. A service token sent to Cloudflare Access cannot be assumed to produce an application-authorized email identity. The startup path therefore uses local liveness and an authenticated MongoDB ping only; public authenticated readiness remains a separate operator/release acceptance gate. No interactive browser cookie or Access credential is required for unattended host boot.

The app unit is a bounded oneshot with no runtime watchdog. It retries no failed startup indefinitely. After an unexpected Backend/Caddy container exit, Docker will leave the container stopped. An operator must first confirm training, evaluation, import, activation, and other persistent writes are idle, then run `systemctl restart inspectra-app.service`. That gate is intentional until Task 4.9 defines race-safe training-aware lifecycle handling. A Docker or MongoDB daemon/service stop binds the app and Tunnel down; bringing the dependency back does not silently restart the Backend. Start the app after checking MongoDB and workload state. This separates automatic host-boot startup and bounded dependency ordering from post-start workload recovery.

Readiness levels remain distinct:

1. Docker container health is listener liveness only.
2. The startup DB probe uses the protected `MONGODB_URI` from the env file and authenticates with MongoDB; it logs only pass/fail.
3. Public application readiness is verified separately using an approved, valid Access identity. `public_readiness.py` accepts a protected curl config for this explicit check, but that file is not installed or required by system startup. `release.sh deploy/rollback` continues to require its own valid authenticated readiness credential at the time of the release operation.

## Install and enable (future approved maintenance window)

Run only after the Task 4.8 source is present at `/opt/inspectra/releases/task4-3-mongodb-network`, `/etc/inspectra/compose.env` is root-owned mode `0600`, the EBS filesystem UUID is confirmed, and operators have confirmed all model/data lifecycle operations are idle. Public readiness credentials are not part of this installation. Do not run during this task.

First record the existing configuration state. The backup directory must be new; do not overwrite an earlier backup:

```sh
backup=/var/backups/inspectra/task4-8-before
sudo test ! -e "$backup" || { echo "Backup path already exists; choose and record a new path." >&2; exit 1; }
sudo install -d -o root -g root -m 0700 "$backup"
for p in \
  systemd/system/docker.service.d/inspectra-storage.conf \
  systemd/system/inspectra-mongodb.service.d/docker-order.conf \
  systemd/system/inspectra-cloudflared.service.d/app-order.conf \
  systemd/system/inspectra-app.service; do
  if sudo test -e "/etc/$p"; then
    sudo install -D -o root -g root -m 0600 "/etc/$p" "$backup/$p"
  else
    sudo install -D -o root -g root -m 0600 /dev/null "$backup/$p.absent"
  fi
done
```

Install the host storage guard and existing preflight, then install only these Task 4.8 units/drop-ins. The files under `/etc/systemd/system` are systemd configuration; preserve unrelated drop-ins:

```sh
cd /opt/inspectra/releases/task4-3-mongodb-network
sudo install -d -o root -g root -m 0755 /usr/local/lib/inspectra
sudo install -o root -g root -m 0750 deployment/systemd/storage-guard /usr/local/lib/inspectra/storage-guard
sudo install -o root -g root -m 0644 deployment/storage-preflight.sh /usr/local/lib/inspectra/storage-preflight.sh
sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-app.service /etc/systemd/system/inspectra-app.service
sudo install -D -o root -g root -m 0644 deployment/systemd/docker.service.d/inspectra-storage.conf /etc/systemd/system/docker.service.d/inspectra-storage.conf
sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-mongodb.service.d/docker-order.conf /etc/systemd/system/inspectra-mongodb.service.d/docker-order.conf
sudo install -D -o root -g root -m 0644 deployment/systemd/inspectra-cloudflared.service.d/app-order.conf /etc/systemd/system/inspectra-cloudflared.service.d/app-order.conf
```

Before reboot, existing Backend and Caddy containers created by the previous Compose revision may still have `unless-stopped`. While the stack is healthy and workload-idle, change only these two known containers' policies; this does not restart them. Verify exact names and project labels before proceeding:

```sh
sudo docker inspect --format '{{.Name}}|{{index .Config.Labels "com.docker.compose.project"}}|{{.HostConfig.RestartPolicy.Name}}' inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
sudo docker update --restart=no inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
sudo docker inspect --format '{{.Name}}|{{.HostConfig.RestartPolicy.Name}}' inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
```

Stop if names/project labels differ or the second command does not show `no` for both. Then validate and activate without pulling or rebuilding:

```sh
sudo bash deployment/storage-preflight.sh check /mnt/inspectra 1d6ae6a8-a402-4ce7-b90b-6d8c732fe976
sudo systemctl daemon-reload
sudo systemd-analyze verify inspectra-app.service docker.service inspectra-mongodb.service inspectra-cloudflared.service
sudo systemctl enable inspectra-app.service
sudo systemctl start inspectra-app.service
sudo systemctl restart inspectra-cloudflared.service
sudo systemctl --no-pager --full status inspectra-app.service inspectra-mongodb.service inspectra-cloudflared.service
```

The start helper reads the accepted image references from the release checkpoint and refuses missing local images; it does not pull. Changing restart policy does not stop current containers. `systemctl start inspectra-app.service` may recreate/restart a service if Compose detects drift; run it in a maintenance window. Restarting Cloudflared applies the new dependency ordering and interrupts public access briefly. It does not test public readiness. If either start fails, leave persistent state in place and inspect only the unit result and redacted journal messages. Do not delete containers, image checkpoint, or data as a repair step.

After local startup passes, perform public authenticated readiness only when an authorized, nonexpired Access identity is available and produces the required application operator email claim. Create the curl config through the approved secret process as root-owned mode `0600`, do not put its values in shell arguments/history/logs, run the following check, then securely remove the temporary config. If no suitable noninteractive Access identity and protected credential-delivery mechanism exists, record public readiness as pending; do not use an interactive browser cookie as a permanent boot dependency:

```sh
sudo /usr/bin/python3 deployment/systemd/public_readiness.py \
  --url https://lamkhang.site/api/health \
  --curl-config /etc/inspectra/access-readiness.curl --timeout 300
```

`release.sh deploy/rollback` also requires a currently valid operator-authorized readiness credential. Startup and releases use the same `/run/lock/inspectra-release.lock`; startup fails quickly if a release owns the lock, and a release fails quickly if startup owns it. Do not run `systemctl stop/restart docker`, `inspectra-mongodb`, or the host during an active release. After a Docker/Mongo service restart, those bound units remain stopped until an operator verifies the release has ended and the workload is idle, starts Docker/MongoDB, and then starts the app. This avoids concurrent Compose mutations; it is not a crash watchdog. The shared nonblocking lock does not queue a system shutdown behind a release operation.

## Rollback

Rollback the Task 4.8 startup configuration only in an approved maintenance window. Stop Tunnel before app; persistent EBS and MongoDB data are not removed:

```sh
sudo systemctl stop inspectra-cloudflared.service inspectra-app.service
sudo systemctl disable inspectra-app.service
```

Stopping Tunnel and the application interrupts public access and stops Backend/Caddy; perform this in a maintenance window. Restore the saved unit files (and remove only those with `.absent` markers), then restore the accepted production Compose definition and the existing container restart policies:

```sh
set -eu
backup=/var/backups/inspectra/task4-8-before
for rel in \
  systemd/system/docker.service.d/inspectra-storage.conf \
  systemd/system/inspectra-mongodb.service.d/docker-order.conf \
  systemd/system/inspectra-cloudflared.service.d/app-order.conf \
  systemd/system/inspectra-app.service; do
  target="/etc/$rel"
  if sudo test -f "$backup/$rel.absent"; then
    sudo rm -f -- "$target"
  elif sudo test -f "$backup/$rel"; then
    sudo install -D -o root -g root -m 0644 "$backup/$rel" "$target"
  else
    echo "Missing rollback record for $target" >&2
    exit 1
  fi
done
sudo git -C /opt/inspectra/releases/task4-3-mongodb-network show 5b0cc2f631e47726112d2ba7108a40a585aeb310:deployment/compose.yaml \
  | sudo tee /opt/inspectra/releases/task4-3-mongodb-network/deployment/compose.yaml >/dev/null
sudo systemctl daemon-reload
sudo systemd-analyze verify docker.service inspectra-mongodb.service inspectra-cloudflared.service
sudo docker inspect --format '{{.Name}}|{{index .Config.Labels "com.docker.compose.project"}}' inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
sudo docker update --restart=unless-stopped inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
sudo docker inspect --format '{{.Name}}|{{.HostConfig.RestartPolicy.Name}}' inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1
```

Verify project labels and confirm `unless-stopped` for both containers. Start the existing systemd MongoDB service, then use the prior accepted Compose operating procedure to start Backend/Caddy and Cloudflared. Do not reset `releases.json`, delete storage, or modify MongoDB data. If rolling back image versions too, use the existing `deployment/release.sh rollback` procedure; it preserves storage and independently checks readiness. That operation still requires a currently valid authenticated readiness credential.

To restore service without reboot, after confirming MongoDB and workload-idle run the storage preflight and start the existing pair without build or pull:

```sh
sudo bash /opt/inspectra/releases/task4-3-mongodb-network/deployment/storage-preflight.sh check /mnt/inspectra 1d6ae6a8-a402-4ce7-b90b-6d8c732fe976
sudo systemctl start inspectra-mongodb.service
sudo docker compose --project-directory /opt/inspectra/releases/task4-3-mongodb-network/deployment \
  --env-file /etc/inspectra/compose.env \
  -f /opt/inspectra/releases/task4-3-mongodb-network/deployment/compose.yaml \
  -f /opt/inspectra/releases/task4-3-mongodb-network/deployment/compose.production.yaml \
  up --detach --no-build --pull never backend caddy
sudo systemctl start inspectra-cloudflared.service
```
After a Docker or MongoDB service restart, explicitly start and verify MongoDB, confirm workload-idle, then start the application and its Tunnel:

```sh
sudo systemctl start docker.service inspectra-mongodb.service
sudo systemctl is-active --quiet inspectra-mongodb.service
sudo systemctl start inspectra-app.service
sudo systemctl start inspectra-cloudflared.service
```

## Controlled reboot acceptance

Do not reboot until Task 4.9 defines training-safe shutdown and the operator confirms no training, evaluation, import, activation, or persistent write is active. Record current unit/image identities and confirm backup status. After installation, first validate the unit graph and perform non-reboot starts. Public readiness after reboot is a separate operator-authenticated acceptance step, not a Cloudflared start hook. For the separately approved controlled reboot:

```sh
sudo systemd-analyze verify inspectra-app.service docker.service inspectra-mongodb.service inspectra-cloudflared.service
sudo systemd-analyze critical-chain inspectra-app.service
sudo systemctl reboot
```

After reconnection, verify without printing environment values:

```sh
findmnt --target /mnt/inspectra --output TARGET,FSTYPE,UUID
sudo bash deployment/storage-preflight.sh check /mnt/inspectra 1d6ae6a8-a402-4ce7-b90b-6d8c732fe976
sudo systemctl --no-pager --full status docker.service inspectra-mongodb.service inspectra-app.service inspectra-cloudflared.service
sudo docker inspect --format '{{.Name}}|{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{end}}|{{.HostConfig.RestartPolicy.Name}}' inspectra-task2-2-backend-1 inspectra-task2-2-caddy-1 inspectra-mongodb
sudo journalctl -u docker.service -u inspectra-mongodb.service -u inspectra-app.service -u inspectra-cloudflared.service --since boot --no-pager
```

Acceptance requires storage UUID/preflight pass before Docker, MongoDB service active and authenticated ping before app activation, local Backend/Caddy health, Cloudflared active after app startup, and a separate authenticated public readiness result when an approved valid Access identity is available. Expected restart policy is `no` for Backend/Caddy/MongoDB, with no unauthorized port publication and no change to the release checkpoint or persistent state. If any gate fails, preserve state, stop at the failing gate, and use the rollback procedure after workload review.

## Local verification boundary

The production host, systemd, Docker daemon, MongoDB, Cloudflared and HTTPS endpoint were not accessed by Task 4.8 implementation. Validate scripts and dependency graph locally; run `systemd-analyze verify` on Ubuntu 24.04 before any EC2 installation. The accepted Task 2.5 evidence established local Compose recovery behavior but did not prove cached MongoClient recovery on EC2.
