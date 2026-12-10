# Inspectra image release and deployment operations

This guide prepares a controlled image delivery path. It does not configure GitHub environments, publish images, connect to an EC2 host, or establish production readiness.

## CI and release boundaries

- `.github/workflows/ci.yml` runs on pull requests and pushes to `main` or `develop`, plus manual dispatch. It has `contents: read`, no secrets, no registry login, and no deployment operation. It clean-builds the official Linux amd64 Backend runtime and test targets plus the Caddy image, validates rendered Compose network/storage policy, runs offline import/image checks, and executes the listed synthetic focused tests in a non-root container.
- Real processed-MVTec manifest tests are not put in public CI. Their accepted private Linux evidence remains tied to its recorded source revision. A later release reviewer must ensure that evidence and the proposed release commit are compatible. The historical Task 2.1 workflow and its failure conclusion/skip policy are unchanged.
- `.github/workflows/release-images.yml` is manual only and refuses refs other than `main`. Configure the `ghcr-release` GitHub Environment with a required human reviewer before use. The environment gate applies before the job starts. The job then builds and tests locally on the runner, checks that the source-SHA registry tags do not already exist, and pushes only after all qualification steps pass. It does not deploy. The package-write permission exists only in this protected job; the login value is GitHub's short-lived `GITHUB_TOKEN`, supplied through stdin and never printed.
- The single publish job tests the local image and pushes that same local image/tag, avoiding a second nondeterministic rebuild or multi-gigabyte image artifact transfer. It publishes two packages sequentially; GHCR has no two-image transaction, so a partial push is possible. A digest pair is reported only after both pushes succeed. If either push fails, treat any pushed tag as an orphaned partial release, do not deploy or retry blindly, and use a separately approved recovery plan. The host release script also rejects a pair unless both pulled images carry the same valid 40-character source revision label; pull/label failure occurs before service activation.
- Tags are `sha-<40-character-source-commit>`. The workflow checks for an existing manifest and fails closed on registry/authentication errors. GHCR itself does not enforce immutability for these tags; serialize writers, keep package write access restricted to the release workflow, and deploy only recorded `@sha256:` references. Digest references remain stable even if a tag is later moved.

## Runner budget and repository/package setup

The selected `ubuntu-24.04` public standard runner is x64 with 4 CPUs, 16 GB RAM and 14 GB SSD. The workflows print actual runner resource details and require at least 8 GiB free before Docker work; each substantial build is sampled every two seconds and terminated if free disk falls below 4 GiB. Jobs are sequential, time-bounded, and do not export image tarballs or configure a persistent cache. The runtime and test images were approximately 2.20 GB and 2.22 GB in prior Phase 2 evidence; those logical image sizes do not equal peak disk use.

The connected GitHub repository was read-only verified as public with default branch `main`. Standard hosted Linux runner use is currently free and unlimited for public repositories. Account-specific plan/billing and current repository Actions settings were not re-read in this task. Private-repository runner use can consume included minutes and may incur overage. GHCR package storage and transfer can be plan-dependent. No package existence or visibility was verifiable here. Before first publication, decide package visibility deliberately: new personal-account packages default private; making a package public cannot be reversed to private. Link each package to this repository and grant the workflow access. Keep packages private unless public image access is explicitly approved; a future EC2 pull path will then need a separately approved read-only registry credential or another approved auth design.

The first workflow `workflow_dispatch` run must be started from `main`; GitHub only exposes a newly added dispatch workflow after it is present on the default branch. Do not merge the candidate workflow simply to test it. The next action is review, then an approved PR/merge to `main`; only after the ordinary CI check passes should an authorized reviewer dispatch the release workflow.

## Image identities and runtime contract

Release names are:

```text
ghcr.io/ttd12super/inspectra-backend:sha-<source-commit>
ghcr.io/ttd12super/inspectra-caddy:sha-<source-commit>
```

The release job records the registry digest for each image in the workflow summary. Compose now reads both `INSPECTRA_BACKEND_IMAGE` and `INSPECTRA_CADDY_IMAGE`; production values must be full registry references ending in `@sha256:<64 lowercase hex>`. The accepted runtime remains amd64, Python 3.13.15, CPU PyTorch 2.14.0+cpu, torchvision 0.29.0+cpu, UID/GID 10001, one Uvicorn worker, private Backend port 8000, loopback-only Caddy, read-only frozen artifact mounts, and external persistent storage.

The official Backend build uses the digest-pinned Python base and existing hash-locked requirements. Caddy uses the Linux amd64 manifest digest for the official `caddy:2.10.2-alpine` image: `sha256:d8c17a862962def15cde69863a3a463f25a2664942eafd7bdbf050e9c3116b83`. The Caddy Dockerfile build is constrained to `linux/amd64`; the digest was checked against Docker Hub's image-layer listing for that platform. No dependency locks are changed here.

CI does not mount or copy AI artifacts. The runtime probe runs without network access and with offline model-cache settings. It checks CPU-only Torch/torchvision, native NMS, imports, `pip check`, non-root UID/GID, expected writable paths, absence of test-only/GPU packages, and prohibited payload file suffixes under `/app` and `/opt/inspectra`. Caddy's Dockerfile-specific ignore file restricts its source context to its static frontend and Caddyfile.

## Guarded host deployment and rollback

`deployment/release.sh` is an operator-run Linux x86_64 script, not a GitHub deployment job. It requires root, `flock`, Docker Compose, Python 3, curl, the configured storage UUID, and an existing reviewed digest checkpoint. The first live release must be initialized from an independently reviewed already-running digest pair; the script intentionally refuses an uninitialized state. Example checkpoint file on the EBS mount:

```json
{"backend":"ghcr.io/ttd12super/inspectra-backend@sha256:<reviewed-backend-digest>","caddy":"ghcr.io/ttd12super/inspectra-caddy@sha256:<reviewed-caddy-digest>"}
```

Create `$INSPECTRA_STORAGE_ROOT/.inspectra-release-state` as root-owned mode `0700`, and `releases.json` as root-owned mode `0600`. Record only image digests there; do not store tokens. Initial content is one reviewed current pair with `previous` set to `null`:

```json
{"current":{"backend":"ghcr.io/ttd12super/inspectra-backend@sha256:<reviewed-backend-digest>","caddy":"ghcr.io/ttd12super/inspectra-caddy@sha256:<reviewed-caddy-digest>"},"previous":null}
```

After a successful deploy or rollback, the script atomically records the new current and prior pair in this one checkpoint file. Keep this state on the verified persistent filesystem.

Store the completed Compose environment file and the Access curl config as root-owned mode `0600`; never pass their contents as arguments or print them. The curl config may contain only a Cloudflare Access session-cookie header or Access service-token headers. Prefer a short-lived Access credential whose resulting edge-issued JWT represents an operator allowed by the backend. A service token alone may satisfy the Access edge but not the application's verified-operator allowlist. The script makes the readiness request through the supplied HTTPS origin without following redirects, suppresses response bodies, and requires HTTP 200 plus `status=ok`, connected MongoDB, ready AI, deployment authorization, and artifact integrity. Cloudflare issuer/signature/allowlist enforcement remains in the application; Access is an additional edge control.

Example deploy after storage, package pull credentials, current checkpoint, environment file, and readiness credential are independently set up:

```sh
sudo bash deployment/release.sh deploy \
  'ghcr.io/ttd12super/inspectra-backend@sha256:<new-backend-digest>' \
  'ghcr.io/ttd12super/inspectra-caddy@sha256:<new-caddy-digest>' \
  /etc/inspectra/compose.env /mnt/inspectra '<verified-filesystem-uuid>' \
  'https://<approved-deployment-origin>' /etc/inspectra/access-readiness.curl
```

The script runs the existing ext4/xfs + UUID + UID/GID storage preflight, renders and checks Compose, pulls only the two selected image digests, and uses `docker compose up --detach --no-build`. It never runs `down`, deletes a bind mount, resets state, or restores a database. A host-wide `flock` prevents concurrent deploy/rollback. It waits up to five minutes for Docker liveness checks and then up to five minutes for authenticated application readiness. On failure it reapplies the previous image pair and verifies it; if rollback verification also fails, it reports that state must be preserved and investigated. Image rollback does not roll back MongoDB, SQLite or filesystem state.

Rollback uses the same protected files and readiness credential:

```sh
sudo bash deployment/release.sh rollback \
  /etc/inspectra/compose.env /mnt/inspectra '<verified-filesystem-uuid>' \
  'https://<approved-deployment-origin>' /etc/inspectra/access-readiness.curl
```

The script was not run against a live service. Its host-only Linux behavior and Cloudflare Access flow remain unverified. Do not use it until real EBS mount, credentials, image pulls, authenticated readiness, backups, and rollback have passed later deployment gates.

## Scope and deferred gates

This task does not publish packages, create GHCR packages, push Git, run workflows, or contact an EC2 host. It does not verify an actual Access-protected HTTPS response or Caddy behavior in the production topology. Still-required gates include the official Backend Dockerfile clean build through this new pipeline; Linux ext4/xfs mount preflight; EBS provisioning, snapshot and isolated restore; production application readiness and representative authenticated inference; authenticated unknown-route behavior; cached MongoClient outage recovery; Cloudflare Access and HTTPS/browser verification; Caddy route/cache/origin-bypass checks; private Backend/database ingress; resource, disk, rate limits, monitoring; training capacity and training-safe scheduled shutdown; and deployment/rollback rehearsal on isolated production-like infrastructure.
