# Inspectra image release, deployment, and rollback operations

For the current guarded production delivery and recovery procedure, follow
[`production-delivery-operations.md`](production-delivery-operations.md). The
historical first-install and proposed OIDC sections below describe the earlier
deployment design. The current release script requires an existing checkpoint.

This is an operator procedure, not a live deployment or production-readiness claim. GitHub image publication and EC2 deployment are separate approvals and workflows.

## Accepted image pair and source identities

The owner-accepted published pair was qualified and published from source `d014e762e3b605df51ee95b6a5e3e4de1a886ee0`:

```text
INSPECTRA_BACKEND_IMAGE=ghcr.io/ttd12super/inspectra-backend@sha256:9896e8b49081e0fe6ea759a6291ddff1cfb8aaf33e5e125ee050dc9ca31f7339
INSPECTRA_CADDY_IMAGE=ghcr.io/ttd12super/inspectra-caddy@sha256:11a39eab9cddc51420087ef8b2a6a3e6c6201a2280e6b103b0718d756ea2422a
```

The release branch now contains workflow-only changes through `a3674f7884fa4ab0f46cffd268f4c3af77f39d63`. That newer workflow revision was not the source of the accepted image pair. The owner approved both GHCR packages as Public. The Backend test image is not published. Do not infer that the current release-branch source has a newly published image pair until its manual release workflow qualifies that exact SHA.

## CI, publication, and deployment boundaries

- Ordinary CI (`.github/workflows/ci.yml`) is read-only and does not publish images or deploy. It validates source and builds images only on its configured events.
- `.github/workflows/release-images.yml` is manual-dispatch only and accepts `refs/heads/release/inspectra-task3-1`. Its frontend test job is read-only. The publication job is gated by `ghcr-release`, has package-write permission only within that job, and publishes only after all required qualification steps succeed. It records immutable manifest digests and does not deploy.
- The first dispatchable copy of a workflow must be registered on the default branch. The default-branch copy remains guarded to the dedicated release branch; dispatch the release workflow with that release branch selected. Do not weaken the branch guard to make dispatch available.
- The owner-confirmed public package policy allows digest pulls without a GHCR credential. Publication still requires the protected GitHub Environment and package-write permission.
- No GitHub Actions job currently has an approved EC2 target or AWS role. Do not add a host-targeting workflow until Phase 4 establishes and reviews the instance identity, IAM scope, environment approval, and exact deployment procedure.

## Runtime configuration and secret custody

Use one completed Compose environment file for both Compose interpolation and Backend `env_file` injection. Store the production file outside the checkout, for example `/etc/inspectra/compose.env`, root-owned with mode `0600`. The separate Access readiness curl config must also be root-owned mode `0600`. Never put values in command arguments, shell history, CI logs, Git, image labels, GHCR, or evidence reports.

`INSPECTRA_RUNTIME_ENV_FILE` points at that same protected file. Set it to the absolute production path in the file itself, and pass that same path to `docker compose --env-file`. The repository-local example uses `./.env.compose` beside `deployment/compose.yaml`; its placeholders must be replaced before startup.

Configuration inventory (names only; never read or report values):

| Class | Variables / material |
| --- | --- |
| Non-secret deployment | `INSPECTRA_RUNTIME_ENV_FILE`, `INSPECTRA_HTTP_PORT`, `INSPECTRA_BACKEND_IMAGE`, `INSPECTRA_CADDY_IMAGE`, `INSPECTRA_STORAGE_ROOT`, `INSPECTRA_STORAGE_UUID`, `INSPECTRA_EXACT_KNN_HOST_PATH`, `INSPECTRA_PATCHCORE_HOST_PATH`, request/upload/image limits, concurrency, localization, training namespace/poll settings |
| Database credential/config | `MONGODB_URI`, `MONGODB_DATABASE`, `MONGODB_COLLECTION`, `MONGODB_TIMEOUT_MS` |
| Backend application secrets | `INSPECTRA_ADMIN_TOKEN`, `INSPECTRA_ACCESS_ISSUER`, `INSPECTRA_ACCESS_AUDIENCE`, operator/admin identity allowlists, `INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST` |
| Browser policy | `INSPECTRA_ALLOWED_BROWSER_ORIGINS`, `CORS_ORIGINS` |
| Cloudflare connector | Tunnel connector credential/configuration, provisioned separately in Phase 5 and mounted as a protected runtime file; it is not a Compose variable in this stack yet |
| Deployment authentication | No long-lived GitHub AWS key. Proposed future GitHub OIDC role and SSM instance profile are not provisioned. GHCR image pull is anonymous under the owner-approved public package policy. |

Protect host access to Docker because container environment values can be inspected by privileged Docker administrators. Keep Cloudflare Access credentials out of the Backend environment; the operator readiness credential belongs only in the separate curl config. A Cloudflare service token is not proof of an application-authorized operator.

## Future AWS deployment authentication design

Preferred candidate: a manually approved GitHub Environment job exchanges a GitHub OIDC token for short-lived AWS credentials, then invokes Systems Manager Run Command on one explicitly identified managed EC2 instance. Scope the role trust to this repository and the exact deployment environment/ref using `token.actions.githubusercontent.com:sub` and `aud=sts.amazonaws.com`; scope permissions to the one SSM document and one instance, and permit only the deployment actions required. The instance uses an instance profile for SSM management. Do not expose SSH to GitHub runners and do not store long-lived AWS keys in GitHub.

This is a design only. It is not implemented or activated because AWS account, region, role, environment, managed-instance ID, and an allowlisted remote command/document have not been selected. A deployment workflow must accept only a complete matching image pair by digest, serialize on the production environment, execute the host-side release procedure, and report status without echoing configuration. AWS documents GitHub OIDC federation and recommends restricting the role subject to a repository/ref or environment; SSM Run Command is available for managed EC2 nodes and has no additional charge for EC2 nodes. [AWS OIDC trust guidance](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_create_for-idp_oidc.html), [Systems Manager Run Command](https://docs.aws.amazon.com/systems-manager/latest/userguide/run-command.html)

## Host prerequisites and configuration

Before a production start, independently verify the EC2 identity/architecture, the mounted EBS filesystem UUID and type, storage ownership, read-only frozen artifact trees, pinned DINOv2 cache availability, private MongoDB connectivity, and protected runtime configuration. Backend runs non-root as UID/GID `10001:10001`, uses one Uvicorn worker, exposes only private port 8000, and receives read-only Exact-kNN/PatchCore mounts. Caddy publishes only on host loopback for the planned Tunnel path. Restrict security groups to the approved tunnel/management design; do not expose Backend or MongoDB. AWS describes security groups as stateful firewalls and recommends least-privilege ingress. [EC2 security groups](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/creating-security-group.html)

Prepare `/etc/inspectra/compose.env` through the approved secret process. Include the exact accepted image digests above until a later exact-SHA release supersedes them. Set `INSPECTRA_RUNTIME_ENV_FILE=/etc/inspectra/compose.env`. Set `INSPECTRA_STORAGE_ROOT`, `INSPECTRA_STORAGE_UUID`, both artifact host paths, MongoDB settings, application security settings, and matching origin/CORS allowlists. For this EC2 MongoDB service use hostname `inspectra-mongodb`, database `industrial_anomaly_detection`, and `authSource=industrial_anomaly_detection`; keep its password only in the protected file and URL-encode reserved characters. The release script validates both Compose files and refuses image pulls unless `inspectra-db-net` is already an internal bridge. Never copy a live environment file into the repository.

Run from the reviewed source checkout on the host. Validate files and storage before Compose:

```sh
sudo bash deployment/storage-preflight.sh check /mnt/inspectra '<verified-filesystem-uuid>'
sudo INSPECTRA_RUNTIME_ENV_FILE=/etc/inspectra/compose.env docker compose \
  --project-directory deployment --env-file /etc/inspectra/compose.env \
  -f deployment/compose.yaml -f deployment/compose.production.yaml config --quiet
```

### First deployment (no previous release checkpoint)

There is no prior image pair to restore on a first install. `release.sh deploy` now supports an absent `releases.json`: it validates the digest refs and same-source image labels, pulls both images, activates the pair, then requires liveness and authenticated application readiness. It atomically records the first current pair only after those checks pass. If readiness fails, it writes no checkpoint and does not claim automatic rollback; preserve the data and follow the first-install recovery procedure. Do not create a fake prior release entry.

The standard release script requires a previous recorded pair for an upgrade rollback. For the first deployment, use the same validation sequence explicitly: check the EBS mount and artifacts, render the base Compose file together with `compose.production.yaml`, pull the two accepted digest images, verify matching revision labels, start with `up --detach --no-build`, verify Docker liveness and authenticated `/api/health`, and only then create the root-owned `0700` state directory and atomically initialized `0600` `releases.json` containing that verified pair as `current` and `previous: null`. The implementation path for first install is the `deploy` action without an existing checkpoint; it performs this sequence and records state after readiness. Do not initialize release state before readiness.

### Upgrade and rollback

Before a deployment, an operator must confirm that training, evaluation, dataset import, activation, and other persistent-state mutations are idle. The current protected management status does not expose a reliable, race-free host deployment lock over those operations; therefore the operator confirmation is a required manual precondition and live deployment remains gated until a reviewed maintenance/quiescence procedure is in place. Do not deploy through active model lifecycle work.

Use the digest-pinned pair and the same protected files:

```sh
sudo bash deployment/release.sh deploy \
  'ghcr.io/ttd12super/inspectra-backend@sha256:<backend-digest>' \
  'ghcr.io/ttd12super/inspectra-caddy@sha256:<caddy-digest>' \
  /etc/inspectra/compose.env /mnt/inspectra '<verified-filesystem-uuid>' \
  'https://<approved-origin>' /etc/inspectra/access-readiness.curl

sudo bash deployment/release.sh rollback \
  /etc/inspectra/compose.env /mnt/inspectra '<verified-filesystem-uuid>' \
  'https://<approved-origin>' /etc/inspectra/access-readiness.curl
```

The script holds a host-wide `flock`, checks protected file ownership/modes and the EBS UUID preflight, renders Compose policy, refuses non-digest refs or mismatched source-revision labels, and explicitly stops on pull, inspection, revision, activation, liveness, or authenticated-readiness failure. Readiness has a 300-second wall-clock deadline, including request time. For a failed upgrade it reapplies and verifies the previously recorded pair. Release state uses atomic replace/fsync; no operation deletes or restores persistent data. If new-pair verification or state recording and rollback both fail, preserve state and investigate. Rollback changes only the image pair; it does not revert MongoDB, SQLite, prediction, dataset, cache, or artifact state.

The readiness curl config accepts only a Cloudflare Access session-cookie header or Access service-token headers. It must produce a verified operator identity that the application allows. The request does not follow redirects, suppresses response bodies, and requires HTTP 200 with `status=ok`, connected database, ready AI, deployment authorization, and verified artifact integrity. A listener health check alone does not establish application readiness.

## Not yet verified

No AWS resource, IAM role, OIDC provider, SSM command, production secret store, EC2 deployment, Cloudflare Tunnel/Access flow, or live rollback was exercised here. EBS/ext4/xfs, authenticated readiness/inference, active-training quiescence, private network boundaries, MongoDB outage behavior, scheduled training-safe shutdown, and production recovery remain release gates.
