# Inspectra production delivery

This is a staged procedure. No cloud resource, credential, Access policy or production service is changed by this implementation. Obtain owner approval before each live bootstrap and release.

## Boundaries

The manual deployment workflow runs only on `release/inspectra-task3-1`. Configure the `production` GitHub environment with independent required reviewers, prevent self-review and disable bypass where supported, and restrict deployment branches to this exact branch. Register the workflow on the default branch through a reviewed one-file PR so it can be dispatched. Protect the release branch and require its reviews and qualification checks. The separate `ghcr-release` approval remains required for image publication.

The deploy job uses OIDC and the repository environment variables `AWS_DEPLOY_ROLE_ARN` and `INSPECTRA_SSM_DOCUMENT_VERSION`. The latter must be a numeric, reviewed SSM document version. Replace the account placeholder in the two `deployment/iam/*.example.json` policies during a separate approved IAM setup. Confirm the actual GitHub OIDC `sub` format before applying the exact trust condition, including immutable repository IDs if enabled. The audience is `sts.amazonaws.com`. Limit the role to the named document and instance; it has no generic shell permission. `GetCommandInvocation` requires `*` resource scope. Restrict document modification and role administration separately.

The SSM document uses `ENV_VAR` interpolation and requires SSM Agent 3.3.2746.0 or newer. Install the reviewed document as `Inspectra-DeployProduction`, record its version, and restrict updates to administrators. The document accepts only a source SHA and two 64-character digests. The fixed host entrypoint checks a root-owned approved pair list and the installed PR #5 safe-stop helper hash before invoking `release.sh`. The workflow also verifies a successful protected release run and its pair artifact. The artifact is emitted only after both images publish and remains usable for 90 days. Expired artifacts require renewed qualification and approval. The root-owned list independently prevents arbitrary SSM parameters from selecting a different pair.

## Readiness identity

The existing human Access JWT path remains unchanged. A dedicated Cloudflare Access service token may be authorized by a Service Auth policy for the same application. The Backend validates the signed issuer, audience and expiry, then permits only the configured `common_name` on exact `GET /api/health`. The identity cannot authorize other API routes. Set `INSPECTRA_ACCESS_READINESS_SERVICE_IDS` in the protected Compose environment to a JSON array of the exact client IDs. In `/etc/inspectra/access-readiness.curl`, root-owned mode `0600`, store only the two `CF-Access-Client-Id` and `CF-Access-Client-Secret` curl header lines. Provision, rotate before expiry and revoke through the approved secret process. Never put these values in GitHub, SSM arguments or logs. Verify actual edge JWT claims and readiness before enabling automated deployment. Cloudflare service credentials alone do not authorize the old Backend.

### Release B bootstrap evidence

The owner confirmed Release B at `a416d1d497a1da2137807f784e637eb1324b832d`, published by [run 49484317840](https://github.com/TTD12Super/industrial-vision-anomaly-detection/actions/runs/49484317840). Host preflight, six deployment dependency comparisons, helper installation, bootstrap and checkpoint/container identity checks passed. Persistent storage was retained, admission was OPEN, and no unresolved transaction was observed.

Machine-authenticated health returned status ok, database connected, AI ready, deployment authorized and integrity verified. The service identity received HTTP 401 on `/api/categories`; human access returned 15 categories. These owner-confirmed checks qualify the bootstrap and readiness identity scope. Live GitHub OIDC deployment and rollback remain pending for a distinct qualified Release C.

### Readiness troubleshooting

Check the HTTP status before parsing the response as JSON. Do not follow redirects when testing readiness. A 302 to Access commonly means the human session has expired. Refresh the human Access session through the approved login flow, update only the root-owned 0600 temporary curl configuration, and retry the readiness check. Remove the temporary credential file through the approved procedure when finished.

For a machine HTTP 403, verify that the Service Auth Policy was saved and attached to the Access Application for the production hostname. Check the intended service token, policy inclusion and application audience. Then verify the Backend allowlist and signed claim contract. Do not broaden human or service policies to bypass a denial. A service identity is limited to exact `GET /api/health`; protected non-health routes must reject it.

For example, an authorized host operator can check status and the expected fields using a protected curl configuration. Keep the response in a root-only temporary file and avoid printing headers, tokens or response bodies.

```bash
sudo bash -c '
  set -euo pipefail
  umask 077
  body=$(mktemp /run/inspectra-readiness.XXXXXX)
  trap '\''rm -f -- "$body"'\'' EXIT
  status=$(curl --config /etc/inspectra/access-readiness.curl --max-time 12 \
    --silent --show-error --output "$body" --write-out "%{http_code}" \
    https://lamkhang.site/api/health)
  printf "Readiness HTTP %s\n" "$status"
  [[ "$status" == 200 ]] || exit 1
  jq -e '\''.status == "ok" and .database == "connected" and .ai.ready == true
    and .ai.deployment_authorized == true and .ai.integrity_verified == true'\'' "$body" >/dev/null
'
```

If readiness configuration is interrupted during release maintenance, leave admission closed and preserve `transaction.json` if present. Stop retries. Under the release lock, compare the journal, checkpoint, running image identities, durable workload state and gate purpose. Refresh the appropriate authorized readiness configuration without exposing it. Follow the reconciliation procedure below and reopen only the release-maintenance gate after the healthy pair and durable idle state are verified. Never force open a scheduled shutdown gate or discard an uncertain transaction.

## Staged installation and qualification

1. Merge only after independent review. Qualify and publish the exact protected release SHA through the approved image workflow. Preserve the current checkpoint and pair. Release A is the currently accepted lifecycle-compatible pair. Do not use the pre-lifecycle historical pair for rollback.
2. Stage the reviewed source in a separate root-owned checkout and verify its revision and hashes. The fixed host entrypoint uses `/opt/inspectra/releases/task4-9-training-safe-shutdown`. During an approved maintenance window, hold `/run/lock/inspectra-release.lock`, confirm no deployment or shutdown is in progress, and back up `deployment/systemd/inspectra_safe_stop.py`, `backend/services/lifecycle_admission.py`, `deployment/systemd/inspectra-safe-stop.service`, and `deployment/inspectra_deploy.py` with ownership and modes. Install the safe-stop helper, lifecycle module, and unit from the same reviewed source; daemon-reload and verify the unit. Install the updated `deployment/inspectra_deploy.py` last, so SSM remains fail-closed throughout the transition. Its helper pin must equal the LF-normalized SHA-256 `4b2820cbfde36b426c634ee345891b8b89c2df514725d1da33653222ecf83d12`. Retain the matching Compose, storage-preflight and policy files. Verify `/usr/bin/setpriv`, source syntax, hashes and unit validity before releasing the lock. Keep the intact backup for rollback. Roll back the four files as one coordinated set under the same lock, restoring the prior entrypoint pin last; never disable the hash check.
3. The owner has completed the Release B bootstrap using short-lived human Access readiness. For a future bootstrap from an older Backend, use the approved human configuration with `release.sh deploy`. If bootstrap fails, restore the compatible prior pair using that human configuration and reconcile any retained transaction. Preserve the checkpoint until authenticated readiness succeeds.
4. The owner has verified machine-authenticated `GET /api/health`, rejection on a protected non-health endpoint, and continuing human access for B. Keep credentials in the root-owned 0600 curl configuration and verify their validity before a separately approved deployment.
5. Qualify a second distinct source revision and publish its matching pair as release C. Under the release lock, add B and C to `/etc/inspectra/approved-release-pairs.json` with the schema `{"<40-hex-source>": {"backend": "<64-hex>", "caddy": "<64-hex>"}}`, root-owned mode 0600. Retain earlier approved entries. Dispatch `deploy-production.yml` on the protected release branch with C's qualified SHA and independently approve the production environment. Verify the checkpoint and open admission. Qualify rollback C to B under separate approval.
6. Live scheduled shutdown and production recovery acceptance remain separate owner-approved checks.

The staged source must also contain the qualified `backend/services/lifecycle_admission.py` at the active source path. The host safe-stop helper loads it directly. Verify the file against the reviewed source alongside the retained safe-stop helper and the Compose, storage and policy files above. Keep the systemd units and drop-ins pointing at the same active source.

## Time and credential budget

The deploy job has a 6,000-second limit. Direct OIDC role assumption requests 7,200 seconds, covering the job including the 4,900-second polling deadline and API overhead. Set the IAM role maximum session duration to at least 7,200 seconds before dispatch. The default one-hour session is insufficient. Role chaining is limited to one hour and is unsuitable for this configuration. Check the role and environment settings before approval.

SSM allows 600 seconds for delivery and 4,200 seconds for execution, giving a 4,800-second total. The polling deadline adds 100 seconds for status propagation. AWS CLI requests use bounded connection/read timeouts and a single attempt. A failed or malformed submission can have an unknown outcome. Check SSM command history for the target, document and source before retrying. A polling timeout or expired credential does not cancel a host transaction. Reconcile the command and host journal with authorized fresh credentials.

The host caps preflight at 1,200 seconds and requires 2,700 seconds remaining before 20:00 Vietnam time. Preflight plus the window reserve and 300 seconds of SSM margin fit the 4,200-second execution limit. The window is checked again immediately before the journal and admission drain. The drain is capped at 395 seconds. Each activation allows 140 seconds, two service identity checks up to 58 seconds, liveness approximately 361 seconds including bounded final probes, and authenticated readiness approximately 305 seconds. Two activation attempts plus a 65-second admission reopen total approximately 2,188 seconds. The remaining window covers checkpoint operations and overhead. These are client-side bounds, and storage or daemon operations can outlive a client timeout. The transaction is never killed merely because the operating window closes. A timed-out Compose activation retains the journal and closed admission for reconciliation instead of starting a potentially competing restore.

## Rollback and uncertain state

Use the active source and `sudo bash deployment/release.sh rollback /etc/inspectra/compose.env /mnt/inspectra 1d6ae6a8-a402-4ce7-b90b-6d8c732fe976 https://lamkhang.site /etc/inspectra/access-readiness.curl` only after checking the checkpoint previous pair is lifecycle- and machine-readiness-compatible. This changes images only and retains persistent data. Establish a distinct known-good compatible pair through a successful approved deployment before any live rollback qualification. Do not use the pre-lifecycle historical previous pair.

If `transaction.json` exists in `/mnt/inspectra/.inspectra-release-state`, stop retries and preserve it. The checkpoint may have been replaced even when fsync reported failure. Under the shared release lock, an authorized operator must compare the journal, checkpoint, actual running image references, health, authenticated readiness and durable workload/gate state. Restore a verified compatible pair through an approved maintenance procedure if they disagree. Reopen only the `release_maintenance` gate after durable idle is established and the checkpoint matches the healthy running pair. Remove the journal and fsync its directory only after reconciliation. Startup refuses unresolved journals. Do not force open a scheduled shutdown gate, delete persistent data or blindly retry an SSM command whose outcome is unknown.

## Rollback qualification

Publish a second independently qualified lifecycle-compatible pair, retain the first as current, and deploy the second only in an approved operating window. Verify readiness, then invoke the explicit rollback under separate approval and verify the first pair, checkpoint and admission. Until that exercise and native host validation pass, live rollback remains unqualified. Existing image IDs and historical checkpoints remain preserved.
