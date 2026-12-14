# Inspectra service recovery operations

This guide describes the recovery behavior of the Compose stack. It does not establish production readiness or scheduled-shutdown safety. For workload-aware admission, safe-stop behavior, and the EventBridge/SSM proposal, see [training-safe-shutdown-operations.md](training-safe-shutdown-operations.md).

## Liveness, readiness, and restart behavior

- Backend Docker health is **process liveness**: a TCP connection to the private port 8000. Its probe uses a 2-second connect timeout, 3-second health-check timeout, 10-second interval, 6 retries, and a 120-second startup grace period. It does not check MongoDB, model initialization, or Access identity.
- Caddy Docker health is **proxy process/static frontend liveness**: an HTTP request to `/` on port 8080. It uses a 3-second timeout, 10-second interval, 3 retries, and a 10-second startup grace period. `depends_on: service_healthy` gates initial Caddy creation on Backend liveness only; it is not a continuous dependency supervisor.
- `/api/health` is the application readiness endpoint. It requires a verified Cloudflare Access operator identity. With valid authorization it reports MongoDB and core AI readiness; it returns 503 when either required dependency is unavailable. Without a valid identity, the response remains 401. Do not add an unauthenticated readiness bypass or expose detailed dependency status publicly.
- Both services use `restart: unless-stopped`. Docker restarts a service after its main process exits, unless an operator explicitly stopped it. Docker marks a running but unresponsive service `unhealthy`; that status alone does **not** restart it. An operator must inspect the cause and restart an unhealthy service when appropriate.
- The API and images remain on the private Compose network. Only Caddy is bound to loopback on the host. Sensitive API errors retain `private, no-store`.

## Operator recovery sequence

Run these commands from the repository root with the protected `deployment/.env.compose` available. Do not print or attach that file to shared logs.

```sh
docker compose --env-file deployment/.env.compose -f deployment/compose.yaml ps
docker compose --env-file deployment/.env.compose -f deployment/compose.yaml logs --tail=100 backend caddy
```

Check the Backend process state, Docker health state, restart count, storage mount/UUID preflight, and MongoDB availability separately. A healthy Backend socket does not prove readiness. Use `/api/health` only through the authorized same-origin route and with a valid Access identity.

If the Backend process exited, Compose's restart policy should start it again. Wait for its liveness probe to become healthy, then verify authorized application readiness. If the process is still running but unhealthy, investigate its logs and dependencies; if recovery is appropriate, restart only Backend:

```sh
docker compose --env-file deployment/.env.compose -f deployment/compose.yaml restart --timeout 90 backend
```

For a MongoDB outage, keep the Backend running while the private database service is restored. The Backend can remain live but not ready. Recheck authorized readiness after database recovery. The Task 2.5 one-shot PyMongo connectivity probe, run inside a disposable Backend-image container with the same synthetic test URI, reconnected after MongoDB returned. It did not inspect the Uvicorn process's cached MongoClient or replace an Access-authorized readiness check. If readiness remains degraded, inspect sanitized Backend/MongoDB logs and follow the separately approved database recovery procedure.

If Caddy is healthy but Backend is unavailable, Caddy continues to serve static assets and returns a gateway failure for `/api/*`; it does not serve frontend HTML as a successful API response. Restore Backend and recheck the API route. Caddy's own health only checks `/`, so it can remain healthy during a Backend outage.

Graceful planned stop:

```sh
docker compose --env-file deployment/.env.compose -f deployment/compose.yaml stop --timeout 90
```

The 90-second window allows Uvicorn lifespan shutdown and management workers to close. Do not schedule a stop while training, evaluation, dataset import, activation, or another persistent-state mutation is active. This policy is not a proof of training-safe EventBridge shutdown; that remains a later release gate.

Never use `docker compose down -v` or remove the EBS-backed bind directories as a recovery shortcut. Check the mounted filesystem and UUID before restarting. The storage entrypoint exits closed with code 78 when required markers or writable mounts are missing/mismatched; the host storage preflight must run against the verified Linux mount before deployment startup.

## Task 2.5 observed local behavior

With the accepted Backend-derived and Caddy images and isolated synthetic state/database, killing only Uvicorn caused the `unless-stopped` process-exit policy to restart Backend; it returned to healthy in 42.7 seconds. A Docker Engine `kill` request itself left the explicitly killed container stopped with restart count 0, so it was not treated as a process-crash test. During a deliberate Backend stop, Caddy stayed healthy, returned 502 for `/api/health` without frontend HTML, and continued to serve `/` with 200. After an isolated MongoDB stop, Backend and Caddy process liveness remained healthy while the database probe reported disconnected; after MongoDB restarted, the probe reconnected in 2.4 seconds. Synthetic state remained on the persistent bind mount. Graceful Compose stop completed in 1.5 seconds and Backend logged application shutdown complete.

The browser readiness endpoint was intentionally not authenticated with a fabricated Cloudflare token. Real Access-authorized readiness, live Cloudflare Access/HTTPS, Linux ext4/xfs mounts, EBS recovery, and training-safe scheduled shutdown remain unverified.
