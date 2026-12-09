# Compose startup and shutdown

This file documents the Task 2.2 local/reverse-proxy contract. The sample environment is intentionally not production-ready.

1. Copy `compose.env.example` to `.env.compose` in this directory. Replace all placeholders with actual protected runtime configuration; keep `.env.compose` private and untracked and restrict it to the deployment operator (for example, `chmod 600 deployment/.env.compose` on Ubuntu).
2. Point `INSPECTRA_EXACT_KNN_HOST_PATH` and `INSPECTRA_PATCHCORE_HOST_PATH` at the independently verified artifact directories. Both are mounted read-only. Keep the configured localization method disabled unless the raw PatchCore bundle is verified and intended to be enabled.
3. Configure the private MongoDB URI. This Compose stack does not create or expose MongoDB.
4. From the repository root, validate with `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml config`.
5. Build the small Caddy static image with `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml build caddy`; the backend image is reused when already present. If the verified backend image is absent, build it explicitly with `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml build backend`.
6. Start using `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml up -d --no-build`. Only Caddy is host-published, on loopback `127.0.0.1:8080` by default. FastAPI port 8000 has no host mapping.
7. Check `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml ps` and `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml logs --tail=100 backend caddy`. The backend health check is listener liveness only; application readiness is separately reported by authenticated `/api/health` and depends on MongoDB and compatible AI artifacts.
8. Open `http://127.0.0.1:8080`. The Caddy image's copied HTML explicitly selects same-origin API mode, so local reverse-proxy requests do not fall back to the browser's `localhost:8000`. `/api` and `/api/*` route to FastAPI; unknown API paths remain backend errors rather than frontend HTML.
9. Graceful shutdown: `docker compose --env-file deployment/.env.compose -f deployment/compose.yaml stop --timeout 90`. Do not stop the stack during active training. This stop grace period and init process do not establish training-safe scheduled EC2 shutdown.

The host port is loopback-only so a host-installed Cloudflare Tunnel can later target `http://127.0.0.1:8080`; Cloudflare is not part of this stack. A future containerized tunnel must use an explicitly designed network path. This task's named volumes are Docker-local preparation, not an EBS backup/restore contract. Task 2.4 must map state and cache storage onto the intended persistent EBS filesystem and verify permissions, capacity, backup, and restore.
