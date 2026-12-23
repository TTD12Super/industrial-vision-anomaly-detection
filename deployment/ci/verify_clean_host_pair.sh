#!/usr/bin/env bash
# Test published runtime images only. No build, registry login or deployment.
set -euo pipefail
backend=ghcr.io/ttd12super/inspectra-backend@sha256:01335c4ae0f2989f542ea83a2fa0a5c28570ff58132281d39f9c4b84629f1ef8
caddy=ghcr.io/ttd12super/inspectra-caddy@sha256:73e6b7e1cf4db1bad6049eaf8b3320a47c14b61ec96adbe1ffe92bfef6c29309
revision=ad14b06d37cc694fac3c875e47d3459665edc6b0

timeout --kill-after=10s 8m docker pull --platform linux/amd64 "$backend"
timeout --kill-after=10s 3m docker pull --platform linux/amd64 "$caddy"
timeout --kill-after=10s 30s bash deployment/ci/verify_backend_image.sh metadata "$backend" "$revision"
timeout --kill-after=10s 40s bash deployment/ci/verify_caddy_image.sh metadata "$caddy" "$revision"
timeout --kill-after=10s 40s bash deployment/ci/verify_caddy_image.sh validation "$caddy"
timeout --kill-after=10s 45s docker run --rm --network none --read-only --user 10001:10001 \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --tmpfs /tmp:rw,size=16m,mode=1777,uid=10001,gid=10001 \
  --env INSPECTRA_DEPLOYMENT_MODE=protected_cloud --entrypoint python "$backend" -c '
from pathlib import Path
from tempfile import TemporaryDirectory
from mvtec_system.namespace_handoff import require_legacy_ledger
from mvtec_system.production_recovery import AUTHORITY_DIR
from mvtec_system.training_jobs import TrainingJobRepository
assert not AUTHORITY_DIR.exists()
with TemporaryDirectory() as directory:
    database = Path(directory) / "jobs.sqlite"
    repository = TrainingJobRepository(database)
    require_legacy_ledger(database)
    with repository.transaction_scope() as db:
        assert db.execute("SELECT key,value FROM job_meta").fetchall()[0][:] == ("schema", "inspectra-training-jobs-v1")
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
print("Published Backend initialized an empty standard ledger in protected_cloud without a recovery ticket.")
'
INSPECTRA_CI_CLEAN_LEDGER=1 timeout --kill-after=10s 4m bash deployment/ci/verify_backend_image.sh smoke "$backend"
