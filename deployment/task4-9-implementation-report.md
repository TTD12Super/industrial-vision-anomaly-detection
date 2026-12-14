# Task 4.9 — Final safety review

## Result

**PARTIAL — local correction prepared; Linux, release, and production acceptance remain open.**

Branch: `codex/task4-9-training-safe-shutdown`

Parent: `0cf474408086c52b1f8d404a077362bd6a0d413a`

## Safety findings addressed

- Fixed the POSIX state-file permission predicate: the previous check required world-readable bits while rejecting all world permissions, so intended `0660` state files always failed on Linux.
- Added atomic reopen under the same admission-then-active lock order used by lease acquisition. Durable SQLite state is checked while both locks are held, preventing a new lease from racing the `OPEN` transition.
- Serialized the 08:00 expiry transition with the deployment/start lock and re-read the request after acquiring it. Timer activation now occurs before admission closes, so a failed timer start cannot strand the gate closed.
- Added backend-image and running-container checks before safe-stop requests, shutdown attempts, release maintenance, admission reopening, and app startup. The verified digest must match the release checkpoint and the Backend must contain the protected-cloud lifecycle middleware/configuration. The Task 3.1 image cannot activate Task 4.9 safe shutdown.
- Aligned the candidate systemd units, helpers, Docker storage guard, and Task 4.9 instructions to the new path `/opt/inspectra/releases/task4-9-training-safe-shutdown`. The existing Task 4.8 and Task 4.3 trees are staged as preserved source/rollback directories.
- Added isolated Linux cross-process tests for host/helper versus Backend `flock` interoperability, admission/close races, lease draining, and safe reopening. Added the historical queue-capacity node and lifecycle tests to the shared hosted regression selection.

Active work, unknown SQLite states, unreadable/missing durable state, or unsafe service-stop results leave the gate closed and prevent the helper from requesting host shutdown. After a crash, unresolved durable `RUNNING` state blocks automatic startup; it requires operator reconciliation. No watchdog or process kill was added. This is intentionally fail-closed, not automatic training recovery.

## Focused checks

- Combined focused Windows run (`test_training_safe_shutdown.py`, `test_inspectra_systemd.py`, lifecycle coordination, and the POSIX module): **38 passed, 2 skipped, 12 subtests passed**, one existing pytest deprecation warning. Skips: the Windows symlink-privilege case and the Linux-only POSIX `flock` module.
- Python AST validation: **11 implementation/test Python files parsed successfully**.
- `git diff --check`: passed; Git emitted only existing working-copy LF-to-CRLF notices.
- The first combined pytest invocation omitted `PYTHONPATH=src;backend` and failed collection with `ModuleNotFoundError: mvtec_system`. Re-running with the repository module paths configured produced the passing result above; this was a test invocation issue, not a source correction.
- POSIX cross-process `flock` tests have **not** run on Linux.
- Earlier selected Windows training run: **60 passed, 1 failed** at `tests/unit/training/test_training_jobs.py::test_queue_capacity_is_atomic_across_independent_processes`; worker processes did not reach the synchronization barrier within 45 seconds. Cause remains unclassified pending Linux execution.
- `systemd-analyze` and native Bash were unavailable in this execution environment. WSL was denied and the available Git Bash process failed with Windows access denied. No shell syntax or native systemd result is claimed.

Run the exact Linux tests, with isolated pytest temp storage and the pinned CPython 3.13.15 Linux test lock, using the commands in `deployment/training-safe-shutdown-operations.md`. The shared hosted runner now selects the queue-capacity node and both lifecycle test modules.

## CI/GHCR path and deployment order

The ordinary CI workflow is read-only and has a manual dispatch trigger; the Task 4.9 branch is not in its push filter. After an authorized branch push, dispatch `ci.yml` against the exact Task 4.9 ref. Review the run for the queue-capacity node, POSIX lock tests, focused suites, image builds, and security checks.

Then submit the reviewed candidate history to the protected `release/inspectra-task3-1` branch through its required PR/review path. Dispatch the existing manual-only `release-images.yml` on that branch. Its `ghcr-release` approval and qualification steps must pass on the exact release-branch head before it publishes the Backend/Caddy pair. Verify both immutable manifest digests and matching `org.opencontainers.image.revision` labels. The test image is not published. A partial push is not a usable pair and must not update the EC2 checkpoint.

The staged bootstrap order is in `deployment/training-safe-shutdown-operations.md`: keep the Task 4.9 timer disabled while Task 4.8 runs; initialize the EBS gate before the new Backend starts; deploy the qualified pair with the Task 4.8 release procedure, which preserves the old checkpoint unless authenticated readiness passes; then switch systemd to the new source path, verify the Backend lifecycle feature, reopen admission, and only afterward enable the local timer. Scheduler remains disabled pending separate approval. If rollback selects an image without the lifecycle gate, the Task 4.9 controller refuses to reopen; restore Task 4.8 units/source and keep the Task 4.9 timer disabled.

No Linux/systemd run, hosted workflow, GHCR publication, EC2 activation, AWS change, reboot, or Scheduler action occurred here. The currently accepted image pair lacks this source revision and remains the active production candidate until an approved qualified pair is released and deployed.
