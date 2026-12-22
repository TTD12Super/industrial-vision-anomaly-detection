from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deployment import inspectra_deploy, release_j_recovery, release_state
import recovery_approval


ROOT = Path(__file__).resolve().parents[2]


def refs(character: str) -> dict[str, str]:
    return {name: f"ghcr.io/ttd12super/inspectra-{name}@sha256:{character * 64}"
            for name in ("backend", "caddy")}


class ForwardFenceTests(unittest.TestCase):
    def approval(self, *, reviewed_at=110, boot="boot"):
        scope = dict(zip(recovery_approval.SCOPE_FIELDS, ("i-a", "vol-a", "i-b", "vol-b", "legacy", "new", "e" * 64)))
        identity = scope | {"review_id": "a" * 64, "boot_id": boot}
        approval = identity | {"checkpoint_sha256": "f" * 64, "reviewed_at": reviewed_at,
                               "valid_until": reviewed_at + 100, "reports": {}}
        reports = {}
        for name, assertions in recovery_approval.SOURCE_EVIDENCE.items():
            reports[f"{name}.json"] = json.dumps(identity | {"observed_at": reviewed_at - 10}
                                                  | dict.fromkeys(assertions, True)).encode()
            approval["reports"][name] = {"sha256": recovery_approval.digest(reports[f"{name}.json"]),
                                         "observed_at": reviewed_at - 10}
        return approval, reports

    def test_source_evidence_requires_independent_review_of_each_scoped_fence(self):
        approval, reports = self.approval()
        with patch.object(release_j_recovery, "protected_bytes", side_effect=lambda p, _: reports[p.name]):
            release_j_recovery.verify_source_evidence(approval)
            restart = json.loads(reports["restart-fence.json"])
            rebound = json.loads(json.dumps(approval))
            for change in ({"source_start_denied": False}, {"destination_volume": "vol-c"},
                           {"epoch": "0" * 64}, {"observed_at": 1}, {"review_id": "0" * 64}):
                with self.subTest(change=change):
                    reports["restart-fence.json"] = json.dumps(restart | change).encode()
                    with self.assertRaisesRegex(ValueError, "evidence changed"):
                        release_j_recovery.verify_source_evidence(approval)
                    rebound["reports"]["restart-fence"]["sha256"] = recovery_approval.digest(reports["restart-fence.json"])
                    with self.assertRaisesRegex(ValueError, "unfenced recovery"):
                        release_j_recovery.verify_source_evidence(rebound)

    def test_renewal_expiry_is_bound_to_current_observations_and_boot(self):
        approval, _ = self.approval()
        recovery_approval.validate_approval(approval, approval, now=180, boot_id="boot")
        for value, now, boot in ((approval, 210, "boot"), (approval, 180, "other-boot"),
                                 (approval | {"reviewed_at": 8000, "valid_until": 8100}, 8000, "boot")):
            with self.subTest(now=now, boot=boot), self.assertRaisesRegex(ValueError, "stale"):
                recovery_approval.validate_approval(value, approval, now=now, boot_id=boot)

    def test_runtime_rejects_replayed_ticket_and_withdrawn_approval(self):
        approval, _ = self.approval()
        def documents(review):
            ticket = review | {"approval_sha256": recovery_approval.approval_digest(review),
                               "issued_at": review["reviewed_at"], "expires_at": review["valid_until"]}
            return {"approval": review, "ticket": ticket}
        old = documents(approval)
        renewed, _ = self.approval(reviewed_at=160)
        renewed["review_id"] = "b" * 64
        recovery_approval.validate_renewal(approval, renewed)
        with self.assertRaisesRegex(ValueError, "replays"):
            recovery_approval.validate_renewal(renewed, approval)
        current = documents(renewed)
        with tempfile.TemporaryDirectory() as tmp, patch.object(recovery_approval, "protected_dir"), \
                patch.object(recovery_approval, "protected_bytes", side_effect=lambda *_: json.dumps(current).encode()):
            path = Path(tmp)
            recovery_approval.verify_approval(path, now=180, boot_id="boot")
            new_ticket = current["ticket"]
            with patch.object(recovery_approval, "protected_bytes", side_effect=PermissionError("approval unreadable")):
                with self.assertRaises(PermissionError):
                    recovery_approval.verify_approval(path, now=180, boot_id="boot")
            current["ticket"] = old["ticket"]
            with self.assertRaisesRegex(ValueError, "match current approval"):
                recovery_approval.verify_approval(path, now=180, boot_id="boot")
            current["ticket"] = new_ticket
            (path / "revoked").touch()
            with self.assertRaisesRegex(ValueError, "revoked"):
                recovery_approval.verify_approval(path, now=180, boot_id="boot")


class ReleaseTransactionTests(unittest.TestCase):
    def setUp(self):
        # Directory fsync is exercised on Linux; Windows lacks O_DIRECTORY.
        if not hasattr(__import__("os"), "O_DIRECTORY"):
            sync = patch.object(release_state, "sync_dir")
            sync.start()
            self.addCleanup(sync.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old, self.new = refs("a"), refs("b")
        self.checkpoint = self.root / "releases.json"
        self.journal = self.root / "transaction.json"
        self.checkpoint.write_text(json.dumps({"current": self.old, "previous": refs("c")}), encoding="utf-8")

    def begin(self):
        release_state.main(["begin", str(self.root), *self.old.values(), *self.new.values()])

    def test_transaction_preserves_previous_and_requires_reconciliation(self):
        self.begin()
        with self.assertRaises(ValueError):
            release_state.main(["clear", str(self.root)])
        release_state.main(["write", str(self.root)])
        self.assertEqual(json.loads(self.checkpoint.read_text()), {"current": self.new, "previous": self.old})
        release_state.main(["finish", str(self.root)])
        self.assertFalse(self.journal.exists())

    def test_forward_recovery_replays_only_the_reviewed_epoch_and_never_keeps_legacy_as_rollback(self):
        begin = ["begin-forward", str(self.root), *self.old.values(), *self.new.values(), "a" * 64]
        commit = ["commit-forward", *begin[1:]]
        receipt = self.root / "forward-commit.json"
        release_state.main(begin)
        release_state.main(begin)
        with self.assertRaises(ValueError):
            release_state.main([*begin[:-1], "b" * 64])
        with self.assertRaises(ValueError):
            release_state.main(["write", str(self.root)])
        with self.assertRaises(ValueError):
            release_state.main(["finish", str(self.root)])
        with patch.object(release_state, "sync_dir", side_effect=OSError("synthetic interruption after checkpoint replace")):
            with self.assertRaises(OSError):
                release_state.main(commit)
        self.assertTrue(self.journal.exists())
        self.assertFalse(receipt.exists())
        release_state.main(begin)
        real_sync = release_state.sync_dir
        def fail_receipt_sync(root):
            if receipt.exists():
                raise OSError("synthetic interruption after receipt replace")
            real_sync(root)
        with patch.object(release_state, "sync_dir", side_effect=fail_receipt_sync):
            with self.assertRaises(OSError):
                release_state.main(commit)
        self.assertTrue(self.journal.exists())
        self.assertTrue(receipt.exists())
        def fail_after_unlink(root):
            if not self.journal.exists():
                raise OSError("synthetic interruption after journal removal")
            real_sync(root)
        with patch.object(release_state, "sync_dir", side_effect=fail_after_unlink):
            with self.assertRaises(OSError):
                release_state.main(commit)
        self.assertEqual(json.loads(self.checkpoint.read_text()), {"current": self.new, "previous": None})
        self.assertFalse(self.journal.exists())
        release_state.main(commit)
        self.assertEqual(json.loads(receipt.read_text())["candidate"], self.new)

    def test_checkpoint_fsync_failure_keeps_journal_even_after_replace(self):
        self.begin()
        with patch.object(release_state, "sync_dir", side_effect=OSError("synthetic fsync failure")):
            with self.assertRaises(OSError):
                release_state.main(["write", str(self.root)])
        self.assertTrue(self.journal.exists())
        self.assertEqual(json.loads(self.checkpoint.read_text())["current"], self.new)
        with self.assertRaises(ValueError):
            release_state.main(["clear", str(self.root)])

    def test_invalid_pairs_and_changed_checkpoint_fail_closed(self):
        with self.assertRaises(ValueError):
            release_state.pair(["bad", self.new["caddy"]])
        self.begin()
        self.checkpoint.write_text(json.dumps({"current": refs("c")}), encoding="utf-8")
        with self.assertRaises(ValueError):
            release_state.main(["write", str(self.root)])
        with self.assertRaises(ValueError):
            release_state.main(["finish", str(self.root)])

    def test_operating_window_reserves_recovery_time(self):
        zone = timezone(timedelta(hours=7))
        for hour, minute, allowed in ((7, 59, False), (8, 0, True), (19, 15, True), (19, 16, False), (20, 0, False)):
            with self.subTest(hour=hour, minute=minute), patch.object(release_state, "datetime") as clock, \
                    patch.object(release_state, "ZoneInfo", return_value=zone):
                clock.now.return_value = datetime(2026, 12, 15, hour, minute, tzinfo=zone)
                if allowed:
                    release_state.main(["window"])
                else:
                    with self.assertRaises(ValueError):
                        release_state.main(["window"])

    def test_activation_and_restore_are_prevalidated_and_gate_is_not_reopened_on_uncertainty(self):
        script = (ROOT / "deployment/release.sh").read_text(encoding="utf-8")
        tail = script[script.index("# A production release requires") :]
        self.assertLess(tail.index('prepare_pair "$new_backend"'), tail.index("maintenance-begin"))
        self.assertLess(tail.index('prepare_pair "$old_backend"'), tail.index("maintenance-begin"))
        self.assertLess(tail.index("Current pair already accepted"), tail.index('release_control begin "'))
        write = tail.index('release_control write "')
        self.assertLess(write, tail.index('open-admission', write))
        self.assertIn('if apply_pair "$old_backend" "$old_caddy"', tail)
        self.assertIn("Checkpoint persistence is uncertain", tail)
        self.assertIn("verify-image", script)

    def test_both_maintenance_runtime_probes_precede_transaction(self):
        script = (ROOT / "deployment/release.sh").read_text(encoding="utf-8")
        tail = script[script.index("# A production release requires") :]
        for pair in ("new_backend", "old_backend"):
            with self.subTest(pair=pair):
                probe = tail.index(f'verify_maintenance_runtime "${pair}"')
                self.assertLess(probe, tail.index('release_control begin "'))
        self.assertIn('verify-maintenance-image "$1" "$env_file"', script)
        self.assertIn("Running pair changed during readiness. Preserve the transaction", tail)


class DeploymentInputTests(unittest.TestCase):
    def test_deployment_timeout_budget_and_oidc_duration(self):
        import re
        workflow = (ROOT / ".github/workflows/deploy-production.yml").read_text(encoding="utf-8")
        script = (ROOT / "deployment/release.sh").read_text(encoding="utf-8")
        state = (ROOT / "deployment/release_state.py").read_text(encoding="utf-8")
        doc = json.loads((ROOT / "deployment/ssm/inspectra-deploy.json").read_text(encoding="utf-8"))
        duration = int(re.search(r"role-duration-seconds:\s*(\d+)", workflow).group(1))
        job_seconds = int(re.search(r"deploy:\s.*?timeout-minutes:\s*(\d+)", workflow, re.S).group(1)) * 60
        poll = int(re.search(r"deadline=\$\(\(SECONDS \+ (\d+)\)\)", workflow).group(1))
        delivery = int(re.search(r"--timeout-seconds (\d+)", workflow).group(1))
        execution = int(doc["mainSteps"][0]["inputs"]["timeoutSeconds"])
        preflight = int(re.search(r"preflight_deadline=(\d+)", script).group(1))
        window = int(re.search(r"timedelta\(seconds=(\d+)\)", state).group(1))
        self.assertGreaterEqual(duration, job_seconds)
        self.assertGreater(poll, delivery + execution)
        self.assertGreater(job_seconds, poll)
        self.assertGreater(execution, preflight + window)
        self.assertIn("Reconcile SSM command", workflow)
        self.assertIn("activation_uncertain=1", script)

    def test_only_approved_pair_and_protected_service_headers_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            access, approved = root / "access.curl", root / "approved.json"
            access.write_text('header = "CF-Access-Client-Id: synthetic.access"\n'
                              'header = "CF-Access-Client-Secret: synthetic"\n', encoding="utf-8")
            approved.write_text(json.dumps({"a" * 40: {"backend": "b" * 64, "caddy": "c" * 64}}), encoding="utf-8")
            with patch.object(inspectra_deploy, "protected_file"):
                command = inspectra_deploy.validate(["a" * 40, "b" * 64, "c" * 64], access, approved_pairs=approved)
                self.assertNotIn("synthetic", " ".join(command))
                for args in (["a" * 40, "b" * 64, "d" * 64],
                             ["a" * 40, "b" * 64, "c" * 64 + ";id"],
                             ["a" * 40 + "$(id)", "b" * 64, "c" * 64]):
                    with self.assertRaises(ValueError):
                        inspectra_deploy.validate(args, access, approved_pairs=approved)
                access.write_text('header = "Cookie: CF_Authorization=synthetic"\n', encoding="utf-8")
                with self.assertRaises(ValueError):
                    inspectra_deploy.validate(["a" * 40, "b" * 64, "c" * 64], access, approved_pairs=approved)

    def test_ssm_parameters_are_strict_and_no_shell_interpolation_is_used(self):
        doc = json.loads((ROOT / "deployment/ssm/inspectra-deploy.json").read_text(encoding="utf-8"))
        self.assertEqual(set(doc["parameters"]), {"SourceRevision", "BackendDigest", "CaddyDigest"})
        import re
        for name, field in doc["parameters"].items():
            self.assertEqual(field["interpolationType"], "ENV_VAR")
            self.assertIsNone(re.fullmatch(field["allowedPattern"], "a" * 64 + ";id"))
        command = "\n".join(doc["mainSteps"][0]["inputs"]["runCommand"])
        self.assertNotIn("{{", command)
        self.assertIn('"$SSM_SourceRevision"', command)

    def test_production_helper_pin_refuses_the_unapproved_release_i_candidate(self):
        self.assertEqual(inspectra_deploy.HELPER_SHA256,
                         "4b2820cbfde36b426c634ee345891b8b89c2df514725d1da33653222ecf83d12")
        with self.assertRaisesRegex(ValueError, "differs from accepted host hotfix"):
            inspectra_deploy.verify_host_helper(ROOT / "deployment/systemd/inspectra_safe_stop.py")

    def test_qualification_helper_matches_separate_reviewed_pin(self):
        helper = ROOT / "deployment/systemd/inspectra_safe_stop.py"
        actual = hashlib.sha256(helper.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(actual, inspectra_deploy.QUALIFICATION_HELPER_SHA256)
        self.assertNotEqual(actual, inspectra_deploy.HELPER_SHA256)

    def test_host_helper_verification_compares_exact_installed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "helper.py"
            approved = b"# synthetic helper\n"
            helper.write_bytes(approved)
            with patch.object(inspectra_deploy, "HELPER_SHA256", hashlib.sha256(approved).hexdigest()):
                inspectra_deploy.verify_host_helper(helper)
                helper.write_bytes(approved.replace(b"\n", b"\r\n"))
                with self.assertRaisesRegex(ValueError, "differs from accepted host hotfix"):
                    inspectra_deploy.verify_host_helper(helper)


if __name__ == "__main__":
    unittest.main()
