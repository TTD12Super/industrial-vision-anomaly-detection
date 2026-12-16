"""Native transient-systemd checks for the safe-stop SQLite reader.

Run as root on Linux with systemd and util-linux setpriv installed. The tests
create only a temporary synthetic database under /var/lib and remove it after
the transient unit exits.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time
import unittest
import uuid


ROOT = Path(__file__).resolve().parents[3]


class SafeStopSQLiteSystemdIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if os.name != "posix" or os.geteuid() != 0:
            raise RuntimeError("run this integration check as root on Linux")
        for executable in ("systemd-run", "setpriv"):
            if shutil.which(executable) is None:
                raise RuntimeError(f"required Linux command is unavailable: {executable}")
        if not Path("/run/systemd/system").is_dir():
            raise RuntimeError("systemd is not running")

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="inspectra-safe-stop-", dir="/var/lib")
        self.root = Path(self.temp.name)
        os.chown(self.root, 10001, 10001)
        os.chmod(self.root, 0o2770)
        self.management = self.root / "management"
        self.lifecycle = self.management / "lifecycle"
        self.management.mkdir(mode=0o2770)
        self.lifecycle.mkdir(mode=0o2770)
        os.chown(self.management, 10001, 10001)
        os.chown(self.lifecycle, 10001, 10001)
        self.database = self.management / "jobs.sqlite"
        with sqlite3.connect(self.database) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE jobs(state TEXT NOT NULL)")
            connection.execute("INSERT INTO jobs(state) VALUES('SUCCEEDED')")
        # The connection context manager commits but does not close. Close it
        # explicitly so setup leaves a stable database with no live WAL files.
        connection.close()
        for suffix in ("-wal", "-shm"):
            if self.database.with_name(self.database.name + suffix).exists():
                raise RuntimeError(f"SQLite setup left an unexpected {suffix} sidecar")
        os.chown(self.database, 10001, 10001)
        os.chmod(self.database, 0o660)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run_reader(self, *, allow_management: bool) -> subprocess.CompletedProcess[str]:
        unit = "inspectra-safe-stop-test-" + uuid.uuid4().hex[:12]
        code = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
            "from pathlib import Path; "
            "from deployment.systemd import inspectra_safe_stop as safe; "
            f"safe.JOBS_DB = Path({str(self.database)!r}); "
            "print(safe._training_state())"
        )
        writable = str(self.management) if allow_management else str(self.lifecycle)
        return subprocess.run(
            [
                "systemd-run", "--wait", "--collect", "--pipe", "--unit", unit,
                "--property=User=root", "--property=UMask=0077",
                "--property=NoNewPrivileges=yes", "--property=PrivateTmp=yes",
                "--property=ProtectSystem=strict", "--property=ProtectHome=yes",
                f"--property=ReadWritePaths={writable}",
                "/usr/bin/python3", "-c", code,
            ],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=25, check=False,
        )

    def test_exact_read_only_sandbox_without_management_write_fails_with_sqlite_diagnostic(self) -> None:
        result = self._run_reader(allow_management=False)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        output = result.stdout + result.stderr
        self.assertIn("SQLITE_CANTOPEN", output)
        self.assertIn("operation=SELECT_DISTINCT_STATE", output)

    def test_management_mount_and_uid_reader_pass_without_sidecars_and_preserve_ownership(self) -> None:
        self.assertFalse(self.database.with_name("jobs.sqlite-wal").exists())
        self.assertFalse(self.database.with_name("jobs.sqlite-shm").exists())
        result = self._run_reader(allow_management=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SUCCEEDED", result.stdout)
        for sidecar in ("jobs.sqlite-wal", "jobs.sqlite-shm"):
            self.assertEqual(self.database.with_name(sidecar).stat().st_uid, 10001)

    def test_systemd_read_only_query_sees_committed_active_state_in_live_wal(self) -> None:
        ready = self.management / "writer-ready"
        release = self.management / "writer-release"
        writer = (
            "import pathlib,sqlite3,sys,time; "
            "c=sqlite3.connect(sys.argv[1]); c.execute('PRAGMA wal_autocheckpoint=0'); "
            "c.execute(\"INSERT INTO jobs(state) VALUES('RUNNING')\"); c.commit(); "
            "pathlib.Path(sys.argv[2]).touch(); "
            "end=time.monotonic()+15; "
            "exec(\"while time.monotonic()<end and not pathlib.Path(sys.argv[3]).exists(): time.sleep(.05)\"); "
            "c.close()"
        )
        process = subprocess.Popen(
            ["/usr/bin/setpriv", "--reuid=10001", "--regid=10001", "--clear-groups", "--",
             "/usr/bin/python3", "-c", writer, str(self.database), str(ready), str(release)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not ready.exists():
                time.sleep(0.05)
            self.assertTrue(ready.exists(), process.stderr.read() if process.poll() is not None else "WAL writer did not start")
            self.assertTrue(self.database.with_name("jobs.sqlite-wal").exists())
            self.assertTrue(self.database.with_name("jobs.sqlite-shm").exists())
            self.assertEqual(self.database.with_name("jobs.sqlite-wal").stat().st_uid, 10001)
            result = self._run_reader(allow_management=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("RUNNING", result.stdout)
        finally:
            release.touch()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
