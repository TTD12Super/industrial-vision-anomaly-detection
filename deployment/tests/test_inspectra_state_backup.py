from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from deployment.inspectra_state_backup import BackupError, backup_state, restore_state, verify_archive


class StateBackupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="inspectra state backup ")
        self.root = Path(self.temporary.name)
        self.source = self.root / "source-state"
        self.source.mkdir()
        (self.source / ".inspectra-storage-uuid").write_text("local-test-volume\n", encoding="ascii")
        self.management = self.source / "management"
        self.management.mkdir()
        candidate = self.management / "workers" / "candidates" / "candidate-fixture" / "receipt.txt"
        candidate.parent.mkdir(parents=True)
        candidate.write_text("synthetic candidate receipt\n", encoding="utf-8")
        database = self.management / "registry-fixture.sqlite"
        with closing(sqlite3.connect(database)) as connection:
            with connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("CREATE TABLE artifact_refs(path TEXT PRIMARY KEY, description TEXT NOT NULL)")
                connection.execute("INSERT INTO artifact_refs VALUES(?, ?)",
                                   ("workers/candidates/candidate-fixture/receipt.txt", "synthetic-only fixture"))
        self.backup = self.root / "backups" / "state.tar.gz"
        self.backup.parent.mkdir()
        self.restore = self.root / "restored-state"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_backup_and_restore_keep_sqlite_file_relationship_and_omit_volume_marker(self) -> None:
        result = backup_state(self.source, self.backup, confirm_quiesced=True)
        self.assertGreater(result["files"], 0)
        self.assertEqual(verify_archive(self.backup)["bytes"], result["bytes"])

        restored = restore_state(self.backup, self.restore)
        self.assertEqual(restored["files"], result["files"])
        self.assertFalse((self.restore / ".inspectra-storage-uuid").exists())
        restored_candidate = self.restore / "management/workers/candidates/candidate-fixture/receipt.txt"
        self.assertEqual(restored_candidate.read_text(encoding="utf-8"), "synthetic candidate receipt\n")
        database = self.restore / "management/registry-fixture.sqlite"
        with closing(sqlite3.connect(database)) as connection:
            self.assertEqual(connection.execute("PRAGMA quick_check").fetchone()[0], "ok")
            path, description = connection.execute("SELECT path,description FROM artifact_refs").fetchone()
        referenced = self.restore / "management" / path
        self.assertEqual(referenced.read_text(encoding="utf-8"), "synthetic candidate receipt\n")
        self.assertEqual(description, "synthetic-only fixture")

    def test_backup_requires_quiescence_and_restore_never_overwrites(self) -> None:
        with self.assertRaises(BackupError):
            backup_state(self.source, self.backup, confirm_quiesced=False)
        backup_state(self.source, self.backup, confirm_quiesced=True)
        self.restore.mkdir()
        with self.assertRaises(BackupError):
            restore_state(self.backup, self.restore)

    def test_backup_refuses_existing_archive_without_changing_it(self) -> None:
        self.backup.write_bytes(b"owner archive sentinel")
        with self.assertRaises(BackupError):
            backup_state(self.source, self.backup, confirm_quiesced=True)
        self.assertEqual(self.backup.read_bytes(), b"owner archive sentinel")


if __name__ == "__main__":
    unittest.main()
