import sqlite3

import pytest

from scripts.inspect_training_restart_safety import inspect, main


def make_jobs_db(path, states):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE jobs (namespace TEXT NOT NULL, state TEXT NOT NULL)")
    connection.executemany("INSERT INTO jobs VALUES (?, ?)", [("test-ns", state) for state in states])
    connection.commit()
    connection.close()


def test_restart_safety_reports_terminal_jobs_without_blocking(tmp_path):
    database = tmp_path / "jobs.sqlite"
    make_jobs_db(database, ["SUCCEEDED", "FAILED"])

    assert inspect(database, "test-ns") == {
        "schema": "inspectra-restart-safety-v1",
        "ok": True,
        "namespace": "test-ns",
        "total_jobs": 2,
        "nonterminal_count": 0,
        "nonterminal_by_state": {},
    }


def test_restart_safety_counts_each_nonterminal_state(tmp_path):
    database = tmp_path / "jobs.sqlite"
    make_jobs_db(database, ["QUEUED", "RUNNING", "RUNNING", "UNRESOLVED"])

    result = inspect(database, "test-ns")

    assert result["nonterminal_count"] == 4
    assert result["nonterminal_by_state"] == {"QUEUED": 1, "RUNNING": 2, "UNRESOLVED": 1}


def test_restart_safety_rejects_missing_or_incompatible_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect(tmp_path / "missing.sqlite", "test-ns")

    incompatible = tmp_path / "wrong.sqlite"
    connection = sqlite3.connect(incompatible)
    connection.execute("CREATE TABLE jobs (state TEXT NOT NULL)")
    connection.close()
    with pytest.raises(ValueError, match="schema is incompatible"):
        inspect(incompatible, "test-ns")


def test_restart_safety_cli_returns_nonzero_structured_result_on_query_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("INSPECTRA_RESTART_SAFETY_DB", str(tmp_path / "missing.sqlite"))
    monkeypatch.setenv("INSPECTRA_RESTART_SAFETY_NAMESPACE", "test-ns")

    assert main() == 2
    result = capsys.readouterr().out
    assert '"ok":false' in result
    assert '"error":"FileNotFoundError"' in result
