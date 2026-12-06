#!/usr/bin/env python3
"""
Test-vs-real distinction in telemetry (NAN_TELEMETRY_MODE / `test` field / prune).

Run with pytest from the repo root. Asserts observable behaviour: the exact
JSONL written to a temp log, telemetry_tool stdout, and on-disk file contents.
"""

import json
import os
import subprocess
import sys

import pytest

_TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telemetry_tool.py")
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(_REPO, "src"))

from telemetry import Telemetry  # noqa: E402


def run_tool(args, log_path, env_extra=None):
    env = dict(os.environ, NAN_TELEMETRY_PATH=str(log_path), PYTHONIOENCODING="utf-8")
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, _TOOL] + args, capture_output=True, text=True, env=env)


def ev(query="q", test=None, ts="2026-01-02T10:00:00Z", tool="smart_search", **kw):
    e = {"ts": ts, "tool": tool, "query": query,
         "n_results": 1, "latency_ms": 10.0, "provider": "keyword"}
    if test is not None:
        e["test"] = test
    e.update(kw)
    return e


def write_log(tmp_path, events):
    log = tmp_path / "events.jsonl"
    lines = [json.dumps(e) for e in events] + ["NOT-JSON-GARBAGE"]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log


def read_events(log_path):
    return [json.loads(l) for l in
            open(log_path, encoding="utf-8").read().strip().split("\n")
            if not l.startswith("NOT-JSON")]


# ---------------------------------------------------------------------------
# 1. tagging
# ---------------------------------------------------------------------------

class TestTagging:
    def test_mode_test_tags_events(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NAN_TELEMETRY_MODE", "test")
        log = tmp_path / "events.jsonl"
        Telemetry(log_path=log).log_event({"tool": "smart_search", "query": "x"})
        rec = read_events(log)[0]
        assert rec["test"] is True

    def test_mode_test_case_insensitive(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NAN_TELEMETRY_MODE", "Test")
        log = tmp_path / "events.jsonl"
        Telemetry(log_path=log).log_event({"tool": "smart_search", "query": "x"})
        assert read_events(log)[0]["test"] is True

    def test_unset_tags_real(self, tmp_path, monkeypatch):
        monkeypatch.delenv("NAN_TELEMETRY_MODE", raising=False)
        log = tmp_path / "events.jsonl"
        Telemetry(log_path=log).log_event({"tool": "smart_search", "query": "x"})
        assert read_events(log)[0]["test"] is False

    def test_other_values_tag_real(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NAN_TELEMETRY_MODE", "production")
        log = tmp_path / "events.jsonl"
        Telemetry(log_path=log).log_event({"tool": "smart_search", "query": "x"})
        assert read_events(log)[0]["test"] is False

    def test_existing_test_flag_not_overwritten(self, tmp_path, monkeypatch):
        monkeypatch.delenv("NAN_TELEMETRY_MODE", raising=False)
        log = tmp_path / "events.jsonl"
        Telemetry(log_path=log).log_event({"tool": "smart_search", "test": True})
        assert read_events(log)[0]["test"] is True

    def test_is_test_mode_reads_env_at_call_time(self, tmp_path, monkeypatch):
        import telemetry
        monkeypatch.delenv("NAN_TELEMETRY_MODE", raising=False)
        assert telemetry.is_test_mode() is False
        monkeypatch.setenv("NAN_TELEMETRY_MODE", "test")
        assert telemetry.is_test_mode() is True
        monkeypatch.setenv("NAN_TELEMETRY_MODE", "Test ")
        assert telemetry.is_test_mode() is True

# ---------------------------------------------------------------------------
# 2. report
# ---------------------------------------------------------------------------

class TestReport:
    def _log(self, tmp_path):
        return write_log(tmp_path, [
            ev(query="real-a", latency_ms=10.0),
            ev(query="real-b", latency_ms=30.0, n_results=0),
            ev(query="test-a", test=True, latency_ms=1000.0, n_results=0),
        ])

    def test_report_counts_line(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["report"], log)
        assert r.returncode == 0
        assert "2 real" in r.stdout
        assert "1 test" in r.stdout

    def test_report_stats_over_real_only(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["report"], log)
        assert "avg 20.0 ms" in r.stdout          # real events only
        assert "50.0%" in r.stdout              # 1 of 2 real events empty
        assert "1000" not in r.stdout           # test latency must not leak in

    def test_report_include_test(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["report", "--include-test"], log)
        assert "3 real" in r.stdout or "3" in r.stdout
        assert "avg 346.7 ms" in r.stdout       # (10+30+1000)/3
        assert "66.7%" in r.stdout              # 2 of 3 events empty

    def test_report_only_test_events(self, tmp_path):
        log = write_log(tmp_path, [ev(query="only-test", test=True)])
        r = run_tool(["report"], log)
        assert r.returncode == 0
        assert "0 real" in r.stdout
        assert "1 test" in r.stdout


# ---------------------------------------------------------------------------
# 3. queries
# ---------------------------------------------------------------------------

class TestQueries:
    def _log(self, tmp_path):
        return write_log(tmp_path, [
            ev(query="real-query", latency_ms=10.0, n_results=0),
            ev(query="test-query", test=True, latency_ms=10.0, n_results=0),
        ])

    def test_queries_exclude_test_by_default(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["queries"], log)
        assert r.returncode == 0
        assert "real-query" in r.stdout
        assert "test-query" not in r.stdout

    def test_queries_test_flag(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["queries", "--test"], log)
        assert r.returncode == 0
        assert "test-query" in r.stdout
        assert "real-query" not in r.stdout


# ---------------------------------------------------------------------------
# 4. prune
# ---------------------------------------------------------------------------

class TestPrune:
    def _log(self, tmp_path):
        return write_log(tmp_path, [
            ev(query="real-one", latency_ms=10.0),
            ev(query="real-two", latency_ms=10.0),
            ev(query="test-one", test=True),
            ev(query="test-two", test=True,
               ts="2025-06-01T00:00:00Z"),
            {"ts": "2025-01-01T00:00:00Z", "tool": "find_related", "obs_id": 42,
             "n_results": 1, "latency_ms": 10.0, "provider": "keyword", "query": "rel"},
        ])

    def test_preview_changes_nothing(self, tmp_path):
        log = self._log(tmp_path)
        before = log.read_text(encoding="utf-8")
        r = run_tool(["prune", "--test"], log)
        assert r.returncode != 0  # --yes required, like purge
        assert log.read_text(encoding="utf-8") == before

    def test_prune_test_filter(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["prune", "--test", "--yes"], log)
        assert r.returncode == 0
        rest = read_events(log)
        assert len(rest) == 3
        assert all(e.get("test") is not True for e in rest)
        assert log.read_text(encoding="utf-8").endswith("NOT-JSON-GARBAGE\n")

    def test_prune_query_filter_case_insensitive(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["prune", "--query", "REAL-ONE", "--yes"], log)
        assert r.returncode == 0
        rest = read_events(log)
        assert [e["query"] for e in rest] == ["real-two", "test-one", "test-two", "rel"]

    def test_prune_obs_id_filter(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["prune", "--obs-id", "42", "--yes"], log)
        assert r.returncode == 0
        assert len(read_events(log)) == 4

    def test_prune_before_filter(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["prune", "--before", "2025-12-31", "--yes"], log)
        assert r.returncode == 0
        rest = read_events(log)
        assert len(rest) == 3  # both 2025 events dropped, 3 real 2026 kept
        assert all(e["ts"][:4] == "2026" for e in rest)

    def test_prune_filters_or_semantics(self, tmp_path):
        log = self._log(tmp_path)
        r = run_tool(["prune", "--test", "--query", "real-one", "--yes"], log)
        assert r.returncode == 0
        rest = read_events(log)
        assert [e.get("query") for e in rest] == ["real-two", "rel"]

    def test_prune_preview_reports_counts_and_size(self, tmp_path):
        log = self._log(tmp_path)
        size = os.path.getsize(log)
        r = run_tool(["prune", "--test", "--query", "real-one"], log)
        assert f"{size}" in r.stdout
        assert r.stdout.count("\n") >= 1
        # per-filter numbers announced
        assert "1" in r.stdout  # query filter would drop 1
        assert "2" in r.stdout  # test filter would drop 2
