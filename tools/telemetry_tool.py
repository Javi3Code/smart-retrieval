#!/usr/bin/env python3
"""
telemetry_tool.py — inspect and maintain smart-retrieval runtime telemetry.

Commands:
  report   Aggregate stats over the live log (default): does it work, how well,
           at what latency.
  queries  Top queries by call count / empty results (miss mining).
  paths    Show every telemetry file this install has left behind: live log,
           rotations, compact archives — with sizes.
  compact  Archive the live log into a dated compact file, truncate the live
           log, purge archives older than --keep-days (default 30).
  purge    Delete every telemetry file found by `paths`. --yes required.

The log location resolves from (in order): --log, $NAN_TELEMETRY_PATH,
the Pi settings file (~/.pi/agent/smart-retrieval.json), else the default
~/.engram/smart-retrieval/events.jsonl.

Usage:
  python3 tools/telemetry_tool.py report
  python3 tools/telemetry_tool.py queries --top 20
  python3 tools/telemetry_tool.py compact --keep-days 30
  python3 tools/telemetry_tool.py purge --yes
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")))

import telemetry  # noqa: E402

DEFAULT_LOG = "~/.engram/smart-retrieval/events.jsonl"
SETTINGS_CANDIDATES = [
    "~/.pi/agent/smart-retrieval.json",
    os.environ.get("SMART_RETRIEVAL_SETTINGS", ""),
]


def resolve_log(args_log):
    if args_log:
        return os.path.abspath(os.path.expanduser(args_log))
    env = os.environ.get("NAN_TELEMETRY_PATH")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    for candidate in SETTINGS_CANDIDATES:
        if not candidate:
            continue
        path = os.path.expanduser(candidate)
        if os.path.exists(path):
            try:
                with open(path) as f:
                    settings = json.load(f)
                value = settings.get("telemetryPath")
                if value:
                    return os.path.abspath(os.path.expanduser(value))
            except (OSError, json.JSONDecodeError):
                pass
    return os.path.abspath(os.path.expanduser(DEFAULT_LOG))


def _files_for(log_path):
    """Every telemetry artifact derived from this log path: live, rotations, archives."""
    files = []
    if os.path.exists(log_path):
        files.append(log_path)
    directory = os.path.dirname(log_path)
    if os.path.isdir(directory):
        for name in os.listdir(directory):
            full = os.path.join(directory, name)
            base = os.path.basename(log_path)
            stem = base[:-len(".jsonl")] if base.endswith(".jsonl") else base
            if name != base and (name.startswith(base + ".") or
                                 name.startswith(stem + ".compact.")):
                files.append(full)
    return sorted(set(files))


def _size_str(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n} GB"


def cmd_paths(args):
    log = resolve_log(args.log)
    files = _files_for(log)
    if not files:
        print(f"no telemetry files at {log}")
        return 0
    total = 0
    for f in files:
        size = os.path.getsize(f)
        total += size
        print(f"{_size_str(size):>10}  {f}")
    print(f"{'-' * 12}  total {_size_str(total)} in {len(files)} file(s)")
    return 0


def cmd_report(args):
    log = resolve_log(args.log)
    stats = telemetry.report_stats(log)
    if not stats.get("total_calls"):
        print(f"no events logged at {log} (telemetry off, or nothing run yet)")
        return 0
    print(f"live log : {log}")
    print(f"calls    : {stats['total_calls']} over {stats.get('days', 0)} day(s)")
    print(f"by tool  : {json.dumps(stats.get('by_tool', {}))}")
    print(f"degraded : {stats['degraded_rate'] * 100:.1f}% (fell back to keyword)")
    print(f"empty    : {stats['empty_rate'] * 100:.1f}% (zero results returned)")
    print(f"latency  : avg {stats['avg_latency_ms']} ms, p95 {stats['p95_latency_ms']} ms")
    if stats.get("avg_top_score") is not None:
        print(f"top score: avg {stats['avg_top_score']}")
    return 0


def cmd_queries(args):
    log = resolve_log(args.log)
    summary = telemetry.compact_jsonl(log)
    groups = [g for g in summary["groups"].values() if g["tool"] == "smart_search"]
    if not groups:
        print(f"no smart_search events at {log}")
        return 0
    print(f"{'calls':>5} {'empty':>5} {'degr':>4} {'avg_ms':>7}  query")
    def sort_key(g):
        if args.sort == "empty":
            return (g["empty"], g["calls"])
        if args.sort == "latency":
            return (g["avg_latency_ms"], g["calls"])
        return (g["calls"],)
    for g in sorted(groups, key=sort_key, reverse=True)[: args.top]:
        query = (g["group"][:60] + "…") if len(g["group"]) > 61 else g["group"]
        print(f"{g['calls']:>5} {g['empty']:>5} {g['degraded']:>4} "
              f"{g['avg_latency_ms']:>7.0f}  {query}")
    return 0


def cmd_compact(args):
    log = resolve_log(args.log)
    if not os.path.exists(log):
        print(f"no live log at {log}")
        return 0
    archive = telemetry.write_compact_archive(log, keep_days=args.keep_days)
    print(f"archived : {archive}")
    print(f"live log truncated; archives older than {args.keep_days} day(s) purged")
    return cmd_paths(args)


def cmd_purge(args):
    log = resolve_log(args.log)
    files = _files_for(log)
    if not files:
        print(f"no telemetry files at {log}")
        return 0
    if not args.yes:
        print("would delete:")
        for f in files:
            print(f"  {_size_str(os.path.getsize(f)):>10}  {f}")
        print("re-run with --yes to delete")
        return 1
    for f in files:
        os.remove(f)
        print(f"deleted  {f}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Inspect and maintain smart-retrieval runtime telemetry.")
    parser.add_argument("--log", help="Path to the live events.jsonl "
                        "(default: $NAN_TELEMETRY_PATH, settings, or "
                        "~/.engram/smart-retrieval/events.jsonl)")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("report", help="Aggregate stats over the live log")
    p_queries = sub.add_parser("queries", help="Per-query aggregation (miss mining)")
    p_queries.add_argument("--top", type=int, default=20)
    p_queries.add_argument("--sort", choices=["calls", "empty", "latency"], default="calls")
    sub.add_parser("paths", help="List every telemetry file with sizes")
    p_compact = sub.add_parser("compact", help="Archive + truncate + purge old archives")
    p_compact.add_argument("--keep-days", type=int, default=30)
    p_purge = sub.add_parser("purge", help="Delete every telemetry file")
    p_purge.add_argument("--yes", action="store_true", help="Actually delete")

    args = parser.parse_args()
    handlers = {"report": cmd_report, "queries": cmd_queries, "paths": cmd_paths,
                "compact": cmd_compact, "purge": cmd_purge}
    command = args.command or "report"
    sys.exit(handlers[command](args))


if __name__ == "__main__":
    main()
