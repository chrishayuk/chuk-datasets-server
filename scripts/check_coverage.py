#!/usr/bin/env python3
"""Per-file coverage gate: every source file must have >= 90% line coverage.

Reads `cargo llvm-cov report --json` on stdin. Exclusions (each needs a
reason here, not in CI config):
  - src/main.rs        — binary glue: env + serve loop, no logic.
  - examples/          — probes run by scripts, not part of the library.

Usage: cargo llvm-cov report --json | python3 scripts/check_coverage.py
"""

import json
import sys

THRESHOLD = 90.0
EXCLUDE = ("src/main.rs", "/examples/")

data = json.load(sys.stdin)
rows = []
for export in data["data"]:
    for f in export["files"]:
        name = f["filename"]
        if any(pat in name for pat in EXCLUDE):
            continue
        lines = f["summary"]["lines"]
        if lines["count"] == 0:
            continue
        rows.append((name, lines["percent"], lines["count"]))

rows.sort(key=lambda r: r[1])
failures = [r for r in rows if r[1] < THRESHOLD]

width = max(len(n.split("/crates/")[-1]) for n, _, _ in rows)
for name, pct, count in rows:
    short = name.split("/crates/")[-1]
    mark = "FAIL" if pct < THRESHOLD else "  ok"
    print(f"{mark}  {short:<{width}}  {pct:6.2f}%  ({count} lines)")

if failures:
    print(f"\n{len(failures)} file(s) below {THRESHOLD}% line coverage", file=sys.stderr)
    sys.exit(1)
print(f"\nall {len(rows)} files >= {THRESHOLD}% line coverage")
