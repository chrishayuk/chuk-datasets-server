#!/usr/bin/env python3
"""Sweeper (spec section 5): delete staging/<job_id>-<tag>/ dirs older than 7
days with no promoted manifest, logging each deletion before it happens.

A staging dir is "promoted" if verify_and_promote.py wrote a .promoted marker
into it. Age is taken from the directory's mtime.

Usage: uv run --project . sweep.py [--dry-run] [--max-age-days 7]
"""

import argparse
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGING = HERE / "staging"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-age-days", type=float, default=7.0)
    args = ap.parse_args()

    if not STAGING.exists():
        print("no staging directory -- nothing to sweep")
        return

    cutoff = time.time() - args.max_age_days * 86400
    swept, kept = 0, 0
    for d in sorted(STAGING.iterdir()):
        if not d.is_dir():
            continue
        promoted = (d / ".promoted").exists()
        age_days = (time.time() - d.stat().st_mtime) / 86400
        if promoted:
            kept += 1
            continue
        if d.stat().st_mtime > cutoff:
            print(f"KEEP  {d.name}  (age {age_days:.1f}d, not promoted, under {args.max_age_days}d threshold)")
            kept += 1
            continue
        print(f"SWEEP {d.name}  (age {age_days:.1f}d, not promoted, exceeds {args.max_age_days}d threshold)")
        if not args.dry_run:
            shutil.rmtree(d)
        swept += 1

    print(f"\n{swept} swept, {kept} kept" + (" (dry run -- nothing actually deleted)" if args.dry_run and swept else ""))


if __name__ == "__main__":
    main()
