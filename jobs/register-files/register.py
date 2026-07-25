#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27"]
# ///
"""Register file-backed datasets in the chuk-datasets catalog, and verify that
what is on disk still matches what the catalog says.

Ingest/registration jobs are the sanctioned exception to Rust-first (spec §7.1,
PIN-2): they run at ingest time and freeze bytes into the catalog, and are never
a runtime dependency of training.

  register.py verify   <spec.json>              # read-only, no credentials
  register.py register <spec.json> [--dry-run]  # needs CHUK_DATASETS_API_KEY

`verify` is what CI runs. It recomputes every dataset's content_sha from the
files on disk and checks the catalog carries a version with that sha. A repo
that edits its corpus without re-registering fails the build, which is the whole
point: the gate corpus a CI job measures against and the corpus the catalog
claims was measured must not be allowed to drift apart silently.

IDENTITY (spec §4.0/§4.1) -- must match chuk-datasets-core exactly:

    manifest_core = {"schema": "chuk-manifest-core-1",
                     "shards": [{"sha256": ..., "size": ..., "offset": ...}]}
    content_sha   = sha256(JCS(manifest_core))

One shard per file, files ordered by their path relative to the dataset root,
`size` the byte length and `offset` the cumulative byte offset, both as decimal
strings (§4.0: anything that can exceed 2^53-1 is a string, never a number).

Why a Python reimplementation of a Rust identity function is safe here: it is
pinned from both ends. SELF_TEST below is a fixed vector checked on every run,
and `verify` re-proves agreement against the real Rust implementation every time
it passes for an already-registered dataset -- a canonicalization difference
would surface as a sha mismatch immediately. This code was originally validated
by reproducing the live registered sha of `v11/corpus`
(96573f3d6c53b644f2e8e210f43e38dd8ea3fff70110339736aedd9969c780a2, 32 files,
confirmed 2026-07-25).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import httpx

MANIFEST_CORE_SCHEMA = "chuk-manifest-core-1"

# Fixed vector: two shards, known canonical form, known sha. Guards against an
# accidental change to jcs()/build_manifest() -- separators, key order,
# ensure_ascii, or the decimal-string rule.
SELF_TEST = {
    "schema": MANIFEST_CORE_SCHEMA,
    "shards": [
        {"sha256": "00" * 32, "size": "3", "offset": "0"},
        {"sha256": "11" * 32, "size": "5", "offset": "3"},
    ],
}
SELF_TEST_SHA = "f24b696daf8d8b540eb0aab92e710197dccc0ff58c20176d8a5925d0eb3fcfc9"


def jcs(value) -> str:
    """RFC 8785 canonical JSON, restricted to the frozen forms this tool emits
    (objects, arrays and strings only). The house rules in spec §4.0 forbid
    floats, nulls and out-of-range integers inside hashed objects, so the
    general-purpose number handling in chuk-datasets-core's jcs.rs has no
    counterpart to reproduce here -- every value below is already a string."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha(manifest_core: dict) -> str:
    return sha256_hex(jcs(manifest_core).encode("utf-8"))


def self_test() -> None:
    got = content_sha(SELF_TEST)
    if got != SELF_TEST_SHA:
        sys.exit(
            f"IDENTITY SELF-TEST FAILED -- refusing to touch the catalog.\n"
            f"  expected {SELF_TEST_SHA}\n  computed {got}\n"
            f"  canonicalization no longer matches chuk-datasets-core.")


def collect_files(root: Path) -> list[Path]:
    """Every file under root, ordered by relative path. Ordering is part of the
    identity, so it is defined here and never left to the filesystem."""
    files = [p for p in root.rglob("*") if p.is_file() and ".DS_Store" not in p.name]
    return sorted(files, key=lambda p: str(p.relative_to(root)))


def build_manifest(root: Path) -> tuple[dict, list[Path], int]:
    shards, offset = [], 0
    files = collect_files(root)
    if not files:
        sys.exit(f"no files under {root} -- an empty manifest is not registrable")
    for path in files:
        data = path.read_bytes()
        shards.append({
            "sha256": sha256_hex(data),
            "size": str(len(data)),
            "offset": str(offset),
        })
        offset += len(data)
    return {"schema": MANIFEST_CORE_SCHEMA, "shards": shards}, files, offset


def catalog_versions(client: httpx.Client, base: str, name: str) -> list[dict] | None:
    """Registered versions of `name`, or None if the dataset does not exist."""
    r = client.get(f"{base}/v1/datasets/{name.replace('/', '%2F')}")
    if r.status_code == 404:
        return None
    if r.status_code in (401, 403):
        # Reads are open on this server, so a 401 here means a bad bearer was
        # sent -- a stale or wrong-scope key is worse than no key at all.
        sys.exit(
            f"{r.status_code} on a read that succeeds unauthenticated -- the key in "
            f"CHUK_DATASETS_API_KEY is not valid for {base}.\n"
            f"Mint a write-scoped key with an admin token, or unset the variable "
            f"to run `verify` anonymously.")
    r.raise_for_status()
    return r.json().get("versions", [])


def auth_headers() -> dict:
    """Reads are open on this server only while no API key exists (auth.rs:
    `scope == Read && !any_keys`). The moment a real key is minted, anonymous
    reads start 401-ing -- including CI's verify. So send a key when one is
    configured, and work anonymously when one is not."""
    key = os.environ.get("CHUK_DATASETS_API_KEY", "").strip()
    return {"authorization": f"Bearer {key}"} if key else {}


def cmd_verify(spec: dict, base: str) -> int:
    failures = 0
    with httpx.Client(timeout=30, headers=auth_headers()) as client:
        for ds in spec["datasets"]:
            root = (SPEC_DIR / ds["root"]).resolve()
            core, files, total = build_manifest(root)
            sha = content_sha(core)
            versions = catalog_versions(client, base, ds["name"])

            label = f"{ds['name']:<28}"
            if versions is None:
                print(f"  MISSING  {label} not in the catalog at all "
                      f"({len(files)} files, {total:,} B, sha {sha[:16]}…)")
                failures += 1
            elif any(v["content_sha"] == sha for v in versions):
                v = next(v for v in versions if v["content_sha"] == sha)
                print(f"  ok       {label} {v['version_id']} "
                      f"({len(files)} files, {total:,} B, sha {sha[:16]}…)")
            else:
                print(f"  DRIFTED  {label} on-disk sha {sha[:16]}… is not registered")
                for v in versions:
                    print(f"           catalog has {v['version_id']}: {v['content_sha'][:16]}…")
                failures += 1
    return failures


def cmd_register(spec: dict, base: str, dry_run: bool) -> int:
    if not os.environ.get("CHUK_DATASETS_API_KEY", "").strip() and not dry_run:
        sys.exit("CHUK_DATASETS_API_KEY is not set (write scope required)")

    with httpx.Client(timeout=60, headers=auth_headers()) as client:
        for ds in spec["datasets"]:
            root = (SPEC_DIR / ds["root"]).resolve()
            core, files, total = build_manifest(root)
            sha = content_sha(core)

            versions = catalog_versions(client, base, ds["name"]) if not dry_run else None
            if versions is not None and any(v["content_sha"] == sha for v in versions):
                print(f"  ok       {ds['name']} already registered at {sha[:16]}…")
                continue

            print(f"  register {ds['name']}  {len(files)} files  {total:,} B  {sha[:16]}…")
            if dry_run:
                continue

            # Create the dataset row. 409 means it already exists, which is fine
            # -- versions are what actually carry identity.
            r = client.post(f"{base}/v1/datasets", json={
                "name": ds["name"], "class": ds["class"],
                "description": ds.get("description", ""),
            })
            if r.status_code not in (200, 201) and r.status_code != 409:
                sys.exit(f"creating {ds['name']}: {r.status_code} {r.text}")

            # content_sha is sent as a claim; the server recomputes it from
            # manifest_core and 400s on mismatch (P1). That is the real
            # cross-implementation check, so always send it.
            body = {
                "version_id": ds.get("version_id", "v1"),
                "manifest_core": core,
                "provenance": ds.get("provenance", {}),
                "envelope": ds.get("envelope", {}),
                "content_sha": sha,
            }
            for opt in ("derived_from", "tokenizer_sha", "verification"):
                if ds.get(opt):
                    body[opt] = ds[opt]

            r = client.post(
                f"{base}/v1/datasets/{ds['name'].replace('/', '%2F')}/versions", json=body)
            if r.status_code not in (200, 201):
                sys.exit(f"registering {ds['name']} version: {r.status_code} {r.text}")
            print(f"           -> {r.json()}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["verify", "register"])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--dry-run", action="store_true",
                    help="register: compute and print, touch nothing")
    ap.add_argument("--server", default="")
    args = ap.parse_args()

    self_test()

    global SPEC_DIR
    spec = json.loads(args.spec.read_text())
    SPEC_DIR = args.spec.resolve().parent
    base = (args.server or os.environ.get("CHUK_DATASETS_URL")
            or spec.get("server", "https://chuk-datasets.fly.dev")).rstrip("/")

    print(f"chuk-datasets {args.command} · {base}")
    failures = (cmd_verify(spec, base) if args.command == "verify"
                else cmd_register(spec, base, args.dry_run))

    if failures:
        print(f"\n{failures} dataset(s) out of sync with the catalog.")
        print("Re-register with:  register.py register <spec.json>")
        sys.exit(1)
    if args.dry_run:
        print("\ndry run -- nothing was sent. Drop --dry-run to register.")
    elif args.command == "verify":
        print("\nall datasets match the catalog.")
    else:
        print("\ndone.")


if __name__ == "__main__":
    main()
