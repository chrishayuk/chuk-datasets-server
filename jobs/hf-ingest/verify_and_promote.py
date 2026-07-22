#!/usr/bin/env python3
"""verified-2run check + Gate G0 comparison + promotion (spec sections 5, 10).

1. Compares run1 vs run2 staging manifests per phase -- byte-identical sha256
   required (the actual automated verified-2run assertion; the original A0
   script never enforced this itself).
2. Compares the result against the already-cataloged A0 dumps
   (tiny-model/v11-pretrain-phase1 / -phase3) -- Gate G0.
3. On match: registers a new verified-2run version on each dataset, same
   content (content_sha naturally matches -- confirms the dedup), with full
   provenance. On mismatch: stops and prints the G0 failure-branch procedure
   without touching the catalog.

Usage: uv run --project . verify_and_promote.py --job-id <job_id>
Requires CHUK_DATASETS_TOKEN in the environment (write-scoped bearer key).
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("CHUK_DATASETS_URL", "https://chuk-datasets.fly.dev")
TOKEN = os.environ.get("CHUK_DATASETS_TOKEN")

PHASE_DATASETS = {
    1: "tiny-model/v11-pretrain-phase1",
    3: "tiny-model/v11-pretrain-phase3",
}


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if TOKEN:
        r.add_header("Authorization", f"Bearer {TOKEN}")
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw.decode(errors="replace")}


def load_manifest(job_id, tag):
    path = os.path.join(HERE, "staging", f"{job_id}-{tag}", "manifest.json")
    if not os.path.exists(path):
        sys.exit(f"missing staging manifest: {path} -- run ingest_tinystories.py --tag {tag} --job-id {job_id} first")
    with open(path) as f:
        return json.load(f), os.path.dirname(path)


def cataloged_content_sha(name):
    encoded = urllib.parse.quote(name, safe="")
    status, body = req("GET", f"/v1/datasets/{encoded}")
    if status != 200:
        sys.exit(f"could not look up cataloged dataset {name}: {status} {body}")
    versions = body.get("versions", [])
    if not versions:
        sys.exit(f"dataset {name} has no versions cataloged")
    return versions[0]["content_sha"]


def cataloged_phase_sha(content_sha):
    status, body = req("GET", f"/v1/content/{content_sha}")
    if status != 200:
        sys.exit(f"could not resolve content {content_sha}: {status} {body}")
    return body["manifest"]["shards"][0]["sha256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--tag1", default="run1")
    ap.add_argument("--tag2", default="run2")
    args = ap.parse_args()

    if not TOKEN:
        sys.exit("CHUK_DATASETS_TOKEN not set -- required to promote on G0 match")

    m1, dir1 = load_manifest(args.job_id, args.tag1)
    m2, _ = load_manifest(args.job_id, args.tag2)

    phases1 = {p["phase"]: p for p in m1["phases"]}
    phases2 = {p["phase"]: p for p in m2["phases"]}

    print(f"=== verified-2run: {args.tag1} vs {args.tag2} ===")
    two_run_ok = True
    for phase in sorted(phases1):
        s1, s2 = phases1[phase]["sha256"], phases2[phase]["sha256"]
        ok = s1 == s2
        two_run_ok &= ok
        print(f"  phase {phase}: {'MATCH' if ok else 'MISMATCH'} ({s1[:12]}... vs {s2[:12]}...)")
    if not two_run_ok:
        sys.exit("verified-2run FAILED: run1 and run2 diverged -- not a determinism claim, do not promote")
    print("verified-2run PASSED (run1 == run2 per phase)\n")

    print("=== Gate G0: compare against cataloged A0 dumps ===")
    g0_ok = True
    for phase, name in PHASE_DATASETS.items():
        new_sha = phases1[phase]["sha256"]
        existing_content_sha = cataloged_content_sha(name)
        existing_phase_sha = cataloged_phase_sha(existing_content_sha)
        match = new_sha == existing_phase_sha
        g0_ok &= match
        print(f"  phase {phase} ({name}): {'MATCH' if match else 'MISMATCH'}")
        print(f"    new      {new_sha}")
        print(f"    existing {existing_phase_sha}")

    if not g0_ok:
        print(
            "\nG0 MISMATCH -- per spec section 10, this is a defined failure branch, "
            "not a design failure: the A0 residual (unrecorded training-time "
            "datasets version) makes divergence a foreseen outcome. Procedure: "
            "bisect candidate `datasets` versions against the A0 shas; if a "
            "matching version is found, pin it and pass G0. If none matches, this "
            "verified-2run dump becomes canonical instead, the divergence is "
            "recorded as a provenance note on both versions (old shas keep their "
            "identity), and downstream consumers re-verify against the new shas. "
            "Not automated here -- resolve manually, then re-run this script."
        )
        sys.exit(1)

    print("\nG0 MATCH -- third independent A0 replication. Promoting.\n")

    for phase, name in PHASE_DATASETS.items():
        p1 = phases1[phase]
        size = os.path.getsize(os.path.join(dir1, p1["file"]))
        manifest_core = {
            "schema": "chuk-manifest-core-1",
            "shards": [{"sha256": p1["sha256"], "size": str(size), "offset": "0"}],
        }
        provenance = dict(m1["provenance"])
        provenance["verified_2run_job_id"] = args.job_id
        provenance["dump_seed"] = str(p1["seed"])
        provenance["tokenizer_sha256"] = m1["tokenizer"]["sha256"]
        encoded_name = urllib.parse.quote(name, safe="")
        status, body = req(
            "POST",
            f"/v1/datasets/{encoded_name}/versions",
            {
                "version_id": "v11-g0-verified",
                "manifest_core": manifest_core,
                "provenance": provenance,
                "envelope": {"format": "u32-token-stream"},
                "verification": "verified-2run",
            },
        )
        if status == 200:
            print(f"  {name}: registered v11-g0-verified, content_sha {body['content_sha']}")
        elif status == 409:
            print(f"  {name}: version already registered ({body})")
        else:
            print(f"  {name}: FAILED {status} {body}")
            sys.exit(1)

    for tag in (args.tag1, args.tag2):
        marker = os.path.join(HERE, "staging", f"{args.job_id}-{tag}", ".promoted")
        with open(marker, "w") as f:
            f.write("promoted by verify_and_promote.py\n")

    print("\nDone. Verify with:")
    for name in PHASE_DATASETS.values():
        print(f"  curl -s {BASE}/v1/datasets/{urllib.parse.quote(name, safe='')} | python3 -m json.tool")


if __name__ == "__main__":
    main()
