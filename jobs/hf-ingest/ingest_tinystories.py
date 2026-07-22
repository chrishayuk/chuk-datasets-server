#!/usr/bin/env python3
"""Pinned-env HF ingest job: re-dump the v11 TinyStories phase streams.

Adapted from cell80/experiments/corpus-atlas/a0_dump_stream.py (the original
A0 gate). Same recipe -- streaming HF roneneldan/TinyStories train split,
.shuffle(seed, buffer_size=10000), BOS-prefixed SentencePiece encode
truncated at max_seq*2 = 512 ids, concatenated into 256-token chunks, stopped
at a fixed per-phase token budget -- with the one change spec section 7.1/G0
calls for: `revision=HUB_SHA` is now pinned on the dataset load, closing the
A0 residual (the original run streamed HEAD, unpinned).

Writes into staging/<job_id>/, never a canonical location -- promotion is a
separate step (verify_and_promote.py), per spec section 5.

Usage: uv run --project . ingest_tinystories.py --tag run1
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from array import array
from datetime import datetime, timezone
from pathlib import Path

import sentencepiece as spm

HERE = Path(__file__).resolve().parent
DEFAULT_TOKENIZER_PATH = (
    Path.home() / "chris-source" / "chris-experiments" / "compilation"
    / "15_v11_model" / "v11_tokenizer" / "v11.model"
)

# The A0 residual fix: this is the exact hub sha the original A0 dump's
# (non-binding) HfApi().dataset_info() snapshot recorded, and the same hash
# tiny-model/model/v11-train/train_tok2.py already pins as HUB_SHA.
HUB_SHA = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"

MAX_SEQ = 256
PHASES = [
    {"phase": 1, "seed": 42, "max_tokens": 16_000_000},
    {"phase": 3, "seed": 43, "max_tokens": 8_000_000},
]
EXPECTED_VOCAB = 71261


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def env_lock_digest():
    lock = HERE / "uv.lock"
    if lock.exists():
        return sha256_file(lock)
    return None


def encode(sp, bos_id, text, max_length):
    ids = sp.encode(text)
    if bos_id >= 0:
        ids = [bos_id] + ids
    if len(ids) > max_length:
        ids = ids[:max_length]
    return ids


def dump_phase(sp, bos_id, phase, seed, max_tokens, out_path):
    from datasets import load_dataset

    ds = load_dataset(
        "roneneldan/TinyStories", split="train", streaming=True, revision=HUB_SHA
    )
    ds = ds.shuffle(seed=seed, buffer_size=10000)

    out = array("I")
    seen_ids = bytearray(EXPECTED_VOCAB)
    tokens_seen = 0
    samples_consumed = 0
    buffer = []
    done = False
    for sample in ds:
        samples_consumed += 1
        ids = encode(sp, bos_id, sample["text"], MAX_SEQ * 2)
        buffer.extend(ids)
        while len(buffer) >= MAX_SEQ:
            chunk = buffer[:MAX_SEQ]
            buffer = buffer[MAX_SEQ:]
            tokens_seen += len(chunk)
            if tokens_seen > max_tokens:
                done = True
                break
            out.extend(chunk)
            for i in chunk:
                seen_ids[i] = 1
        if done:
            break
    assert sys.byteorder == "little", "u32 dump is defined little-endian"
    assert array("I").itemsize == 4
    with open(out_path, "wb") as f:
        out.tofile(f)
    n = len(out)
    print(
        f"  phase {phase}: {n:,} tokens ({n // MAX_SEQ:,} chunks), "
        f"{samples_consumed:,} stories consumed -> {out_path.name}"
    )
    assert n == min(max_tokens, (max_tokens // MAX_SEQ) * MAX_SEQ)
    return {
        "phase": phase,
        "seed": seed,
        "max_tokens": max_tokens,
        "tokens_dumped": n,
        "chunks": n // MAX_SEQ,
        "stories_consumed": samples_consumed,
        "distinct_ids": sum(seen_ids),
        "dtype": "uint32-le",
        "file": out_path.name,
        "sha256": sha256_file(out_path),
    }


def datasets_version():
    try:
        from importlib.metadata import version

        return version("datasets")
    except Exception as e:
        return f"unknown ({e!r})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="run1 / run2 (verified-2run)")
    ap.add_argument("--job-id", default=None, help="staging dir name; default UTC timestamp")
    ap.add_argument("--tokenizer-path", default=str(DEFAULT_TOKENIZER_PATH))
    args = ap.parse_args()

    tokenizer_path = Path(args.tokenizer_path)
    if not tokenizer_path.exists():
        sys.exit(
            f"tokenizer not found at {tokenizer_path} -- this job requires the "
            "original v11 SentencePiece .model file (see README.md), not the "
            "v-tokenizers Rust reimplementation."
        )

    job_id = args.job_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging_dir = HERE / "staging" / f"{job_id}-{args.tag}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor()
    sp.load(str(tokenizer_path))
    vocab = sp.get_piece_size()
    assert vocab == EXPECTED_VOCAB, f"tokenizer identity: {vocab} != {EXPECTED_VOCAB}"
    bos_id = sp.bos_id()

    print(
        f"[{args.tag}] vocab={vocab} bos_id={bos_id} datasets={datasets_version()} "
        f"sentencepiece={spm.__version__} revision={HUB_SHA}"
    )

    manifest = {
        "gate": "G0",
        "tag": args.tag,
        "job_id": job_id,
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": sha256_file(tokenizer_path),
            "vocab_size": vocab,
            "bos_id": bos_id,
        },
        "provenance": {
            "source": "hf",
            "repo": "roneneldan/TinyStories",
            "revision": HUB_SHA,
            "datasets_version": datasets_version(),
            "streaming_args": {"split": "train", "streaming": True, "shuffle_buffer": 10000},
            "script": "jobs/hf-ingest/ingest_tinystories.py",
            "env_lock": env_lock_digest(),
        },
        "env": {
            "python": platform.python_version(),
            "datasets": datasets_version(),
            "sentencepiece": spm.__version__,
            "byteorder": sys.byteorder,
        },
        "max_seq": MAX_SEQ,
        "phases": [],
    }
    for spec in PHASES:
        out_path = staging_dir / f"v11_stream_phase{spec['phase']}_{args.tag}.u32"
        manifest["phases"].append(
            dump_phase(sp, bos_id, spec["phase"], spec["seed"], spec["max_tokens"], out_path)
        )

    man_path = staging_dir / "manifest.json"
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[{args.tag}] staged -> {staging_dir}")
    for p in manifest["phases"]:
        print(f"  phase {p['phase']} sha256 {p['sha256']}")
    sys.stdout.flush()
    # datasets' streaming leaves non-daemon threads that block interpreter
    # shutdown; all artifacts are flushed above, so exit hard.
    import os

    os._exit(0)


if __name__ == "__main__":
    main()
