#!/usr/bin/env python3
"""Generate the cross-implementation determinism battery.

Runs chuk-mlx's actual TokenBudgetBatchSampler over a meta-seeded random
battery of configurations and dumps every batch order to JSON. The Rust
test suite (tests/chuk_mlx_battery.rs) replays the same configurations and
must match batch-for-batch — implementation invariance proven at scale,
not on a single hand-picked case.

Regenerate (only if the battery design changes — never to "fix" a mismatch):
  <chuk-mlx>/.venv/bin/python scripts/gen_determinism_battery.py \
      > crates/chuk-datasets-batchplan/tests/fixtures/chuk_mlx_battery.json
"""

import asyncio
import json
import random
import sys

sys.path.insert(0, "/Users/christopherhay/chris-source/chuk-mlx/src")
from chuk_lazarus.data.batching.core.buckets import BucketSpec  # noqa: E402
from chuk_lazarus.data.batching.core.sampler import TokenBudgetBatchSampler  # noqa: E402

META_SEED = 20260722
N_CONFIGS = 25

EDGE_CHOICES = [
    [128, 256, 512, 1024],
    [64, 128, 256],
    [100, 200, 400, 800, 1600],
    [256],
]


def gen_config(rng: random.Random, idx: int) -> dict:
    edges = rng.choice(EDGE_CHOICES)
    overflow = edges[-1] * 2
    n = rng.randint(5, 200)
    max_len = min(overflow, 600)
    lengths = {f"c{idx:02d}s{i:04d}": rng.randint(1, max_len) for i in range(n)}
    return {
        "idx": idx,
        "seed": rng.randint(0, 2**32 - 1),
        "token_budget": rng.choice([256, 512, 1024, 4096]),
        "edges": edges,
        "overflow_max": overflow,
        "min_length": rng.choice([1, 1, 1, 16]),
        "drop_last": rng.random() < 0.5,
        "interleave": rng.random() < 0.5,
        "epochs": [0, 1],
        "sample_order": list(lengths.keys()),
        "lengths": lengths,
    }


async def run_case(cfg: dict, epoch: int) -> list[dict]:
    spec = BucketSpec(
        edges=cfg["edges"],
        overflow_max=cfg["overflow_max"],
        min_length=cfg["min_length"],
    )
    sampler = TokenBudgetBatchSampler(
        lengths=cfg["lengths"],
        bucket_spec=spec,
        token_budget=cfg["token_budget"],
        seed=cfg["seed"],
        drop_last=cfg["drop_last"],
    )
    return [
        {
            "samples": list(b.sample_ids),
            "bucket": int(b.bucket_id),
            "max_length": b.max_length,
            "token_count": b.token_count,
        }
        async for b in sampler.iter_epoch(
            epoch=epoch, interleave_buckets=cfg["interleave"]
        )
    ]


def main() -> None:
    rng = random.Random(META_SEED)
    configs = [gen_config(rng, i) for i in range(N_CONFIGS)]
    for cfg in configs:
        cfg["expected"] = {
            str(epoch): asyncio.run(run_case(cfg, epoch)) for epoch in cfg["epochs"]
        }
    total = sum(len(v) for c in configs for v in c["expected"].values())
    print(
        json.dumps(
            {
                "source": "chuk_lazarus TokenBudgetBatchSampler (CPython)",
                "meta_seed": META_SEED,
                "total_batches": total,
                "configs": configs,
            },
            indent=None,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
