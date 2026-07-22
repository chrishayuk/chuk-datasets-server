#!/usr/bin/env bash
# Determinism proof harness (Thinking-Machines style): run the same plan
# materialization many times under conditions a correct implementation must
# be invariant to — fresh OS processes, perturbed environments, debug vs
# release codegen — and count unique output hashes. Expected: 1 per config.
#
# Usage: scripts/prove_determinism.sh [runs_per_condition]
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS="${1:-100}"
CONFIGS=(
  "token-budget 42 3 200 true false"
  "token-budget 42 3 200 false true"
  "token-budget 7 2 50 true true"
  "shuffle 42 3 200"
)

echo "building probe (debug + release)..."
cargo build -q --example plan_hash
cargo build -q --release --example plan_hash
DEBUG_BIN=target/debug/examples/plan_hash
RELEASE_BIN=target/release/examples/plan_hash

overall_fail=0
for cfg in "${CONFIGS[@]}"; do
  read -ra ARGS <<<"$cfg"
  hashes=$(mktemp)

  # Condition 1: fresh process per run (fresh ASLR / allocator state).
  for _ in $(seq "$RUNS"); do "$RELEASE_BIN" "${ARGS[@]}" >>"$hashes"; done

  # Condition 2: perturbed environment (env size shifts initial stack layout;
  # locale and TZ are classic sort-order contaminants).
  for i in $(seq 20); do
    env "PAD$i=$(head -c $((i * 97)) /dev/zero | tr '\0' x)" \
        LANG=C LC_ALL=C TZ=UTC "$RELEASE_BIN" "${ARGS[@]}" >>"$hashes"
    env LANG=en_US.UTF-8 TZ=Asia/Tokyo "$RELEASE_BIN" "${ARGS[@]}" >>"$hashes"
  done

  # Condition 3: different working directory.
  (cd /tmp && "$OLDPWD/$RELEASE_BIN" "${ARGS[@]}") >>"$hashes"

  # Condition 4: opt-level invariance (debug vs release codegen).
  "$DEBUG_BIN" "${ARGS[@]}" >>"$hashes"

  runs=$(wc -l <"$hashes" | tr -d ' ')
  unique=$(sort -u "$hashes" | wc -l | tr -d ' ')
  first8=$(sort -u "$hashes" | head -1 | cut -c1-8)
  if [ "$unique" = "1" ]; then
    echo "PASS  [$cfg]  $runs runs -> 1 unique hash ($first8...)"
  else
    echo "FAIL  [$cfg]  $runs runs -> $unique unique hashes"
    overall_fail=1
  fi
  rm -f "$hashes"
done

exit "$overall_fail"
