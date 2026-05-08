#!/usr/bin/env zsh
# run_parallel.sh — launch N parallel seed-level run.py invocations.
#
# Rationale: run.py supports --seed-start/--seed-end CLI overrides. Each seed
# has its own RNG stream (rng.{obs_prime,control_prime,vi_prime_*} primes
# times seed, per src/... bookkeeping) and writes to its own seed_*.json,
# so parallel invocations are reproducible and collision-free on output.
#
# Shared writes per process: fab_std_provenance.json + run_provenance.json.
# Both are deterministic (seed=42 MC pushforward + config hash), so parallel
# writers race on identical content — benign. run.log (Python stdout) is NOT
# shared — each process redirects to its own logs/seed_NNN.log.
#
# Usage:
#   ./run_parallel.sh <config.yaml> [max_parallel] [module]
#
# Examples:
#   ./run_parallel.sh experiments/clements_pilot/config_c3_n10.yaml 8
#   ./run_parallel.sh experiments/clements_pilot/config_c4_n60.yaml 12
#   ./run_parallel.sh experiments/clements_pilot/config_c4_n60_fullrank.yaml 12 run_fullrank
#
# Invoke from the repo root (so python -m experiments.clements_pilot.run
# resolves correctly).

set -euo pipefail

CONFIG="${1:?usage: $0 <config.yaml> [max_parallel] [module]}"
PAR="${2:-8}"
MODULE="${3:-run}"

if [[ ! -f "$CONFIG" ]]; then
  echo "config not found: $CONFIG" >&2
  exit 1
fi

# Extract seeds.start / seeds.end from YAML without a YAML parser dependency.
# The config format is strict enough that grep + awk is safe (and fails loudly
# if the format changes).
S_START=$(awk '/^seeds:/{f=1;next} f && /start:/{print $2; exit}' "$CONFIG")
S_END=$(awk '/^seeds:/{f=1;next} f && /end:/{print $2; exit}' "$CONFIG")
OUT_DIR=$(awk '/^output_dir:/{print $2; exit}' "$CONFIG")

if [[ -z "$S_START" || -z "$S_END" || -z "$OUT_DIR" ]]; then
  echo "failed to parse seeds.start / seeds.end / output_dir from $CONFIG" >&2
  exit 1
fi

N_SEEDS=$((S_END - S_START + 1))
LOG_DIR="$OUT_DIR/parallel_logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "config:         $CONFIG"
echo "seeds:          $S_START..$S_END  ($N_SEEDS total)"
echo "parallelism:    $PAR"
echo "module:         experiments.clements_pilot.$MODULE"
echo "output_dir:     $OUT_DIR"
echo "per-seed logs:  $LOG_DIR/seed_NNN.log"
echo

# xargs -P runs up to $PAR children in parallel. Each gets one seed via -n 1.
# The inner bash reads seed from $0 (xargs positional passing).
START_TS=$(date +%s)
seq "$S_START" "$S_END" | xargs -n 1 -P "$PAR" -I {} zsh -c '
  seed="$1"; config="$2"; log_dir="$3"; module="$4"
  log="$log_dir/seed_$(printf %03d "$seed").log"
  echo "[$(date +%H:%M:%S)] seed=$seed START"
  python -m "experiments.clements_pilot.$module" \
    --config "$config" \
    --seed-start "$seed" --seed-end "$seed" \
    >"$log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] seed=$seed DONE (exit=$rc)"
  exit "$rc"
' _ {} "$CONFIG" "$LOG_DIR" "$MODULE"

ELAPSED=$(($(date +%s) - START_TS))
N_LANDED=$(ls "$OUT_DIR"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
echo
echo "all seeds dispatched. elapsed=${ELAPSED}s  seeds_landed=$N_LANDED/$N_SEEDS"
if [[ "$N_LANDED" -ne "$N_SEEDS" ]]; then
  echo "WARNING: seed count mismatch — check $LOG_DIR for failures" >&2
  exit 2
fi
