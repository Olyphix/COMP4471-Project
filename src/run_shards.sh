#!/usr/bin/env bash
# Run Calligrapher samples on several GPUs in parallel, one process per GPU.
#
# The model files (~35 GB) are shared between processes via the Linux file
# cache; each process adds its own private memory. Measured on a 125 GB RAM server with 3080 Ti cards:
#   plain: ~7 GB/process  -> up to 6 GPUs
#   glyph / glyphstrip: ~17 GB/process -> at most 4 GPUs (more starves the file cache)
# Ctrl-C does not stop the jobs: pkill -u $USER -f run_calligrapher_sfx.py
#
# usage: bash run_shards.sh <manifest.jsonl> <image_root> [mode] [NUM]
#   mode: plain | glyph | glyphstrip (experimental)   (default plain)
#   NUM:  number of GPUs/processes (default 2)
# env overrides: REPO, OUT, STEPS (20), N (20 SFX), SEEDS (2),
#                IDS (file or comma list of SFX ids; replaces random selection),
#                STAGGER (seconds between starts, 60),
#                TOTAL_SHARDS / SHARD_OFFSET (split one job across two servers, e.g.
#                server A: TOTAL_SHARDS=8 SHARD_OFFSET=0 with NUM=4; server B: SHARD_OFFSET=4)
set -euo pipefail

MANIFEST=${1:?manifest}
IMAGE_ROOT=${2:?image root}
MODE=${3:-plain}
NUM=${4:-2}
REPO=${REPO:-../Calligrapher}
OUT=${OUT:-./calli_out}
STEPS=${STEPS:-20}
N=${N:-20}
SEEDS=${SEEDS:-2}
IDS=${IDS:-}
IDS_ARG=()
STAGGER=${STAGGER:-60}
TOTAL_SHARDS=${TOTAL_SHARDS:-$NUM}
SHARD_OFFSET=${SHARD_OFFSET:-0}
if [ -n "$IDS" ]; then IDS_ARG=(--ids "$IDS"); fi
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$OUT/logs"
PIDS=()
for ((i=0; i<NUM; i++)); do
  S=$((SHARD_OFFSET + i))
  CUDA_VISIBLE_DEVICES=$i nohup python "$HERE/run_calligrapher_sfx.py" \
      --repo "$REPO" --manifest "$MANIFEST" --image-root "$IMAGE_ROOT" \
      --out "$OUT" --mode "$MODE" --memory seq \
      --n "$N" --seeds "$SEEDS" --steps "$STEPS" \
      --shard "$S" --num-shards "$TOTAL_SHARDS" "${IDS_ARG[@]}" \
      > "$OUT/logs/${MODE}_shard$S.log" 2>&1 &
  PIDS+=($!)
  echo "started shard $S of $TOTAL_SHARDS on GPU $i (pid $!) -> $OUT/logs/${MODE}_shard$S.log"
  sleep "$STAGGER"   # stagger model loading so peak RAM doesn't stack up
done

FAILED=0
for ((i=0; i<NUM; i++)); do
  if ! wait "${PIDS[$i]}"; then
    FAILED=$((FAILED + 1))
    S=$((SHARD_OFFSET + i))
    echo "!! shard $S FAILED. Last lines of $OUT/logs/${MODE}_shard$S.log:"
    tail -15 "$OUT/logs/${MODE}_shard$S.log"
  fi
done
if [ "$FAILED" -gt 0 ]; then
  echo "$FAILED of $NUM shards failed"
  exit 1
fi
echo "all $NUM shards done; sheets in $OUT/${MODE}_shard*/sheet_*.jpg"
