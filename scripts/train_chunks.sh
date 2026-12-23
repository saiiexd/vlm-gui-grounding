#!/usr/bin/env bash
# Train in pieces, taking the shared GPU lock for one piece at a time so other GPU jobs
# on this laptop get a turn in between.
# Usage: bash scripts/train_chunks.sh <run name> [train.py options...]
set -u
cd "$(dirname "$0")/.."
source env.sh
RUN=$1; shift
LOCK=${GPU_LOCK:-/tmp/screenagent-gpu.lock}
CHUNK=${CHUNK_HOURS:-0.75}
mkdir -p runs
until [ -f "runs/$RUN/done.json" ]; do
  # --resume is safe on a new run too (no state.json means a fresh start). It is decided
  # inside train.py, after the lock is held, so a piece still running is never restarted.
  flock "$LOCK" .venv/bin/python -W ignore -m screenagent.train --run "$RUN" --chunk-hours "$CHUNK" --resume "$@" \
    >> "runs/$RUN.log" 2>&1 || { echo "training piece failed, see runs/$RUN.log" >> "runs/$RUN.log"; exit 1; }
  sleep 45   # let a waiting job take the lock
done
echo "run $RUN finished" >> "runs/$RUN.log"
