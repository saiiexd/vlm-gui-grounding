#!/usr/bin/env bash
# The whole measured pipeline, one GPU job at a time, each under the shared GPU lock.
# Usage: bash scripts/pipeline.sh <run name> <image edge> [extra train.py options...]
set -u
cd "$(dirname "$0")/.."
source env.sh
RUN=$1; EDGE=$2; shift 2
LOCK=${GPU_LOCK:-/tmp/screenagent-gpu.lock}
PY=".venv/bin/python -W ignore"
log() { echo "[$(date +%H:%M)] $*" >> "runs/$RUN.pipeline.log"; }
mkdir -p runs results

until [ -f data/processed/train.jsonl ] && [ -f data/processed/val.jsonl ]; do sleep 10; done
log "data ready"

# 1. The untouched model, scored once on the whole benchmark.
if [ ! -f results/base.summary.json ]; then
  flock "$LOCK" $PY -m screenagent.evaluate --tag base --image-edge "$EDGE" >> "runs/$RUN.base-eval.log" 2>&1 \
    || { log "base evaluation failed"; exit 1; }
fi
log "base scored"

# 2. Training, in pieces.
bash scripts/train_chunks.sh "$RUN" --image-edge "$EDGE" "$@" || { log "training failed"; exit 1; }
log "training finished"

# 3. Register the run, then score the chosen checkpoint once on the benchmark.
$PY -m screenagent.register --run "$RUN" >> "runs/$RUN.pipeline.log" 2>&1 || { log "register failed"; exit 1; }
flock "$LOCK" $PY -m screenagent.evaluate --tag tuned --image-edge "$EDGE" --adapter "runs/$RUN/best" \
  >> "runs/$RUN.tuned-eval.log" 2>&1 || { log "tuned evaluation failed"; exit 1; }
log "tuned scored; pipeline complete"
