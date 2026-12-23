#!/usr/bin/env bash
# Finish a run in ONE turn on the shared GPU: the rest of training, registration, the
# benchmark score of the chosen checkpoint and the browser-agent measurement.
# Holding the lock across all of them avoids queueing behind other GPU jobs between steps.
# Usage: bash scripts/finish.sh <run name> <image edge> [extra train.py options...]
# The web server must be running (the agent test uses its demo page).
set -u
cd "$(dirname "$0")/.."
source env.sh
RUN=$1; EDGE=$2; shift 2
LOCK=${GPU_LOCK:-/tmp/screenagent-gpu.lock}
mkdir -p runs results
exec 9>"$LOCK"
flock 9
PY=".venv/bin/python -W ignore"
log() { echo "[$(date +%H:%M)] $*" >> "runs/$RUN.pipeline.log"; }
log "finish: GPU lock held"
$PY -m screenagent.train --run "$RUN" --image-edge "$EDGE" --resume "$@" >> "runs/$RUN.log" 2>&1 \
  || { log "training failed"; exit 1; }
[ -f "runs/$RUN/done.json" ] || { log "training did not finish"; exit 1; }
log "training finished"
$PY -m screenagent.register --run "$RUN" >> "runs/$RUN.pipeline.log" 2>&1 || { log "register failed"; exit 1; }
$PY -m screenagent.evaluate --tag tuned --image-edge "$EDGE" --adapter "runs/$RUN/best" \
  >> "runs/$RUN.tuned-eval.log" 2>&1 || { log "tuned evaluation failed"; exit 1; }
log "tuned scored"
$PY -m screenagent.agent_eval --repeats 3 > "runs/$RUN.agent-eval.log" 2>&1 || { log "agent evaluation failed"; exit 1; }
log "agent measured; finish complete"
