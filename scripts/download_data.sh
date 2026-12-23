#!/usr/bin/env bash
# Download the benchmark and a slice of the training data. Safe to re-run: it resumes.
# Usage: bash scripts/download_data.sh                  (benchmark + training data, ~6 GB)
#        bash scripts/download_data.sh --benchmark-only (benchmark only, enough to run the app)
set -u
cd "$(dirname "$0")/.."
B=https://huggingface.co/datasets

get() {  # get <url> <output file>
  mkdir -p "$(dirname "$2")"
  [ -s "$2" ] && return 0
  for attempt in 1 2 3 4 5 6 7 8; do
    if curl -sfL -C - --connect-timeout 20 --speed-limit 20000 --speed-time 40 \
         -A "generic-client" -o "$2.part" "$1"; then
      mv "$2.part" "$2"; echo "ok   $2"; return 0
    fi
    sleep 3
  done
  echo "FAIL $2"; return 1
}

shards() {  # shards <subset> <total shards> <indexes...>
  local s=$1 n=$2; shift 2
  for i in "$@"; do
    get "$B/smolagents/aguvis-stage-1/resolve/main/$s/train-$(printf %05d "$i")-of-$(printf %05d "$n").parquet" \
        "data/raw/aguvis/$s/train-$(printf %05d "$i").parquet"
  done
}

# Benchmark: ScreenSpot-v2 (1,272 items). Evaluation only.
for f in test-00000-of-00002 test-00001-of-00002; do
  get "$B/HongxinLi/ScreenSpot_v2/resolve/main/data/$f.parquet" "data/raw/screenspot_v2/$f.parquet"
done

[ "${1:-}" = "--benchmark-only" ] && { echo "benchmark downloaded"; exit 0; }

# Training: a slice of Aguvis stage 1, spread over web, mobile and desktop sources.
shards omniact 15 $(seq 0 14)        # desktop apps (small subset, taken whole)
shards seeclick 265 0 1 2            # web
shards webui350k 70 0 1              # web
shards guienv 62 0 1                 # web
shards ricosca 19 0 1                # mobile
shards widget_captioning 19 0        # mobile
shards ui_refexp 6 0                 # mobile
shards ricoig16k 21 0                # mobile
echo "all downloads finished"
