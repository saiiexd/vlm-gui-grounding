#!/usr/bin/env bash
# Assemble the static (recorded) site: the interface from web/ plus the data in site/.
# Usage: bash scripts/build_site.sh [output folder]     (default: _site)
set -eu
cd "$(dirname "$0")/.."
OUT=${1:-_site}
mkdir -p "$OUT"
cp -r web/. "$OUT"/
cp -r site/. "$OUT"/
sed -i 's/<html lang="en">/<html lang="en" data-mode="static">/' "$OUT/index.html"
grep -q 'data-mode="static"' "$OUT/index.html" || { echo "index.html was not switched to static mode"; exit 1; }
for f in summary benchmark training agent_tasks model; do
  [ -s "$OUT/data/$f.json" ] || { echo "missing data/$f.json: run scripts/export_static.py and commit site/"; exit 1; }
done
echo "built $OUT ($(du -sh "$OUT" | cut -f1))"
