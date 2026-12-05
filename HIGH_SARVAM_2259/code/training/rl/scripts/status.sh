#!/usr/bin/env bash
# Safe any time (login or GPU node): STATUS.md, latest summaries, last log lines, uploads, GPU.
#   bash ~/rl_job/scripts/status.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "== STATUS ($(date '+%F %T') on $(hostname)) =="
[ -f "$ROOT/STATUS.md" ] && tail -n 15 "$ROOT/STATUS.md"
for s in "$ROOT"/logs/*_summary.json; do
  [ -f "$s" ] || continue
  echo "-- $(basename "$s" _summary.json):"
  python3 -c 'import json,sys; [print(f"   {a}: {b}" + (f" | {c}" if c else "")) for a,b,c in json.load(open(sys.argv[1]))]' "$s"
done
last="$(ls -t "$ROOT"/logs/*_2*.log 2>/dev/null | head -n 1)"
[ -n "$last" ] && { echo "-- last log: $last"; tail -n 8 "$last"; }
[ -f "$ROOT/logs/upload.log" ] && { echo "-- uploads:"; grep -E "uploaded|FAILED|ABORTED" "$ROOT/logs/upload.log" | tail -n 6; }
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
exit 0
