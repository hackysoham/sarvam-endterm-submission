#!/usr/bin/env bash
# Waits (on the node) for the audio fetch to complete and the prep stage to finish, then runs the
# cache stage (validate + Mimi token cache + backup). Gives up if either reports a failure.
SSD="/mnt/localssd/$USER"
cd "$HOME/sarvam_v7/lora_finetuning"
echo "[$(date +%T)] waiter started" >> "$SSD/v9_build.log"
for i in $(seq 1 720); do           # up to 12 h
  F=$(grep -c "FETCH COMPLETE" "$SSD/v9_fetch.log" 2>/dev/null)
  P=$(grep -c "PREP DONE" "$SSD/v9_build.log" 2>/dev/null)
  if grep -q "FETCH INCOMPLETE" "$SSD/v9_fetch.log" 2>/dev/null; then echo "[$(date +%T)] waiter: fetch incomplete, not starting cache" >> "$SSD/v9_build.log"; exit 1; fi
  if grep -qE "=== (VALIDATE|PREPARE|DOWNLOAD|no )|Traceback" "$SSD/v9_build.log" 2>/dev/null; then echo "[$(date +%T)] waiter: build reported a problem, not starting cache" >> "$SSD/v9_build.log"; exit 1; fi
  if [ "${F:-0}" -ge 1 ] && [ "${P:-0}" -ge 1 ]; then
    echo "[$(date +%T)] waiter: fetch complete + prep done -> cache stage" >> "$SSD/v9_build.log"
    exec bash cluster/run_build_v9.sh cache
  fi
  sleep 60
done
echo "[$(date +%T)] waiter: timed out" >> "$SSD/v9_build.log"
