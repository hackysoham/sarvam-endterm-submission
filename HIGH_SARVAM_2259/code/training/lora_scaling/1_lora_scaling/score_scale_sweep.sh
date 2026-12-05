#!/usr/bin/env bash
# Waits for both sweep lanes, then scores all runs on suite_val_full (MetricX vs ref, QE, chrF++, latency,
# pauses, noise-only) and prints paired MetricX/QE differences vs v9 (x100) and vs base.
#   setsid nohup srun --jobid=6976 --overlap bash cluster/score_scale_sweep.sh "sweep_base sweep_x100 ..." > /dev/null 2>&1 &
RUNS=${1:-"sweep_base sweep_x100 sweep_x085 sweep_x070 sweep_x055 sweep_x040"}
SSD=/mnt/localssd/$USER
exec >> $SSD/scale_score.log 2>&1
cd ~/sarvam_v7/lora_finetuning
S=$SSD/fast_suite
need=$(echo $RUNS | wc -w)
echo "[$(date +%T)] waiting for $need complete runs: $RUNS"
for i in $(seq 1 720); do
  ok=0; for r in $RUNS; do grep -q "FAST SUITE GEN DONE" $S/$r.gen.log 2>/dev/null && ok=$((ok+1)); done
  [ $ok -eq $need ] && break; sleep 30
done
export HF_HOME=$SSD/eval_cache HF_HUB_OFFLINE=1 TMPDIR=$SSD/tmp FAST_SUITE_FILE=$S/suite_val_full.jsonl PYTHONPYCACHEPREFIX=$SSD/pycache
files=(); for r in $RUNS; do files+=($S/$r.jsonl); done
echo "[$(date +%T)] scoring"
~/venvs/gate0/bin/python cluster/fast_suite.py score "${files[@]}" --metricx --out $S/scale_sweep_score.json > $S/scale_sweep_score.txt 2>&1
~/venvs/gate0/bin/python cluster/fast_suite.py qe "${files[@]}" > $S/scale_sweep_qe.txt 2>&1
grep -E "^run|^sweep|vs sweep_base" $S/scale_sweep_score.txt; grep QE-MetricX $S/scale_sweep_qe.txt
python3 - $S $RUNS <<'PY'
import json, random, sys
S, runs = sys.argv[1], sys.argv[2:]
mx = {r: json.load(open(f"{S}/{r}.metricx.json")) for r in runs}
def paired(a, b):
    ids = sorted(set(mx[a]) & set(mx[b]))
    d = [mx[a][i] - mx[b][i] for i in ids]
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(1000))
    return sum(d) / len(d), bs[25], bs[975], len(d)
print("\npaired MetricX (lower is better): run minus v9 (x100) | run minus base")
for r in runs:
    if r in ("sweep_x100",): continue
    m1, l1, h1, n = paired(r, "sweep_x100") if "sweep_x100" in mx else (float("nan"),) * 4
    m2, l2, h2, _ = paired(r, "sweep_base")
    print(f"  {r:12s} vs v9 {m1:+.3f} [{l1:+.3f},{h1:+.3f}] | vs base {m2:+.3f} [{l2:+.3f},{h2:+.3f}]  n={n}")
PY
echo "[$(date +%T)] === SWEEP SCORED"
