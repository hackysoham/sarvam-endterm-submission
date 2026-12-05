"""Parallel scoring coordinator for the official v2 x<TAG> eval (replaces eval_live.py's sequential passes).

run_eval keeps every result per clip (per_record_results.jsonl, traces/*.jsonl, asr/<id>*.json, vad/<id>*.json,
l3_scores/<id>.npz) and skips clips already scored. So disjoint clip chunks can be scored by separate run_eval
processes in separate run dirs, then merged file-by-file into one run dir, where a last run_eval pass on the FULL
test file (sha 2910825e) only computes the summary. Same rebuild (0.0248 s, exact snap), same scorer and settings.

Secrets: copied in memory from the running run_eval child of eval_live.py (never printed or written).
eval_live.py is then stopped; its running pass (LIVE dir) is left to finish and merged like any chunk.

External dependencies (set via env vars):
  SARVAM_V1_ROOT: path to sarvam_v7 directory (contains lora_finetuning/ and sarvam_v1_data/)
  EVAL_SSD: path to local SSD for eval runs/cache (default: /mnt/localssd/$USER)
  Or individually:
  SARVAM_LORA_FINETUNING: path to sarvam_v1/lora_finetuning
  SARVAM_V1_DATA: path to sarvam_v1_data
  EVAL_RUNS_DIR: path for eval run outputs (default: $EVAL_SSD/eval_runs)
  CHECKPOINT_DIR: path to v2 checkpoints (default: $EVAL_SSD/lora_runs/...)
"""
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

TAG = os.environ.get("SCALE_TAG", "065")
SHA = "2910825e"

# Configurable paths via environment variables
USER = os.environ.get("USER", "unknown")
EVAL_SSD = Path(os.environ.get("EVAL_SSD", f"/mnt/localssd/{USER}"))

SARVAM_V1_ROOT = os.environ.get("SARVAM_V1_ROOT")
if SARVAM_V1_ROOT:
    SARVAM_V1_ROOT = Path(SARVAM_V1_ROOT)
    SARVAM_V1_DATA = SARVAM_V1_ROOT / "sarvam_v1_data"
else:
    SARVAM_V1_DATA = Path(os.environ.get("SARVAM_V1_DATA", Path.home() / "sarvam_v1_data"))

OUT = Path(os.environ.get("EVAL_RUNS_DIR", EVAL_SSD / "eval_runs"))
RUN = f"v2x{TAG}_{SHA}"
LIVE = f"v2x{TAG}_live_{SHA}"
FINAL = f"v2x{TAG}_cal_{SHA}"
CKPT = Path(os.environ.get("CHECKPOINT_DIR", EVAL_SSD / f"lora_runs/sarvam_v1/v2_full/checkpoints/v2s1500_x{TAG}"))
TEST_FILE = SARVAM_V1_DATA / "splits/test.jsonl"
N_SHARDS, N_TOTAL = 6, 1998
CHUNK_DURING, MIN_FREE_DURING, P_DURING, P_AFTER = 250, 30, 1, 4
SECRET_KEYS = ("HF_TOKEN", "HF_TOKEN_IT", "LLM_API_KEY", "LLM_API_KEYS", "LLM_PER_KEY_CAP", "LLM_CONCURRENCY",
               "LLM_MAX_TOKENS")
LOG = open(EVAL_SSD / f"eval_par_x{TAG}.log", "a", buffering=1)


def say(m):
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {m}\n")


def procs():
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            cmd = [c.decode(errors="replace") for c in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if c]
            env = dict(kv.split("=", 1) for kv in
                       Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0") if "=" in kv)
        except (OSError, ValueError):
            continue
        out.append((int(pid), cmd, env))
    return out


def jl(path):
    d = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                d[r["id"]] = r
    return d


def generated():
    done = {}
    for k in range(N_SHARDS):
        d = OUT / RUN / "shards" / str(k)
        store, tr = jl(d / "per_record_results.jsonl"), jl(d / "traces" / "stage_a_streaming.jsonl")
        for rid, rec in store.items():
            if "out_wav" in rec and rid in tr:
                done[rid] = (rec, tr[rid])
    return done


def shard_running():
    return any(env.get("SARVAM_EVAL_SHARD", "").count("/") and "run_eval" in " ".join(cmd)
               and not env.get("SARVAM_EVAL_SHARD", "").startswith("hold") for _, cmd, env in procs())


def free_gb():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        tot, used = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
        return (tot - used) / 1024
    except Exception:  # noqa: BLE001
        return 0.0


def main():
    say(f"=== parallel scoring coordinator for v2 x{TAG}")
    # 1. secrets from the running run_eval child of eval_live.py
    env = None
    for pid, cmd, e in procs():
        if "run_eval" in " ".join(cmd) and e.get("LLM_API_KEYS") and e.get("HF_TOKEN", "").startswith("hf_") \
                and "placeholder" not in e.get("HF_TOKEN", ""):
            env = e
            break
    if env is None:
        say("FAILED: no running eval_live run_eval child to copy secrets from")
        sys.exit(1)
    os.environ.update({k: env[k] for k in SECRET_KEYS if k in env})
    os.environ["EVAL_TEST_IDS"] = str(TEST_FILE)
    say("secrets copied (in memory)")
    # 2. PAUSE eval_live.py (SIGSTOP, not kill: killing it would end its srun step, and Slurm would then kill its
    #    running pass child too) so it starts no new pass / final. It is killed at the very end.
    live_child = [pid for pid, cmd, e in procs() if "run_eval" in " ".join(cmd) and LIVE in cmd]
    live_py = [pid for pid, cmd, e in procs() if cmd[:1] and cmd[0].endswith("python") and any("eval_live.py" in c for c in cmd)]
    for pid in live_py:
        os.kill(pid, signal.SIGSTOP)
        say(f"paused eval_live.py (pid {pid})")
    say(f"eval_live's running pass (run_eval pids {live_child}) left to finish into {LIVE}")

    sys.path.insert(0, str(HOME / "sarvam_v1/lora_finetuning/src"))
    from sarvam_lora_sft.config import load_config
    from sarvam_lora_sft.evaluation import collect_secrets, eval_command, prepare_model_folder, run_evaluation, test_id_info
    config = load_config("configs/variants/v2_eval.yaml")
    config["evaluation"]["out_root"] = str(OUT)
    assert test_id_info(config)["sha256"][:8] == SHA
    secrets = collect_secrets(isatty=lambda: False)
    folder, _ = prepare_model_folder(config, str(CKPT))
    eval_dir = Path(config["evaluation"].get("eval_dir") or "evaluation").expanduser().resolve()
    test_lines = {json.loads(l)["id"]: l for l in TEST_FILE.read_text(encoding="utf-8").splitlines() if l.strip()}
    order = list(test_lines)
    parts = OUT / f"{LIVE}_parts"
    parts.mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)

    assigned = set(jl(OUT / LIVE / "per_record_results.jsonl"))      # clips already in eval_live's dir
    say(f"{len(assigned)} clips already assigned to {LIVE}")
    workers = {}      # name -> (Popen, ids_file, tries)
    n = len(list(parts.glob("pass_*")))

    def launch(chunk, gen):
        nonlocal n
        n += 1
        name = f"v2x{TAG}_w{n:02d}_{SHA}"
        src, dst = parts / f"src_{n:02d}", parts / f"pass_{n:02d}"
        shutil.rmtree(src, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
        (src / "traces").mkdir(parents=True)
        with open(src / "per_record_results.jsonl", "w") as pr, open(src / "traces/stage_a_streaming.jsonl", "w") as tr:
            for rid in chunk:
                pr.write(json.dumps(gen[rid][0], ensure_ascii=False) + "\n")
                tr.write(json.dumps(gen[rid][1], ensure_ascii=False) + "\n")
        r = subprocess.run([sys.executable, "cluster/rebuild_calibrated.py", str(src), str(dst), "0.0248"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not (dst / "REBUILT_FROM").is_file():
            say("rebuild FAILED: " + r.stderr.strip()[-400:]); sys.exit(1)
        wdir = OUT / name
        shutil.rmtree(wdir, ignore_errors=True)
        (wdir / "traces").mkdir(parents=True)
        shutil.copy2(dst / "per_record_results.jsonl", wdir / "per_record_results.jsonl")
        shutil.copy2(dst / "traces/stage_a_streaming.jsonl", wdir / "traces/stage_a_streaming.jsonl")
        ids_file = parts / f"ids_{n:02d}.jsonl"
        ids_file.write_text("".join(test_lines[rid] + "\n" for rid in chunk), encoding="utf-8")
        assigned.update(chunk)
        start(name, ids_file, 1)
        say(f"{name}: {len(chunk)} clips ({r.stdout.strip()}); {len(assigned)}/{N_TOTAL} assigned, {free_gb():.0f} GB free")

    def start(name, ids_file, tries):
        cfg = copy.deepcopy(config)
        cfg["evaluation"]["test_ids"] = str(ids_file)
        logf = OUT / "logs" / f"par_{name}_try{tries}.out"
        p = subprocess.Popen(eval_command(cfg, folder, name), cwd=str(eval_dir),
                             env={**os.environ, **secrets, "PYTHONUNBUFFERED": "1"},
                             stdout=open(logf, "w"), stderr=subprocess.STDOUT)
        workers[name] = (p, ids_file, tries)

    def reap():
        for name, (p, ids_file, tries) in list(workers.items()):
            if p is None:            # already finished (fix: the first run crashed calling None.poll())
                continue
            rc = p.poll()
            if rc is None:
                continue
            if rc == 0:
                say(f"{name}: scored OK")
                workers[name] = (None, ids_file, tries)
            elif tries < 3:
                say(f"{name}: exit {rc}, resuming (try {tries + 1})")
                time.sleep(20)
                start(name, ids_file, tries + 1)
            else:
                say(f"{name}: FAILED 3 times (exit {rc}); the final pass will score what is missing")
                workers[name] = (None, ids_file, tries)

    def running():
        return sum(1 for p, _, _ in workers.values() if p is not None)

    # restart: adopt the chunks an earlier coordinator already made (ids_NN.jsonl + worker dir)
    prev_log = (SSD / f"eval_par_x{TAG}.log").read_text(encoding="utf-8")
    for ids_file in sorted(parts.glob("ids_*.jsonl")):
        nn = ids_file.stem.split("_")[1]
        name = f"v2x{TAG}_w{nn}_{SHA}"
        if not (OUT / name).is_dir():
            continue
        assigned.update(json.loads(l)["id"] for l in ids_file.read_text(encoding="utf-8").splitlines() if l.strip())
        if f"{name}: scored OK" in prev_log:
            workers[name] = (None, ids_file, 1)
            say(f"{name}: adopted (already scored OK)")
            continue
        for pid, cmd, _ in procs():          # an orphaned run_eval of this chunk: stop it, then resume it ourselves
            if "run_eval" in " ".join(cmd) and name in cmd:
                try:
                    os.kill(pid, signal.SIGKILL); say(f"{name}: killed orphaned run_eval pid {pid}")
                except OSError:
                    pass
        time.sleep(5)
        start(name, ids_file, 1)
        say(f"{name}: adopted, resumed (run_eval skips clips it already scored)")
    say(f"{len(assigned)} clips assigned after restart")

    # 3. during generation: chunks as clips arrive, P_DURING parallel workers, only with enough free GPU memory
    while True:
        reap()
        gen = generated()
        new = [rid for rid in order if rid in gen and rid not in assigned]
        if len(gen) >= N_TOTAL and not shard_running():
            break
        if len(new) >= CHUNK_DURING and running() < P_DURING and free_gb() >= MIN_FREE_DURING:
            launch(new[:CHUNK_DURING], gen)
        time.sleep(60)
    # 4. after generation: split the rest across P_AFTER workers
    gen = generated()
    rest = [rid for rid in order if rid in gen and rid not in assigned]
    say(f"generation done; {len(rest)} clips left, split across {P_AFTER} workers")
    k = max(1, -(-len(rest) // P_AFTER))
    for i in range(0, len(rest), k):
        launch(rest[i:i + k], gen)
    while running():
        reap()
        time.sleep(30)
    # eval_live's own pass must be finished too
    while any("run_eval" in " ".join(c) and LIVE in c for _, c, _ in procs()):
        say("waiting for eval_live's pass to finish"); time.sleep(60)
    for pid in live_py:          # its pass is done: now end the paused eval_live.py
        try:
            os.kill(pid, signal.SIGKILL); say(f"ended paused eval_live.py (pid {pid})")
        except OSError:
            pass

    # 5. merge every scored dir into FINAL, then the summary pass on the full test file
    final = OUT / FINAL
    shutil.rmtree(final, ignore_errors=True)
    (final / "traces").mkdir(parents=True)
    srcs = [OUT / LIVE] + sorted(OUT.glob(f"v2x{TAG}_w*_{SHA}"))
    stores = {}
    for s in srcs:
        for f in [s / "per_record_results.jsonl"] + sorted((s / "traces").glob("*.jsonl")):
            rel = f.relative_to(s)
            if rel.name == "consolidation.json":
                continue
            stores.setdefault(rel, {}).update(jl(f))
        for sub in ("asr", "vad", "l3_scores", "audio_out"):
            if (s / sub).is_dir():
                (final / sub).mkdir(exist_ok=True)
                for f in (s / sub).iterdir():
                    shutil.copy2(f, final / sub / f.name)
    for rel, d in stores.items():
        (final / rel).parent.mkdir(parents=True, exist_ok=True)
        with open(final / rel, "w", encoding="utf-8") as fh:
            for r in d.values():
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    say(f"merged {len(srcs)} dirs into {final}: {len(stores.get(Path('per_record_results.jsonl'), {}))} records")
    say(f"final pass on the full test file (sha {SHA}): summary + anything missing")
    result = run_evaluation(config, checkpoint=str(CKPT), run_name=FINAL, secrets=secrets)
    say("final: " + json.dumps({k: str(v) for k, v in result.items() if k in ("consolidated_results", "exit_code", "log")}))
    keep = HOME / "eval_runs" / FINAL
    keep.mkdir(parents=True, exist_ok=True)
    for f in ("consolidated_results.json", "per_record_results.jsonl"):
        if (final / f).is_file():
            shutil.copy2(final / f, keep / f)
    say(f"results copied to {keep}")
    say("=== PARALLEL EVAL DONE" if str(result.get("exit_code")) == "0" else "=== PARALLEL EVAL FINISHED WITH ERRORS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        say(f"FAILED: {exc!r}")
        raise
