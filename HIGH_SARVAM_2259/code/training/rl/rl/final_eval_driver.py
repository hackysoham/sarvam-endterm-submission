"""Official test evaluation of the RL pick (RL_FINAL_EVAL), run by scripts/05_final_eval.sh inside the team's
evaluation environment (cwd ~/sarvam_v1/lora_finetuning, `uv run --env-file .env.run`). Stdlib + sarvam_lora_sft only.

Same method as cluster/eval_scaled_run.sh (v2xdep040ta060): configs/variants/v2_eval.yaml, prepare_model_folder,
6 staggered Stage A shards (SARVAM_EVAL_SHARD=k/6), merge, calibrated rebuild (0.0248 s), run_evaluation, test ids
sha 2910825e. Only out_root / models_dir point to $RL_SCRATCH/final (write roots); nothing else is written.

    python final_eval_driver.py smoke   # first test id of each shard, v2_best (must reproduce its official text) + RL pick
    python final_eval_driver.py full    # 1998 clips, RL pick
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCR = Path(os.environ["RL_SCRATCH"])
RL_ROOT = Path(os.environ["RL_ROOT"])
FINAL = SCR / "final"
OUT = FINAL / "eval_runs"
MODELS = FINAL / "eval_models"
N = 6
SHA = "2910825e"
V9_CKPT = Path(f"/mnt/localssd/{os.environ['USER']}/lora_runs/sarvam_v1/v2_full/checkpoints/v2s1500_xdep040ta060")
V9_OFFICIAL = Path(f"/mnt/localssd/{os.environ['USER']}/eval_runs/v2xdep040ta060_cal_{SHA}/per_record_results.jsonl")
TEST = Path.home() / "sarvam_v1_data/splits/test.jsonl"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _inside(p: Path):
    p = Path(p).resolve()
    if not (str(p).startswith(str(SCR.resolve()) + "/") or str(p).startswith(str(RL_ROOT.resolve()) + "/")):
        raise SystemExit(f"refusing to write outside the write roots: {p}")
    return p


def setup(ids_file: Path):
    from sarvam_lora_sft.config import load_config
    from sarvam_lora_sft.evaluation import check_ready, collect_secrets, evaluation_section, preflight_tokens
    os.environ["EVAL_TEST_IDS"] = str(ids_file)
    config = load_config("configs/variants/v2_eval.yaml")
    config["evaluation"]["out_root"] = str(_inside(OUT))
    config["evaluation"]["models_dir"] = str(_inside(MODELS))
    check_ready(config)
    secrets = collect_secrets(isatty=lambda: False)
    for line in preflight_tokens(config, secrets, None):
        say("token check OK: " + line)
    return config, secrets, evaluation_section(config)


def stage_a(config, secrets, section, folder: Path, run: str) -> Path:
    from sarvam_lora_sft.evaluation import eval_command
    eval_dir = Path(section.get("eval_dir") or "evaluation").expanduser().resolve()
    logs = _inside(OUT / "logs")
    logs.mkdir(parents=True, exist_ok=True)
    raw = OUT / run
    done = [k for k in range(N) if (raw / "shards" / str(k) / "DONE_RL").is_file()]
    cmd = eval_command(config, folder, run)
    procs = []
    for k in range(N):
        if k in done:
            continue
        env = {**os.environ, **secrets, "PYTHONUNBUFFERED": "1", "SARVAM_EVAL_SHARD": f"{k}/{N}"}
        log = logs / f"shard_{run}_{k}of{N}.out"
        procs.append((k, log, subprocess.Popen(cmd, cwd=str(eval_dir), env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
        say(f"shard {k}/{N} started, log {log}")
        while procs[-1][2].poll() is None and "Stage A:" not in log.read_text(errors="replace"):
            time.sleep(10)
        if procs[-1][2].poll() not in (None, 0):
            raise SystemExit(f"shard {k} failed early, see {log}")
    for k, log, p in procs:
        if p.wait() != 0:
            raise SystemExit(f"shard {k} failed, see {log}")
        (raw / "shards" / str(k) / "DONE_RL").write_text("ok\n")
    return raw


def merge_rebuild(raw: Path, run: str) -> Path:
    merged = _inside(OUT / f"{run}_merged")
    shutil.rmtree(merged, ignore_errors=True)
    (merged / "traces").mkdir(parents=True)
    with open(merged / "per_record_results.jsonl", "w") as pr, open(merged / "traces/stage_a_streaming.jsonl", "w") as tr:
        for k in range(N):
            d = raw / "shards" / str(k)
            pr.write((d / "per_record_results.jsonl").read_text())
            tr.write((d / "traces" / "stage_a_streaming.jsonl").read_text())
    dst = _inside(OUT / run.replace("_raw", "_cal"))
    shutil.rmtree(dst, ignore_errors=True)
    r = subprocess.run([sys.executable, "cluster/rebuild_calibrated.py", str(merged), str(dst), "0.0248"],
                       capture_output=True, text=True)
    say("rebuild: " + (r.stdout.strip() or r.stderr.strip()[-500:]))
    if r.returncode != 0 or not (dst / "REBUILT_FROM").is_file():
        raise SystemExit("calibrated rebuild failed")
    return dst


def rl_folder(config):
    from sarvam_lora_sft.evaluation import prepare_model_folder
    fw = json.loads((RL_ROOT / "configs/final_weights.json").read_text())
    folder, label = prepare_model_folder(config, fw["ckpt_dir"])
    cfg = json.loads((Path(folder) / "config.json").read_text())
    say(f"RL pick folder {folder} ({label}), lm_gen_config {cfg.get('lm_gen_config')}")
    want = fw["lm_gen_config"]
    if any(cfg.get("lm_gen_config", {}).get(k) != v for k, v in want.items()):
        raise SystemExit(f"lm_gen_config {cfg.get('lm_gen_config')} != exported settings {want}")
    return Path(folder), fw


def _texts(path: Path) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rid = r.get("id") or r.get("record_id") or r.get("clip_id")
        out[rid] = {k: v for k, v in r.items() if isinstance(v, str) and ("text" in k or "hyp" in k or "transl" in k)}
    return out


def cmd_smoke():
    ids6 = _inside(FINAL / "smoke_ids.jsonl")
    lines = [l for l in TEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids6.parent.mkdir(parents=True, exist_ok=True)
    ids6.write_text("\n".join(lines[:N]) + "\n", encoding="utf-8")       # shard k gets record k = its official 1st clip
    config, secrets, section = setup(ids6)
    from sarvam_lora_sft.evaluation import prepare_model_folder
    v9dir = _inside(MODELS / V9_CKPT.name)
    v9dir.mkdir(parents=True, exist_ok=True)
    if not (v9dir / "model.safetensors").is_file():                     # a copy: the official folder is read-only
        shutil.copy2(SCR / "models/v2_best/model.safetensors", v9dir / "model.safetensors.tmp")
        os.replace(v9dir / "model.safetensors.tmp", v9dir / "model.safetensors")
    v9folder, _ = prepare_model_folder(config, str(V9_CKPT))
    res = {}
    raw = stage_a(config, secrets, section, Path(v9folder), "smoke_v9_raw")
    got = {}
    for k in range(N):
        got.update(_texts(raw / "shards" / str(k) / "per_record_results.jsonl"))
    off = _texts(V9_OFFICIAL)
    cmp_ = []
    for rid, fields in got.items():
        o = off.get(rid, {})
        keys = [k for k in fields if k in o]
        cmp_.append(dict(id=rid, keys=keys, same=bool(keys) and all(fields[k] == o[k] for k in keys)))
    v9_ok = len(cmp_) == N and all(c["same"] for c in cmp_)
    res["v2_best"] = dict(n=len(cmp_), identical=sum(c["same"] for c in cmp_), detail=cmp_)
    print(f"{'PASS' if v9_ok else 'FAIL'}: smoke_v2_best | {res['v2_best']['identical']}/{len(cmp_)} clips reproduce the "
          f"official v2xdep040ta060 text (first clip of each shard, same seed)", flush=True)
    folder, fw = rl_folder(config)
    raw = stage_a(config, secrets, section, folder, "smoke_rl_raw")
    n = sum(1 for k in range(N) for _ in open(raw / "shards" / str(k) / "per_record_results.jsonl"))
    rl_ok = n == N
    res["rl_pick"] = dict(records=n, folder=str(folder))
    print(f"{'PASS' if rl_ok else 'FAIL'}: smoke_rl_pick | {n}/{N} records through Stage A with the RL weights "
          f"({fw['sha256'][:12]})", flush=True)
    (_inside(RL_ROOT / "eval/smoke.json")).parent.mkdir(parents=True, exist_ok=True)
    (RL_ROOT / "eval/smoke.json").write_text(json.dumps(res, indent=2))
    return 0 if (v9_ok and rl_ok) else 1


def cmd_full():
    config, secrets, section = setup(TEST)
    from sarvam_lora_sft.evaluation import run_evaluation, test_id_info
    ids = test_id_info(config)
    say(f"test IDs: {ids['count_evaluated']} of {ids['count_in_file']}, sha {ids['sha256'][:8]}")
    assert ids["sha256"][:8] == SHA, "test-ID file differs from the official runs'"
    folder, fw = rl_folder(config)
    run = f"rl_pick_raw_{SHA}"
    raw = stage_a(config, secrets, section, folder, run)
    nrec = sum(1 for k in range(N) for _ in open(raw / "shards" / str(k) / "per_record_results.jsonl"))
    say(f"all shards done; {nrec} records")
    assert nrec == 1998, "expected 1998 records"
    cal = merge_rebuild(raw, run)
    say(f"scoring {cal.name}")
    result = run_evaluation(config, checkpoint=fw["ckpt_dir"], run_name=cal.name, secrets=secrets)
    say("scored: " + json.dumps({k: str(v) for k, v in result.items() if k in ("consolidated_results", "returncode")}))
    keep = _inside(RL_ROOT / "eval" / "test")
    keep.mkdir(parents=True, exist_ok=True)
    for f in ("consolidated_results.json", "per_record_results.jsonl"):
        if (cal / f).is_file():
            shutil.copy2(cal / f, keep / f)
    print(f"PASS: final_eval | results in {keep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(cmd_smoke() if sys.argv[1:] == ["smoke"] else cmd_full())
