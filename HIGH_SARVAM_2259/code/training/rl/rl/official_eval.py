"""Discovery of the official eval pipeline (x065_eval_pipeline) on the cluster, read-only.

    python -m rl.official_eval discover      -> configs/official_eval.json + readable lines

Finds what RL_FINAL_EVAL §3 needs to reproduce v2_best's official run (tag v2xdep040ta060) exactly:
  - the team pipeline folder (~/sarvam_v1/lora_finetuning), its eval venv, v2_eval.yaml, the test-id file
    (sha256 prefix 2910825e, 1,998 ids)
  - sha256 of the cluster copies of run_eval.py / evaluation.py / eval_live.py / rebuild_calibrated.py vs the
    local copies we read (inputs/official_eval_local_sha.json): a difference means the cluster code was patched
  - the dep040 / ta060 launcher(s), the adapter folder and its SCALED_FROM.json, the model folder's config.json
    lm_gen_config, and the "lm_gen_config=" line run_eval printed when it loaded the model in the shard logs
    (the definitive record of the sampling settings used)
  - start/end times of earlier official runs (eval_x*.log, eval_live_x*.log) -> measured duration
Never reads secret files or process environments.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import time
from pathlib import Path

from .common import ROOT, write_json

HOME = Path.home()
USER = os.environ.get("USER", "")
SSD = Path(f"/mnt/localssd/{USER}")
LF = Path(os.environ.get("OFFICIAL_EVAL_ROOT", HOME / "sarvam_v1/lora_finetuning"))
TAG_RE = re.compile(r"dep0?40.*ta0?60|ta0?60.*dep0?40", re.I)
FILES = {"run_eval.py": "evaluation/run_eval.py", "evaluation.py": "src/sarvam_lora_sft/evaluation.py",
         "eval_live.py": "cluster/eval_live.py", "rebuild_calibrated.py": "cluster/rebuild_calibrated.py",
         "eval_scaled_run.sh": "cluster/eval_scaled_run.sh", "eval_shards_only.sh": "cluster/eval_shards_only.sh",
         "config.py": "src/sarvam_lora_sft/config.py"}
CRLF, LF_BYTES = bytes([13, 10]), bytes([10])   # hash with LF endings (local copies are CRLF)
TS = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]")


def sha(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes().replace(CRLF, LF_BYTES)).hexdigest()
    except OSError:
        return None


def _span(log: Path) -> dict:
    """First/last [HH:MM:SS] stamps of a log + file mtimes -> rough duration (handles one midnight wrap)."""
    try:
        lines = log.read_text(errors="replace").splitlines()
    except OSError:
        return {}
    stamps = [TS.match(l) for l in lines]
    stamps = [int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) for m in stamps if m]
    if not stamps:
        return {"lines": len(lines)}
    total, prev = 0, stamps[0]
    for s in stamps[1:]:
        d = s - prev
        total += d if d >= 0 else d + 86400
        prev = s
    marks = [l for l in lines if re.search(r"DONE|FAILED|all \d+ shards|rebuilt|final pass|scored", l)][-6:]
    return {"first": lines[0][:120], "duration_h": round(total / 3600, 2), "mtime": time.ctime(log.stat().st_mtime),
            "milestones": [m[:160] for m in marks]}


def _grep(paths, pat, limit=20):
    out = []
    for p in paths:
        try:
            for i, l in enumerate(Path(p).read_text(errors="replace").splitlines()):
                if pat.search(l):
                    out.append(f"{p}:{i + 1}: {re.sub(r'hf_[A-Za-z0-9]+', 'hf_***', l.strip())[:200]}")
                    if len(out) >= limit:
                        return out
        except OSError:
            pass
    return out


def discover() -> dict:
    d: dict = {"pipeline_root": str(LF), "exists": LF.is_dir()}
    local_sha = {}
    f = ROOT / "inputs/official_eval_local_sha.json"
    if f.is_file():
        local_sha = json.loads(f.read_text())
    d["files"] = {}
    for name, rel in FILES.items():
        s = sha(LF / rel)
        d["files"][name] = {"path": str(LF / rel), "sha256": (s or "")[:12] or None,
                            "same_as_local_copy": (s == local_sha.get(name)) if s and name in local_sha else None}
    d["eval_venv"] = (LF / "evaluation/.venv/bin/python").is_file()
    d["eval_env_sh"] = (LF / "evaluation/env.sh").is_file()
    d["v9_eval_yaml"] = str(LF / "configs/variants/v2_eval.yaml") if (LF / "configs/variants/v2_eval.yaml").is_file() else None
    d["setup_sh"] = (LF / "setup.sh").is_file()
    d["uv"] = any(Path(p, "uv").is_file() for p in [HOME / ".local/bin", *os.environ.get("PATH", "").split(":")])

    test = HOME / "sarvam_v1_data/splits/test.jsonl"
    d["test_ids"] = {"path": str(test), "exists": test.is_file()}
    if test.is_file() and (LF / "evaluation/test_ids.py").is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("s2st_test_ids", LF / "evaluation/test_ids.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        ids = m.load_ids(test)
        d["test_ids"].update(count=len(ids), sha256=m.ids_sha256(ids)[:12])
        d["test_ids"]["ok"] = d["test_ids"]["sha256"][:8] == "2910825e" and len(ids) == 1998

    # launchers / code that mention the dep040+ta060 variant or set temperatures
    code = [p for p in glob.glob(str(LF / "cluster/*")) + glob.glob(str(LF / "*.sh")) + glob.glob(str(HOME / "*.sh"))
            if Path(p).is_file() and Path(p).suffix in (".py", ".sh")]
    d["launchers_dep040ta060"] = sorted({l.split(":")[0] for l in _grep(code, TAG_RE, 200)})
    d["temperature_lines"] = _grep(code + [str(LF / "evaluation/run_eval.py")],
                                   re.compile(r"temp_audio|temp_text|\btemp\s*=|lm_gen_config|AUDIO_TEMP|TEXT_TEMP|\bTEMP\b|_TEMP="), 30)

    # adapter + model folders of the variant
    ck = sorted(set(glob.glob(str(SSD / "lora_runs/**/checkpoints/*"), recursive=True)))
    d["variant_checkpoints"] = []
    for c in ck:
        if TAG_RE.search(Path(c).name) or re.search(r"dep0?40", Path(c).name):
            e = {"path": c}
            sf = Path(c) / "SCALED_FROM.json"
            if sf.is_file():
                e["SCALED_FROM"] = json.loads(sf.read_text())
            d["variant_checkpoints"].append(e)
    d["variant_model_folders"] = []
    for c in sorted(glob.glob(str(SSD / "lora_runs/**/eval_models/*"), recursive=True)) + \
            sorted(glob.glob(str(HOME / "**/eval_models/*"), recursive=False)):
        if re.search(r"dep0?40|x065", Path(c).name):
            e = {"path": c}
            cfg = Path(c) / "config.json"
            if cfg.is_file():
                e["lm_gen_config"] = json.loads(cfg.read_text()).get("lm_gen_config")
            ms = Path(c) / "MODEL_SOURCE.json"
            if ms.is_file():
                e["MODEL_SOURCE"] = json.loads(ms.read_text())
            d["variant_model_folders"].append(e)

    # what run_eval actually loaded: "loaded <folder> (...), lm_gen_config={...}" in the shard logs
    shard_logs = sorted(glob.glob(str(SSD / "eval_runs/logs/*dep040*"))) + sorted(glob.glob(str(SSD / "eval_runs/logs/*ta060*")))
    d["shard_logs"] = shard_logs[:12]
    d["loaded_lines"] = _grep(shard_logs, re.compile(r"^loaded .*lm_gen_config="), 6)
    d["eval_run_dirs"] = sorted({str(p) for p in glob.glob(str(SSD / "eval_runs/*dep040*"))} |
                                {str(p) for p in glob.glob(str(HOME / "eval_runs/*dep040*"))})

    # timings of earlier official runs
    d["timings"] = {}
    for log in sorted(glob.glob(str(SSD / "eval_x*.log")) + glob.glob(str(SSD / "eval_live_x*.log"))):
        d["timings"][Path(log).name] = _span(Path(log))
    out = ROOT / "configs/official_eval.json"
    write_json(out, d)
    return d


def main():
    import sys
    if sys.argv[1:] != ["discover"]:
        raise SystemExit("usage: python -m rl.official_eval discover")
    d = discover()
    print(f"pipeline {d['pipeline_root']} exists={d['exists']} eval_venv={d['eval_venv']} v2_eval.yaml={bool(d['v9_eval_yaml'])}")
    print(f"test ids: {d['test_ids']}")
    for k, v in d["files"].items():
        print(f"  {k}: sha {v['sha256']} same_as_local={v['same_as_local_copy']}")
    print(f"launchers mentioning dep040/ta060: {d['launchers_dep040ta060']}")
    for l in d["temperature_lines"][:12]:
        print(f"  temp: {l}")
    for e in d["variant_checkpoints"]:
        print(f"adapter: {e}")
    for e in d["variant_model_folders"]:
        print(f"model folder: {e}")
    for l in d["loaded_lines"]:
        print(f"loaded: {l}")
    print(f"run dirs: {d['eval_run_dirs']}")
    for k, v in d["timings"].items():
        print(f"timing {k}: {v.get('duration_h')} h, {v.get('milestones', [])[-2:]}")


if __name__ == "__main__":
    main()
