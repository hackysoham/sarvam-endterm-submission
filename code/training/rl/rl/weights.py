"""Locate (or merge) the v9_best start weights and build a model folder fast_suite can load.

v9_best = 65_dep40: base + 0.65 * delta_v9 (temporal), depth-transformer delta x 0.4, already baked
into a scaled adapter ("dep040") by the team. Merging = W + scaling * B @ A for every adapted Linear
(the v9 recipe in sarvam_lora_sft/export.py), saved in BF16, reloaded and checked on random tokens.

  python -m rl.weights discover            # writes configs/discovered.json, prints candidates
  python -m rl.weights build OUT_DIR       # model folder (merge if needed) + start_weights.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from .common import ROOT, log, sha256_file, write_json

HOME = Path.home()
USER = os.environ.get("USER", "user")
SSD = Path(f"/mnt/localssd/{USER}")
SKIP_DIRS = {"hf", "eval_cache", ".cache", "datasets", "wandb", "uv", "pycache", "triton", "inductor", "torch",
             "tmp", "xdg", "cuda", "numba", "mpl", "node_modules", ".git", "site-packages", "part_a", "rollouts"}
DEP_RE = re.compile(r"dep0?40|65_dep40|x065_dep", re.I)


def _own_dirs() -> set:
    """Our own job folder and scratch: never searched (they hold copies of v9_best made by this code)."""
    return {str(Path(os.environ[v]).expanduser().absolute()) for v in ("RL_ROOT", "RL_SCRATCH") if os.environ.get(v)}


def _walk(roots, max_depth=7):
    own = _own_dirs()
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            depth = len(Path(dirpath).parts) - base
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".venv") and depth < max_depth
                           and str(Path(dirpath) / d) not in own]
            yield Path(dirpath), filenames


def read_env_run() -> dict:
    p = HOME / "sarvam_v7/lora_finetuning/.env.run"
    env = {}
    if p.is_file():
        for line in p.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = os.path.expandvars(v)
    return env


def discover() -> dict:
    env = read_env_run()
    found = dict(env_run={k: env.get(k) for k in ("SARVAM_CHECKPOINT", "SARVAM_CONFIG", "MIMI_CHECKPOINT",
                                                    "SARVAM_TOKENIZER", "PART_A_AUDIO_ROOT", "RUN_OUTPUT_DIR")},
                 merged_v9best=[], dep040_adapters=[], fast_suite_files=[], count_negations=[],
                 base_checkpoints=[], venvs=[])
    for d, files in _walk([SSD, HOME]):
        sd = str(d)
        if DEP_RE.search(sd):
            if "model.safetensors" in files:
                found["merged_v9best"].append(str(d / "model.safetensors"))
            for f in files:
                if f.endswith(".safetensors") and ("adapter" in f or "lora" in f):
                    found["dep040_adapters"].append(str(d / f))
        for f in files:
            if f.endswith(".safetensors") and DEP_RE.search(f) and "adapter" not in f:
                (found["merged_v9best"] if "lora" not in f else found["dep040_adapters"]).append(str(d / f))
            if f == "count_negations.py":
                found["count_negations"].append(str(d / f))
            if f in ("suite_v1.jsonl",) or (f.endswith(".jsonl") and "dep040" in f and "fast_suite" in sd):
                found["fast_suite_files"].append(str(d / f))
        if d.name == "fast_suite":
            found["fast_suite_files"] += [str(d / f) for f in files if f.endswith((".jsonl", ".meta.json"))
                                          and ("dep04" in f or "suite_v1" in f or "v9x" in f)]
    for k in ("merged_v9best", "dep040_adapters", "fast_suite_files", "count_negations"):
        found[k] = sorted(set(found[k]))
    ck = env.get("SARVAM_CHECKPOINT")
    if ck and Path(ck).is_file():
        found["base_checkpoints"].append(ck)
    for v in (HOME / "sarvam_v7/lora_finetuning/evaluation/.venv", HOME / "venvs/sarvam-lora",
              HOME / "sarvam_v7/lora_finetuning/.venv"):
        if (v / "bin/python").exists():
            found["venvs"].append(str(v))
    return found


# ----------------------------------------------------------------------------- merge
def _yaml_lora_scaling(path: Path):
    """lora.scaling from a team yaml (v9_eval.yaml is what the official export used for the dep040 adapter)."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml
        cfg = yaml.safe_load(text) or {}
        v = (cfg.get("lora") or {}).get("scaling")
        return float(v) if isinstance(v, (int, float)) else None
    except Exception:  # noqa: BLE001 - no PyYAML: indentation-aware scan of the lora: block
        block = False
        for line in text.splitlines():
            if re.match(r"^lora:\s*$", line):
                block = True
            elif block and re.match(r"^\S", line):
                block = False
            elif block:
                m = re.match(r"^\s+scaling:\s*([0-9.eE+-]+)\s*(#.*)?$", line)
                if m:
                    return float(m.group(1))
    return None


def _scaling_for(adapter: Path, extra_dirs=()) -> tuple[float, str]:
    """LoRA scaling for merging the v9_best adapter. Sources: metadata next to the adapter (or in the v9 repo's
    files), then the official pipeline's v9_eval.yaml / v9_full.yaml. No default: if none is found, or two sources
    disagree, stop and ask the user."""
    found = []
    for d in (adapter.parent, *map(Path, extra_dirs)):
        for name in ("SCALED_FROM.json", "adapter_config.json", "metadata.json", "lora_config.json"):
            p = d / name
            if not p.is_file():
                continue
            try:
                meta = json.loads(p.read_text())
            except json.JSONDecodeError:
                continue
            for key in ("lora_scaling", "scaling"):
                if isinstance(meta.get(key), (int, float)):
                    found.append((float(meta[key]), f"{p}:{key}"))
            lora = meta.get("lora") or (meta.get("resolved_config") or {}).get("lora") or {}
            if isinstance(lora, dict) and isinstance(lora.get("scaling"), (int, float)):
                found.append((float(lora["scaling"]), f"{p}:lora.scaling"))
    lf = Path(os.environ.get("OFFICIAL_EVAL_ROOT", HOME / "sarvam_v7/lora_finetuning"))
    for y in (lf / "configs/variants/v9_eval.yaml", lf / "configs/variants/v9_full.yaml", lf / "configs/v9_full.yaml"):
        v = _yaml_lora_scaling(y)
        if v is not None:
            found.append((v, f"{y}:lora.scaling"))
    if not found:
        raise SystemExit(f"LoRA scaling for {adapter} not found (no SCALED_FROM/adapter_config/metadata json, no "
                         "v9_eval.yaml lora.scaling). Not guessing: ask the user for the scaling.")
    values = {round(v, 6) for v, _ in found}
    if len(values) > 1:
        raise SystemExit(f"LoRA scaling sources disagree for {adapter}: {found}. Not choosing: ask the user.")
    return found[0][0], "; ".join(s for _, s in found)


def _is_moshi_config(p: Path) -> bool:
    """A moshi LM config (usable as the model folder's config.json), not a training / adapter config."""
    try:
        cfg = json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and {"card", "n_q", "delays"} <= set(cfg)


def checkpoint_info(weights, config_path, mimi, tokenizer):
    from moshi.models import loaders
    return loaders.CheckpointInfo.from_hf_repo("kyutai/hibiki-zero-3b-pytorch-bf16", Path(weights), Path(mimi),
                                               Path(tokenizer), config_path=Path(config_path))


def merge_adapter(base_weights, adapter, config_path, mimi, tokenizer, out_file: Path, scaling=None) -> dict:
    """base + scaling * B @ A over every adapted Linear -> BF16 safetensors (verified by reload)."""
    import torch
    from moshi.modules.lora import LoRALinear, replace_all_linear_with_lora
    from safetensors.torch import load_file, save_file
    adapter = Path(adapter)
    state = load_file(str(adapter), device="cuda")
    a_keys = [k for k in state if k.endswith(".lora_A.weight")]
    if not a_keys:
        raise SystemExit(f"{adapter}: no .lora_A.weight keys (not a moshi LoRA adapter)")
    ranks = sorted({int(state[k].shape[0]) for k in a_keys})
    if len(ranks) != 1:
        raise SystemExit(f"{adapter}: mixed LoRA ranks {ranks}")
    scaling, scaling_src = scaling if scaling is not None else _scaling_for(adapter)
    info = checkpoint_info(base_weights, config_path, mimi, tokenizer)
    lm = info.get_moshi(device="cuda", dtype=torch.bfloat16)
    replace_all_linear_with_lora(lm, ranks[0], scaling, device="cuda")
    res = lm.load_state_dict({k: v.to(torch.float32) for k, v in state.items()}, strict=False, assign=True)
    if res.unexpected_keys:
        raise SystemExit(f"adapter keys not in the model: {res.unexpected_keys[:5]}")
    lora_missing = [k for k in res.missing_keys if ".lora_" in k]
    adapted = {k.rsplit(".lora_A.weight", 1)[0] for k in a_keys}
    by_part = {"temporal": 0, "depth": 0, "other": 0}
    norms = {"temporal": 0.0, "depth": 0.0, "other": 0.0}

    def merge(module, prefix=""):
        for name, child in module.named_children():
            full = f"{prefix}{name}"
            if isinstance(child, LoRALinear):
                base = child.frozen_W
                if full in adapted:
                    delta = child.scaling * (child.lora_B.weight.float() @ child.lora_A.weight.float())
                    part = "temporal" if full.startswith("transformer.") else ("depth" if full.startswith("depformer.") else "other")
                    by_part[part] += 1
                    norms[part] += float(delta.norm()) ** 2
                    w = base.weight.float() + delta.to(base.weight.device)
                else:
                    w = base.weight.float()
                lin = torch.nn.Linear(base.in_features, base.out_features, bias=False, device=base.weight.device,
                                      dtype=torch.bfloat16)
                with torch.no_grad():
                    lin.weight.copy_(w.to(torch.bfloat16))
                setattr(module, name, lin)
            else:
                merge(child, full + ".")

    merge(lm)
    lm.to(dtype=torch.bfloat16).eval()
    sd = {k: v.detach().cpu().contiguous() for k, v in lm.state_dict().items()}
    from .safety import disk_guard, prepare_write
    out_file = prepare_write(out_file)
    disk_guard(out_file.parent, int(Path(base_weights).stat().st_size * 1.05), label="merged v9_best weights")
    partial = prepare_write(out_file.with_name(".partial." + out_file.name))
    save_file(sd, str(partial), metadata={"format": "hibiki_zero_lm_merged", "source": "rl v9_best merge"})
    # verify: reload through moshi's loader, compare logits on random tokens
    fresh = checkpoint_info(partial, config_path, mimi, tokenizer).get_moshi(device="cuda", dtype=torch.bfloat16).eval()
    g = torch.Generator().manual_seed(0)
    toks = torch.randint(0, 2048, (1, 33, 24), generator=g)
    toks[:, 0] = torch.randint(4, 1000, (1, 24), generator=g)
    toks = toks.cuda()
    with torch.no_grad():
        a, b = lm(toks), fresh(toks)
    td = (a.text_logits.float() - b.text_logits.float()).nan_to_num().abs().max().item()
    ad = (a.logits.float() - b.logits.float()).nan_to_num().abs().max().item()
    del fresh, lm
    torch.cuda.empty_cache()
    if td > 1e-2 or ad > 1e-2:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"merged weights do not reload identically (text {td}, audio {ad})")
    os.replace(partial, out_file)
    return dict(adapter=str(adapter), adapter_sha256=sha256_file(adapter), rank=ranks[0], scaling=scaling,
                scaling_source=scaling_src, adapted_linears=by_part, delta_fro_norm={k: v ** 0.5 for k, v in norms.items()},
                lora_keys_missing_in_adapter=len(lora_missing), reload_max_abs_logit_diff=dict(text=td, audio=ad))


def _place(src: Path, dst: Path) -> None:
    """Link a READ-ONLY input into our folder (never writes to src)."""
    from .safety import prepare_write
    dst = prepare_write(dst)
    try:
        os.link(src, dst)
    except OSError:
        try:
            dst.symlink_to(Path(src).resolve())
        except OSError:
            shutil.copy2(src, dst)


def build_folder(out_dir: Path, weights: Path, config_path: Path, mimi: Path, tokenizer: Path, source: dict) -> Path:
    from .safety import check_write
    out_dir = check_write(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if Path(weights).resolve() != (out_dir / "model.safetensors").resolve():
        _place(Path(weights), out_dir / "model.safetensors")
    _place(Path(mimi), out_dir / Path(mimi).name)
    _place(Path(tokenizer), out_dir / Path(tokenizer).name)
    cfg = json.loads(Path(config_path).read_text())
    cfg["moshi_name"], cfg["mimi_name"], cfg["tokenizer_name"] = "model.safetensors", Path(mimi).name, Path(tokenizer).name
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    write_json(out_dir / "MODEL_SOURCE.json", source)
    return out_dir


def resolve_inputs(disc: dict) -> dict:
    """Pick the v9_best source: env overrides (configs/rl.env) win, else a unique discovered candidate."""
    env = disc.get("env_run", {})
    pick = dict(
        merged=os.environ.get("V9_BEST_WEIGHTS") or None,
        adapter=os.environ.get("V9_BEST_ADAPTER") or None,
        base=os.environ.get("BASE_CHECKPOINT") or env.get("SARVAM_CHECKPOINT"),
        config=os.environ.get("BASE_CONFIG") or env.get("SARVAM_CONFIG"),
        mimi=os.environ.get("MIMI_CHECKPOINT") or env.get("MIMI_CHECKPOINT"),
        tokenizer=os.environ.get("TEXT_TOKENIZER") or env.get("SARVAM_TOKENIZER"),
    )
    if not pick["merged"] and not pick["adapter"]:
        # the user named the v9_best repo (namang34/sarvam-hibiki-v9-lora-dep040-ta060) as the source of truth
        from .v9hub import resolve
        plan = resolve(disc)
        pick["hub_plan"] = plan
        pick[plan["kind"]] = plan["path"] or "HUB"
    elif os.environ.get("V9_SOURCE", "").strip().lower() == "hub":
        raise SystemExit("V9_SOURCE=hub but V9_BEST_WEIGHTS / V9_BEST_ADAPTER are also set: clear one of them")
    for k in ("config", "mimi", "tokenizer") + (("base",) if pick["adapter"] and not pick["merged"] else ()):
        if not pick[k] or not Path(pick[k]).is_file():
            raise SystemExit(f"{k} file not found ({pick[k]!r}); set it in configs/rl.env")
    return pick


def build(out_dir: Path) -> dict:
    disc_path = ROOT / "configs/discovered.json"
    disc = json.loads(disc_path.read_text()) if disc_path.exists() else discover()
    pick = resolve_inputs(disc)
    out_dir = Path(out_dir)
    rec_path = out_dir / "start_weights.json"
    if rec_path.exists() and (out_dir / "model.safetensors").exists():
        log(f"v9_best folder already built: {out_dir}")
        return json.loads(rec_path.read_text())
    plan = pick.get("hub_plan")
    source = {}
    if plan:
        w = plan["hub"]["weights"]
        source = dict(repo=plan["hub"]["repo"], revision=plan["hub"]["revision"], file=w["path"],
                      lfs_sha256=w["lfs_sha256"], note=plan["note"])
        if plan["path"] is None:
            from .v9hub import fetch
            pick[plan["kind"]] = str(fetch(plan))
            source["note"] = f"downloaded to {pick[plan['kind']]} (sha256 verified)"
        log(f"v9_best source: {source}")
    meta_dirs = [plan["hub"]["meta_dir"]] if plan else []
    if pick["merged"]:
        weights = Path(pick["merged"])
        recipe = dict(kind="existing merged v9_best", path=str(weights), source=source)
        hub_cfg = (plan or {}).get("hub", {}).get("merged_config")
        src_cfg = Path(hub_cfg) if hub_cfg else weights.parent / "config.json"
        config_path = src_cfg if _is_moshi_config(src_cfg) else Path(pick["config"])
        if plan and hub_cfg and config_path != src_cfg:
            raise SystemExit(f"{hub_cfg} from the v9_best repo is not a moshi LM config: ask the user")
        if plan:   # the repo ships the mimi + tokenizer for these weights: ours must be the same files
            comp = plan["hub"].get("companions") or {}
            for key in ("mimi", "tokenizer"):
                mine = Path(pick[key])
                match = [f for p, f in comp.items() if Path(p).name == mine.name]
                if comp and not match:
                    raise SystemExit(f"{key} {mine.name} is not among the repo's files {list(comp)}: ask the user")
                if match and match[0].get("lfs_sha256") and sha256_file(mine) != match[0]["lfs_sha256"]:
                    raise SystemExit(f"local {key} {mine} differs from the repo's {match[0]['path']} (sha256): ask the user")
            recipe["companions_verified"] = sorted(comp)
    else:
        log(f"merging base {pick['base']} + adapter {pick['adapter']}")
        weights = out_dir / "model.safetensors"
        scaling = _scaling_for(Path(pick["adapter"]), meta_dirs)
        recipe = dict(kind="merged here: base + scaling * B @ A (adapter already carries 0.65 temporal / dep x0.4)",
                      base=pick["base"], base_sha256=sha256_file(pick["base"]), source=source,
                      **merge_adapter(pick["base"], pick["adapter"], pick["config"], pick["mimi"], pick["tokenizer"],
                                      weights, scaling=scaling))
        config_path = Path(pick["config"])
    build_folder(out_dir, weights, config_path, Path(pick["mimi"]), Path(pick["tokenizer"]), recipe)
    rec = dict(recipe=recipe, model_dir=str(out_dir), sha256=sha256_file(out_dir / "model.safetensors"),
               config=str(config_path), mimi=pick["mimi"], tokenizer=pick["tokenizer"],
               lm_gen_config=json.loads((out_dir / "config.json").read_text()).get("lm_gen_config"))
    write_json(rec_path, rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    b = sub.add_parser("build")
    b.add_argument("out_dir")
    a = ap.parse_args()
    if a.cmd == "discover":
        d = discover()
        write_json(ROOT / "configs/discovered.json", d)
        print(json.dumps(d, indent=2))
    else:
        print(json.dumps(build(Path(a.out_dir)), indent=2))


if __name__ == "__main__":
    main()
