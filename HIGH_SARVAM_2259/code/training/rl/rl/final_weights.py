"""Export the RL pick for the official pipeline (RL_FINAL_EVAL: 04_final_weights.sh).

    python -m rl.final_weights --adapter RUN/ckpt_N/adapter.safetensors --scale S --temp-text T --name NAME

W = W_v9best + S * (alpha/rank) * B @ A for every RL LoRA module (fp32 math, saved bf16), written to
$RL_SCRATCH/final/eval_models/NAME/model.safetensors (prepare_model_folder skips its own merge when this file
exists) + $RL_SCRATCH/final/ckpts/NAME/{LM_GEN_OVERRIDE.json, RL_FROM.json} (the "checkpoint" handed to
prepare_model_folder; LM_GEN_OVERRIDE carries the sampling settings). Verified: logits of the exported weights vs
v9_best + adapter on a random input. Writes configs/final_weights.json (sha256 + exact settings for 05).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import ROOT, log, scratch, sha256_file, write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--temp-text", type=float, required=True)
    ap.add_argument("--name", default="rl_pick")
    ap.add_argument("--model-dir", default=str(scratch() / "models" / "v9_best"))
    a = ap.parse_args(argv)
    import torch
    from safetensors.torch import load_file, save_file
    from . import policy
    from .gen import load_model_folder
    from .logprob import build_delayed_inputs, teacher_forced_logits
    from .safety import disk_guard, prepare_write
    src = Path(a.model_dir) / "model.safetensors"
    dest = scratch() / "final" / "eval_models" / a.name / "model.safetensors"
    disk_guard(dest.parent, src.stat().st_size, label="RL merged weights")
    info, lm, mimi, tok = load_model_folder(a.model_dir)
    lm.eval()
    policy.attach(lm)
    policy.load(lm, a.adapter)
    policy.set_scale(lm, a.scale)
    sd = load_file(str(src))
    n = 0
    with torch.no_grad():
        for name, m in policy.lora_modules(lm):
            key = name + ".weight"
            if key not in sd:
                raise SystemExit(f"{key} not in v9_best weights: cannot merge")
            delta = (m.rl_lora_B.float() @ m.rl_lora_A.float()) * m.rl_scale
            sd[key] = (sd[key].float() + delta.cpu()).to(sd[key].dtype)
            n += 1
    out = prepare_write(dest)
    save_file(sd, str(out), metadata={"format": "pt"})
    sha = sha256_file(out)
    # verify: exported weights (fresh load) vs v9_best + adapter, same input
    g = torch.Generator().manual_seed(0)
    S = 40
    text = torch.randint(4, 1000, (1, S), generator=g).cuda()
    audio = torch.randint(0, 2000, (1, 16, S), generator=g).cuda()
    inc = torch.randint(0, 2000, (1, 16, S), generator=g).cuda()
    X, Y = build_delayed_inputs(text, audio, inc, lm.delays, lm.text_initial_token_id, lm.initial_token_id)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t1, _ = teacher_forced_logits(lm, X, Y)
    del lm
    torch.cuda.empty_cache()
    import shutil
    vdir = scratch() / "final" / "verify_folder"
    prepare_write(vdir / "x").parent.mkdir(parents=True, exist_ok=True)
    for f in Path(a.model_dir).iterdir():
        if f.name != "model.safetensors" and f.is_file():
            shutil.copy2(f, prepare_write(vdir / f.name))
    tgt = vdir / "model.safetensors"
    if tgt.exists() or tgt.is_symlink():
        tgt.unlink()
    tgt.symlink_to(out)
    _, lm2, _, _ = load_model_folder(vdir)
    lm2.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t2, _ = teacher_forced_logits(lm2, X, Y)
    diff = float((t1.float() - t2.float()).abs().max())
    ok = diff < 0.5
    ck = scratch() / "final" / "ckpts" / a.name
    cfg = json.loads((Path(a.model_dir) / "config.json").read_text())
    override = dict(cfg.get("lm_gen_config", {}), temp_text=a.temp_text)
    write_json(ck / "LM_GEN_OVERRIDE.json", override)
    write_json(ck / "RL_FROM.json", dict(adapter=a.adapter, adapter_sha256=sha256_file(a.adapter), scale=a.scale,
                                         base="v9_best", base_sha256=sha256_file(src), modules=n))
    res = dict(name=a.name, weights=str(out), sha256=sha, ckpt_dir=str(ck), models_dir=str(out.parent.parent),
               lm_gen_config=override, adapter=a.adapter, scale=a.scale, merged_modules=n,
               verify_max_abs_text_logit_diff=diff, verified=ok)
    write_json(ROOT / "configs" / "final_weights.json", res)
    (ROOT / "configs" / "final_weights.sha256").write_text(f"{sha}  model.safetensors\n")
    log("FINAL WEIGHTS " + json.dumps(res))
    print(f"{'PASS' if ok else 'FAIL'}: final_weights | {n} modules merged, sha256 {sha[:16]}, max text-logit diff "
          f"{diff:.3g} (bf16 rounding), gen {override}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
