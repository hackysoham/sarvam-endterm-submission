"""Where did v9's fine-tuning change the model? Per-module size of the LoRA update dW = scaling * B @ A,
absolute and relative to the base weight (||dW||_F / ||W||_F), grouped temporal transformer (by layer) vs depformer.
CPU only. Usage: python cluster/adapter_anatomy.py ADAPTER.safetensors BASE_DIR"""
import glob
import re
import sys
from collections import defaultdict

import torch
from safetensors import safe_open

ad_path, base_dir = sys.argv[1], sys.argv[2]
SCALING = 2.0
ad = {}
with safe_open(ad_path, "pt") as f:
    for k in f.keys():
        ad[k] = f.get_tensor(k)
pairs = sorted({k.rsplit(".lora_", 1)[0] for k in ad if ".lora_" in k})
print("adapter tensors:", len(ad), "| LoRA modules:", len(pairs), "| e.g.", pairs[:2], pairs[-2:])
base = {}
for p in glob.glob(f"{base_dir}/**/*.safetensors", recursive=True):
    with safe_open(p, "pt") as f:
        for k in f.keys():
            base[k] = (p, k)
print("base tensors:", len(base))


def base_w(mod):
    for cand in (mod + ".weight", mod.replace("base_model.model.", "") + ".weight"):
        if cand in base:
            p, k = base[cand]
            with safe_open(p, "pt") as f:
                return f.get_tensor(k).float()
    return None


groups = defaultdict(lambda: [0.0, 0.0, 0, 0])  # sum ||dW||^2, sum ||W||^2, n modules, n params
rows = []
missing = 0
for mod in pairs:
    A = ad[mod + ".lora_A.weight"].float(); B = ad[mod + ".lora_B.weight"].float()
    dW = SCALING * (B @ A)
    W = base_w(mod)
    dn = dW.norm().item()
    wn = W.norm().item() if W is not None and W.shape == dW.shape else float("nan")
    missing += W is None
    m = re.search(r"(depformer|transformer)\.layers\.(\d+)", mod)
    part = "depformer" if "depformer" in mod else ("temporal" if m else "other")
    layer = int(m.group(2)) if m else -1
    kind = mod.split(".")[-1] if "." in mod else mod
    rows.append((part, layer, mod, dn, wn))
    for g in (part, f"{part}.L{layer:02d}" if layer >= 0 else f"{part}.{kind}", f"{part}.{kind}"):
        s = groups[g]; s[0] += dn ** 2; s[1] += (wn ** 2 if wn == wn else 0); s[2] += 1; s[3] += A.numel() + B.numel()
print("base weights not found for", missing, "modules")
print(f"\n{'group':34s} {'modules':>7s} {'LoRA params':>12s} {'|dW|':>9s} {'|dW|/|W|':>9s}")
for g in sorted(groups, key=lambda g: (g.split('.')[0], g)):
    d2, w2, n, npar = groups[g]
    rel = (d2 ** 0.5) / (w2 ** 0.5) if w2 > 0 else float("nan")
    print(f"{g:34s} {n:7d} {npar:12,d} {d2 ** 0.5:9.3f} {rel:9.4f}")
