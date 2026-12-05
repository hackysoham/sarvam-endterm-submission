"""LoRA scaling: a copy of a checkpoint's adapter with every lora_B multiplied by SCALE, so the merged
weights are W + SCALE * (scaling * B @ A): 0 = base, 1 = the trained adapter. A deterministic post-processing
of our trained adapter (declared in TRAINING.md / model_card.md). The source checkpoint is not modified.
Optional per-part overrides (each module gets the scale of the first part that matches it, else SCALE):
  text_head     = text_linear (temporal transformer's text-token head: word vs PAD, i.e. timing)
  depformer     = depformer.layers.*, depformer_in.*, linears.* (audio-code generation)
  temporal_top  = transformer.layers.19-26.*
  python cluster/make_scaled_adapter.py SRC_CKPT_DIR SCALE OUT_CKPT_DIR [part=scale ...]"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from safetensors.torch import load_file, save_file

PARTS = {
    "text_head": r"^text_linear\.",
    "depformer": r"^(depformer\.layers\.|depformer_in\.|linears\.)",
    "temporal_top": r"^transformer\.layers\.(19|2[0-6])\.",
}
src, scale, out = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
over = {}
for a in sys.argv[4:]:
    part, v = a.split("=")
    assert part in PARTS, f"unknown part {part}; known: {list(PARTS)}"
    over[part] = float(v)
for v in [scale, *over.values()]:
    assert 0.0 <= v <= 1.5, v
state = load_file(str(src / "adapter.safetensors"))
n_b, used = 0, Counter()
for k in state:
    if k.endswith(".lora_B.weight"):
        s, who = scale, "rest"
        for part, v in over.items():
            if re.search(PARTS[part], k):
                s, who = v, part
                break
        state[k] = (state[k].float() * s).to(state[k].dtype)
        n_b += 1
        used[who] += 1
assert n_b, "no lora_B tensors found"
for part in over:
    assert used[part] > 0, f"part {part} matched no lora_B tensor"
out.mkdir(parents=True, exist_ok=True)
save_file(state, str(out / "adapter.safetensors"))
src_sha = hashlib.sha256((src / "adapter.safetensors").read_bytes()).hexdigest()
(out / "SCALED_FROM.json").write_text(json.dumps({"source": str(src), "source_sha256": src_sha, "scale": scale,
                                                  "part_scales": over, "lora_B_tensors_by_part": dict(used),
                                                  "lora_B_tensors_scaled": n_b}, indent=2))
print(f"{out}: scale {scale}, overrides {over}, lora_B per part {dict(used)}, source sha {src_sha[:12]}")
