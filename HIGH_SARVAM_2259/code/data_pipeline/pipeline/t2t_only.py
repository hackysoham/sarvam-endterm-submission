"""Run only Phase 3 (IndicTrans2 translation) over existing outputs/*.json.

Stages 1-2 are already done. This imports nothing from src.asr, so it can run on the
transformers 4.x that IndicTrans2 requires, while the main pipeline stays on 5.x.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/Bill-Cipher")

import torch
import yaml

from src.pipeline import PHASE3_CHUNK_CLIPS, atomic_write_json, combined_method, needs_translation
from src.registry import get_t2t
from src.schema import ClipResult
from src.t2t.base import T2TModel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--limit", type=int, default=0, help="stop after N clips (0 = all)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    t2t_name = cfg["t2t"]["name"]
    t2t_params = cfg["t2t"].get("params") or {}

    files = sorted(Path(args.outputs).glob("*.json"))
    mine = [f for i, f in enumerate(files) if i % args.shards == args.shard]

    queue: list[tuple[Path, ClipResult]] = []
    for f in mine:
        try:
            res = ClipResult.model_validate_json(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if needs_translation(res):
            queue.append((f, res))
    if args.limit:
        queue = queue[: args.limit]

    print(f"[shard {args.shard}/{args.shards}] files={len(mine)} to_translate={len(queue)}", flush=True)
    if not queue:
        return 0

    model = get_t2t(t2t_name, **t2t_params)
    model.load("cuda")
    print(f"[shard {args.shard}] model loaded", flush=True)

    done = 0
    t0 = time.time()
    for c0 in range(0, len(queue), PHASE3_CHUNK_CLIPS):
        chunk = queue[c0 : c0 + PHASE3_CHUNK_CLIPS]
        src_texts = [s.hi_text for _, r in chunk for s in r.sentences]
        try:
            if isinstance(model, T2TModel):
                flat = model.translate_many(src_texts)
            else:
                flat = [model.translate(t) for t in src_texts]
        except Exception as e:  # fall back to one clip at a time
            print(f"[shard {args.shard}] batch failed ({type(e).__name__}: {e})", flush=True)
            flat = None

        pos = 0
        for f, res in chunk:
            n = len(res.sentences)
            try:
                clip_results = flat[pos : pos + n] if flat is not None else [
                    model.translate(s.hi_text) for s in res.sentences
                ]
                for s, t in zip(res.sentences, clip_results):
                    s.en_text = t.en_text
                    s.en_alt = t.en_alt
                res.translation_method = combined_method([t.translation_method for t in clip_results])
                atomic_write_json(f, res)
            except Exception as e:
                print(f"[shard {args.shard}] clip failed {f.name}: {type(e).__name__}: {e}", flush=True)
            pos += n

        done += len(chunk)
        if done % 512 == 0 or done == len(queue):
            el = max(time.time() - t0, 1e-6)
            print(f"[shard {args.shard}] {done}/{len(queue)} ({100*done/len(queue):.1f}%) {done/el:.1f} clips/s", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[shard {args.shard}] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
