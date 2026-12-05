"""Step 1 (v2 silence plan): Hindi<->English word links for every train/val pair.

SimAlign-style (Jalili Sabet et al., 2020): contextual embeddings from multilingual BERT
(bert-base-multilingual-cased, layer 8), subword vectors averaged per word, cosine similarity,
links = MUTUAL ARGMAX ("ArgMax" method, the high-precision variant) plus ITERMAX's second pass
for words left unlinked (only accepted if it is the row/column best among remaining words).

Hindi words = the realigned manifest's hi_words (same order as the timings we use).
English words = whitespace tokens of the pair's en_text (same tokens as part_b.words).
Output (one row per pair): id, n_hi, n_en, links = per English token the list of linked Hindi
word indices (0-based, may be empty), plus coverage diagnostics.
  python cluster/build_align_map.py OUT.jsonl [--limit N]"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

H = Path.home()
MODEL = "bert-base-multilingual-cased"
LAYER = 8


def load_pairs(limit, input_path=None):
    if input_path:   # generic input: rows with id, hi_words (list of str), tokens (list of str)
        rows = [json.loads(l) for l in open(input_path, encoding="utf-8")]
        pairs = [(r["id"], r["hi_words"], r["tokens"]) for r in rows]
        return pairs[:limit] if limit else pairs
    hi = {}
    for line in open(H / "aligners_task/full_out/manifest_realigned.jsonl", encoding="utf-8"):
        r = json.loads(line)
        hi[r["id"]] = [w["w"] for w in r["hi_words"]]
    pairs = []
    for name in ("train_pairs.staged.jsonl", "val_pairs.staged.jsonl"):
        for line in open(H / "sarvam_v1_data" / name, encoding="utf-8"):
            p = json.loads(line)
            if p["id"] in hi:
                pairs.append((p["id"], hi[p["id"]], p["part_b"]["en_text"].split()))
    return pairs[:limit] if limit else pairs


def embed(tok, model, words_batch, device):
    enc = tok(words_batch, is_split_into_words=True, return_tensors="pt", padding=True,
              truncation=True, max_length=512)
    with torch.inference_mode():
        out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    hs = out.hidden_states[LAYER].float()
    vecs = []
    for b in range(len(words_batch)):
        ids = enc.word_ids(b)
        n = len(words_batch[b])
        acc = torch.zeros(n, hs.shape[-1], device=device)
        cnt = torch.zeros(n, device=device)
        for t, w in enumerate(ids):
            if w is not None:
                acc[w] += hs[b, t]
                cnt[w] += 1
        ok = cnt > 0
        acc[ok] /= cnt[ok, None]
        vecs.append((acc, ok))
    return vecs


def align(sim):
    """Mutual argmax, then one itermax round over still-unlinked rows/cols."""
    n_en, n_hi = sim.shape
    links = set()
    fwd = sim.argmax(1)
    bwd = sim.argmax(0)
    for i in range(n_en):
        if bwd[fwd[i]] == i:
            links.add((i, int(fwd[i])))
    used_en = {i for i, _ in links}
    used_hi = {j for _, j in links}
    free_en = [i for i in range(n_en) if i not in used_en]
    free_hi = [j for j in range(n_hi) if j not in used_hi]
    if free_en and free_hi:
        sub = sim[free_en][:, free_hi]
        f2, b2 = sub.argmax(1), sub.argmax(0)
        for a, i in enumerate(free_en):
            if b2[f2[a]] == a:
                links.add((i, free_hi[int(f2[a])]))
    return links


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--input", default=None, help="jsonl with id, hi_words, tokens (e.g. en_alt selection)")
    a = ap.parse_args()
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval().half()
    pairs = load_pairs(a.limit, a.input)
    print(f"{len(pairs)} pairs", flush=True)
    out = open(a.out, "w", encoding="utf-8")
    linked_en = total_en = trunc = 0
    for b in range(0, len(pairs), a.batch):
        chunk = pairs[b:b + a.batch]
        ev = embed(tok, model, [c[2] for c in chunk], device)
        hv = embed(tok, model, [c[1] for c in chunk], device)
        for (pid, hw, ew), (E, eok), (Hh, hok) in zip(chunk, ev, hv):
            En = torch.nn.functional.normalize(E, dim=-1)
            Hn = torch.nn.functional.normalize(Hh, dim=-1)
            sim = En @ Hn.T
            sim[~eok] = -1
            sim[:, ~hok] = -1
            links = align(sim.cpu())
            per = [[] for _ in ew]
            for i, j in sorted(links):
                per[i].append(j)
            trunc += int((~eok).any() or (~hok).any())
            linked_en += sum(1 for x in per if x)
            total_en += len(ew)
            out.write(json.dumps({"id": pid, "n_hi": len(hw), "n_en": len(ew), "links": per,
                                  "truncated": bool((~eok).any() or (~hok).any())}) + "\n")
        if (b // a.batch) % 100 == 0:
            print(f"{b + len(chunk)}/{len(pairs)} pairs; English tokens linked {linked_en / max(total_en,1):.1%}", flush=True)
    out.close()
    print(f"ALIGN MAP DONE: {len(pairs)} pairs, English tokens linked {linked_en/total_en:.1%}, "
          f"pairs truncated at 512 subwords {trunc}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
