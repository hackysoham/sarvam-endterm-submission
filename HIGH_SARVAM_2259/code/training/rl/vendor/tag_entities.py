"""Item 13: entity word tags for the v8 text loss (CPU, evaluation venv's spaCy).

Same tagger and labels as the evaluation's E1/E2 entity metrics: spaCy en_core_web_lg,
labels PERSON NORP GPE LOC FAC ORG PRODUCT, on the REFERENCE English (part_b.en_text) of
train + val pairs. Entity character spans are mapped to the whitespace words of en_text,
which are the pair's target words (part_b.words, same order); pairs whose word count does
not match are skipped (counted). Leading "the" and honorific-only words are not tagged.

Output (SSD): {"pairs": {pair_id: [[word_index, normalised_word], ...]}, "meta": {...}}
  evaluation/.venv/bin/python cluster/tag_entities.py OUT.json
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import spacy

LABELS = {"PERSON", "NORP", "GPE", "LOC", "FAC", "ORG", "PRODUCT"}
SKIP_WORDS = {"the", "mr", "mrs", "ms", "dr", "shri", "smt", "ji", "sir", "madam", "of", "and"}
DATA = Path.home() / "sarvam_v7_data"
_PUNCT = re.compile(r"^[^\w']+|[^\w']+$")


def norm(w):
    return _PUNCT.sub("", w.strip().lower().replace("’", "'"))


def main(out):
    nlp = spacy.load("en_core_web_lg", disable=["lemmatizer"])
    rows = []
    for name in ("train_pairs.staged.jsonl", "val_pairs.staged.jsonl"):
        for line in open(DATA / name, encoding="utf-8"):
            r = json.loads(line)
            rows.append((r["id"], r["part_b"]["en_text"], len(r["part_b"].get("words") or [])))
    pairs, labels, skipped, tagged_words = {}, Counter(), 0, 0
    for (pid, text, n_words), doc in zip(rows, nlp.pipe((t for _, t, _ in rows), batch_size=256, n_process=8)):
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        if len(spans) != n_words:
            skipped += 1
            continue
        hits = {}
        for e in doc.ents:
            if e.label_ not in LABELS:
                continue
            labels[e.label_] += 1
            for i, (a, b) in enumerate(spans):
                w = norm(text[a:b])
                if a < e.end_char and b > e.start_char and w and w not in SKIP_WORDS and not w.isdigit():
                    hits[i] = w
        if hits:
            pairs[pid] = sorted(hits.items())
            tagged_words += len(hits)
    meta = dict(tagger="spacy en_core_web_lg " + spacy.__version__, labels=sorted(LABELS), n_pairs=len(rows),
                pairs_with_entities=len(pairs), entity_words=tagged_words, skipped_word_count_mismatch=skipped,
                entity_label_counts=dict(labels))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"pairs": pairs, "meta": meta}, ensure_ascii=False))
    meta["sha256"] = hashlib.sha256(Path(out).read_bytes()).hexdigest()
    print(json.dumps(meta, indent=2))
    for pid in list(pairs)[:3]:
        print(pid, pairs[pid][:6])


if __name__ == "__main__":
    main(sys.argv[1])
