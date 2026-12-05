"""Compare two partial fast-suite generations on their common clips (batching sanity check)."""
import json
import sys

import sacrebleu

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fast_suite import build_suite, clip_metrics, norm  # noqa: E402

clips = {c["cid"]: c for c in build_suite()}
a = {json.loads(l)["cid"]: json.loads(l) for l in open(sys.argv[1])}
b = {json.loads(l)["cid"]: json.loads(l) for l in open(sys.argv[2])}
ids = [c for c in a if c in b and clips[c]["kind"] == "speech"]
ma = {c: clip_metrics(a[c], clips[c]) for c in ids}
mb = {c: clip_metrics(b[c], clips[c]) for c in ids}
refs = [norm(clips[c]["ref"]) for c in ids]
for name, m in (("A", ma), ("B", mb)):
    hyps = [norm(m[c]["hyp"]) for c in ids]
    fw = sorted(m[c].get("first_word_s", 0) for c in ids)
    print(name, "chrF++", round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
          "median first word", round(fw[len(fw) // 2], 2), "words", sum(m[c]["n_words"] for c in ids))
same = sum(norm(ma[c]["hyp"]) == norm(mb[c]["hyp"]) for c in ids)
print(f"{len(ids)} clips, identical text {same}")
for c in ids[:3]:
    print("A:", ma[c]["hyp"][:110]); print("B:", mb[c]["hyp"][:110]); print("R:", clips[c]["ref"][:110]); print()
