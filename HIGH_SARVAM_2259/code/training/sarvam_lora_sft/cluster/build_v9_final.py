"""Build the v9 training manifests from the final dataset Lorav9T/sarvam-hi-en-s2st (CPU).

  python3 cluster/build_v9_final.py map    DATA_ROOT OUT_DIR   # text->MFA mapping + aligner input
  (GPU)   cluster/build_align_map.py OUT_DIR/align_map.jsonl --input OUT_DIR/align_input.jsonl
  python3 cluster/build_v9_final.py plans  DATA_ROOT OUT_DIR   # silence plans -> train/val manifests

DATA_ROOT: the downloaded dataset (splits/{train,val}/manifest.jsonl + the WAVs they name).
Every row, whether its text lines up 1:1 with MFA or not (~24%), goes through
text_mfa_map.map_text_to_mfa: each punctuated text word gets the MFA times of the words it
became ("7:09" -> seven oh nine). Silence plan: silence_v9.POLICIES["v9"] (Tight + start budget
4 s + sentence hold 3 s + comma hold 3 s, trailing Hindi silence capped at 1 s).
Train split -> train.jsonl, val split -> val.jsonl. Test is never touched.
Output rows use the staged-pair schema the trainer reads (part_a / part_b / synthesis), with
audio paths relative to DATA_ROOT (data.audio_roots.source = .target = DATA_ROOT).
"""
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.home() / "sarvam_v7/lora_finetuning/src"))
from sarvam_lora_sft.silence_v9 import POLICIES, build_plan  # noqa: E402
from sarvam_lora_sft.text_mfa_map import map_text_to_mfa  # noqa: E402

DATASET_REPO = "Lorav9T/sarvam-hi-en-s2st"
HINDI_REPO, HINDI_REVISION = "team2-2-59/sarvam-midterm-dataset", "d2d8f9ed6157fc824a93c227bed1e1160d3a2896"
UNDER_RATIO = 0.45        # English words / Hindi words below this: under-translated pair (same rule as trials)
SPLITS = ("train", "val")
SYNTHESIS = {"language_code": "en-IN", "model": "bulbul:v3", "pace": 1.0, "speech_sample_rate": 24000,
             "temperature": 0.7, "voice": "shubh"}


def rows(data, split):
    with open(Path(data) / f"splits/{split}/manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def cmd_map(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with open(out / "mapped.jsonl", "w", encoding="utf-8") as fm, \
            open(out / "align_input.jsonl", "w", encoding="utf-8") as fa:
        for split in SPLITS:
            status, kinds = Counter(), Counter()
            for r in rows(data, split):
                e, h = r["english"], r["hindi"]
                res = map_text_to_mfa(e["text"], e["words"])
                status[res["status"]] += 1
                if res["status"] != "ok":
                    continue
                stats = res["stats"]
                kinds["one_to_one" if stats["one_to_one"] else "remapped"] += 1
                hi_words = [w["w"] for w in h["words"]]
                tokens = [w["word"] for w in res["words"]]
                fm.write(json.dumps({
                    "id": r["id"], "split": split, "eval_stream": r.get("eval_stream"),
                    "hindi_audio": h["audio_path"], "hi_clip_s": float(r["duration"]),
                    "hi_ends": [float(w["end"]) for w in h["words"]], "n_hi": len(hi_words),
                    "english_audio": e["audio_path"], "en_duration": float(e["duration"]),
                    "variant": e.get("variant"), "alt_index": e.get("alt_index"),
                    "en_text": res["text"], "words": res["words"], "map_stats": stats,
                }, ensure_ascii=False) + "\n")
                fa.write(json.dumps({"id": r["id"], "hi_words": hi_words, "tokens": tokens},
                                    ensure_ascii=False) + "\n")
            report[split] = {"status": dict(status), **kinds}
    (out / "map_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def cmd_plans(data, out, revision):
    out = Path(out)
    pol = POLICIES["v9"]
    links = {}
    for line in open(out / "align_map.jsonl", encoding="utf-8"):
        x = json.loads(line)
        links[x["id"]] = x["links"]
    files = {s: open(out / f"{s}.jsonl", "w", encoding="utf-8") for s in SPLITS}
    part_a = {s: open(out / f"part_a_{s}.jsonl", "w", encoding="utf-8") for s in SPLITS}
    drops = {s: Counter() for s in SPLITS}
    kept = {s: [] for s in SPLITS}
    for line in open(out / "mapped.jsonl", encoding="utf-8"):
        m = json.loads(line)
        s = m["split"]
        lk = links.get(m["id"])
        if lk is None or len(lk) != len(m["words"]):
            drops[s]["drop_no_links"] += 1
            continue
        if len(m["words"]) / max(1, m["n_hi"]) < UNDER_RATIO:
            drops[s]["drop_under_translated"] += 1
            continue
        # MFA times are rounded to ms and can overshoot the WAV by < 1 ms: keep words inside the audio
        lim = int(m["en_duration"] * 1000) / 1000 - 0.002
        ends = [min(w["end"], lim) for w in m["words"]]
        starts = [min(w["start"], e) for w, e in zip(m["words"], ends)]
        tokens = [w["word"] for w in m["words"]]
        res = build_plan(tokens, starts, ends, lk, m["hi_ends"], m["hi_clip_s"], m["en_duration"], pol)
        if res["status"] != "ok":
            drops[s][res["status"]] += 1
            continue
        files[s].write(json.dumps({
            "id": m["id"], "split": s,
            "part_a": {"audio": m["hindi_audio"], "duration": m["hi_clip_s"], "record_id": m["id"],
                       "repo": HINDI_REPO, "revision": HINDI_REVISION},
            "part_b": {"repo": DATASET_REPO, "revision": revision, "file_name": m["english_audio"],
                       "en_text": m["en_text"], "text_source": m["variant"], "alt_index": m["alt_index"],
                       "words": res["words"], "plan": res["plan"], "duration_clean": m["en_duration"],
                       "duration_out": res["duration_out"], "text_mfa_map": m["map_stats"]},
            "synthesis": SYNTHESIS,
        }, ensure_ascii=False) + "\n")
        part_a[s].write(json.dumps({"id": m["id"], "audio": m["hindi_audio"]}) + "\n")
        kept[s].append(res["stats"] | {"dur": res["duration_out"], "stream": m["eval_stream"]})
    for f in (*files.values(), *part_a.values()):
        f.close()
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))] if v else float("nan")
    summary = {}
    for s in SPLITS:
        k = kept[s]
        summary[s] = {
            "kept": len(k), "drops": dict(drops[s]),
            "hours_after_silence": round(sum(x["dur"] for x in k) / 3600, 2),
            "start_silence_p50_p90": [q([x["head_s"] for x in k], .5), q([x["head_s"] for x in k], .9)],
            "first_word_p50": q([x["first_word_s"] for x in k], .5),
            "pauses_over_1s_per_clip": round(st.mean(x["pauses_over_1s"] for x in k), 3) if k else None,
            "source_trimmed": sum(x["source_trimmed"] for x in k),
            "early_tokens": sum(x["early_tokens"] for x in k),
        }
        (out / f"{s}.summary.json").write_text(json.dumps(summary[s], indent=2))
    summary["policy"] = pol.name
    summary["max_steps_for_1_epoch"] = -(-summary["train"]["kept"] // 16)
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cmd, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if cmd == "map":
        cmd_map(data, out)
    elif cmd == "plans":
        cmd_plans(data, out, sys.argv[4] if len(sys.argv) > 4 else "unknown")
    else:
        raise SystemExit(__doc__)
