"""Build training / validation pair manifests from the team split + causal plan.

Inputs
  * a split manifest from team2-2-59/sarvam_endterm_model (splits/train.jsonl,
    splits/val.jsonl): Hindi + English repo-relative paths, English text;
  * en_causal_plan.jsonl (causal_offset.py --lookahead 1 --margin 0.24
    --max-pause 5 --max-tail 6): head silence + insertions per clip and
    ``words_out`` (MFA times already shifted onto the padded English audio).

Rules (from the team spec; the plan's numbers are never changed):
  * keep only plan rows with ``status == "ok"``;
  * text targets are the ORIGINAL English text tokens (``en_text.split()``);
  * token times come from ``words_out`` through ``causal_offset.token_spans``
    (the same matcher the plan used): start = words_out[first].start,
    end = words_out[last].end;
  * a token with no span is interpolated between its neighbours (the previous
    token's end and the next token's start); a clip with no matched token at
    all is dropped;
  * the English target audio is the head-trimmed WAV with the plan applied
    (``apply_plan``) at token-preparation time, never in the token domain.

Each output row records what the competition's training-pair manifest needs:
Part A record ID, en_text, Bulbul settings, the plan's head_s / insertions /
policy, and the English word timings (``words``: per en_text token, and
``words_out`` as published by the plan).

Augmentation & Silence Configuration (v2):
  * Hindi source augmentation: seeded DynamicAugmenter (noise, gain, rir, bandpass,
    time_mask, polarity) at 24 kHz; timing augmentations disabled by default.
  * English target silence: v2 policy (tight_budget4_sent3_comma3_src1) with
    head_frames, insertions, tail_frames, fade_ms=5ms, source_tail_cap_s=1s.
"""

from __future__ import annotations

import sys
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

for _root in Path(__file__).resolve().parents:
    if (_root / "training_pair_construction").is_dir():
        sys.path.insert(0, str(_root))
        break
from training_pair_construction import (
    FRAME_S,
    token_spans,
    DEFAULT_AUGMENT_CONFIG,
    augment_config_sha256,
    SILENCE_POLICIES,
    BULBUL_SETTINGS,
    PLAN_POLICY,
    AUGMENT_CONFIG,
    AUGMENT_CONFIG_SHA256,
    SILENCE_POLICY_V2,
    SILENCE_POLICY_NAME,
)

MIN_INTERPOLATED_WIDTH_S = 0.01


def _jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def token_timings(en_text: str, words_out: list[Mapping[str, Any]], duration: float):
    """Per en_text token {word, start, end, interpolated} on the padded-audio clock.

    Returns (timings, n_interpolated) or (None, reason) when the clip must be dropped.
    """
    tokens = en_text.split()
    if not tokens:
        return None, "empty_en_text"
    spans = token_spans(en_text, list(words_out))
    known = [
        (float(words_out[s[0]]["start"]), float(words_out[s[1]]["end"])) if s is not None else None
        for s in spans
    ]
    if all(k is None for k in known):
        return None, "no_token_matched"
    out: list[dict[str, Any]] = []
    interpolated = 0
    for index, token in enumerate(tokens):
        if known[index] is not None:
            start, end = known[index]
            out.append({"word": token, "start": round(start, 3), "end": round(end, 3)})
            continue
        previous_end = next((known[j][1] for j in range(index - 1, -1, -1) if known[j]), None)
        next_start = next((known[j][0] for j in range(index + 1, len(known)) if known[j]), None)
        start = previous_end if previous_end is not None else next_start
        end = next_start if next_start is not None else previous_end
        if previous_end is not None and out:
            start = max(start, out[-1]["start"])
        if end - start < MIN_INTERPOLATED_WIDTH_S:
            end = min(start + MIN_INTERPOLATED_WIDTH_S, duration)
        if end <= start or start < 0:
            return None, "interpolation_failed"
        out.append(
            {"word": token, "start": round(start, 3), "end": round(end, 3), "interpolated": True}
        )
        interpolated += 1
    for previous, current in zip(out, out[1:]):
        if current["start"] < previous["start"]:
            return None, "token_times_unordered"
    if out[-1]["end"] > duration + 1e-6:
        return None, "token_past_audio_end"
    return out, interpolated


def _json_safe(value: Any) -> Any:
    """JSON-safe copy: tuple/int mapping keys are stringified (augment config)."""
    if isinstance(value, Mapping):
        return {
            ("|".join(key) if isinstance(key, tuple) else str(key)): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def build_pair_manifest(
    *,
    split_manifest: str | Path,
    plan_path: str | Path,
    output: str | Path,
    split_name: str,
    hindi_repo: str,
    hindi_revision: str,
    english_repo: str,
    english_revision: str,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    output = Path(output)
    reference = output.with_name(f"{output.stem}.part_a_reference.jsonl")
    summary_path = output.with_name(f"{output.stem}.summary.json")
    if not overwrite and any(p.exists() for p in (output, reference, summary_path)):
        raise FileExistsError(f"Refusing to overwrite {output} (pass overwrite=True)")

    plan = {row["id"]: row for row in _jsonl(plan_path)}
    policies = {json.dumps(row.get("policy"), sort_keys=True) for row in plan.values()}
    if policies != {json.dumps(PLAN_POLICY, sort_keys=True)}:
        raise ValueError(f"Plan policy {policies} is not the expected {PLAN_POLICY}")

    counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    interpolated_tokens = 0
    plan_unmatched_disagreements = 0
    hindi_hours = english_hours = 0.0
    for record in _jsonl(split_manifest):
        counts["split_rows"] += 1
        rid = record["id"]
        row = plan.get(rid)
        if row is None:
            counts["drop_not_in_plan"] += 1
            continue
        if row["status"] != "ok":
            counts[f"drop_plan_{row['status']}"] += 1
            continue
        english = record["english"]
        hindi = record["hindi"]
        if english.get("audio_path") != row.get("file_name"):
            counts["drop_english_path_mismatch"] += 1
            continue
        duration_out = float(row["duration_out_s"])
        timings, info = token_timings(english["text"], row["words_out"], duration_out)
        if timings is None:
            counts[f"drop_{info}"] += 1
            continue
        interpolated_tokens += info
        if info != int(row.get("unmatched_tokens", 0)):
            # Same matcher as the plan: a difference would mean a different
            # normaliser (num2words/unidecode) than the one the plan used.
            plan_unmatched_disagreements += 1
        rows.append(
            {
                "id": rid,
                "split": split_name,
                "part_a": {
                    "record_id": rid,
                    "repo": hindi_repo,
                    "revision": hindi_revision,
                    "audio": hindi["audio_path"],
                    "duration": record["duration"],
                },
                "part_b": {
                    "repo": english_repo,
                    "revision": english_revision,
                    "file_name": english["audio_path"],
                    "duration_trimmed": english.get("duration"),
                    "duration_out": duration_out,
                    "en_text": english["text"],
                    "words": timings,
                    "words_out": row["words_out"],
                    "plan": {
                        "policy": row["policy"],
                        "head_frames": row["head_frames"],
                        "head_s": row["head_s"],
                        "insertions": row["insertions"],
                        "added_s": row["added_s"],
                        "en_first_start_s": row["en_first_start_s"],
                        "hi_speech_end_s": row["hi_speech_end_s"],
                        "tail_lag_s": row["tail_lag_s"],
                    },
                },
                "synthesis": dict(BULBUL_SETTINGS),
                "augmentation": {
                    "enabled": True,
                    "config": _json_safe(AUGMENT_CONFIG),
                    "config_sha256": AUGMENT_CONFIG_SHA256,
                    "applies_to": "hindi_source_only",
                },
                "silence": {
                    "policy": SILENCE_POLICY_NAME,
                    "config": {
                        "lookahead": SILENCE_POLICY_V2.lookahead,
                        "margin_s": SILENCE_POLICY_V2.margin_s,
                        "cap_mid_s": SILENCE_POLICY_V2.cap_mid_s,
                        "cap_punct_s": SILENCE_POLICY_V2.cap_punct_s,
                        "cap_sent_s": SILENCE_POLICY_V2.cap_sent_s,
                        "sent_hold_s": SILENCE_POLICY_V2.sent_hold_s,
                        "punct_hold_s": SILENCE_POLICY_V2.punct_hold_s,
                        "head_budget_s": SILENCE_POLICY_V2.head_budget_s,
                        "tail_s": SILENCE_POLICY_V2.tail_s,
                        "fade_ms": SILENCE_POLICY_V2.fade_ms,
                        "gap_min_s": SILENCE_POLICY_V2.gap_min_s,
                        "max_head_s": SILENCE_POLICY_V2.max_head_s,
                        "source_tail_cap_s": SILENCE_POLICY_V2.source_tail_cap_s,
                    },
                },
                "hashes": {
                    # sha256 of the plan row this pair was built from, and of
                    # the timed text targets; WAV sha256s are recorded per pair
                    # in run_metadata.json (data.pair_audio_sha256) at training.
                    "plan_row_sha256": _json_sha256(row),
                    "words_sha256": _json_sha256(timings),
                },
            }
        )
        counts["kept"] += 1
        hindi_hours += float(record["duration"]) / 3600
        english_hours += duration_out / 3600
        if limit is not None and len(rows) >= limit:
            break

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    output.write_text(payload, encoding="utf-8", newline="\n")
    reference.write_text(
        "".join(
            json.dumps({"id": r["id"], "audio": r["part_a"]["audio"]}, ensure_ascii=False) + "\n"
            for r in rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "split": split_name,
        "split_manifest": str(split_manifest),
        "split_manifest_sha256": _sha256(split_manifest),
        "plan": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "plan_policy": PLAN_POLICY,
        "counts": dict(counts),
        "pairs": len(rows),
        "hindi_hours": round(hindi_hours, 3),
        "english_hours_after_plan": round(english_hours, 3),
        "interpolated_tokens": interpolated_tokens,
        "clips_where_unmatched_differs_from_plan": plan_unmatched_disagreements,
        "bulbul": BULBUL_SETTINGS,
        "sources": {
            "hindi": {"repo": hindi_repo, "revision": hindi_revision},
            "english": {"repo": english_repo, "revision": english_revision},
        },
        "manifest_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "frame_s": FRAME_S,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _json_sha256(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="sarvam-lora-build-pairs")
    parser.add_argument("--split-manifest", required=True, help="splits/train.jsonl or splits/val.jsonl")
    parser.add_argument("--plan", required=True, help="en_causal_plan.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--hindi-repo", default="team2-2-59/sarvam-midterm-dataset")
    parser.add_argument("--hindi-revision", default="d2d8f9ed6157fc824a93c227bed1e1160d3a2896")
    parser.add_argument("--english-repo", default="samplergugu/sarvam-checkpoint-ft-pairs")
    parser.add_argument("--english-revision", default="d51f3397f54c0a5102f25af2499249ae9a64ddf8")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    summary = build_pair_manifest(
        split_manifest=args.split_manifest,
        plan_path=args.plan,
        output=args.output,
        split_name=args.split_name,
        hindi_repo=args.hindi_repo,
        hindi_revision=args.hindi_revision,
        english_repo=args.english_repo,
        english_revision=args.english_revision,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
