"""01_prep driver (SPEC sections 1, 4a; RUNBOOK section 2). Every stage is resumable: it writes its
outputs atomically and is skipped when they exist.

  python -m rl.prep manifest     # find + download the main manifest (team2-2-59 @ pinned revision)
  python -m rl.prep suite        # freeze the fast_suite val suite (200 speech + 40 noise-only)
  python -m rl.prep audio        # download Part A WAVs for the 8k RL clips + the suite speech clips
  python -m rl.prep align-input  # rows for build_align_map.py (generic mode)
  python -m rl.prep entities     # spaCy entity tags for clips not covered by entities_v2.json
  python -m rl.prep clips        # data/rl_clips.jsonl + data/suite_clips.jsonl + data/prep_report.json
  python -m rl.prep noise-index  # inputs/noise_index.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import ROOT, add_vendor_path, log, read_jsonl, scratch, sha256_file, write_json, write_jsonl

MAIN_REPO = os.environ.get("MAIN_REPO", "team2-2-59/sarvam-midterm-dataset")
MAIN_REVISION = os.environ.get("MAIN_REVISION", "d2d8f9ed6157fc824a93c227bed1e1160d3a2896")
EXPECTED_MAIN_ROWS = 40732
DATA = ROOT / "data"
INPUTS = ROOT / "inputs"
RL_MANIFEST = INPUTS / "rl_8k_en_text_manifest.jsonl"
MAX_CLIP_S = float(os.environ.get("RL_MAX_CLIP_S", "45"))


def main_manifest_path() -> Path:
    return scratch() / "data" / "main_manifest.jsonl"


def part_a_root() -> Path:
    return scratch() / "part_a"


def load_main() -> dict:
    return {r["id"]: r for r in read_jsonl(main_manifest_path())}


# ----------------------------------------------------------------------------- manifest
def cmd_manifest() -> None:
    out = main_manifest_path()
    if out.exists() and sum(1 for _ in open(out, encoding="utf-8")) == EXPECTED_MAIN_ROWS:
        log(f"main manifest present: {out}")
        return
    from .hub import api, download, token
    tok = token("HF_TOKEN_MAIN")
    files = api("HF_TOKEN_MAIN").list_repo_files(MAIN_REPO, repo_type="dataset", revision=MAIN_REVISION, token=tok)
    if os.environ.get("MAIN_MANIFEST_FILE"):
        cands = [os.environ["MAIN_MANIFEST_FILE"]]
    else:
        cands = [f for f in files if f.endswith(".jsonl") and "manifest" in f.lower()]
        cands += [f for f in files if f.endswith(".jsonl") and f.count("/") <= 1 and f not in cands]
        cands.sort(key=lambda f: ("manifest" not in f.lower(), f.count("/"), "split" in f.lower(), len(f)))
        cands = cands[:12]
    log(f"{len(files)} files in {MAIN_REPO}@{MAIN_REVISION[:8]}; manifest candidates: {cands[:10]}")
    for f in cands:
        p = download(f, cache_dir=str(scratch() / "hf"))
        rows = read_jsonl(p)
        if len(rows) == EXPECTED_MAIN_ROWS and all("hi_words" in r and "audio" in r for r in rows[:50]):
            write_jsonl(out, rows)
            write_json(INPUTS / "main_manifest_revision.json",
                       dict(repo=MAIN_REPO, revision=MAIN_REVISION, file=f, rows=len(rows), sha256=sha256_file(p)))
            log(f"main manifest: {f} ({len(rows)} rows)")
            return
        log(f"  {f}: {len(rows)} rows, not the main manifest")
    raise SystemExit(f"no manifest with {EXPECTED_MAIN_ROWS} rows and hi_words found among {cands}")


# ----------------------------------------------------------------------------- suite
def _suite_candidates() -> list[Path]:
    user = os.environ.get("USER", "user")
    return [Path(os.environ["SUITE_FILE"]).expanduser()] if os.environ.get("SUITE_FILE") else [
        Path(f"/mnt/localssd/{user}/fast_suite/suite_v1.jsonl"),
        Path.home() / "sarvam_v1_data/fast_suite/suite_v1.jsonl",
        Path.home() / "sarvam_v1_data/v9/suite_v1.jsonl"]


def rebuild_suite(main: dict) -> list[dict]:
    """Fallback when the frozen suite file is gone: same quotas, seed and noise-only clips as
    fast_suite.build_suite, strata approximated from the main manifest (real = not synthetic,
    numbers = digits or number words in en_text)."""
    from .textnorm import number_values
    add_vendor_path()
    import fast_suite as fs  # noqa: E402
    val = read_jsonl(INPUTS / "val.jsonl")
    by = {}
    for p in sorted(val, key=lambda p: p["id"]):
        m = main.get(p["id"])
        if m is None or m["duration"] > 45:
            continue
        real = not m["source"].get("synthetic")
        ref = p["part_b"]["en_text"]
        if real:
            s = "real_long" if m["duration"] >= 20 else "real_numbers" if number_values(ref) else "real_other"
        else:
            s = "syn_long" if m["duration"] >= 30 else "syn_other"
        by.setdefault(s, []).append(dict(cid=p["id"], id=p["id"], kind="speech", stratum=s,
                                         stream="real" if real else "synthetic", duration=m["duration"],
                                         audio=None, src=" ".join(x["hi_text"] for x in m["sentences"]), ref=ref))
    rng = random.Random(20261130)
    clips = []
    for name, n in fs.QUOTAS:
        pool = by.get(name, [])
        clips += rng.sample(pool, min(n, len(pool)))
    kinds = ["brown", "pink", "white"]
    clips += [dict(cid=f"noise_{j:03d}", id=None, kind="noise_only", stratum="noise_only", stream="noise_only",
                   duration=fs.NOISE_ONLY_S, noise=kinds[j % 3], seed=5000 + j, audio=None, src="", ref="")
              for j in range(fs.N_NOISE_ONLY)]
    return clips


def cmd_suite() -> None:
    out = DATA / "suite_v1.jsonl"
    if out.exists():
        log(f"suite present: {out}")
        return
    main = load_main()
    src = next((p for p in _suite_candidates() if p.is_file()), None)
    if src:
        clips = read_jsonl(src)
        meta = dict(source=str(src), sha256=sha256_file(src), rebuilt=False)
    else:
        clips = rebuild_suite(main)
        meta = dict(source="rebuilt from inputs/val.jsonl (fast_suite quotas + seed, approximated strata)", rebuilt=True)
    missing = [c["id"] for c in clips if c["kind"] == "speech" and c["id"] not in main]
    if missing:
        raise SystemExit(f"{len(missing)} suite clips not in the main manifest, e.g. {missing[:3]}")
    rl_ids = {r["id"] for r in read_jsonl(RL_MANIFEST)}
    overlap = [c["id"] for c in clips if c.get("id") in rl_ids]
    if overlap:
        raise SystemExit(f"LEAK: {len(overlap)} suite clips are RL prompts, e.g. {overlap[:3]}")
    for c in clips:
        if c["kind"] == "speech":
            c["audio"] = str(part_a_root() / main[c["id"]]["audio"])
    write_jsonl(out, clips)
    meta.update(n=len(clips), strata=dict(Counter(c["stratum"] for c in clips)))
    write_json(DATA / "suite_meta.json", meta)
    log(f"suite: {meta}")


# ----------------------------------------------------------------------------- audio
def needed_audio(main: dict) -> list[str]:
    ids = [r["id"] for r in read_jsonl(RL_MANIFEST)]
    if (DATA / "suite_v1.jsonl").exists():
        ids += [c["id"] for c in read_jsonl(DATA / "suite_v1.jsonl") if c["kind"] == "speech"]
    return sorted({main[i]["audio"] for i in ids})


def cmd_audio(workers: int = 16) -> None:
    from .hub import download
    from .safety import prepare_write
    main = load_main()
    root = part_a_root()
    paths = needed_audio(main)
    todo = [p for p in paths if not (root / p).is_file() or (root / p).stat().st_size < 1000]
    # reuse an identical local copy first: the team's Part A root (same pinned revision, from .env.run)
    from .weights import read_env_run
    env = read_env_run()
    local_root = os.environ.get("PART_A_LOCAL_ROOT") or env.get("PART_A_AUDIO_ROOT")
    reused = 0
    if local_root and env.get("PART_A_REVISION", MAIN_REVISION) == MAIN_REVISION and Path(local_root).is_dir():
        for p in list(todo):
            src = Path(local_root) / p
            if src.is_file() and src.stat().st_size >= 1000:
                dst = prepare_write(root / p)
                try:
                    os.link(src, dst)
                except OSError:
                    import shutil
                    shutil.copy2(src, dst)
                reused += 1
        todo = [p for p in todo if not (root / p).is_file()]
    log(f"Part A audio: {len(paths)} needed, reused {reused} from {local_root}, {len(todo)} to download")
    from .safety import disk_guard
    disk_guard(root, len(todo) * 1_500_000, label=f"Part A audio download ({len(todo)} WAVs)")
    failed = []

    def fetch(p):
        import time
        for attempt in range(6):
            try:
                return download(p, local_dir=str(root))
            except Exception as exc:  # noqa: BLE001 - 429 / transient: back off
                if attempt == 5:
                    raise
                time.sleep(min(120, 5 * 2 ** attempt) if "429" in str(exc) else 3 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, p): p for p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as exc:  # noqa: BLE001
                failed.append((futs[f], type(exc).__name__))
            if i % 500 == 0:
                log(f"  downloaded {i}/{len(todo)}, failed {len(failed)}")
    have = sum((root / p).is_file() for p in paths)
    write_json(DATA / "audio_report.json", dict(needed=len(paths), present=have, failed=failed[:50], n_failed=len(failed)))
    if have != len(paths):
        raise SystemExit(f"Part A audio incomplete: {have}/{len(paths)} (re-run 01_prep.sh to resume)")
    log(f"Part A audio complete: {have} files")


# ----------------------------------------------------------------------------- alignment input
def all_prep_rows(main: dict) -> list[dict]:
    """(id, en_text) of every clip that needs links: the 8k RL prompts + the suite speech clips."""
    rows = [dict(id=r["id"], en_text=r["part_b"]["en_text"], role="rl") for r in read_jsonl(RL_MANIFEST)]
    for c in read_jsonl(DATA / "suite_v1.jsonl"):
        if c["kind"] == "speech":
            rows.append(dict(id=c["id"], en_text=c["ref"], role="suite"))
    return rows


def cmd_align_input() -> None:
    out = scratch() / "data" / "align_input.jsonl"
    main = load_main()
    rows = [dict(id=r["id"], hi_words=[w["w"] for w in main[r["id"]]["hi_words"]], tokens=r["en_text"].split())
            for r in all_prep_rows(main)]
    write_jsonl(out, rows)
    log(f"align input: {len(rows)} rows -> {out}")


# ----------------------------------------------------------------------------- entities
def cmd_entities() -> None:
    out = DATA / "entities_extra.json"
    if out.exists():
        log("extra entities present")
        return
    base = json.loads((INPUTS / "entities_v2.json").read_text(encoding="utf-8"))["pairs"]
    main = load_main()
    rows = [r for r in all_prep_rows(main) if r["id"] not in base]
    log(f"entities: {len(rows)} clips not in entities_v2.json -> spaCy en_core_web_lg")
    add_vendor_path()
    try:
        import spacy
        import tag_entities as te  # noqa: E402  (same labels / normaliser as entities_v2.json)
        nlp = spacy.load("en_core_web_lg", disable=["lemmatizer"])
    except Exception as exc:  # noqa: BLE001
        write_json(out, dict(pairs={}, meta=dict(error=f"{type(exc).__name__}: {exc}", n_untagged=len(rows))))
        log(f"WARNING: spaCy en_core_web_lg unavailable ({exc}); those clips get number entities only")
        return
    import re
    pairs = {}
    for r, doc in zip(rows, nlp.pipe((r["en_text"] for r in rows), batch_size=256)):
        text = r["en_text"]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        hits = {}
        for e in doc.ents:
            if e.label_ not in te.LABELS:
                continue
            for i, (a, b) in enumerate(spans):
                w = te.norm(text[a:b])
                if a < e.end_char and b > e.start_char and w and w not in te.SKIP_WORDS and not w.isdigit():
                    hits[i] = w
        if hits:
            pairs[r["id"]] = sorted(hits.items())
    write_json(out, dict(pairs=pairs, meta=dict(tagger="spacy en_core_web_lg " + spacy.__version__, n=len(rows),
                                                 with_entities=len(pairs))))
    log(f"entities: tagged {len(rows)} clips, {len(pairs)} with entities")


# ----------------------------------------------------------------------------- clips
def _terciles(values):
    v = sorted(values)
    return v[len(v) // 3], v[2 * len(v) // 3]


def cmd_clips(links_path: str) -> None:
    from .clipprep import build_clip
    add_vendor_path()
    main = load_main()
    links = {}
    for x in read_jsonl(links_path):
        links[x["id"]] = x["links"]
    names = json.loads((INPUTS / "entities_v2.json").read_text(encoding="utf-8"))["pairs"]
    extra_p = DATA / "entities_extra.json"
    if extra_p.exists():
        names.update(json.loads(extra_p.read_text(encoding="utf-8"))["pairs"])
    root = part_a_root()
    drops = Counter()
    out = []
    rl_rows = read_jsonl(RL_MANIFEST)
    for r in rl_rows:
        m = main[r["id"]]
        lk = links.get(r["id"])
        if lk is None or len(lk) != len(r["part_b"]["en_text"].split()):
            drops["no_links"] += 1
            continue
        if m["duration"] > MAX_CLIP_S:
            drops[f"longer_than_{MAX_CLIP_S:g}s"] += 1
            continue
        out.append(build_clip(r, m, lk, names.get(r["id"]), str(root / m["audio"])))
    lo, hi = _terciles([c["duration"] for c in out])
    for c in out:
        c["dur_tercile"] = 0 if c["duration"] < lo else (1 if c["duration"] < hi else 2)
        c["stratum"] = f"{'syn' if c['synthetic'] else 'real'}_t{c['dur_tercile']}_{'neg' if c['has_negation'] else 'pos'}"
    write_jsonl(DATA / "rl_clips.jsonl", out)
    suite = []
    for c in read_jsonl(DATA / "suite_v1.jsonl"):
        if c["kind"] != "speech":
            continue
        m = main[c["id"]]
        lk = links.get(c["id"])
        row = dict(id=c["id"], part_b=dict(en_text=c["ref"]))
        if lk is None or len(lk) != len(c["ref"].split()):
            drops["suite_no_links"] += 1
            continue
        sc = build_clip(row, m, lk, names.get(c["id"]), c["audio"])
        sc.update(cid=c["cid"], stratum=c["stratum"])
        suite.append(sc)
    write_jsonl(DATA / "suite_clips.jsonl", suite)
    units = [len(c["units"]) for c in out]
    unit_words = [len(u) for c in out for u in c["units"]]
    mono = all(all(a <= b + 1e-9 for a, b in zip(c["deadlines"], c["deadlines"][1:])) for c in out)
    report = dict(
        rl_clips=len(out), suite_clips=len(suite), drops=dict(drops),
        hours=round(sum(c["duration"] for c in out) / 3600, 2), synthetic=sum(c["synthetic"] for c in out),
        with_negation=sum(c["has_negation"] for c in out), with_entities=sum(bool(c["entities"]) for c in out),
        entities_per_clip=round(st.mean(len(c["entities"]) for c in out), 2),
        units_per_clip=dict(mean=round(st.mean(units), 2), max=max(units)),
        unit_words=dict(mean=round(st.mean(unit_words), 2), min=min(unit_words), max=max(unit_words)),
        deadlines_non_decreasing=mono,
        links_coverage=round(sum(bool(x) for c in out for x in c["links"]) / max(1, sum(len(c["links"]) for c in out)), 3),
        duration_terciles_s=[lo, hi], strata=dict(Counter(c["stratum"] for c in out)),
    )
    write_json(DATA / "prep_report.json", report)
    log("prep report: " + json.dumps(report))


# ----------------------------------------------------------------------------- noise
def cmd_noise_index() -> None:
    nd = os.environ.get("NOISE_DIR", "").strip()
    frac = float(os.environ.get("NOISE_PREPEND_FRAC", "0.25"))
    if nd and Path(nd).expanduser().is_dir():
        files = sorted(str(p.relative_to(Path(nd).expanduser())) for p in Path(nd).expanduser().rglob("*")
                       if p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3"))
        idx = dict(kind="library", noise_dir=nd, n_files=len(files), files=files,
                   license_source=os.environ.get("NOISE_LICENSE", "see the library's README"), prepend_frac=frac)
    else:
        idx = dict(kind="synthetic", colours=["brown", "pink", "white"], generator="fast_suite.noise()",
                   seed_base=900000, note="seeds disjoint from the noise-only suite (5000-5039)", prepend_frac=frac)
    write_json(INPUTS / "noise_index.json", idx)
    log(f"noise index: kind={idx['kind']}, prepend fraction {frac}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["manifest", "suite", "audio", "align-input", "entities", "clips", "noise-index"])
    ap.add_argument("--links", default=str(scratch() / "data" / "links.jsonl"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"manifest": cmd_manifest, "suite": cmd_suite, "align-input": cmd_align_input, "entities": cmd_entities,
     "noise-index": cmd_noise_index}.get(a.cmd, lambda: None)()
    if a.cmd == "audio":
        cmd_audio(a.workers)
    elif a.cmd == "clips":
        cmd_clips(a.links)


if __name__ == "__main__":
    sys.exit(main())
