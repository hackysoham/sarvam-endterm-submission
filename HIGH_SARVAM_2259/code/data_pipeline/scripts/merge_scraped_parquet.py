"""Merge Bill-Cipher Phase 1 & 2 outputs back into full-fidelity Parquet tables from the scraped-audio dataset (`HF_SCRAPED_REPO`).

Reads clip results from outputs/<stem>.json (Phase 1 ASR + Aligner, Phase 2 Cadence
punctuation), matches each record to rows in the original scraped parquet tables
by uid, clip_stem, or via data/scraped_metadata_cache.json, populates the Phase 1 & 2
columns in the PyArrow table, and writes the enriched tables to:
  dataset/parquet/<subset>/<filename>.parquet

Enriched columns populated per Section 5.2 / Bill-Cipher specification:
  - sentences_json: json representation of [s.model_dump() for s in res.sentences]
  - hi_words_json: json representation of [w.model_dump() for w in res.hi_words]
  - asr_transcript: " ".join(s.hi_text for s in res.sentences)
  - aligner_model: "vakyansh"
  - asr_model: "indic_transcribe"
  - punct_applied: True
  - final_record_id: res.id
  - final_audio_path: f"audio/{res.id}.wav"
  - review_status: "phase12_completed"
  - translation_method: res.translation_method ("indictrans2" or "nmt+llm")
  - en_translation / upstream_en_translation / translation: " ".join(s.en_text for s in res.sentences if s.en_text)
All other 130+ columns (uid, dataset_id, license, audio struct, etc.) are 100% preserved.

usage: uv run python -m scripts.merge_scraped_parquet [--outputs outputs] [--dest dataset/parquet]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
import pyarrow as pa
import pyarrow.parquet as pq

load_dotenv()
# Also check parent .env if running from inside Bill-Cipher or root
for env_cand in (Path(".env"), Path("../.env"), Path("Bill-Cipher/.env")):
    if env_cand.exists():
        load_dotenv(env_cand)

try:
    from src.schema import ClipResult, SentenceOut, WordOut
except ImportError:
    # If running from outside Bill-Cipher package root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.schema import ClipResult, SentenceOut, WordOut

log = logging.getLogger("merge_scraped_parquet")

DEFAULT_HF_REPO = os.getenv("HF_SCRAPED_REPO", "organization/scraped-audio")
DEFAULT_ALIGNER_MODEL = "vakyansh"
DEFAULT_ASR_MODEL = "indic_transcribe"
DEFAULT_REVIEW_STATUS = "phase12_completed"
DEFAULT_READ_TOKEN = os.environ.get("HF_READ_TOKEN", "")


def resolve_hf_token(cli_token: str | None = None) -> str | None:
    """Resolve HF read token in priority: CLI arg -> env HF_READ_TOKEN -> env HF_TOKEN -> hf_sources.json -> default."""
    if cli_token:
        return cli_token
    token = os.getenv("HF_READ_TOKEN") or os.getenv("HF_TOKEN")
    if token and not token.startswith("hf_your_token"):
        return token

    # Check hf_sources.json
    for cand in (Path("hf_sources.json"), Path("Bill-Cipher/hf_sources.json")):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "token" in data:
                    return data["token"]
                elif isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and item.get("repo_id") == DEFAULT_HF_REPO and "token" in item:
                            return item["token"]
                        elif isinstance(item, dict) and "token" in item:
                            return item["token"]
            except Exception:
                pass

    try:
        from huggingface_hub import get_token
        t = get_token()
        if t:
            return t
    except Exception:
        pass
    return DEFAULT_READ_TOKEN


class OutputIndex:
    """Fast in-memory index of Bill-Cipher clip outputs matching against Parquet rows."""

    def __init__(self) -> None:
        self.by_id: dict[str, ClipResult] = {}
        self.by_stem: dict[str, ClipResult] = {}
        self.by_uid: dict[str, ClipResult] = {}
        self.by_dataset_and_uid: dict[tuple[str, str], ClipResult] = {}

    def add(self, stem: str, res: ClipResult) -> None:
        self.by_id[res.id] = res
        self.by_stem[stem] = res
        self.by_uid[res.id] = res

        # If stem or res.id contains delimiter, extract candidate UID suffix
        for s in (stem, res.id):
            if "_" in s:
                candidate = s.rsplit("_", 1)[-1]
                self.by_uid[candidate] = res

        # If corpus/dataset is known
        corpus = res.source.corpus if res.source and res.source.corpus else None
        if corpus:
            self.by_dataset_and_uid[(corpus, res.id)] = res
            if "_" in res.id:
                self.by_dataset_and_uid[(corpus, res.id.rsplit("_", 1)[-1])] = res
            if "_" in stem:
                self.by_dataset_and_uid[(corpus, stem.rsplit("_", 1)[-1])] = res

    def find_match(self, uid: Any, dataset_id: str | None = None) -> ClipResult | None:
        """Find matching ClipResult by uid, dataset_id + uid, or stem patterns."""
        if uid is None or uid == "":
            return None
        uid_str = str(uid)

        # 1. Exact dataset_id + uid match
        if dataset_id:
            ds_str = str(dataset_id)
            if (ds_str, uid_str) in self.by_dataset_and_uid:
                return self.by_dataset_and_uid[(ds_str, uid_str)]
            if (ds_str, uid) in self.by_dataset_and_uid:
                return self.by_dataset_and_uid[(ds_str, uid)]
            # Check composite stems
            comp1 = f"public_scraped_{ds_str}_{uid_str}"
            if comp1 in self.by_id:
                return self.by_id[comp1]
            if comp1 in self.by_stem:
                return self.by_stem[comp1]
            comp2 = f"{ds_str}_{uid_str}"
            if comp2 in self.by_id:
                return self.by_id[comp2]
            if comp2 in self.by_stem:
                return self.by_stem[comp2]

        # 2. Direct ID or stem match
        if uid_str in self.by_id:
            return self.by_id[uid_str]
        if uid_str in self.by_stem:
            return self.by_stem[uid_str]
        if uid_str in self.by_uid:
            return self.by_uid[uid_str]
        if uid in self.by_uid:
            return self.by_uid[uid]

        # 3. Suffix match across stems or IDs
        for key, res in self.by_stem.items():
            if key.endswith(f"_{uid_str}") or key == uid_str:
                return res
        for key, res in self.by_id.items():
            if key.endswith(f"_{uid_str}") or key == uid_str:
                return res

        return None

    def __len__(self) -> int:
        return len(self.by_id)


def load_output_index(
    outputs_dir: Path,
    cache_path: Path | None = None,
) -> OutputIndex:
    """Load all ClipResult objects from outputs/<stem>.json and correlate with metadata cache."""
    index = OutputIndex()

    # Load cache if available to pre-populate stem/uid cross-mappings
    cache_data: dict[str, dict] = {}
    if cache_path and cache_path.exists():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            log.info("Loaded %d entries from scraped metadata cache: %s", len(cache_data), cache_path)
        except Exception as e:
            log.warning("Could not parse scraped metadata cache %s: %s", cache_path, e)

    if not outputs_dir.exists():
        log.warning("Outputs directory %s does not exist", outputs_dir)
        return index

    for p in sorted(outputs_dir.glob("*.json")):
        if p.name in ("metrics_cache.json", "dataset_manifest.json", "scraped_metadata_cache.json"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "sentences" not in data:
                continue
            res = ClipResult.model_validate(data)
            index.add(p.stem, res)
        except Exception as e:
            log.debug("Skipping unparseable output %s: %s", p.name, e)

    # Cross-link cache mappings
    for cache_key, item in cache_data.items():
        if not isinstance(item, dict):
            continue
        uid = item.get("uid")
        ds = item.get("dataset_id")
        key_stem = Path(cache_key).stem
        # If cache key matched an existing output
        matched_res = index.by_stem.get(key_stem) or index.by_id.get(key_stem) or index.by_uid.get(key_stem)
        if matched_res and uid is not None and uid != "":
            index.by_uid[str(uid)] = matched_res
            index.by_uid[uid] = matched_res
            if ds:
                index.by_dataset_and_uid[(str(ds), str(uid))] = matched_res
                index.by_dataset_and_uid[(str(ds), uid)] = matched_res

    log.info("Indexed %d clip results from %s", len(index), outputs_dir)
    return index


def merge_parquet_table(
    table: pa.Table,
    output_index: OutputIndex,
    aligner_model: str = DEFAULT_ALIGNER_MODEL,
    asr_model: str = DEFAULT_ASR_MODEL,
    review_status: str = DEFAULT_REVIEW_STATUS,
) -> tuple[pa.Table, int]:
    """Enrich a PyArrow table with Phase 1 & 2 outputs matching rows by uid or clip_stem.
    
    Preserves all other 130+ columns with 100% fidelity.
    Returns (updated_table, matched_count).
    """
    n_rows = len(table)
    if n_rows == 0:
        return table, 0

    col_names = set(table.column_names)

    # Extract existing arrays (or initialize lists)
    def get_existing(col_name: str, default: Any) -> list:
        if col_name in col_names:
            return table[col_name].to_pylist()
        return [default] * n_rows

    uids = get_existing("uid", None)
    dataset_ids = get_existing("dataset_id", None)

    col_sentences_json = get_existing("sentences_json", None)
    col_hi_words_json = get_existing("hi_words_json", None)
    col_asr_transcript = get_existing("asr_transcript", None)
    col_aligner_model = get_existing("aligner_model", None)
    col_asr_model = get_existing("asr_model", None)
    col_punct_applied = get_existing("punct_applied", False)
    col_final_record_id = get_existing("final_record_id", None)
    col_final_audio_path = get_existing("final_audio_path", None)
    col_review_status = get_existing("review_status", None)
    col_translation_method = get_existing("translation_method", None)

    # Check for possible English translation columns in original parquet
    translation_cols = [c for c in ("en_translation", "upstream_en_translation", "translation") if c in col_names]
    col_translations = {c: table[c].to_pylist() for c in translation_cols}

    matched_count = 0
    for i in range(n_rows):
        uid = uids[i]
        ds = dataset_ids[i]
        res = output_index.find_match(uid, ds)
        if res is not None:
            matched_count += 1
            col_sentences_json[i] = json.dumps([s.model_dump() for s in res.sentences], ensure_ascii=False)
            col_hi_words_json[i] = json.dumps([w.model_dump() for w in res.hi_words], ensure_ascii=False)
            col_asr_transcript[i] = " ".join(s.hi_text for s in res.sentences).strip()
            col_aligner_model[i] = aligner_model
            col_asr_model[i] = asr_model
            col_punct_applied[i] = True
            col_final_record_id[i] = res.id
            col_final_audio_path[i] = f"audio/{res.id}.wav"
            col_review_status[i] = review_status
            if getattr(res, "translation_method", None):
                col_translation_method[i] = res.translation_method

            en_full = " ".join(s.en_text for s in res.sentences if s.en_text).strip()
            if en_full:
                for c in translation_cols:
                    col_translations[c][i] = en_full

    # Build updated columns preserving field types; append columns even if matched_count == 0
    # to guarantee 100% PyArrow schema consistency across all parquet shards
    field_updates = {
        "sentences_json": (col_sentences_json, pa.string()),
        "hi_words_json": (col_hi_words_json, pa.string()),
        "asr_transcript": (col_asr_transcript, pa.string()),
        "aligner_model": (col_aligner_model, pa.string()),
        "asr_model": (col_asr_model, pa.string()),
        "punct_applied": (col_punct_applied, pa.bool_()),
        "final_record_id": (col_final_record_id, pa.string()),
        "final_audio_path": (col_final_audio_path, pa.string()),
        "review_status": (col_review_status, pa.string()),
        "translation_method": (col_translation_method, pa.string()),
    }
    for c in translation_cols:
        field_updates[c] = (col_translations[c], pa.string())

    updated_table = table
    for name, (vals, default_type) in field_updates.items():
        if name in updated_table.column_names:
            idx = updated_table.schema.get_field_index(name)
            target_type = updated_table.schema.field(idx).type
            arr = pa.array(vals, type=target_type)
            updated_table = updated_table.set_column(idx, name, arr)
        else:
            arr = pa.array(vals, type=default_type)
            updated_table = updated_table.append_column(name, arr)

    return updated_table, matched_count


def discover_parquet_files(
    local_dir: Path | None = None,
    hf_repo: str | None = DEFAULT_HF_REPO,
    token: str | None = None,
    subsets: list[str] | None = None,
    limit_files: int | None = None,
) -> list[tuple[str, Path, str]]:
    """Find parquet files locally or download from Hugging Face repo.
    
    Returns list of (subset, local_file_path, repo_relpath).
    """
    found: list[tuple[str, Path, str]] = []

    # 1. Search local directory if provided
    search_dirs = []
    if local_dir and local_dir.exists():
        search_dirs.append(local_dir)
    for cand in (
        Path("data/scraped_parquet"),
        Path("data/parquet"),
        Path("data"),
        Path("../data"),
    ):
        if cand.exists() and cand not in search_dirs:
            search_dirs.append(cand)

    for sdir in search_dirs:
        for p in sdir.rglob("*.parquet"):
            rel_parts = p.relative_to(sdir).parts
            if not rel_parts:
                continue
            subset = rel_parts[0] if len(rel_parts) > 1 else p.stem.replace(".parquet", "")
            if subsets and subset not in subsets:
                continue
            rel_path = p.relative_to(sdir).as_posix()
            found.append((subset, p, rel_path))

    if found:
        log.info("Found %d local parquet file(s)", len(found))
        if limit_files:
            found = found[:limit_files]
        return found

    # 2. Download from Hugging Face if no local files found
    if hf_repo:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=token)
        try:
            info = api.repo_info(hf_repo, repo_type="dataset")
            sha = getattr(info, "sha", None)
            repo_files = api.list_repo_files(hf_repo, repo_type="dataset", revision=sha)
            parquet_files = [f for f in repo_files if f.endswith(".parquet")]
            log.info("Found %d parquet file(s) in %s", len(parquet_files), hf_repo)

            target_files = []
            for f in parquet_files:
                parts = f.split("/")
                subset = parts[1] if len(parts) >= 2 else parts[0].replace(".parquet", "")
                if subsets and subset not in subsets:
                    continue
                target_files.append((subset, f))

            if limit_files:
                target_files = target_files[:limit_files]

            for subset, rel_path in target_files:
                local_path = Path(
                    hf_hub_download(
                        repo_id=hf_repo,
                        filename=rel_path,
                        repo_type="dataset",
                        revision=sha,
                        token=token,
                    )
                )
                found.append((subset, local_path, rel_path))
        except Exception as e:
            log.error("Could not fetch parquet files from HF repo %s: %s", hf_repo, e)

    return found


def update_metadata_cache(
    cache_path: Path,
    output_index: OutputIndex,
    aligner_model: str = DEFAULT_ALIGNER_MODEL,
    asr_model: str = DEFAULT_ASR_MODEL,
    review_status: str = DEFAULT_REVIEW_STATUS,
) -> int:
    """Optionally update data/scraped_metadata_cache.json with Phase 1 & 2 outputs."""
    if not cache_path.exists():
        return 0
    try:
        cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning("Could not read cache %s: %s", cache_path, e)
        return 0

    updated = 0
    for k, item in cache_data.items():
        if not isinstance(item, dict):
            continue
        uid = item.get("uid")
        ds = item.get("dataset_id")
        res = output_index.find_match(uid, ds) or output_index.find_match(Path(k).stem, ds)
        if res:
            item["sentences_json"] = json.dumps([s.model_dump() for s in res.sentences], ensure_ascii=False)
            item["hi_words_json"] = json.dumps([w.model_dump() for w in res.hi_words], ensure_ascii=False)
            item["asr_transcript"] = " ".join(s.hi_text for s in res.sentences).strip()
            item["aligner_model"] = aligner_model
            item["asr_model"] = asr_model
            item["punct_applied"] = True
            item["final_record_id"] = res.id
            item["final_audio_path"] = f"audio/{res.id}.wav"
            item["review_status"] = review_status
            if getattr(res, "translation_method", None):
                item["translation_method"] = res.translation_method
            en_full = " ".join(s.en_text for s in res.sentences if s.en_text).strip()
            if en_full:
                for c in ("en_translation", "upstream_en_translation", "translation"):
                    if c in item:
                        item[c] = en_full
            updated += 1

    cache_path.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Updated %d entries in metadata cache %s", updated, cache_path)
    return updated


def merge_scraped_dataset(
    outputs_dir: Path = Path("outputs"),
    dest_dir: Path = Path("dataset/parquet"),
    parquet_dir: Path | None = None,
    hf_repo: str = DEFAULT_HF_REPO,
    token: str | None = None,
    cache_path: Path = Path("data/scraped_metadata_cache.json"),
    subsets: list[str] | None = None,
    limit_files: int | None = None,
    aligner_model: str = DEFAULT_ALIGNER_MODEL,
    asr_model: str = DEFAULT_ASR_MODEL,
    review_status: str = DEFAULT_REVIEW_STATUS,
    update_cache: bool = True,
) -> dict[str, Any]:
    """Execute full merge pipeline from Bill-Cipher outputs to enriched Parquet files."""
    token = resolve_hf_token(token)
    output_index = load_output_index(outputs_dir, cache_path)

    if update_cache and cache_path.exists():
        update_metadata_cache(cache_path, output_index, aligner_model, asr_model, review_status)

    parquet_files = discover_parquet_files(
        local_dir=parquet_dir,
        hf_repo=hf_repo,
        token=token,
        subsets=subsets,
        limit_files=limit_files,
    )

    if not parquet_files:
        log.warning("No parquet files found to merge.")
        return {"total_files": 0, "total_rows": 0, "total_enriched": 0}

    dest_dir.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    total_enriched = 0
    files_processed = 0

    for subset, src_path, rel_path in parquet_files:
        try:
            table = pq.read_table(src_path)
            total_rows += len(table)

            updated_table, n_matched = merge_parquet_table(
                table,
                output_index,
                aligner_model=aligner_model,
                asr_model=asr_model,
                review_status=review_status,
            )
            total_enriched += n_matched

            # Determine clean destination path
            # If rel_path starts with data/, keep subdirectory structure under dest_dir
            clean_rel = rel_path
            if clean_rel.startswith("data/"):
                clean_rel = clean_rel[len("data/"):]
            elif clean_rel.startswith("metadata/"):
                clean_rel = clean_rel

            out_file = dest_dir / clean_rel
            out_file.parent.mkdir(parents=True, exist_ok=True)

            pq.write_table(updated_table, out_file)
            files_processed += 1
            log.info(
                "Wrote enriched parquet [%d/%d]: %s (%d rows, %d enriched)",
                files_processed, len(parquet_files), out_file, len(updated_table), n_matched,
            )

            del table, updated_table
            if files_processed % 5 == 0:
                import gc
                gc.collect()
        except Exception as e:
            log.error("Failed processing %s: %s", src_path, e)

    log.info(
        "=== Merge Complete: %d files processed, %d total rows, %d enriched rows ===",
        files_processed, total_rows, total_enriched,
    )
    return {
        "total_files": files_processed,
        "total_rows": total_rows,
        "total_enriched": total_enriched,
        "output_index_size": len(output_index),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=Path("outputs"), help="dir containing <stem>.json")
    ap.add_argument("--dest", type=Path, default=Path("dataset/parquet"), help="output dir for enriched parquets")
    ap.add_argument("--parquet-dir", type=Path, help="source parquet dir on local disk (optional)")
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HF source dataset repository")
    ap.add_argument("--token", help="Hugging Face API token")
    ap.add_argument("--cache", type=Path, default=Path("data/scraped_metadata_cache.json"), help="metadata cache path")
    ap.add_argument("--subset", action="append", dest="subsets", help="subsets to process (repeatable)")
    ap.add_argument("--limit-files", type=int, help="limit number of parquet files processed")
    ap.add_argument("--aligner-model", default=DEFAULT_ALIGNER_MODEL)
    ap.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    ap.add_argument("--review-status", default=DEFAULT_REVIEW_STATUS)
    ap.add_argument("--no-cache-update", action="store_true", help="do not write updates to scraped_metadata_cache.json")
    args = ap.parse_args()

    res = merge_scraped_dataset(
        outputs_dir=args.outputs,
        dest_dir=args.dest,
        parquet_dir=args.parquet_dir,
        hf_repo=args.hf_repo,
        token=args.token,
        cache_path=args.cache,
        subsets=args.subsets,
        limit_files=args.limit_files,
        aligner_model=args.aligner_model,
        asr_model=args.asr_model,
        review_status=args.review_status,
        update_cache=not args.no_cache_update,
    )
    return 0 if res["total_files"] >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
