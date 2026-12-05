"""Upload the finished run to a private Hugging Face dataset repo.

Builds dataset/manifest.jsonl (via export_manual_dataset / export_scraped_dataset / export_manifest) and dataset/metrics.csv
(one row per exported clip), creates the repo if needed (private), and uploads
the manifest, the browsable CSVs/JSONs, the 24kHz audio, the metrics, and the enriched tables in one commit.
The commit hash (the revision Sarvam needs) is printed and saved to dataset/hf_revision.txt.

Target repos:
- configured with `$HF_OUTPUT_REPO` (or `--repo`); default `organization/output-dataset`

usage: uv run python -m scripts.push_to_hf [--repo owner/name] [--token TOKEN] [--source-type {auto,manual,scraped,standard}] [--manifest MANIFEST] [--cache CACHE]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()
for env_cand in (Path(".env"), Path("../.env"), Path("Bill-Cipher/.env")):
    if env_cand.exists():
        load_dotenv(env_cand)

from scripts.export_manifest import load_references
from src.metrics import COLUMNS, compute_all, summarize

DEFAULT_REPO = os.getenv("HF_OUTPUT_REPO", "organization/output-dataset")

log = logging.getLogger("push_to_hf")


def resolve_hf_token(cli_token: str | None = None, repo: str | None = None) -> str | None:
    """Resolve Hugging Face write token for pushing to destination repo.

    Priority:
    1. Explicit CLI token (--token)
    2. HF_WRITE_TOKEN environment variable
    3. HF_TOKEN environment variable (if non-placeholder)
    4. huggingface_hub cached credentials
    """
    if cli_token:
        return cli_token
    token = os.getenv("HF_WRITE_TOKEN") or os.getenv("HF_TOKEN")
    if token and not token.startswith("hf_your_token"):
        return token

    try:
        from huggingface_hub import get_token
        t = get_token()
        if t:
            return t
    except Exception:
        pass

    return None


def build_metrics(
    outputs: Path,
    dest: Path,
    only_ids: set[str] | None = None,
    manifest_path: Path | None = None,
) -> int:
    ref_manifest = manifest_path or Path("data/dataset_manifest.json")
    refs = load_references(ref_manifest)
    rows = compute_all(outputs, refs, outputs / "metrics_cache.json")
    if only_ids is not None:
        rows = [r for r in rows if r.get("id") in only_ids]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (dest.parent / "metrics_summary.json").write_text(
        json.dumps(summarize(rows), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return len(rows)


def detect_source_type(
    outputs: Path,
    cache: Path | None = None,
    source_type: str = "auto",
) -> str:
    """Infer whether this is a manual, scraped, or standard dataset export."""
    if source_type != "auto":
        return source_type

    if cache:
        c_str = str(cache).lower()
        if "voices_store" in c_str or "manual" in c_str:
            return "manual"
        if "scraped" in c_str:
            return "scraped"

    # Check relative to outputs directory hierarchy
    for cand in (
        outputs / "voices_store_cache.json",
        outputs.parent / "data/manual/voices_store_cache.json",
        outputs.parent / "voices_store_cache.json",
        outputs.parent / "data/voices_store_cache.json",
    ):
        if cand.exists():
            return "manual"

    for cand in (
        outputs / "scraped_metadata_cache.json",
        outputs.parent / "data/scraped_metadata_cache.json",
        outputs.parent / "scraped_metadata_cache.json",
    ):
        if cand.exists():
            return "scraped"

    # If outputs is the default "outputs" path, check top-level data/
    if outputs in (Path("outputs"), Path("outputs/manual")):
        if (
            Path("data/manual/voices_store_cache.json").exists()
            or Path("data/voices_store_cache.json").exists()
        ):
            return "manual"
        if Path("data/scraped_metadata_cache.json").exists():
            return "scraped"

    return "standard"


def push(
    repo: str,
    outputs: Path,
    dest: Path,
    with_audio: bool = True,
    with_metrics: bool = True,
    with_parquet: bool = True,
    token: str | None = None,
    allow_no_translation: bool = True,
    merge_parquet_first: bool = False,
    parquet_dir: Path | None = None,
    source_type: str = "auto",
    manifest: Path | None = None,
    cache: Path | None = None,
) -> str:
    """Export manifest, enrich parquet (if requested), and upload to HF dataset repo in ONE commit."""
    resolved_token = resolve_hf_token(token, repo=repo)
    st = detect_source_type(outputs, cache=cache, source_type=source_type)

    # Optional pre-step: merge parquet files if requested (for scraped sources)
    if merge_parquet_first and st == "scraped":
        log.info("Running merge_scraped_parquet before push...")
        try:
            from scripts.merge_scraped_parquet import merge_scraped_dataset
            merge_scraped_dataset(
                outputs_dir=outputs,
                dest_dir=dest / "parquet",
                parquet_dir=parquet_dir,
            )
        except Exception as e:
            log.warning("merge_scraped_parquet failed: %s", e)

    # Select and run exporter
    if st == "manual":
        exporter = "scripts.export_manual_dataset"
        cmd = [sys.executable, "-m", exporter, "--outputs", str(outputs), "--dest", str(dest)]
        if cache:
            cmd.extend(["--cache", str(cache)])
        elif (outputs.parent / "data/manual/voices_store_cache.json").exists():
            cmd.extend(["--cache", str(outputs.parent / "data/manual/voices_store_cache.json")])
        elif Path("data/manual/voices_store_cache.json").exists():
            cmd.extend(["--cache", "data/manual/voices_store_cache.json"])

        if manifest:
            cmd.extend(["--manifest", str(manifest)])
        elif (outputs.parent / "data/manual/dataset_manifest.json").exists():
            cmd.extend(["--manifest", str(outputs.parent / "data/manual/dataset_manifest.json")])
        elif Path("data/manual/dataset_manifest.json").exists():
            cmd.extend(["--manifest", "data/manual/dataset_manifest.json"])

        if allow_no_translation:
            cmd.append("--allow-no-translation")
        else:
            cmd.append("--require-translation")
    elif st == "scraped":
        exporter = "scripts.export_scraped_dataset"
        cmd = [sys.executable, "-m", exporter, "--outputs", str(outputs), "--dest", str(dest)]
        if cache:
            cmd.extend(["--cache", str(cache)])
        if manifest:
            cmd.extend(["--manifest-cache", str(manifest)])
        if allow_no_translation:
            cmd.append("--allow-no-translation")
    else:
        exporter = "scripts.export_manifest"
        cmd = [sys.executable, "-m", exporter, "--outputs", str(outputs), "--dest", str(dest)]
        if allow_no_translation:
            cmd.append("--allow-no-translation")

    log.info("Running exporter: %s", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"{exporter} failed with exit code {r.returncode}")

    manifest_file = dest / "manifest.jsonl"
    ids = set()
    if manifest_file.exists():
        ids = {
            json.loads(line)["id"]
            for line in manifest_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    # Define upload patterns based on layout
    if st == "manual":
        patterns = [
            "manifest.jsonl",
            "metadata.csv",
            "README.md",
            "excluded.json",
            "data/*.csv",
            "json/**/*.json",
            "meta/**/*.json",
            "annotations/**/*.json",
            "provenance/*",
        ]
        if with_audio:
            patterns.append("audio/**/*.wav")
            patterns.append("source_audio/public/**/*.wav")
        if with_metrics and ids:
            try:
                ref_m = manifest
                if not ref_m:
                    if (outputs.parent / "data/manual/dataset_manifest.json").exists():
                        ref_m = outputs.parent / "data/manual/dataset_manifest.json"
                    elif Path("data/manual/dataset_manifest.json").exists():
                        ref_m = Path("data/manual/dataset_manifest.json")
                n = build_metrics(outputs, dest / "metrics.csv", ids, manifest_path=ref_m)
                log.info("metrics.csv: %d rows", n)
                patterns.extend(["metrics.csv", "metrics_summary.json"])
                # Re-finalize artifact hashes to include metrics
                try:
                    from scripts.export_manual_dataset import finalize_artifact_hashes
                    finalize_artifact_hashes(dest)
                except Exception as e:
                    log.warning("Could not finalize artifact_hashes.csv after metrics: %s", e)
            except Exception as e:
                log.warning("Could not build metrics: %s", e)

        delete_patterns = ["audio/**/*.wav"] if with_audio else None
        commit_msg = (
            f"Bill-Cipher manual dataset: {len(ids)} records, CSVs, JSONs, 24kHz audio, provenance"
        )
    else:
        # Standard or Scraped deliverable patterns
        patterns = [
            "manifest.jsonl",
            "data/*.csv",
            "json/**/*.json",
        ]
        if with_audio:
            patterns.append("source_audio/public/**/*.wav")
            patterns.append("audio/*.wav")
        if with_metrics and ids:
            try:
                n = build_metrics(outputs, dest / "metrics.csv", ids, manifest_path=manifest)
                log.info("metrics.csv: %d rows", n)
                patterns.extend(["metrics.csv", "metrics_summary.json"])
            except Exception as e:
                log.warning("Could not build metrics: %s", e)
        if with_parquet:
            patterns.append("parquet/**/*.parquet")
            patterns.append("parquet/*.parquet")

        delete_patterns = ["source_audio/public/**/*.wav", "audio/*.wav"] if with_audio else None
        commit_msg = f"Bill-Cipher Phase 1 & 2 dataset: {len(ids)} records, CSVs, JSONs, 24kHz audio"

    api = HfApi(token=resolved_token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    try:
        info = api.dataset_info(repo)
        if not info.private:
            raise RuntimeError(f"{repo} is public; refusing to upload (the dataset must stay private)")
    except Exception as e:
        if "is public" in str(e):
            raise
        log.warning("Could not check dataset privacy status: %s", e)

    commit = api.upload_folder(
        folder_path=str(dest),
        repo_id=repo,
        repo_type="dataset",
        allow_patterns=patterns,
        delete_patterns=delete_patterns,
        commit_message=commit_msg,
    )
    revision = commit.oid
    (dest / "hf_revision.txt").write_text(f"https://huggingface.co/datasets/{repo}\n{revision}\n", encoding="utf-8")
    log.info("Uploaded to https://huggingface.co/datasets/%s (private) at revision %s", repo, revision)
    return revision


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.getenv("HF_OUTPUT_REPO", DEFAULT_REPO))
    ap.add_argument("--token", help="Hugging Face write token")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--dest", type=Path, default=Path("dataset"))
    ap.add_argument(
        "--source-type",
        choices=["auto", "manual", "scraped", "standard"],
        default="auto",
        help="type of source dataset (default: auto)",
    )
    ap.add_argument("--manifest", type=Path, help="path to dataset_manifest.json")
    ap.add_argument("--cache", type=Path, help="path to metadata cache file")
    ap.add_argument("--no-audio", action="store_true", help="upload only manifest and parquets (without audio)")
    ap.add_argument("--no-metrics", action="store_true", help="do not upload metrics.csv / metrics_summary.json")
    ap.add_argument("--no-parquet", action="store_true", help="do not upload enriched parquet tables")
    ap.add_argument("--merge-parquet", action="store_true", help="merge Phase 1 & 2 outputs into parquet before push")
    ap.add_argument("--parquet-dir", type=Path, help="source parquet directory for --merge-parquet")
    ap.add_argument(
        "--allow-no-translation",
        action="store_true",
        default=True,
        help="allow records without English translation",
    )
    ap.add_argument(
        "--require-translation",
        dest="allow_no_translation",
        action="store_false",
        help="fail manifest export if English translation is missing",
    )
    a = ap.parse_args()

    push(
        a.repo,
        a.outputs,
        a.dest,
        with_audio=not a.no_audio,
        with_metrics=not a.no_metrics,
        with_parquet=not a.no_parquet,
        token=a.token,
        allow_no_translation=a.allow_no_translation,
        merge_parquet_first=a.merge_parquet,
        parquet_dir=a.parquet_dir,
        source_type=a.source_type,
        manifest=a.manifest,
        cache=a.cache,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
