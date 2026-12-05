"""End-to-end data preparation, MFA alignment, and Hub upload."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

from .env import Tokens
from .mfa import MfaError, MfaRunner
from .normalize import normalize_text, word_list


def _default_work_dir() -> Path:
    local_ssd = Path("/mnt/localssd")
    if local_ssd.is_dir():
        return local_ssd / os.environ.get("USER", "unknown") / "mfa_work"
    return Path.home() / "mfa_work"


@dataclass(frozen=True)
class Config:
    audio_repo: str = "samplergugu/sarvam-checkpoint-ft-pairs"
    audio_root: str = "english_head_trimmed"
    text_repo: str = "team2-2-59/sarvam-midterm-dataset"
    text_revision: str = "790f4d34b0b22a5c30996c85b141548e42b55512"
    text_dir: str = "english_target_audio_silence_corrected/_meta_alignments"
    out_prefix: str = "mfa_alignments"
    mfa_model: str = "english_us_arpa"
    work_dir: Path = _default_work_dir()
    output_dir: Path = Path.home() / "mfa_runs"
    mfa_env: Path = Path.home() / "venvs" / "mfa"
    mfa_root: Path = Path.home() / ".mfa"
    jobs: int = 4
    parts: tuple[str, ...] | None = None
    max_clips: int | None = None
    overwrite: bool = False
    upload: bool = True
    prepare_only: bool = False
    validate_only: bool = False
    allow_missing_words: bool = False


@dataclass
class Dataset:
    clip_path: dict[str, str]
    part_of: dict[str, str]
    en_text: dict[str, str]
    normalized: dict[str, str]
    all_parts: tuple[str, ...]
    audio_revision: str
    text_revision: str


def _api(token: str) -> HfApi:
    return HfApi(token=token)


def _role(who: Mapping[str, Any]) -> str | None:
    try:
        return who["auth"]["accessToken"]["role"]
    except (KeyError, TypeError):
        return None


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield value


def _part_number(part: str) -> int:
    match = re.search(r"(\d+)$", part)
    if not match:
        raise ValueError(f"Invalid part name: {part!r}")
    return int(match.group(1))


class Pipeline:
    def __init__(self, config: Config, tokens: Tokens):
        self.config = config
        self.tokens = tokens
        self.audio_api = _api(tokens.audio)
        self.text_api = _api(tokens.text)

    # ------------------------------------------------------------------
    # preparation and validation
    # ------------------------------------------------------------------
    def prepare(self) -> Dataset:
        cfg = self.config
        who = self.text_api.whoami()
        text_user = who.get("name")
        who = self.audio_api.whoami()
        audio_user = who.get("name")
        if _role(who) != "write":
            raise PermissionError(
                f"HF_TOKEN2 must be a write token; account {audio_user!r} has "
                f"role {_role(who)!r}."
            )
        print(f"Tokens: text={text_user!r}, audio={audio_user!r} (values hidden)")

        audio_info = self.audio_api.dataset_info(cfg.audio_repo)
        audio_revision = audio_info.sha
        repo_files = self.audio_api.list_repo_files(
            cfg.audio_repo, repo_type="dataset", revision=audio_revision
        )
        repo_set = set(repo_files)
        print(
            f"Audio repo {cfg.audio_repo}@{audio_revision[:12]} "
            f"private={audio_info.private} files={len(repo_set)}"
        )

        text_info = self.text_api.dataset_info(
            cfg.text_repo, revision=cfg.text_revision
        )
        text_revision = text_info.sha
        if text_revision != cfg.text_revision:
            raise ValueError(
                f"Requested text revision {cfg.text_revision} resolved to {text_revision}"
            )

        cfg.work_dir.mkdir(parents=True, exist_ok=True)
        plan_path = hf_hub_download(
            cfg.audio_repo,
            "trim_plan.jsonl",
            repo_type="dataset",
            revision=audio_revision,
            token=self.tokens.audio,
            local_dir=str(cfg.work_dir / "meta"),
        )
        plan: dict[str, str] = {}
        for row in _read_jsonl(Path(plan_path)):
            record_id = row.get("id")
            destination = row.get("dst_path")
            if not isinstance(record_id, str) or not isinstance(destination, str):
                raise ValueError("trim_plan.jsonl row is missing id/dst_path")
            if record_id in plan:
                raise ValueError(f"Duplicate trim_plan id: {record_id}")
            if destination not in repo_set:
                raise ValueError(
                    f"trim_plan destination is absent from audio repo: {destination}"
                )
            plan[record_id] = destination

        clip_path: dict[str, str] = {}
        for filename in repo_files:
            if not (
                filename.startswith(cfg.audio_root + "/part_")
                and filename.endswith(".wav")
            ):
                continue
            record_id = Path(filename).stem
            if record_id in clip_path:
                raise ValueError(f"Duplicate audio id: {record_id}")
            clip_path[record_id] = filename
        if set(clip_path) != set(plan):
            missing = sorted(set(plan) - set(clip_path))
            extra = sorted(set(clip_path) - set(plan))
            raise ValueError(
                "trim_plan/audio file mismatch: "
                f"missing={len(missing)} extra={len(extra)} "
                f"examples={missing[:3]} / {extra[:3]}"
            )

        text_local = snapshot_download(
            repo_id=cfg.text_repo,
            repo_type="dataset",
            revision=text_revision,
            token=self.tokens.text,
            local_dir=str(cfg.work_dir / "text"),
            allow_patterns=[f"{cfg.text_dir}/*.jsonl"],
        )
        en_text: dict[str, str] = {}
        for path in sorted((Path(text_local) / cfg.text_dir).glob("*.jsonl")):
            for row in _read_jsonl(path):
                record_id = row.get("id")
                text = row.get("en_text")
                if not isinstance(record_id, str) or not isinstance(text, str):
                    continue
                previous = en_text.get(record_id)
                if previous is not None and previous != text:
                    raise ValueError(f"Conflicting en_text for id {record_id!r}")
                en_text[record_id] = text

        missing_text = [record_id for record_id in clip_path if not en_text.get(record_id, "").strip()]
        if missing_text:
            raise ValueError(
                f"{len(missing_text)} audio clips have no nonempty en_text; "
                f"examples={missing_text[:5]}"
            )
        normalized = {record_id: normalize_text(en_text[record_id]) for record_id in clip_path}
        empty = [record_id for record_id, text in normalized.items() if not text]
        if empty:
            raise ValueError(f"Empty normalized transcript IDs: {empty[:5]}")

        part_of = {record_id: filename.split("/")[1] for record_id, filename in clip_path.items()}
        all_parts = tuple(sorted(set(part_of.values()), key=_part_number))
        print(
            f"Joined {len(clip_path)} clips across {len(all_parts)} parts; "
            f"text revision {text_revision[:12]}"
        )
        return Dataset(
            clip_path=clip_path,
            part_of=part_of,
            en_text=en_text,
            normalized=normalized,
            all_parts=all_parts,
            audio_revision=audio_revision,
            text_revision=text_revision,
        )

    def selected_parts(self, data: Dataset) -> tuple[str, ...]:
        if self.config.parts is None:
            return data.all_parts
        wanted = set(self.config.parts)
        unknown = sorted(wanted - set(data.all_parts))
        if unknown:
            raise ValueError(f"Unknown requested parts: {unknown}; available={data.all_parts}")
        return tuple(part for part in data.all_parts if part in wanted)

    # ------------------------------------------------------------------
    # Hub helpers
    # ------------------------------------------------------------------
    def remote_files(self) -> set[str]:
        return set(
            self.audio_api.list_repo_files(
                self.config.audio_repo, repo_type="dataset"
            )
        )

    def commit(self, operations: list[CommitOperationAdd], message: str) -> Any:
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                return self.audio_api.create_commit(
                    repo_id=self.config.audio_repo,
                    repo_type="dataset",
                    operations=operations,
                    commit_message=message,
                )
            except Exception as exc:  # transient 429/5xx and commit races
                last_error = exc
                print(f"commit retry {attempt + 1}/6: {type(exc).__name__}")
                time.sleep(min(30 * (attempt + 1), 120))
        raise RuntimeError(f"Hub commit failed: {message}") from last_error

    def upload_file(self, path_in_repo: str, local_path: Path, message: str) -> None:
        if not self.config.upload:
            return
        if self.config.max_clips:
            print("MAX_CLIPS set: skipping upload")
            return
        if path_in_repo in self.remote_files() and not self.config.overwrite:
            print(f"remote already has {path_in_repo}; skipping")
            return
        self.commit([CommitOperationAdd(path_in_repo, str(local_path))], message)
        print(f"uploaded {path_in_repo}")

    # ------------------------------------------------------------------
    # dictionary and alignment
    # ------------------------------------------------------------------
    def _dict_ok(self, path: Path, vocab: set[str]) -> bool:
        if not path.is_file():
            return False
        words: set[str] = set()
        try:
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    if line.strip() and "\t" in line:
                        words.add(line.split("\t", 1)[0])
        except OSError:
            return False
        return vocab <= words

    def prepare_dictionary(self, data: Dataset) -> tuple[Path, MfaRunner]:
        cfg = self.config
        cfg.work_dir.mkdir(parents=True, exist_ok=True)
        vocab = {word for text in data.normalized.values() for word in text.split()}
        dict_name = f"g2p_{cfg.mfa_model}.dict"
        remote_dict = f"{cfg.out_prefix}/{dict_name}"
        local_dict = cfg.work_dir / dict_name
        remote = self.remote_files()
        if remote_dict in remote and not cfg.overwrite:
            downloaded = hf_hub_download(
                cfg.audio_repo,
                remote_dict,
                repo_type="dataset",
                token=self.tokens.audio,
                local_dir=str(cfg.work_dir / "remote_dict"),
            )
            shutil.copyfile(downloaded, local_dict)
            if not self._dict_ok(local_dict, vocab):
                raise RuntimeError(
                    f"Remote {remote_dict} does not cover the transcript vocabulary; "
                    "rerun with --overwrite to regenerate it."
                )
        if not self._dict_ok(local_dict, vocab):
            runner = MfaRunner(
                env_dir=cfg.mfa_env,
                root_dir=cfg.mfa_root,
                work_dir=cfg.work_dir,
                jobs=cfg.jobs,
                acoustic_model=cfg.mfa_model,
                g2p_model=cfg.mfa_model,
            )
            runner.download_models()
            wordlist = cfg.work_dir / "wordlist.txt"
            wordlist.write_text("\n".join(sorted(vocab)) + "\n", encoding="utf-8")
            print(f"Generating G2P dictionary for {len(vocab)} words ...")
            runner.make_dictionary(wordlist, local_dict)
            if not self._dict_ok(local_dict, vocab):
                raise RuntimeError("G2P dictionary is missing transcript words")
            if remote_dict in remote and cfg.overwrite:
                print(f"overwriting remote dictionary {remote_dict}")
            self.upload_file(
                remote_dict,
                local_dict,
                f"Add MFA G2P dictionary ({cfg.mfa_model})",
            )
        else:
            runner = MfaRunner(
                env_dir=cfg.mfa_env,
                root_dir=cfg.mfa_root,
                work_dir=cfg.work_dir,
                jobs=cfg.jobs,
                acoustic_model=cfg.mfa_model,
                g2p_model=cfg.mfa_model,
            )
        lex: set[str] = set()
        with local_dict.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip() and "\t" in line:
                    lex.add(line.split("\t", 1)[0])
        missing = sorted(vocab - lex)
        if missing and not cfg.allow_missing_words:
            raise RuntimeError(
                f"G2P dictionary is missing {len(missing)} words: {missing[:20]}"
            )
        print(f"Dictionary ready: {len(lex)} words, {len(missing)} missing")
        return local_dict, runner

    def _download_part(self, data: Dataset, part: str) -> tuple[list[str], Path]:
        cfg = self.config
        ids = sorted(record_id for record_id in data.clip_path if data.part_of[record_id] == part)
        if cfg.max_clips:
            ids = ids[: cfg.max_clips]
        destination = cfg.work_dir / "downloads" / part
        patterns = (
            [data.clip_path[record_id] for record_id in ids]
            if cfg.max_clips
            else [f"{cfg.audio_root}/{part}/*.wav"]
        )
        for attempt in range(5):
            try:
                snapshot_download(
                    repo_id=cfg.audio_repo,
                    repo_type="dataset",
                    revision=data.audio_revision,
                    token=self.tokens.audio,
                    local_dir=str(destination),
                    allow_patterns=patterns,
                    max_workers=min(16, max(2, cfg.jobs * 2)),
                )
                break
            except Exception as exc:
                print(f"[{part}] download retry {attempt + 1}/5: {type(exc).__name__}")
                time.sleep(min(30 * (attempt + 1), 120))
        else:
            raise RuntimeError(f"Could not download {part}")
        missing = [data.clip_path[record_id] for record_id in ids if not (destination / data.clip_path[record_id]).is_file()]
        if missing:
            raise RuntimeError(f"{part}: {len(missing)} downloaded WAVs are missing")
        return ids, destination

    @staticmethod
    def _parse_mfa_json(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tiers = payload.get("tiers", payload)
        if isinstance(tiers, list):
            tiers = {str(item.get("name", index)): item for index, item in enumerate(tiers)}
        if not isinstance(tiers, Mapping):
            raise ValueError(f"Unexpected MFA JSON structure: {path}")
        words: list[dict[str, Any]] = []
        phones: list[dict[str, Any]] = []
        for name, tier in tiers.items():
            if not isinstance(tier, Mapping):
                continue
            lowered = str(name).lower()
            if lowered.endswith("words"):
                target, label_key = words, "word"
            elif lowered.endswith("phones"):
                target, label_key = phones, "phone"
            else:
                continue
            for entry in tier.get("entries", []):
                if isinstance(entry, Mapping):
                    start = entry.get("start", entry.get("begin"))
                    end = entry.get("end")
                    label = entry.get("label", entry.get("text", entry.get(label_key)))
                elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    start, end, label = entry[0], entry[1], entry[2]
                else:
                    continue
                if label in ("", "<eps>", None):
                    continue
                try:
                    start_f, end_f = float(start), float(end)
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(start_f) and math.isfinite(end_f)):
                    continue
                if start_f < 0 or end_f < start_f:
                    continue
                target.append(
                    {
                        label_key: str(label),
                        "start": round(start_f, 3),
                        "end": round(end_f, 3),
                    }
                )
        words.sort(key=lambda item: item["start"])
        phones.sort(key=lambda item: item["start"])
        return words, phones

    @staticmethod
    def _wav_duration(path: Path) -> float:
        import wave

        with wave.open(str(path)) as stream:
            return round(stream.getnframes() / stream.getframerate(), 3)

    def _align_part(
        self,
        runner: MfaRunner,
        data: Dataset,
        part: str,
        ids: list[str],
        download_dir: Path,
    ) -> tuple[list[dict[str, Any]], Counter[str]]:
        cfg = self.config
        corpus = cfg.work_dir / "corpora" / part
        speaker = corpus / "spk"
        shutil.rmtree(corpus, ignore_errors=True)
        speaker.mkdir(parents=True)

        def prepare(record_id: str) -> tuple[str, float | None]:
            source = download_dir / data.clip_path[record_id]
            target = speaker / f"{record_id}.wav"
            result = subprocess.run(
                [
                    str(runner.ffmpeg_bin),
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(target),
                ]
            )
            if result.returncode != 0 or not target.is_file():
                return record_id, None
            (speaker / f"{record_id}.lab").write_text(
                data.normalized[record_id], encoding="utf-8"
            )
            return record_id, self._wav_duration(target)

        workers = min(8, max(1, cfg.jobs * 2), max(1, len(ids)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            durations = dict(pool.map(prepare, ids))
        shutil.rmtree(download_dir, ignore_errors=True)
        prepared = sum(duration is not None for duration in durations.values())
        print(f"[{part}] prepared {prepared}/{len(ids)} clips")

        output = cfg.work_dir / "aligned" / part
        shutil.rmtree(output, ignore_errors=True)
        result = runner.align(corpus, self._dict_path, output, beam=10, retry_beam=40)
        got = {path.stem: path for path in output.rglob("*.json")} if output.is_dir() else {}
        if result.returncode != 0 and not got:
            raise RuntimeError(f"[{part}] mfa align failed")
        failed = [record_id for record_id in ids if durations.get(record_id) and record_id not in got]
        if failed:
            print(f"[{part}] retrying {len(failed)} failures with wider beams")
            retry_corpus = cfg.work_dir / "retry" / part
            retry_speaker = retry_corpus / "spk"
            shutil.rmtree(retry_corpus, ignore_errors=True)
            retry_speaker.mkdir(parents=True)
            for record_id in failed:
                for suffix in (".wav", ".lab"):
                    shutil.copyfile(
                        speaker / f"{record_id}{suffix}",
                        retry_speaker / f"{record_id}{suffix}",
                    )
            retry_output = cfg.work_dir / "aligned_retry" / part
            shutil.rmtree(retry_output, ignore_errors=True)
            runner.align(retry_corpus, self._dict_path, retry_output, beam=100, retry_beam=400)
            if retry_output.is_dir():
                got.update({path.stem: path for path in retry_output.rglob("*.json")})

        rows: list[dict[str, Any]] = []
        stats: Counter[str] = Counter()
        for record_id in ids:
            duration = durations.get(record_id)
            row: dict[str, Any] = {
                "id": record_id,
                "file_name": data.clip_path[record_id],
                "duration": duration,
                "en_text": data.en_text[record_id],
                "normalized_text": data.normalized[record_id],
                "words": [],
                "phones": [],
            }
            if duration is None:
                row["status"] = "decode_error"
            elif record_id not in got:
                row["status"] = "failed"
            else:
                words, phones = self._parse_mfa_json(got[record_id])
                inside = all(
                    0 <= item["start"] <= item["end"] <= duration + 0.05
                    for item in words + phones
                )
                row["words"], row["phones"] = words, phones
                row["status"] = "aligned" if words and inside else "failed"
            row["num_words"] = len(row["words"])
            row["words_match"] = [item["word"] for item in row["words"]] == data.normalized[record_id].split()
            stats[row["status"]] += 1
            rows.append(row)

        for path in (corpus, output, cfg.work_dir / "retry" / part, cfg.work_dir / "aligned_retry" / part):
            shutil.rmtree(path, ignore_errors=True)
        matches = sum(row["words_match"] for row in rows)
        print(f"[{part}] {dict(stats)} | words_match {matches}/{len(rows)}")
        return rows, stats

    # ------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        cfg = self.config
        data = self.prepare()
        if cfg.validate_only:
            print(
                "Validation complete; no MFA models were loaded and no files were changed."
            )
            return {
                "validated": True,
                "clips": len(data.clip_path),
                "parts": list(data.all_parts),
                "audio_revision": data.audio_revision,
                "text_revision": data.text_revision,
            }
        dictionary, runner = self.prepare_dictionary(data)
        self._dict_path = dictionary
        if cfg.prepare_only:
            print("Preparation complete; no alignment or upload was performed.")
            return {"prepared": True, "clips": len(data.clip_path)}

        # The dictionary may already exist remotely, but the acoustic model is
        # still needed for alignment. These downloads are idempotent.
        runner.download_models()
        selected = self.selected_parts(data)
        if cfg.max_clips:
            cfg = replace(cfg, upload=False)
            self.config = cfg
        output_dir = cfg.output_dir / "mfa_alignments"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Selected parts: {selected}")
        remote = self.remote_files()
        todo = [
            part
            for part in selected
            if cfg.overwrite
            or f"{cfg.out_prefix}/{part}.jsonl" not in remote
        ]
        for part in selected:
            if part not in todo:
                print(f"[{part}] already present in repo; skipping")
        if not todo:
            self._write_manifest(data, runner)
            return {"parts": [], "clips": len(data.clip_path), "skipped": list(selected)}

        # Download the next part while MFA works on the current one. This keeps
        # the CPU/ffmpeg stage from waiting on the network without using the GPU.
        with ThreadPoolExecutor(max_workers=1) as downloader:
            next_download = downloader.submit(self._download_part, data, todo[0])
            for index, part in enumerate(todo):
                ids, download_dir = next_download.result()
                if index + 1 < len(todo):
                    next_download = downloader.submit(
                        self._download_part, data, todo[index + 1]
                    )
                rows, stats = self._align_part(runner, data, part, ids, download_dir)
                local = output_dir / f"{part}.jsonl"
                with local.open("w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.upload_file(
                    f"{cfg.out_prefix}/{part}.jsonl",
                    local,
                    f"Add MFA alignments for {cfg.audio_root}/{part} ({dict(stats)})",
                )

        self._write_manifest(data, runner)
        return {
            "audio_revision": data.audio_revision,
            "text_revision": data.text_revision,
            "parts": list(selected),
            "clips": len(data.clip_path),
            "output_dir": str(output_dir),
        }

    def _write_manifest(self, data: Dataset, runner: MfaRunner) -> None:
        cfg = self.config
        if cfg.max_clips or not cfg.upload:
            return
        remote = self.remote_files()
        done = {
            Path(name).stem
            for name in remote
            if name.startswith(cfg.out_prefix + "/part_") and name.endswith(".jsonl")
        }
        if not set(data.all_parts) <= done:
            print(f"Manifest not written; parts in repo: {sorted(done)}")
            return
        counts: Counter[str] = Counter()
        per_part: dict[str, dict[str, int]] = {}
        total_match = 0
        for part in data.all_parts:
            path = hf_hub_download(
                cfg.audio_repo,
                f"{cfg.out_prefix}/{part}.jsonl",
                repo_type="dataset",
                token=self.tokens.audio,
                local_dir=str(cfg.work_dir / "final"),
            )
            rows = list(_read_jsonl(Path(path)))
            expected = {record_id for record_id in data.clip_path if data.part_of[record_id] == part}
            if {row.get("id") for row in rows} != expected:
                raise ValueError(f"{part}: ID set mismatch in uploaded JSONL")
            per_part[part] = {}
            for row in rows:
                status = str(row.get("status"))
                counts[status] += 1
                per_part[part][status] = per_part[part].get(status, 0) + 1
                total_match += bool(row.get("words_match"))
        manifest = {
            "pipeline": "mfa_align_g2p",
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "aligner": {
                "tool": "Montreal Forced Aligner",
                "version": runner.version(),
                "acoustic_model": cfg.mfa_model,
                "g2p_model": cfg.mfa_model,
                "dictionary": f"{cfg.out_prefix}/g2p_{cfg.mfa_model}.dict",
                "flags": "--single_speaker --output_format json --beam 10 --retry_beam 40; failures retried with --beam 100 --retry_beam 400",
                "audio_preprocessing": "resampled to 16 kHz mono for MFA; timestamps are seconds on the original clip timeline",
            },
            "audio": {
                "repo": cfg.audio_repo,
                "revision": data.audio_revision,
                "dir": cfg.audio_root,
            },
            "text": {
                "repo": cfg.text_repo,
                "revision": data.text_revision,
                "dir": cfg.text_dir,
                "field": "en_text",
            },
            "join_key": "id (= WAV file stem); file_name is the exact WAV path in this repo",
            "files": {part: f"{cfg.out_prefix}/{part}.jsonl" for part in data.all_parts},
            "record_schema": {
                "id": "clip id",
                "file_name": "repo path of the WAV",
                "duration": "seconds",
                "en_text": "original transcript",
                "normalized_text": "text given to MFA",
                "status": "aligned | failed | decode_error",
                "words": "[{word,start,end}] seconds",
                "phones": "[{phone,start,end}] ARPAbet, seconds",
                "num_words": "len(words)",
                "words_match": "aligned word sequence == normalized_text words",
            },
            "counts": {
                "total": sum(counts.values()),
                **dict(counts),
                "words_match": total_match,
                "per_part": per_part,
            },
        }
        local = cfg.output_dir / "mfa_alignments" / "manifest.json"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.upload_file(
            f"{cfg.out_prefix}/manifest.json",
            local,
            "Add MFA alignment manifest",
        )
        print(json.dumps(manifest["counts"], indent=2))
