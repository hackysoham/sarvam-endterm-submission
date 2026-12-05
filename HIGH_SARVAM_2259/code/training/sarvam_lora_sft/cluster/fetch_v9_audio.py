"""Fetch the v9 dataset (Lorav9T/sarvam-hi-en-s2st, train + val) onto the SSD, fast and within HF limits.

Hugging Face limits (free account, per 5 min): Hub API 1,000, Resolvers (/resolve/ downloads) 5,000.
snapshot_download spent one API call per file and hit the 1,000 limit. Here:
  1. ONE repo listing with every file's size + sha256 (a few dozen API calls, paginated);
  2. local files that already exist (Hindi source clips, en_alt clips from the trials) are reused as
     hard links ONLY when their sha256 equals the repo's;
  3. the rest: one plain GET per file on its /resolve/ URL (no HEAD / metadata call), paced by a
     shared token bucket at RATE requests/s (default 14/s = 4,200 per 5 min, under 5,000), N
     parallel workers; a 429 pauses every worker for the server's Retry-After/RateLimit time;
  4. every downloaded file is sha256-checked before it is renamed into place. Resumable.
Token: env V9_HF_TOKEN (set from a hidden prompt by download_v9.sh), never written anywhere.
"""
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi

REPO = "Lorav9T/sarvam-hi-en-s2st"
REV = "f7c0f198b7f43b5c64d270d7dca50d2abd908d05"
RATE = float(os.environ.get("FETCH_RATE", "14"))          # requests per second (resolver bucket)
WORKERS = int(os.environ.get("FETCH_WORKERS", "24"))
SSD = Path(os.path.expandvars("/mnt/localssd/$USER"))
DEST = SSD / "datasets/v9_final"
HOME = Path.home() / "sarvam_v7_data"
TOKEN = os.environ["V9_HF_TOKEN"]
LOG = open(SSD / "v9_fetch.log", "a", buffering=1)


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


class Bucket:
    """Shared pacing: at most RATE starts per second; a 429 pauses everyone."""
    def __init__(self, rate):
        self.interval, self.next, self.lock = 1.0 / rate, time.monotonic(), threading.Lock()

    def take(self):
        with self.lock:
            now = time.monotonic()
            wait = self.next - now
            self.next = max(now, self.next) + self.interval
        if wait > 0:
            time.sleep(wait)

    def pause(self, seconds):
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def retry_after(resp):
    for name in ("Retry-After", "RateLimit-Reset"):
        if resp.headers.get(name, "").strip().isdigit():
            return int(resp.headers[name])
    m = re.search(r"t=(\d+)", resp.headers.get("RateLimit", ""))
    return int(m.group(1)) if m else 60


def main():
    api = HfApi(token=TOKEN)
    say("listing repo (paginated tree listing, no per-file calls) ...")
    files = {}
    for item in api.list_repo_tree(REPO, repo_type="dataset", revision=REV, recursive=True, expand=False):
        if getattr(item, "size", None) is None:
            continue
        lfs = getattr(item, "lfs", None)
        files[item.path] = (int(item.size), (lfs.sha256 if lfs else None))
    say(f"listed {len(files)} files")
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {TOKEN}"
    bucket = Bucket(RATE)

    def url(path):
        return f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}"

    def get(path):
        """Download one file to DEST/path (sha-checked, atomic). Returns 'ok'/'have'."""
        dst = DEST / path
        size, sha = files[path]
        if dst.exists() and dst.stat().st_size == size:
            return "have"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        for attempt in range(8):
            bucket.take()
            try:
                with session.get(url(path), stream=True, timeout=120) as r:
                    if r.status_code == 429:
                        wait = retry_after(r) + 2
                        say(f"429 rate limited: all workers pause {wait}s")
                        bucket.pause(wait)
                        continue
                    r.raise_for_status()
                    h = hashlib.sha256()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                            h.update(chunk)
                if os.path.getsize(tmp) != size or (sha and h.hexdigest() != sha):
                    raise IOError("size/sha256 mismatch")
                os.replace(tmp, dst)
                return "ok"
            except Exception as exc:  # noqa: BLE001
                tmp.unlink(missing_ok=True)
                if attempt == 7:
                    raise RuntimeError(f"{path}: {exc}") from exc
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"{path}: gave up")

    # 1. manifests first (the build's CPU/GPU prep can start as soon as they exist)
    for s in ("train", "val"):
        get(f"splits/{s}/manifest.jsonl")
    for extra in ("README.md", "config.json"):
        if extra in files:
            get(extra)
    say("manifests ready")
    need = []
    local = {}
    ref = {}
    for name in ("train_pairs.part_a_reference.jsonl", "val_pairs.part_a_reference.jsonl"):
        for line in open(HOME / name, encoding="utf-8"):
            x = json.loads(line)
            ref[x["id"]] = SSD / "source" / x["audio"]
    for s in ("train", "val"):
        for line in open(DEST / f"splits/{s}/manifest.jsonl", encoding="utf-8"):
            r = json.loads(line)
            h, e = r["hindi"]["audio_path"], r["english"]["audio_path"]
            need += [h, e]
            if r["id"] in ref:
                local[h] = ref[r["id"]]
            if r["english"].get("variant") == "en_alt" and r["english"].get("alt_index") is not None:
                local[e] = SSD / f"datasets/en_alt/english_alt_audio/{r['id']}__alt{int(r['english']['alt_index']):02d}.wav"
    missing_in_repo = [p for p in need if p not in files]
    if missing_in_repo:
        say(f"WARNING {len(missing_in_repo)} manifest paths not in the repo listing, e.g. {missing_in_repo[:3]}")
    need = [p for p in need if p in files]
    say(f"need {len(need)} wavs; local candidates {len(local)}")

    # 2. reuse verified local copies (hash in parallel; SSD reads)
    def reuse(path):
        dst = DEST / path
        size, sha = files[path]
        if dst.exists() and dst.stat().st_size == size:
            return "have"
        src = local.get(path)
        if not src or not src.exists() or src.stat().st_size != size or not sha or sha256(src) != sha:
            return "download"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except FileExistsError:
            pass
        return "linked"

    counts, todo = {}, []
    with ThreadPoolExecutor(32) as ex:
        for path, res in zip(need, ex.map(reuse, need)):
            counts[res] = counts.get(res, 0) + 1
            if res == "download":
                todo.append(path)
    say(f"local reuse: {counts}")

    # 3. download the rest, paced
    done = failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(get, p): p for p in todo}
        last = time.time()
        for fut in as_completed(futs):
            try:
                fut.result()
                done += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                say(f"FAILED {exc}")
            if time.time() - last > 30:
                rate = done / max(1, time.time() - t0)
                left = (len(todo) - done - failed) / max(rate, 1e-6)
                say(f"downloaded {done}/{len(todo)} ({rate*60:.0f}/min), failed {failed}, ~{left/60:.0f} min left")
                last = time.time()
    say(f"download pass done: {done} ok, {failed} failed of {len(todo)}")
    still = [p for p in need if not (DEST / p).exists()]
    say(f"FETCH {'COMPLETE' if not still else 'INCOMPLETE (rerun to resume): ' + str(len(still)) + ' missing'}")
    sys.exit(0 if not still else 1)


if __name__ == "__main__":
    main()
