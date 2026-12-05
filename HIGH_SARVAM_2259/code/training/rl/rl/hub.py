"""Two-account Hugging Face access (SPEC section 14).

HF_TOKEN_MAIN    team2-2-59: read team2-2-59/sarvam-midterm-dataset
HF_TOKEN_RESULTS team2-2-59/sarvam_endterm_model:   create + write the PRIVATE results repo team2-2-59/sarvam_endterm_model

Tokens come only from the environment (scripts/env.sh sources ~/.rl_secrets), are passed with
token= on every call, and are never printed. Uploads run in a detached process, serialised by a
lock file, retried, and refused if any staged file contains a token.

  python -m rl.hub check                         # whoami for both tokens (usernames only)
  python -m rl.hub ensure-private                # create as private + assert private (idempotent)
  python -m rl.hub upload LOCAL PATH_IN_REPO [--wait] [--message M]
"""
from __future__ import annotations

import argparse
import mmap
import os
import re
import subprocess
import sys
import time
from pathlib import Path

MAIN_REPO = os.environ.get("MAIN_REPO", "team2-2-59/sarvam-midterm-dataset")
MAIN_REVISION = os.environ.get("MAIN_REVISION", "d2d8f9ed6157fc824a93c227bed1e1160d3a2896")
RESULTS_REPO = os.environ.get("RESULTS_REPO", "team2-2-59/sarvam_endterm_model")
EXPECTED_USERS = {"HF_TOKEN_MAIN": "team2-2-59", "HF_TOKEN_RESULTS": "team2-2-59/sarvam_endterm_model"}
TOKEN_RE = re.compile(rb"hf_[A-Za-z0-9]{30,}")
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".log", ".csv", ".yaml", ".yml", ".env", ".sh", ".py", ".tsv"}
BINARY_SCAN_MAX = 16 << 30


def token(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"{name} is not set: run `bash scripts/save_rl_secrets.sh` on the login node, "
                         f"then re-run (scripts/env.sh sources ~/.rl_secrets)")
    return value


# ------------------------------------------------------------------ guarded Hub access (SPEC safety item 1)
WRITE_REPO = "team2-2-59/sarvam_endterm_model"              # the ONLY repo this code may write to (hard-coded)
READ_REPO = "team2-2-59/sarvam-midterm-dataset"     # read-only: downloads at the pinned revision only
V2_REPO = "team2-2-59/sarvam_endterm_model"   # v2_best: read-only with HF_TOKEN_RESULTS, pinned commit
READ_REPOS = frozenset({READ_REPO, V2_REPO, WRITE_REPO})
READ_METHODS = frozenset({"whoami", "repo_info", "model_info", "dataset_info", "list_repo_files", "list_repo_tree",
                          "file_exists", "get_paths_info", "auth_check"})
WRITE_METHODS = frozenset({"create_repo", "upload_file", "upload_folder", "create_commit"})
SHA_RE = re.compile(r"[0-9a-f]{40}")


class HubRefused(SystemExit):
    pass


def _repo_arg(args, kwargs):
    return kwargs.get("repo_id", args[0] if args else None)


class GuardedApi:
    """Allow-list proxy around HfApi. Any method not listed is refused, every deletion (any delete_* method) is
    refused for every repo, writes go to WRITE_REPO only and only with HF_TOKEN_RESULTS, and reads of READ_REPO
    must name the pinned MAIN_REVISION."""

    def __init__(self, token_name: str):
        from huggingface_hub import HfApi
        self._token_name = token_name
        self._api = HfApi(token=token(token_name))

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name.startswith("delete") or "delete" in name:
            raise HubRefused(f"REFUSED: {name}: this code never deletes anything on the Hub")
        if name in WRITE_METHODS:
            if self._token_name != "HF_TOKEN_RESULTS":
                raise HubRefused(f"REFUSED: {name} with {self._token_name}: that token is read-only here")
            fn = getattr(self._api, name)

            def write(*args, **kwargs):
                repo = _repo_arg(args, kwargs)
                if repo != WRITE_REPO or RESULTS_REPO != WRITE_REPO:
                    raise HubRefused(f"REFUSED: {name} to {repo!r}: the only writable repo is {WRITE_REPO}")
                if kwargs.get("repo_type", "model") != "model":
                    raise HubRefused(f"REFUSED: {name}: repo_type must be model")
                if name == "create_repo" and kwargs.get("private") is not True:
                    raise HubRefused("REFUSED: create_repo without private=True")
                return fn(*args, **kwargs)
            return write
        if name in READ_METHODS:
            fn = getattr(self._api, name)

            def read(*args, **kwargs):
                repo = _repo_arg(args, kwargs)
                if name not in ("whoami", "auth_check") and repo not in READ_REPOS:
                    raise HubRefused(f"REFUSED: {name} on {repo!r}: not one of {sorted(READ_REPOS)}")
                if repo == READ_REPO and name != "auth_check" and kwargs.get("revision") != MAIN_REVISION:
                    raise HubRefused(f"REFUSED: {name} on {READ_REPO} without the pinned revision")
                if repo == V2_REPO and name not in ("repo_info", "model_info", "auth_check") \
                        and not SHA_RE.fullmatch(str(kwargs.get("revision"))):
                    raise HubRefused(f"REFUSED: {name} on {V2_REPO} without a pinned 40-hex commit")
                return fn(*args, **kwargs)
            return read
        raise HubRefused(f"REFUSED: HfApi.{name} is not on the allow-list")


def api(name: str) -> GuardedApi:
    return GuardedApi(name)


def download(path_in_repo: str, *, local_dir: str | None = None, cache_dir: str | None = None) -> str:
    """Read-only download of one file of READ_REPO at the pinned MAIN_REVISION (the only download path)."""
    from huggingface_hub import hf_hub_download
    if MAIN_REPO != READ_REPO or not SHA_RE.fullmatch(MAIN_REVISION):
        raise HubRefused(f"REFUSED: downloads only from {READ_REPO} at a pinned 40-hex revision "
                         f"(got {MAIN_REPO}@{MAIN_REVISION})")
    from .safety import check_write
    if local_dir:
        check_write(local_dir)
    if cache_dir:
        check_write(cache_dir)
    return hf_hub_download(READ_REPO, path_in_repo, repo_type="dataset", revision=MAIN_REVISION,
                           token=token("HF_TOKEN_MAIN"), local_dir=local_dir, cache_dir=cache_dir)


def download_v2(path_in_repo: str, *, revision: str, local_dir: str) -> str:
    """Read-only download of one file of the v2_best repo (V2_REPO) at a pinned commit, with HF_TOKEN_RESULTS."""
    from huggingface_hub import hf_hub_download
    if not SHA_RE.fullmatch(str(revision)):
        raise HubRefused(f"REFUSED: {V2_REPO} downloads need a pinned 40-hex commit (got {revision!r})")
    from .safety import check_write
    check_write(local_dir)
    return hf_hub_download(V2_REPO, path_in_repo, repo_type="model", revision=revision,
                           token=token("HF_TOKEN_RESULTS"), local_dir=local_dir)


def check() -> dict:
    """whoami for both tokens; returns {var: username}; raises on a wrong account."""
    out = {}
    for var, expected in EXPECTED_USERS.items():
        who = api(var).whoami(token=token(var))
        user = who.get("name")
        out[var] = user
        print(f"{var}: user={user} (expected {expected})", flush=True)
        if user != expected:
            raise SystemExit(f"{var} belongs to {user!r}, expected {expected!r}")
    a = api("HF_TOKEN_MAIN")
    a.dataset_info(MAIN_REPO, revision=MAIN_REVISION, token=token("HF_TOKEN_MAIN"))
    print(f"HF_TOKEN_MAIN can read {MAIN_REPO}@{MAIN_REVISION[:8]}", flush=True)
    return out


class RepoNotPrivate(SystemExit):
    pass


def ensure_private() -> None:
    """RL_FINAL_EVAL §2: create the results repo as private, then REQUIRE repo_info().private is True.
    If it exists and is public (or visibility is unknown) nothing is uploaded and the caller exits non-zero.
    This module never changes a repo's visibility."""
    tok = token("HF_TOKEN_RESULTS")
    a = api("HF_TOKEN_RESULTS")
    a.create_repo(RESULTS_REPO, repo_type="model", private=True, exist_ok=True, token=tok)
    info = a.repo_info(RESULTS_REPO, repo_type="model", token=tok)
    if info.private is not True:
        print("FAIL: results repo is public", flush=True)
        raise RepoNotPrivate(2)
    print(f"repo: {RESULTS_REPO} private=True", flush=True)


create = ensure_private   # old name, kept for scripts


def _known_tokens() -> list[bytes]:
    return [os.environ[v].strip().encode() for v in ("HF_TOKEN_MAIN", "HF_TOKEN_RESULTS", "HF_TOKEN")
            if os.environ.get(v, "").strip()]


def scan_for_tokens(path: Path) -> list[str]:
    """Files under path that contain a HF token (regex on text files, exact known tokens everywhere)."""
    bad = []
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    known = _known_tokens()
    for f in files:
        if f.name in (".rl_secrets",) or f.name.startswith(".rl_secrets"):
            bad.append(str(f))
            continue
        size = f.stat().st_size
        if size == 0:
            continue
        try:
            with open(f, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
                if f.suffix.lower() in TEXT_SUFFIXES or size < (8 << 20):
                    if TOKEN_RE.search(m):
                        bad.append(str(f))
                        continue
                if size <= BINARY_SCAN_MAX and any(m.find(k) != -1 for k in known):
                    bad.append(str(f))
        except (OSError, ValueError):
            bad.append(str(f) + " (unreadable)")
    return bad


def upload(local: str, path_in_repo: str, message: str | None = None, retries: int = 6) -> bool:
    local_p = Path(local).expanduser().resolve()
    if not local_p.exists():
        print(f"upload skipped: {local_p} does not exist", flush=True)
        return False
    bad = scan_for_tokens(local_p)
    if bad:
        print(f"UPLOAD ABORTED: token-like content in {bad[:5]}", flush=True)
        return False
    lock_path = Path(os.environ.get("RL_ROOT", ".")).expanduser() / "logs" / ".upload.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ensure_private()
    except SystemExit:
        print(f"UPLOAD ABORTED: {RESULTS_REPO} is not private (or could not be verified)", flush=True)
        return False
    import fcntl  # Linux only; imported after the privacy check
    a = api("HF_TOKEN_RESULTS")
    msg = message or f"upload {path_in_repo}"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(1, retries + 1):
            try:
                if local_p.is_file():
                    a.upload_file(path_or_fileobj=str(local_p), path_in_repo=path_in_repo, repo_id=RESULTS_REPO,
                                  repo_type="model", commit_message=msg, token=token("HF_TOKEN_RESULTS"))
                else:
                    a.upload_folder(folder_path=str(local_p), path_in_repo=path_in_repo or None,
                                    repo_id=RESULTS_REPO, repo_type="model", commit_message=msg,
                                    token=token("HF_TOKEN_RESULTS"))
                print(f"uploaded {local_p} -> {RESULTS_REPO}/{path_in_repo} (attempt {attempt})", flush=True)
                return True
            except Exception as exc:  # noqa: BLE001 - retried, never fatal for training
                text = re.sub(r"hf_[A-Za-z0-9]+", "hf_***", str(exc))[:300]
                print(f"upload {path_in_repo} attempt {attempt} failed: {type(exc).__name__}: {text}", flush=True)
                time.sleep(min(300, 15 * attempt * attempt))
    print(f"UPLOAD FAILED after {retries} attempts: {path_in_repo} (kept on disk)", flush=True)
    return False


def upload_background(local: str | Path, path_in_repo: str, message: str | None = None) -> None:
    """Detached upload (never blocks the GPU job); output goes to logs/upload.log."""
    root = Path(os.environ.get("RL_ROOT", ".")).expanduser()
    log = root / "logs" / "upload.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "rl.hub", "upload", str(local), path_in_repo]
    if message:
        cmd += ["--message", message]
    with open(log, "a") as fh:
        subprocess.Popen(cmd, cwd=str(root), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("create")
    sub.add_parser("ensure-private")
    u = sub.add_parser("upload")
    u.add_argument("local")
    u.add_argument("path_in_repo")
    u.add_argument("--message")
    u.add_argument("--wait", action="store_true", help="(uploads always run in this process; flag kept for scripts)")
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    elif a.cmd in ("create", "ensure-private"):
        ensure_private()
    else:
        sys.exit(0 if upload(a.local, a.path_in_repo, a.message) else 1)


if __name__ == "__main__":
    main()
