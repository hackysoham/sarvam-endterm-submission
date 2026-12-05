"""v2_best from its Hub repo (user, 2026-12-04): team2-2-59/sarvam_endterm_model, read-only, with
HF_TOKEN_RESULTS (same team2-2-59/sarvam_endterm_model account; no third token).

    python -m rl.v2hub inspect     -> configs/v2_hub.json: pinned commit, file list (size, LFS sha256), small
                                      metadata files (README / *.json / *.yaml) downloaded and shown, weight kind
Rules (user: "if anything is missing or unexpected, notify me and ask before deciding"):
  - exactly one weights file must be identifiable (one *.safetensors, or one adapter-named / one >= 3 GB file);
    anything else -> FAIL with the listing, nothing is guessed
  - every later download uses the pinned commit sha, never "main"
  - a local copy on the node is used only if its sha256 equals the repo file's LFS sha256; a local v2_best-like file
    that differs -> FAIL (ask), unless V2_SOURCE=hub (use the repo) or V2_SOURCE=local (use V2_BEST_* paths) is set
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from .common import ROOT, log, scratch, write_json

SMALL_EXT = (".json", ".md", ".yaml", ".yml", ".txt")
SMALL_MAX = 256 * 1024
MERGED_MIN = 3 << 30


class V2SourceProblem(SystemExit):
    pass


def _redact(t: str) -> str:
    return re.sub(r"hf_[A-Za-z0-9]{10,}", "hf_***", t)


def inspect() -> dict:
    from . import hub
    a = hub.api("HF_TOKEN_RESULTS")
    info = a.repo_info(hub.V2_REPO, repo_type="model")
    sha = info.sha
    files = []
    for e in a.list_repo_tree(hub.V2_REPO, repo_type="model", revision=sha, recursive=True):
        if getattr(e, "size", None) is None:          # folders
            continue
        lfs = getattr(e, "lfs", None)
        lsha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        files.append({"path": e.path, "size": int(e.size), "lfs_sha256": lsha})
    d = {"repo": hub.V2_REPO, "revision": sha, "private": getattr(info, "private", None), "files": files,
         "metadata": {}, "problems": []}
    meta_dir = scratch() / "v2_hub" / sha
    for f in files:
        if f["path"].endswith(SMALL_EXT) and f["size"] <= SMALL_MAX:
            p = hub.download_v2(f["path"], revision=sha, local_dir=str(meta_dir))
            d["metadata"][f["path"]] = _redact(Path(p).read_text(encoding="utf-8", errors="replace"))[:20000]
    st = [f for f in files if f["path"].endswith(".safetensors")]
    want = os.environ.get("V2_REPO_FILE", "").strip()       # set by the user's decision (configs/rl.env)
    if want:
        w = next((f for f in st if f["path"] == want), None)
        if w is None:
            d["problems"].append(f"V2_REPO_FILE={want!r} is not a .safetensors file in the repo ({[f['path'] for f in st]})")
    elif len(st) == 1:
        w = st[0]
    else:
        named = [f for f in st if re.search(r"adapter|lora", f["path"], re.I)]
        big = [f for f in st if f["size"] >= MERGED_MIN]
        w = named[0] if len(named) == 1 and not big else big[0] if len(big) == 1 and not named else None
        if w is None:
            d["problems"].append(f"cannot identify ONE weights file among {[f['path'] for f in st] or 'none'}")
    if w:
        w = dict(w, kind="merged" if w["size"] >= MERGED_MIN else "adapter")
        if not w["lfs_sha256"]:
            d["problems"].append(f"{w['path']}: no LFS sha256 in the repo listing (cannot verify copies)")
    d["weights"] = w
    d["meta_dir"] = str(meta_dir)
    # merged weights: the model folder's own config.json (lm_gen_config) and the mimi / tokenizer it ships with
    if w and w["kind"] == "merged":
        folder = str(Path(w["path"]).parent).replace("\\", "/")
        pre = "" if folder in ("", ".") else folder + "/"
        d["merged_config"] = str(meta_dir / f"{pre}config.json") if f"{pre}config.json" in d["metadata"] else None
        d["companions"] = {f["path"]: f for f in files if f["path"].startswith(pre) and f["path"] != w["path"]
                           and (f["path"].endswith(".safetensors") or f["path"].endswith(".model"))}
    # sampling settings recorded in the repo, if any
    gen = {}
    for name, text in d["metadata"].items():
        if name.endswith(".json"):
            try:
                j = json.loads(text)
            except json.JSONDecodeError:
                continue
            for k in ("lm_gen_config", "sampling", "gen_config"):
                if isinstance(j.get(k), dict):
                    gen[f"{name}:{k}"] = j[k]
    d["sampling_in_repo"] = gen
    write_json(ROOT / "configs/v2_hub.json", d)
    return d


def local_identical(path: str | Path, w: dict) -> bool:
    from .common import sha256_file
    p = Path(path)
    return p.is_file() and p.stat().st_size == w["size"] and sha256_file(p) == w["lfs_sha256"]


def resolve(disc: dict) -> dict:
    """-> {"path": local file to use (None = download), "hub": {...}, "kind": merged|adapter, "note": ...}."""
    hub_json = ROOT / "configs/v2_hub.json"
    if not hub_json.is_file():
        raise V2SourceProblem("configs/v2_hub.json missing: run `python -m rl.v2hub inspect` (setup_env.sh does)")
    d = json.loads(hub_json.read_text(encoding="utf-8"))
    if d.get("problems"):
        raise V2SourceProblem("v2_best repo problem(s): " + "; ".join(d["problems"]) + " -> ask the user")
    w = d["weights"]
    source = os.environ.get("V2_SOURCE", "").strip().lower()
    cands = disc.get("merged_v2best", []) if w["kind"] == "merged" else disc.get("dep040_adapters", [])
    same = [c for c in cands if Path(c).is_file() and Path(c).stat().st_size == w["size"]]
    for c in same:
        if local_identical(c, w):
            return {"path": c, "kind": w["kind"], "hub": d, "note": f"local copy {c} is identical to the repo file"}
    if cands and source != "hub":
        raise V2SourceProblem(
            f"local v2_best-like {w['kind']} file(s) {cands} differ from {d['repo']}@{d['revision'][:8]}:{w['path']} "
            "(size/sha256). Not choosing on my own: set V2_SOURCE=hub in configs/rl.env to use the repo file, or "
            "V2_SOURCE=local with V2_BEST_WEIGHTS / V2_BEST_ADAPTER to use a local one, after checking with the user.")
    return {"path": None, "kind": w["kind"], "hub": d, "note": f"download {d['repo']}@{d['revision'][:8]}:{w['path']}"}


def fetch(plan: dict) -> Path:
    """Download the weights file (pinned commit) next to its metadata; verify the LFS sha256."""
    from . import hub
    from .common import sha256_file
    from .safety import disk_guard
    d, w = plan["hub"], plan["hub"]["weights"]
    dest = Path(d["meta_dir"])
    target = dest / w["path"]
    if not (target.is_file() and target.stat().st_size == w["size"]):
        disk_guard(dest, w["size"], label=f"download {w['path']}")
        log(f"downloading {d['repo']}@{d['revision'][:8]}:{w['path']} ({w['size'] / 2**30:.2f} GB)")
        hub.download_v2(w["path"], revision=d["revision"], local_dir=str(dest))
    got = sha256_file(target)
    if got != w["lfs_sha256"]:
        raise V2SourceProblem(f"downloaded {w['path']} sha256 {got[:12]} != repo LFS sha256 {w['lfs_sha256'][:12]}")
    return target


def main():
    if sys.argv[1:] != ["inspect"]:
        raise SystemExit("usage: python -m rl.v2hub inspect")
    d = inspect()
    print(f"repo {d['repo']} @ {d['revision']} (private={d['private']})")
    for f in d["files"]:
        print(f"  {f['path']}  {f['size'] / 2**20:.1f} MB  lfs_sha256={(f['lfs_sha256'] or '-')[:12]}")
    print(f"weights: {d['weights']}")
    for k, v in d["sampling_in_repo"].items():
        print(f"sampling in repo: {k} = {json.dumps(v)}")
    for name, text in d["metadata"].items():
        print(f"----- {name} -----\n{text[:3000]}")
    for p in d["problems"]:
        print(f"PROBLEM: {p}")
    sys.exit(1 if d["problems"] else 0)


if __name__ == "__main__":
    main()