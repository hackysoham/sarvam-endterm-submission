#!/usr/bin/env python3
"""S2ST evaluation pipeline: Hindi -> English speech (script version of s2st_evaluation_pipeline_3.ipynb).

Runs the 14 tests (T1-T3, I1-I3, E1-E2, L1-L3, A1-A3) on the first N records of a private HF dataset repo
in the PS 5.2 format (manifest .jsonl + Hindi .wav), for one Hibiki-Zero-style streaming checkpoint.

Outputs (in <out-root>/<run-name>/):
  per_record_results.jsonl    scores, one line per record
  consolidated_results.json   every metric with a 95% bootstrap CI
  traces/<stage>.jsonl        full audit logs, one line per record
  traces/consolidation.json   which records went into each metric
  audio_out/<id>.wav          what a listener hears (listener timeline)
  asr/, vad/, l3_scores/      intermediate files
and <out-root>/<run-name>_results.tar.gz with all of it, ready for scp.

Every stage skips records it already scored, so re-running after a crash or timeout resumes.
"""
import argparse
import getpass
import os
import sys


def _args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-repo", default="team2-2-59/sarvam-midterm-dataset", help="HF dataset repo (PS 5.2 format)")
    p.add_argument("--dataset-revision", default="main")
    p.add_argument("--manifest", default=None, help="manifest path inside the repo (default: auto-detect *.jsonl)")
    p.add_argument("--n-records", type=int, default=50, help="first N records of the manifest")
    p.add_argument("--model-repo", required=True,
                   help="checkpoint to evaluate: HF model repo id, or a local folder with config.json + weights")
    p.add_argument("--model-revision", default="main")
    p.add_argument("--lora", default=None, help="optional LoRA weights (local path or hf://repo/file)")
    p.add_argument("--run-name", default="baseline", help="one per checkpoint, e.g. baseline, ft_step2000")
    p.add_argument("--out-root", default="./eval_runs")
    p.add_argument("--cache-dir", default="./cache", help="model downloads (several GB); put it on scratch if home is small")
    p.add_argument("--gpu-profile", default="auto", choices=["auto", "small", "large"],
                   help="large = A100/H100 (MetricX-XL, bf16, bigger batches); small = T4/L4/V100-class")
    p.add_argument("--timeline-mode", default="ca", choices=["ca", "ideal"])
    p.add_argument("--no-input-eos", action="store_true",
                   help="do not send Hibiki-Zero's input end-of-speech marker after the last Hindi frame")
    p.add_argument("--force-rerun", action="store_true")
    p.add_argument("--prefetch-only", action="store_true",
                   help="download data subset + every model into --cache-dir, then exit (run on a login node with internet)")
    p.add_argument("--offline", action="store_true", help="HF offline mode (after --prefetch-only); the LLM judge still needs internet")
    p.add_argument("--hf-token-model", default=None, help=argparse.SUPPRESS)
    # [team addition] evaluate a fixed list of record IDs (e.g. splits/test_real.jsonl)
    # instead of the first N records of the manifest; see test_ids.py.
    p.add_argument("--test-ids", default=None,
                   help="jsonl with 'id' fields or one id per line; only these records are evaluated")
    p.add_argument("--disjoint-from", nargs="*", default=[],
                   help="train / validation manifests; abort if any test id appears in them")
    return p.parse_args()


ARGS = _args()

# [team addition] test-ID selection, checked before any secret is asked for.
TEST_IDS = None
TEST_IDS_SHA = None
if ARGS.test_ids:
    from test_ids import assert_disjoint, ids_sha256, load_ids

    TEST_IDS = load_ids(ARGS.test_ids)
    TEST_IDS_SHA = ids_sha256(TEST_IDS)
    assert_disjoint(TEST_IDS, {str(f): f for f in ARGS.disjoint_from})
    print(f"test ids: {len(TEST_IDS)} from {ARGS.test_ids} (sha256 {TEST_IDS_SHA[:12]}), "
          f"disjoint from {len(ARGS.disjoint_from)} file(s)")
elif ARGS.disjoint_from:
    sys.exit("--disjoint-from needs --test-ids")


def _ask(env_name, prompt):
    """Secret from the environment / secrets file, else typed at the terminal (never echoed, never logged)."""
    v = os.environ.get(env_name, "").strip()
    if v:
        return v
    if sys.stdin.isatty():
        return getpass.getpass(prompt).strip()
    sys.exit(f"{env_name} is not set and there is no terminal to ask on. Use submit.sh (sbatch) or run inside srun --pty.")


_sf = os.environ.get("S2ST_SECRETS")
if _sf and os.path.exists(_sf):
    for _line in open(_sf, encoding="utf-8"):
        if "=" in _line:
            _k, _v = _line.rstrip("\n").split("=", 1)
            os.environ.setdefault(_k, _v)

HF_TOKEN = _ask("HF_TOKEN", "Hugging Face token (read access to the dataset and model repos): ")
LLM_API_KEY = "" if ARGS.prefetch_only else _ask("LLM_API_KEY", "LLM API key (opencode endpoint): ")
HF_TOKEN_MODEL = os.environ.get("HF_TOKEN_MODEL", "").strip() or HF_TOKEN
HF_TOKEN_DATA = HF_TOKEN
HF_TOKEN_IT = os.environ.get("HF_TOKEN_IT", "").strip() or HF_TOKEN   # must have accepted the IndicTrans2 licence
assert HF_TOKEN.startswith("hf_"), "that does not look like a Hugging Face token (hf_...)"
os.environ["HF_TOKEN"] = HF_TOKEN

CACHE_DIR = os.path.abspath(ARGS.cache_dir)
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR
os.environ["TORCH_HOME"] = os.path.join(CACHE_DIR, "torch")
if ARGS.offline:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ---------------- Repos ----------------
MODEL_REPO_ID    = ARGS.model_repo
MODEL_REVISION   = ARGS.model_revision
TESTSET_REPO_ID  = ARGS.dataset_repo
TESTSET_REVISION = ARGS.dataset_revision

FIELDS = dict(id="id", audio="audio", sentences="sentences", hi_text="hi_text", en_text="en_text",
              hi_words="hi_words", slice="slice")

# ---------------- Run ----------------
RUN_NAME    = ARGS.run_name
OUT_ROOT    = os.path.abspath(os.path.join(ARGS.out_root, RUN_NAME))
MAX_RECORDS = ARGS.n_records
FORCE_RERUN = ARGS.force_rerun
DELETE_WEIGHTS_AFTER_STAGE = False   # cloud disk: keep the cache so later runs start immediately
SEED = 0
DEVICE = "cuda"
import os
# ---------------- Stage A: S2ST model ----------------
S2ST_DTYPE  = "float16"    # T4 has no bf16; if fp16 gives NaNs or garbage audio, use "float32" (~12 GB for 3B)
SR_MODEL    = 24000        # model input/output sample rate (PS: 24 kHz mono)
FRAME_MS    = 80           # PS harness frame size
TIMELINE_MODE = "ca"       # "ca": measured compute time on this GPU delays output (like the harness)
                           # "ideal": output arrives as soon as its input frame is sent (no compute delay)
MAX_TAIL_S  = 30.0         # PS: session_complete within 30 s of input_end
TAIL_STOP_SILENCE_S = 3.0  # stop feeding silence after input end once output has been silent this long
SPEECH_RMS  = 1e-3         # output chunks below this RMS count as silence

# ---------------- Stage B: ASR on the output speech ----------------
ASR_BACKEND = "faster_whisper"   # "faster_whisper" or "transformers" (fallback if ctranslate2/cuDNN fails)
ASR_MODEL   = "large-v3"         # faster-whisper name; for transformers use "openai/whisper-large-v3"

HI_ASR_LANGUAGE = "hi"           # Whisper on the Hindi input (only for records whose manifest has no hi_words)

# ---------------- L3 context-aware lag: IndicTrans2 contextual alignment ----------------
# Same alignment as the Part 1 silence-schedule notebook: for every English output word, score its
# log-prob under IndicTrans2 given each Hindi prefix; the Hindi word where it jumps is where its content arrives.
L3_IT_MODEL   = "ai4bharat/indictrans2-indic-en-1B"
L3_DTYPE      = "float16"   # T4: float16. A100/H100: "bfloat16"
L3_BATCH      = 16          # Hindi prefixes per forward pass (32 on A100, 64-128 on H100)
L3_MAX_TOKENS = 512
L3_MAX_WORDS  = 110         # longer sessions are split into proportional blocks ...
L3_CHUNK_OVERLAP = 8        # ... each with this many Hindi context words on both sides
L3_MIN_TRANSFER_COVERAGE = 0.5   # manifest hi_text gets Whisper-hi timings only if >= this share of words match exactly
# Arrival policy: SAME values as Part 1, so a model that follows the training schedule scores ~MARGIN_S (0.25-0.33 s).
L3_WIN_BACK, L3_WIN_FWD = 4, 14                    # search window around the prior (Hindi words back / forward)
L3_PRIOR_LAMBDA_BACK, L3_PRIOR_LAMBDA_FWD = 0.50, 0.20
L3_MIN_JUMP_NATS = 0.35     # weaker jumps (function words): the word inherits the running need
L3_CP_OFFSET     = 1        # need = end of the Hindi word AFTER the change point (Part 1 safety word)
L3_EPS_NATS, L3_EPS_FRAC = 0.5, 0.05               # k_suf (sufficiency point), diagnostic only
L3_KSUF_BLEND    = 0.0      # 0 = pure change point (Part 1 default)
# Scoring
L3_ANTICIPATION_TOL_S = 0.2 # word starts > this before its content word ends -> anticipated
L3_LATE_S        = 1.0      # excess above this -> flagged late in the trace
L3_MIN_SCORED_WORDS = 3     # fewer scored words -> L3 not reported for the record
L3_UNIT_MIN_WORDS = 4       # wait-for-end: only Hindi sentence units of at least this many words
L3_UNIT_PAUSE_S  = 0.6      # unit boundaries from pauses when there are no sentences / punctuation

# ---------------- T1 MetricX ----------------
# The spec names MetricX-24-Hybrid-XL. On a T4 use Large in fp32: mT5 overflows in fp16 and XL in fp32 does not fit 16 GB.
# On an A100/H100 switch to XL + mt5-xl + bfloat16.
METRICX_MODEL     = "google/metricx-24-hybrid-large-v2p6"
METRICX_TOKENIZER = "google/mt5-large"
METRICX_DTYPE     = "float32"
METRICX_MAX_LEN   = 1536
METRICX_BATCH     = 2

# ---------------- T3 / I1 LLM judge (OpenAI-compatible API; nothing runs locally) ----------------
LLM_API_BASE    = "https://opencode.ai/inference/go/openai/v1"
LLM_MODEL       = "deepseek-v4.1-flash"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS  = 1024
LLM_JSON_MODE   = True     # sends response_format={"type": "json_object"}; switched off automatically if the endpoint rejects it
LLM_CONCURRENCY = 4        # parallel requests; lower it if you hit rate limits
LLM_TIMEOUT_S   = 120
LLM_MAX_RETRIES = 5        # on rate limit / timeout / 5xx, with exponential backoff

# ---------------- Intent / entity / audio ----------------
NLI_MODEL        = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
SPACY_NEG_MODEL  = "en_core_web_sm"
SPACY_NER_MODEL  = "en_core_web_lg"   # spec allows trf; lg avoids a transformers version clash on Kaggle
NAME_MATCH_JW    = 0.90
UTMOS_HUB        = ("tarepan/SpeechMOS:v1.2.0", "utmos22_strong")
LONG_PAUSE_S     = 1.0
TRIM_KEEP_S      = 0.3    # long silences are shortened to this before UTMOS / DNSMOS
N_BOOTSTRAP      = 1000

print("Run:", RUN_NAME, "->", OUT_ROOT)
# ---------------- GPU profile (overrides the T4 defaults above) ----------------
import torch as _torch

if not ARGS.prefetch_only:
    assert _torch.cuda.is_available(), "no CUDA GPU visible: run this inside the SLURM job (srun / sbatch)"
    _props = _torch.cuda.get_device_properties(0)
    _mem_gb = _props.total_memory / 2**30
    _profile = ARGS.gpu_profile
    if _profile == "auto":
        _profile = "large" if (_mem_gb >= 39 and _torch.cuda.is_bf16_supported()) else "small"
    print(f"GPU: {_props.name} ({_mem_gb:.0f} GB) -> profile '{_profile}'")
else:
    _profile = ARGS.gpu_profile if ARGS.gpu_profile != "auto" else "large"

if _profile == "large":
    S2ST_DTYPE        = "bfloat16"
    METRICX_MODEL     = "google/metricx-24-hybrid-xl-v2p6"   # the spec's model
    METRICX_TOKENIZER = "google/mt5-xl"
    METRICX_DTYPE     = "bfloat16"
    METRICX_BATCH     = 8
    L3_DTYPE          = "bfloat16"
    L3_BATCH          = 64
TIMELINE_MODE = ARGS.timeline_mode
INPUT_EOS = not ARGS.no_input_eos

# ====================================================================================================
# Common helpers
# ====================================================================================================
import json, gc, time, math, re, random, shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import soundfile as sf
import soxr
import io, functools
from tqdm import tqdm as _tqdm
tqdm = functools.partial(_tqdm, mininterval=15, ascii=True)   # log-friendly progress bars

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

OUT = Path(OUT_ROOT)
for sub in ["audio_out", "asr", "vad", "traces"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
TRACE_DIR         = OUT / "traces"
PER_RECORD_PATH   = OUT / "per_record_results.jsonl"
CONSOLIDATED_PATH = OUT / "consolidated_results.json"


def _jd(o):
    """JSON fallback for numpy / torch / Path values."""
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
    return str(o)


def r4(x, n=4):
    return None if x is None else round(float(x), n)


class JsonlStore:
    """Dict of records keyed by `id`, persisted as JSONL (one line per record)."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.data[r["id"]] = r

    def get(self, rid):
        return self.data.setdefault(rid, {"id": rid})

    def update(self, rid, **kv):
        self.get(rid).update(kv)

    def put(self, rid, obj):
        """Replace the whole line for this record."""
        self.data[rid] = {"id": rid, **obj}

    def has(self, rid, key=None):
        return rid in self.data if key is None else key in self.data.get(rid, {})

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in self.data.values():
                f.write(json.dumps(r, ensure_ascii=False, default=_jd) + "\n")
        os.replace(tmp, self.path)


STORE = JsonlStore(PER_RECORD_PATH)
_TRACES = {}


def trace(name):
    """Audit log for one stage/test: traces/<name>.jsonl."""
    if name not in _TRACES:
        _TRACES[name] = JsonlStore(TRACE_DIR / f"{name}.jsonl")
    return _TRACES[name]


def save_all():
    STORE.save()
    for t in _TRACES.values():
        t.save()


def todo(rid, key, tr=None):
    """True if this record still needs `key` computed (or its trace line written)."""
    if FORCE_RERUN:
        return True
    return (not STORE.has(rid, key)) or (tr is not None and not trace(tr).has(rid))


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def delete_hf_weights(repo_id, repo_type="model"):
    """Remove a downloaded repo from the HF cache to free disk."""
    if not DELETE_WEIGHTS_AFTER_STAGE:
        return
    prefix = {"model": "models", "dataset": "datasets"}[repo_type]
    d = Path(CACHE_DIR) / "hub" / f"{prefix}--{repo_id.replace('/', '--')}"
    shutil.rmtree(d, ignore_errors=True)


def load_audio(path, sr):
    """Mono float32 at `sr`."""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if file_sr != sr:
        mono = soxr.resample(mono, file_sr, sr, quality="HQ")
    return mono.astype(np.float32)


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_jd), encoding="utf-8")


def nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None

def display(x):
    """Notebook display() for a log file."""
    import pandas as _pd
    if isinstance(x, (_pd.DataFrame, _pd.Series)):
        with _pd.option_context("display.max_rows", 200, "display.max_columns", 50, "display.width", 250):
            print(x.to_string())
    else:
        print(x)


# ====================================================================================================
# Load the first N test records
# ====================================================================================================
from huggingface_hub import HfApi, hf_hub_download

DATA_DIR = Path(CACHE_DIR) / "testset" / TESTSET_REPO_ID.replace("/", "__")
_TEST_ID_SET = set(TEST_IDS or [])


def fetch_subset(n):
    """Take the first n records of the repo's manifest and download only their audio.
    Returns (local folder, manifest path inside it). Falls back to a parquet/`datasets` repo."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if TEST_IDS is None:
        local_manifest = DATA_DIR / f"manifest_first{n}.jsonl"
    else:
        local_manifest = DATA_DIR / f"manifest_testids_{TEST_IDS_SHA[:12]}_n{n}.jsonl"
    if local_manifest.exists() and ARGS.offline:
        return DATA_DIR, local_manifest.name
    api = HfApi(token=HF_TOKEN_DATA)
    files = api.list_repo_files(TESTSET_REPO_ID, repo_type="dataset", revision=TESTSET_REVISION)
    fset = set(files)
    cands = [ARGS.manifest] if ARGS.manifest else (
        [f for f in ("manifest.jsonl", "metadata.jsonl") if f in fset]
        + sorted(f for f in files if f.endswith(".jsonl") and f not in ("manifest.jsonl", "metadata.jsonl")))
    for mf in cands:
        p = hf_hub_download(TESTSET_REPO_ID, mf, repo_type="dataset", revision=TESTSET_REVISION,
                            token=HF_TOKEN_DATA, local_dir=DATA_DIR)
        rows = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    m = json.loads(line)
                    if TEST_IDS is not None:
                        # [team addition] keep only the requested ids (order fixed below)
                        if str(m.get(FIELDS["id"])) in _TEST_ID_SET and FIELDS["audio"] in m and (
                                FIELDS["sentences"] in m or FIELDS["en_text"] in m):
                            rows.append(m)
                        continue
                    if FIELDS["audio"] in m and (FIELDS["sentences"] in m or FIELDS["en_text"] in m):
                        rows.append(m)
                    if len(rows) >= n:
                        break
        if TEST_IDS is not None and rows:
            by_id = {str(m[FIELDS["id"]]): m for m in rows}
            missing = [i for i in TEST_IDS if i not in by_id]
            if missing:
                sys.exit(f"{len(missing)} test ids not found in {TESTSET_REPO_ID}/{mf} (e.g. {missing[:5]})")
            rows = [by_id[i] for i in TEST_IDS]
            if n and n > 0:
                rows = rows[:n]      # first n test ids, in the test file's order
        if not rows:
            print(f"  {mf}: no records with '{FIELDS['audio']}' and sentences/en_text, trying the next .jsonl")
            continue
        base = str(Path(mf).parent) if str(Path(mf).parent) != "." else ""
        for m in tqdm(rows, desc=f"download first {len(rows)} wavs"):
            a = m[FIELDS["audio"]]
            cand = [a, f"{base}/{a}" if base else a]
            rel = next((c for c in cand if c in fset), None)
            if rel is None:
                raise FileNotFoundError(f"record {m.get('id')}: audio '{a}' not found in {TESTSET_REPO_ID}")
            hf_hub_download(TESTSET_REPO_ID, rel, repo_type="dataset", revision=TESTSET_REVISION,
                            token=HF_TOKEN_DATA, local_dir=DATA_DIR)
            m[FIELDS["audio"]] = rel
        with open(local_manifest, "w", encoding="utf-8") as f:
            for m in rows:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"test set: first {len(rows)} records of {TESTSET_REPO_ID}/{mf}")
        return DATA_DIR, local_manifest.name
    return fetch_subset_datasets(n, local_manifest)


def fetch_subset_datasets(n, local_manifest):
    """Fallback for a parquet / `datasets` repo: stream n rows, write wavs + a PS 5.2 style manifest."""
    from datasets import load_dataset, Audio
    ds = load_dataset(TESTSET_REPO_ID, split="train", streaming=True, token=HF_TOKEN_DATA, revision=TESTSET_REVISION)
    feats = ds.features or {}
    acol = next((k for k, v in feats.items() if isinstance(v, Audio)), FIELDS["audio"])
    ds = ds.cast_column(acol, Audio(decode=False))
    (DATA_DIR / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        rid = str(ex.get(FIELDS["id"], f"rec-{i:06d}"))
        a = ex[acol]
        rel = f"audio/{rid}.wav"
        if a.get("bytes"):
            y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
        else:
            y, sr = sf.read(a["path"], dtype="float32", always_2d=True)
        sf.write(DATA_DIR / rel, y, sr, subtype="PCM_16")
        m = {k: v for k, v in ex.items() if k != acol}
        m[FIELDS["id"]], m[FIELDS["audio"]] = rid, rel
        for k in (FIELDS["sentences"], FIELDS["hi_words"]):
            if isinstance(m.get(k), str):
                m[k] = json.loads(m[k])
        rows.append(m)
    if not rows:
        sys.exit(f"{TESTSET_REPO_ID}: found no manifest .jsonl and no rows via `datasets`")
    with open(local_manifest, "w", encoding="utf-8") as f:
        for m in rows:
            f.write(json.dumps(m, ensure_ascii=False, default=str) + "\n")
    print(f"test set: first {len(rows)} rows streamed with `datasets` (audio column '{acol}')")
    return DATA_DIR, local_manifest.name
def prefetch():
    """Download the test subset and every model into CACHE_DIR, so the GPU job can run with --offline."""
    from huggingface_hub import snapshot_download
    fetch_subset(MAX_RECORDS)
    jobs = [(MODEL_REPO_ID, HF_TOKEN_MODEL), (METRICX_MODEL, None), (METRICX_TOKENIZER, None),
            (NLI_MODEL, None), (L3_IT_MODEL, HF_TOKEN_IT), ("kyutai/hibiki-zero-3b-pytorch-bf16", None)]
    for repo, tok in jobs:
        if Path(repo).is_dir():
            continue
        print("prefetch", repo)
        try:
            snapshot_download(repo, token=tok or HF_TOKEN, revision=MODEL_REVISION if repo == MODEL_REPO_ID else None,
                              allow_patterns=None if repo != METRICX_TOKENIZER else ["*.json", "*.model", "*.txt"])
        except Exception as e:
            print(f"  FAILED {repo}: {e!r}")
            if repo == L3_IT_MODEL:
                print("  -> accept the licence at https://huggingface.co/ai4bharat/indictrans2-indic-en-1B with this token's account")
    print("prefetch faster-whisper", ASR_MODEL)
    from faster_whisper.utils import download_model
    download_model(ASR_MODEL, cache_dir=str(Path(CACHE_DIR) / "faster_whisper"))
    print("prefetch UTMOS")
    torch.hub.load(*UTMOS_HUB, trust_repo=True)
    print("prefetch DNSMOS")
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos
    dnsmos(torch.zeros(16000), 16000, False, device="cpu")
    print("prefetch done ->", CACHE_DIR)


if ARGS.prefetch_only:
    prefetch()
    sys.exit(0)


TESTSET_DIR, TESTSET_MANIFEST = fetch_subset(MAX_RECORDS)

_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+")


def _split_sents(text):
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]


RECORDS = []
with open(Path(TESTSET_DIR) / TESTSET_MANIFEST, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        m = json.loads(line)
        if FIELDS["sentences"] in m and m[FIELDS["sentences"]]:
            sents = m[FIELDS["sentences"]]
            hi_sents = [s[FIELDS["hi_text"]] for s in sents]
            ref_sents = [s[FIELDS["en_text"]] for s in sents]
        else:
            hi_sents = _split_sents(m[FIELDS["hi_text"]])
            ref_sents = _split_sents(m[FIELDS["en_text"]])
        RECORDS.append(dict(
            id=str(m[FIELDS["id"]]),
            audio=str(Path(TESTSET_DIR) / m[FIELDS["audio"]]),
            hi_text=" ".join(hi_sents),
            hi_sents=hi_sents,
            ref_sents=ref_sents,
            hi_words=m.get(FIELDS["hi_words"]) or [],
            slice=m.get(FIELDS["slice"], "all"),
        ))

if MAX_RECORDS:
    RECORDS = RECORDS[:MAX_RECORDS]
REC = {r["id"]: r for r in RECORDS}
for r in RECORDS:
    STORE.update(r["id"], slice=r["slice"])
    trace("testset").put(r["id"], dict(audio=r["audio"], slice=r["slice"], hi_text=r["hi_text"],
                                       ref_sents=r["ref_sents"], n_hi_word_timings=len(r["hi_words"])))
save_all()
print(f"{len(RECORDS)} test records; slices: {pd.Series([r['slice'] for r in RECORDS]).value_counts().to_dict()}")

# ====================================================================================================
# from whisper_normalizer.english import EnglishTextNormalizer
# ====================================================================================================
from whisper_normalizer.english import EnglishTextNormalizer

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5,
           "lacs": 10**5, "crore": 10**7, "crores": 10**7, "million": 10**6, "millions": 10**6,
           "billion": 10**9, "billions": 10**9}
_REPEAT = {"double": 2, "triple": 3}
_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?[kK]?(?![A-Za-z])|[A-Za-z]+|\s+|.", re.S)
_DIGIT_GROUPING = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?")


def _fmt(v):
    if isinstance(v, float) and not v.is_integer():
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(int(v))


def _digit_token_value(tok):
    t = tok
    mult = 1
    if t[-1] in "kK":
        mult, t = 1000, t[:-1]
    if "," in t:
        if not _DIGIT_GROUPING.fullmatch(t):
            return None
        t = t.replace(",", "")
    try:
        v = float(t) if "." in t else int(t)
    except ValueError:
        return None
    return v * mult


def _kind(w):
    if w in _REPEAT: return "repeat"
    if w in _ONES:
        v = _ONES[w]
        return "zero" if v == 0 else ("ones" if v < 10 else "teen")
    if w in _TENS: return "tens"
    if w == "hundred": return "hundred"
    if w in _SCALES: return "scale"
    return None


_CAN_FOLLOW = {  # which word kind may continue the same number after `prev`
    "ones": {"hundred", "scale"},
    "teen": {"hundred", "scale"},
    "tens": {"ones", "hundred", "scale"},
    "hundred": {"ones", "teen", "tens", "scale"},
    "scale": {"ones", "teen", "tens", "scale"},
    "zero": set(),
}


def _group_value(words):
    total, current, last_scale = 0, 0, None
    for w in words:
        k = _kind(w)
        if k in ("ones", "teen", "zero"):
            current += _ONES[w]
        elif k == "tens":
            current += _TENS[w]
        elif k == "hundred":
            current = (current or 1) * 100
        elif k == "scale":
            s = _SCALES[w]
            if current == 0 and total > 0 and (last_scale is None or s > last_scale):
                total *= s
            else:
                total += (current or 1) * s
            current, last_scale = 0, s
    return total + current


def _parse_words(words):
    """Split a run of number words into groups; one group -> value, several -> digit string."""
    groups, cur, prev = [], [], None
    i = 0
    while i < len(words):
        w = words[i]
        k = _kind(w)
        if k == "repeat":  # "double five" -> "55"
            if i + 1 < len(words) and _kind(words[i + 1]) in ("ones", "zero"):
                if cur: groups.append(cur); cur = []
                groups.append(("rep", str(_ONES[words[i + 1]]) * _REPEAT[w]))
                prev, i = None, i + 2
                continue
            break
        if cur and (prev is None or k not in _CAN_FOLLOW.get(prev, set())):
            groups.append(cur); cur = []
        cur.append(w); prev = k
        i += 1
    if cur:
        groups.append(cur)
    parts = [g[1] if isinstance(g, tuple) else _group_value(g) for g in groups]
    if len(parts) == 1 and not isinstance(groups[0], tuple):
        return parts[0]
    return "".join(p if isinstance(p, str) else str(p) for p in parts)


def canonicalize_numbers(text, convert_small=True):
    """Rewrite every number expression as digits. convert_small=False keeps lone words 'one'..'nine'."""
    toks = _TOKEN_RE.findall(text or "")
    out, i, n = [], 0, len(toks)
    while i < n:
        t = toks[i]
        tl = t.lower()
        # digit-led: 5 lakh, 2.5 crore, 25k, 4,50,000
        if t[0].isdigit():
            v = _digit_token_value(t)
            if v is None:
                out.append(t); i += 1; continue
            j = i + 1
            while j + 1 < n and toks[j].isspace() and toks[j + 1].lower() in _SCALES:
                v = v * _SCALES[toks[j + 1].lower()]
                j += 2
            out.append(_fmt(v if not isinstance(v, float) else float(v))); i = j
            continue
        # word-led
        if _kind(tl) is not None:
            words, j, last_word_j = [], i, i
            while j < n:
                tj = toks[j].lower()
                if _kind(tj) is not None:
                    words.append(tj); last_word_j = j; j += 1
                elif toks[j].isspace() or toks[j] == "-":
                    j += 1
                elif tj == "and" and words and _kind(words[-1]) in ("hundred", "scale") \
                        and j + 2 < n and _kind(toks[j + 2].lower()) in ("ones", "teen", "tens"):
                    j += 1
                else:
                    break
            if words and words[0] in _REPEAT and len(words) == 1:
                out.append(t); i += 1; continue
            if len(words) == 1 and not convert_small and _kind(words[0]) in ("ones", "zero"):
                out.append(t); i += 1; continue
            val = _parse_words(words)
            out.append(val if isinstance(val, str) else _fmt(val))
            i = last_word_j + 1
            continue
        out.append(t); i += 1
    return "".join(out)


_WHISPER_NORM = EnglishTextNormalizer()


def to_raw(text):
    """Cased, punctuated text with canonical numbers (MetricX, NLI, LLM)."""
    return re.sub(r"\s+", " ", canonicalize_numbers(text, convert_small=False)).strip()


def to_lex(text):
    """Lower-cased, punctuation-free text (chrF++, entity values, word counts)."""
    return re.sub(r"\s+", " ", _WHISPER_NORM(canonicalize_numbers(text, convert_small=True))).strip()


# quick self-check
for a, b in [("five lakh rupees", "500000 rupees"), ("Rs 4,50,000", "Rs 450000"),
             ("two thousand crore", "20000000000"), ("nine eight seven six", "9876"),
             ("twenty-five thousand", "25000"), ("25k", "25000"), ("double five two", "552"),
             ("one hundred and five", "105"), ("2.5 crore", "25000000")]:
    assert canonicalize_numbers(a) == b, (a, canonicalize_numbers(a), b)
print("number canonicaliser OK")

# ====================================================================================================
# from rapidfuzz.distance import Levenshtein
# ====================================================================================================
from rapidfuzz.distance import Levenshtein


def _norm_tok(w):
    return re.sub(r"[^\w']", "", w.lower())


def resegment(hyp_text, ref_sents, return_cost=False):
    """Return len(ref_sents) strings: contiguous pieces of hyp_text aligned to each reference sentence."""
    hyp_words = hyp_text.split()
    K = len(ref_sents)
    if K == 0:
        return ([], []) if return_cost else []
    H = [_norm_tok(w) for w in hyp_words]
    R = [[_norm_tok(w) for w in s.split()] for s in ref_sents]
    if K == 1:
        segs = [hyp_text]
        return (segs, [Levenshtein.distance(H, R[0])]) if return_cost else segs
    N, INF = len(H), float("inf")
    dp = np.full((K + 1, N + 1), INF)
    back = np.zeros((K + 1, N + 1), dtype=int)
    dp[0, 0] = 0
    for k in range(1, K + 1):
        L = len(R[k - 1])
        span = 3 * L + 10
        for j in range(N + 1):
            best, arg = INF, j
            for i in range(max(0, j - span), j + 1):
                if dp[k - 1, i] == INF:
                    continue
                c = dp[k - 1, i] + Levenshtein.distance(H[i:j], R[k - 1])
                if c < best:
                    best, arg = c, i
            dp[k, j], back[k, j] = best, arg
    cuts, j = [], N
    for k in range(K, 0, -1):
        i = back[k, j]
        cuts.append((i, j)); j = i
    cuts.reverse()
    segs = [" ".join(hyp_words[i:j]) for i, j in cuts]
    if return_cost:
        return segs, [Levenshtein.distance(H[i:j], R[k]) for k, (i, j) in enumerate(cuts)]
    return segs


print(resegment("hello there how are you I am fine",
                ["Hello there.", "How are you?", "I am fine."], return_cost=True))

# ====================================================================================================
# Stage A: Hibiki-Zero streaming adapter
# ====================================================================================================
class S2STAdapter:
    """Contract the simulator relies on.

    load():   download / load weights onto DEVICE.
    reset():  start a new session (clear caches, streaming state).
    step(frame) -> (out_pcm, text):
              frame   = float32 np.ndarray, shape (1920,), 24 kHz, one 80 ms input frame.
              out_pcm = float32 np.ndarray of English audio at 24 kHz produced by this step (may be empty).
              text    = text-stream piece produced by this step ('' if none / not exposed).
    mark_input_end(): optional; called once, just before the first frame after the Hindi audio ends.
    finished(): True once the model has signalled the end of its translation (optional).
    unload(): free GPU memory.
    """
    def load(self): ...
    def reset(self): ...
    def step(self, frame): raise NotImplementedError
    def finished(self): return False
    def unload(self): ...


def _checkpoint_info():
    from moshi.models import loaders
    lora = ARGS.lora
    if Path(MODEL_REPO_ID).is_dir():
        d = Path(MODEL_REPO_ID).resolve()
        cfg = json.loads((d / "config.json").read_text())

        def local(key, default):
            name = cfg.get(key, default)
            if name is None:
                return None
            return d / name if (d / name).exists() else name   # e.g. "hf://kyutai/..." stays remote
        return loaders.CheckpointInfo.from_hf_repo(
            "kyutai/hibiki-zero-3b-pytorch-bf16", local("moshi_name", "model.safetensors"),
            local("mimi_name", None), local("tokenizer_name", None), config_path=d / "config.json",
            lora_weights=lora)
    return loaders.CheckpointInfo.from_hf_repo(MODEL_REPO_ID, lora_weights=lora, revision=MODEL_REVISION)


class HibikiZeroAdapter(S2STAdapter):
    """Streaming adapter for a Hibiki-Zero (moshi) checkpoint, frame by frame, as in
    hibiki_zero/inference.py::ServerState (the official real-time server)."""

    def load(self):
        from moshi.models import LMGen
        from moshi.run_inference import get_condition_tensors
        os.environ["HF_TOKEN"] = HF_TOKEN_MODEL
        self.dtype = getattr(torch, S2ST_DTYPE)
        info = _checkpoint_info()
        self.mimi = info.get_mimi(device=DEVICE)
        self.text_tok = info.get_text_tokenizer()
        lm = info.get_moshi(device=DEVICE, dtype=self.dtype, fuse_lora=True)
        cond = get_condition_tensors(info.model_type, lm, batch_size=1, cfg_coef=1)
        self.lm_gen = LMGen(lm, cfg_coef=1, condition_tensors=cond, **info.lm_gen_config)
        fs = int(self.mimi.sample_rate / self.mimi.frame_rate)
        assert int(self.mimi.sample_rate) == SR_MODEL and fs == FRAME, (self.mimi.sample_rate, fs)
        self.eos_id = self.text_tok.eos_id()
        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        with torch.inference_mode():               # warm-up, as the official server does
            for _ in range(4):
                codes = self.mimi.encode(torch.zeros(1, 1, FRAME, dtype=torch.float32, device=DEVICE))
                for c in range(codes.shape[-1]):
                    tok = self.lm_gen.step(codes[:, :, c:c + 1])
                    if tok is not None:
                        self.mimi.decode(tok[:, 1:])
        torch.cuda.synchronize()
        print(f"loaded {MODEL_REPO_ID} ({info.model_type}, {S2ST_DTYPE}), lm_gen_config={info.lm_gen_config}")
        os.environ["HF_TOKEN"] = HF_TOKEN

    def reset(self):
        self.mimi.reset_streaming()
        self.lm_gen.reset_streaming()
        self.skip_frames = 1
        self.eos_pending = False
        self.steps_since_eos = None

    def mark_input_end(self):
        self.eos_pending = INPUT_EOS

    @torch.inference_mode()
    def step(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)).to(DEVICE)[None, None]
        codes = self.mimi.encode(x)
        if self.skip_frames:
            # first frame is "in the past" for the model: reset the encoder padding (official server logic)
            self.mimi.reset_streaming()
            self.skip_frames -= 1
        if self.eos_pending:
            # Hibiki-Zero input end-of-speech marker (hibiki_zero/inference.py::add_input_eos)
            codes = torch.full_like(codes, self.mimi.cardinality)
            self.eos_pending = False
        pcm_out, text = [], ""
        for c in range(codes.shape[-1]):
            tokens = self.lm_gen.step(codes[:, :, c:c + 1])
            if tokens is None:
                continue
            pcm_out.append(self.mimi.decode(tokens[:, 1:]).float().cpu().numpy().reshape(-1))
            t = int(tokens[0, 0, 0].item())
            if t == self.eos_id and self.steps_since_eos is None:
                self.steps_since_eos = 0
            elif t not in (0, 3):
                text += self.text_tok.id_to_piece(t).replace("▁", " ")
        if self.steps_since_eos is not None:
            self.steps_since_eos += 1
        return (np.concatenate(pcm_out) if pcm_out else np.zeros(0, np.float32)), text

    def finished(self):
        return self.steps_since_eos is not None and self.steps_since_eos >= 3

    def unload(self):
        for a in ("lm_gen", "mimi", "text_tok"):
            if hasattr(self, a):
                delattr(self, a)
        free_gpu()


ADAPTER = HibikiZeroAdapter()


# ====================================================================================================
# Stage A: streaming simulator
# ====================================================================================================
FRAME = SR_MODEL * FRAME_MS // 1000   # 1920 samples
FRAME_S = FRAME_MS / 1000


def run_session(adapter, wav):
    """Stream one session through the model; return (listener timeline audio, score info, trace info)."""
    n_valid = len(wav)
    n_frames = int(math.ceil(n_valid / FRAME))
    wav = np.pad(wav, (0, n_frames * FRAME - n_valid))
    max_frames = n_frames + int(MAX_TAIL_S / FRAME_S)
    adapter.reset()

    chunks, texts, compute, backlog = [], [], [], []
    clock = 0.0                     # time the model finishes the current step (CA mode)
    last_speech_k = n_frames - 1
    stop_reason = "max_tail"
    k = 0
    while k < max_frames:
        frame = wav[k * FRAME:(k + 1) * FRAME] if k < n_frames else np.zeros(FRAME, np.float32)
        t_sent = k * FRAME_S        # PS: frame k is sent at k x 80 ms
        start = max(t_sent, clock)
        backlog.append(start - t_sent)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        if k == n_frames and hasattr(adapter, "mark_input_end"):
            adapter.mark_input_end()   # first frame after the Hindi audio ends
        out, txt = adapter.step(frame)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        compute.append(dt)
        clock = start + dt
        arrival = clock if TIMELINE_MODE == "ca" else t_sent
        if out is not None and len(out):
            out = np.asarray(out, np.float32).reshape(-1)
            rms = float(np.sqrt(np.mean(out ** 2)))
            chunks.append((k, arrival, out, rms))
            if rms > SPEECH_RMS:
                last_speech_k = max(last_speech_k, k)
        if txt:
            texts.append((k, txt))
        k += 1
        if k >= n_frames:
            if adapter.finished():
                stop_reason = "model_finished"; break
            if (k - 1 - last_speech_k) * FRAME_S >= TAIL_STOP_SILENCE_S:
                stop_reason = "output_silent_after_input_end"; break

    # listener timeline: chunk starts at max(arrival, end of previous chunk)
    placed, play_end = [], 0.0
    for kk, arr, pcm, rms in chunks:
        s = max(arr, play_end)
        placed.append((kk, arr, s, pcm, rms))
        play_end = s + len(pcm) / SR_MODEL
    timeline = np.zeros(int(math.ceil(play_end * SR_MODEL)) + 1, np.float32)
    for kk, arr, s, pcm, rms in placed:
        a = int(round(s * SR_MODEL))
        timeline[a:a + len(pcm)] += pcm[: max(0, len(timeline) - a)]
    c = np.array(compute)
    rtf = c / FRAME_S
    info = dict(input_dur_s=n_valid / SR_MODEL, frames_fed=k,
                rtf_mean=float(rtf.mean()), rtf_p99=float(np.percentile(rtf, 99)))
    tr = dict(
        input_dur_s=r4(n_valid / SR_MODEL), input_frames=n_frames, frames_fed=k,
        tail_frames=k - n_frames, stop_reason=stop_reason, timeline_mode=TIMELINE_MODE,
        output_timeline_s=r4(len(timeline) / SR_MODEL),
        compute_ms=dict(mean=r4(c.mean() * 1e3, 2), p50=r4(np.percentile(c, 50) * 1e3, 2),
                        p90=r4(np.percentile(c, 90) * 1e3, 2), p99=r4(np.percentile(c, 99) * 1e3, 2),
                        max=r4(c.max() * 1e3, 2)),
        steps_slower_than_frame=int((c > FRAME_S).sum()),
        max_backlog_behind_realtime_s=r4(max(backlog)),
        n_output_chunks=len(placed),
        n_speech_chunks=sum(1 for p in placed if p[4] > SPEECH_RMS),
        # [step k, arrival s, play start s, duration s, rms]
        chunks=[[kk, r4(arr, 3), r4(s, 3), r4(len(pcm) / SR_MODEL, 3), r4(rms, 5)]
                for kk, arr, s, pcm, rms in placed],
        text_stream=[[kk, t] for kk, t in texts],
        text_stream_joined="".join(t for _, t in texts),
    )
    return np.clip(timeline, -1, 1), info, tr

# ====================================================================================================
# TR = "stage_a_streaming"
# ====================================================================================================
TR = "stage_a_streaming"
pending = [r for r in RECORDS if todo(r["id"], "out_wav", TR)]
print(f"Stage A: {len(pending)} sessions to run")
if pending:
    ADAPTER.load()
    for i, r in enumerate(tqdm(pending, desc="S2ST")):
        wav = load_audio(r["audio"], SR_MODEL)
        out, info, tr = run_session(ADAPTER, wav)
        p = OUT / "audio_out" / f"{r['id']}.wav"
        sf.write(p, out, SR_MODEL, subtype="PCM_16")
        STORE.update(r["id"], out_wav=str(p), **info)
        trace(TR).put(r["id"], dict(out_wav=str(p), **tr))
        if i % 10 == 0:
            save_all()
    save_all()
    ADAPTER.unload()
    free_gpu()
    delete_hf_weights(MODEL_REPO_ID)

# ====================================================================================================
# TR = "stage_b_asr"
# ====================================================================================================
TR = "stage_b_asr"


def transcribe_all(records):
    if ASR_BACKEND == "faster_whisper":
        from faster_whisper import WhisperModel
        model = WhisperModel(ASR_MODEL, device="cuda", compute_type="float16",
                             download_root=str(Path(CACHE_DIR) / "faster_whisper"))

        def run(path):
            segs, info = model.transcribe(path, language="en", beam_size=5, temperature=0.0,
                                          vad_filter=True, word_timestamps=True,
                                          condition_on_previous_text=False)
            segs = list(segs)
            words = [dict(w=w.word.strip(), start=r4(w.start, 3), end=r4(w.end, 3), p=r4(w.probability, 3))
                     for s in segs for w in (s.words or [])]
            seg_tr = [dict(start=r4(s.start, 3), end=r4(s.end, 3), text=s.text.strip(),
                           avg_logprob=r4(s.avg_logprob), no_speech_prob=r4(s.no_speech_prob),
                           compression_ratio=r4(s.compression_ratio)) for s in segs]
            return " ".join(s.text.strip() for s in segs).strip(), words, seg_tr
    else:
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model=ASR_MODEL, torch_dtype=torch.float16,
                       device=0, chunk_length_s=30, return_timestamps="word")

        def run(path):
            o = asr(path, generate_kwargs={"language": "en", "task": "transcribe"})
            words = [dict(w=c["text"].strip(), start=c["timestamp"][0],
                          end=c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0], p=None)
                     for c in o.get("chunks", [])]
            return o["text"].strip(), words, []
        model = asr

    for r in tqdm(records, desc="ASR"):
        rid = r["id"]
        path = STORE.get(rid)["out_wav"]
        dur = len(load_audio(path, 16000)) / 16000
        if dur < 0.1:
            text, words, seg_tr, note = "", [], [], "output shorter than 0.1 s: not transcribed"
        else:
            (text, words, seg_tr), note = run(path), ""
        write_json(OUT / "asr" / f"{rid}.json", dict(text=text, words=words))
        STORE.update(rid, hyp_text=text)
        low = [w for w in words if w.get("p") is not None and w["p"] < 0.5]
        trace(TR).put(rid, dict(asr=f"{ASR_BACKEND}:{ASR_MODEL}", audio_dur_s=r4(dur, 3), note=note,
                                transcript=text, n_words=len(words),
                                low_confidence_words=[[w["w"], w["start"], w["p"]] for w in low],
                                segments=seg_tr, words=words))
    save_all()
    del model
    free_gpu()


pending = [r for r in RECORDS if todo(r["id"], "hyp_text", TR)]
print(f"Stage B: {len(pending)} outputs to transcribe")
if pending:
    transcribe_all(pending)

# ====================================================================================================
# TR = "stage_b_asr_hi"
# ====================================================================================================
TR = "stage_b_asr_hi"
_HI_P = ".,;:!?\"'()।॥-"   # explicit set: \w would strip Devanagari vowel signs


def transcribe_hindi(records):
    """Whisper on the Hindi INPUT, with word timestamps. Only for records whose manifest has no hi_words."""
    if ASR_BACKEND == "faster_whisper":
        from faster_whisper import WhisperModel
        model = WhisperModel(ASR_MODEL, device="cuda", compute_type="float16",
                             download_root=str(Path(CACHE_DIR) / "faster_whisper"))

        def run(path):
            segs, info = model.transcribe(path, language=HI_ASR_LANGUAGE, beam_size=5, temperature=0.0,
                                          vad_filter=True, word_timestamps=True,
                                          condition_on_previous_text=False)
            segs = list(segs)
            words = [dict(w=w.word.strip(), start=r4(w.start, 3), end=r4(w.end, 3), p=r4(w.probability, 3))
                     for s in segs for w in (s.words or [])]
            seg_tr = [dict(start=r4(s.start, 3), end=r4(s.end, 3), text=s.text.strip(),
                           avg_logprob=r4(s.avg_logprob), no_speech_prob=r4(s.no_speech_prob)) for s in segs]
            return " ".join(s.text.strip() for s in segs).strip(), words, seg_tr
    else:
        from transformers import pipeline
        model = pipeline("automatic-speech-recognition", model=ASR_MODEL, torch_dtype=torch.float16,
                         device=0, chunk_length_s=30, return_timestamps="word")

        def run(path):
            o = model(path, generate_kwargs={"language": HI_ASR_LANGUAGE, "task": "transcribe"})
            words = [dict(w=c["text"].strip(), start=c["timestamp"][0],
                          end=c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0], p=None)
                     for c in o.get("chunks", [])]
            return o["text"].strip(), words, []

    for r in tqdm(records, desc="ASR (Hindi input)"):
        rid = r["id"]
        text, words, seg_tr = run(r["audio"])
        write_json(OUT / "asr" / f"{rid}.hi.json", dict(text=text, words=words))
        STORE.update(rid, hi_asr_n_words=len(words))
        low = [w for w in words if w.get("p") is not None and w["p"] < 0.5]
        trace(TR).put(rid, dict(asr=f"{ASR_BACKEND}:{ASR_MODEL} language={HI_ASR_LANGUAGE}",
                                manifest_hi_text=r["hi_text"], transcript=text, n_words=len(words),
                                word_edit_distance_to_manifest=Levenshtein.distance(
                                    [x.strip(_HI_P) for x in r["hi_text"].split()],
                                    [w["w"].strip(_HI_P) for w in words]) if r["hi_text"] else None,
                                low_confidence_words=[[w["w"], w["start"], w["p"]] for w in low],
                                segments=seg_tr, words=words))
    save_all()
    del model
    free_gpu()


pending = [r for r in RECORDS if not r["hi_words"] and todo(r["id"], "hi_asr_n_words", TR)]
print(f"Stage B (Hindi): {len(pending)} inputs without manifest hi_words to transcribe")
if pending:
    transcribe_hindi(pending)


# ====================================================================================================
# TXT = {}
# ====================================================================================================
TXT = {}
for r in RECORDS:
    rid = r["id"]
    hyp = STORE.get(rid).get("hyp_text", "") or ""
    ref_raw = [to_raw(s) for s in r["ref_sents"]]
    hyp_raw = to_raw(hyp)
    segs, seg_cost = resegment(hyp_raw, ref_raw, return_cost=True)
    TXT[rid] = dict(
        src=r["hi_text"],
        ref_sents_raw=ref_raw,
        ref_raw=" ".join(ref_raw),
        ref_lex=to_lex(" ".join(r["ref_sents"])),
        hyp_raw=hyp_raw,
        hyp_lex=to_lex(hyp),
        hyp_segs_raw=segs,
        words=read_json(OUT / "asr" / f"{rid}.json")["words"],
    )
    STORE.update(rid, ref_lex=TXT[rid]["ref_lex"], hyp_lex=TXT[rid]["hyp_lex"])
    t = TXT[rid]
    trace("text_views").put(rid, dict(
        src=t["src"], ref_original=r["ref_sents"], ref_raw=t["ref_raw"], ref_lex=t["ref_lex"],
        hyp_original=hyp, hyp_raw=t["hyp_raw"], hyp_lex=t["hyp_lex"],
        alignment=[dict(ref=a, hyp=b, word_edits=c) for a, b, c in zip(ref_raw, segs, seg_cost)]))
save_all()
print("text views ready for", len(TXT), "records")

# ====================================================================================================
# from transformers import AutoTokenizer, MT5ForConditionalGeneration
# ====================================================================================================
from transformers import AutoTokenizer, MT5ForConditionalGeneration

TR = "T1_metricx"
pending = [r["id"] for r in RECORDS if todo(r["id"], "t1_metricx", TR)]
print(f"T1: {len(pending)} records")
if pending:
    mx_tok = AutoTokenizer.from_pretrained(METRICX_TOKENIZER)
    mx = MT5ForConditionalGeneration.from_pretrained(
        METRICX_MODEL, torch_dtype=getattr(torch, METRICX_DTYPE), token=HF_TOKEN).to(DEVICE).eval()

    def mx_input(rid):
        t = TXT[rid]
        return f"source: {t['src']} candidate: {t['hyp_raw']} reference: {t['ref_raw']}"

    full_len = {rid: len(mx_tok(mx_input(rid))["input_ids"]) for rid in pending}
    enc = {rid: mx_tok(mx_input(rid), max_length=METRICX_MAX_LEN, truncation=True)["input_ids"][:-1]
           for rid in pending}
    order = sorted(pending, key=lambda rid: len(enc[rid]))
    for b in tqdm(range(0, len(order), METRICX_BATCH), desc="MetricX"):
        ids = order[b:b + METRICX_BATCH]
        batch = mx_tok.pad({"input_ids": [enc[i] for i in ids]}, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out = mx(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                     decoder_input_ids=torch.zeros((len(ids), 1), dtype=torch.long, device=DEVICE))
        raw = out.logits[:, 0, 250089].float().cpu().tolist()
        for rid, s in zip(ids, raw):
            clipped = float(min(25.0, max(0.0, s)))
            STORE.update(rid, t1_metricx=clipped)
            trace(TR).put(rid, dict(model=METRICX_MODEL, dtype=METRICX_DTYPE, input=mx_input(rid),
                                    n_tokens=full_len[rid], truncated=full_len[rid] > METRICX_MAX_LEN,
                                    raw_score=r4(s), score=r4(clipped), scale="0 (best) to 25 (worst)"))
    save_all()
    del mx
    free_gpu()
    delete_hf_weights(METRICX_MODEL)

# ====================================================================================================
# from sacrebleu.metrics import CHRF
# ====================================================================================================
from sacrebleu.metrics import CHRF
CHRF_PP = CHRF(word_order=2)

TR = "T2_chrf"
for r in RECORDS:
    rid = r["id"]
    if not todo(rid, "t2_chrf_sentence", TR):
        continue
    h, ref = TXT[rid]["hyp_lex"], TXT[rid]["ref_lex"]
    s = CHRF_PP.sentence_score(h, [ref]).score
    STORE.update(rid, t2_chrf_sentence=s)
    hw, rw = set(h.split()), set(ref.split())
    trace(TR).put(rid, dict(hyp_lex=h, ref_lex=ref, sentence_chrf_pp=r4(s, 2),
                            ref_words_missing_in_output=sorted(rw - hw),
                            output_words_not_in_reference=sorted(hw - rw)))
save_all()
corpus = CHRF_PP.corpus_score([TXT[r["id"]]["hyp_lex"] for r in RECORDS], [[TXT[r["id"]]["ref_lex"] for r in RECORDS]])
print("T2 corpus chrF++:", round(corpus.score, 2))

# ====================================================================================================
# import openai
# ====================================================================================================
import openai
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

_RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


class LLMJudge:
    def __init__(self):
        self.client = OpenAI(base_url=LLM_API_BASE, api_key=LLM_API_KEY, timeout=LLM_TIMEOUT_S, max_retries=0)
        self.model_id = LLM_MODEL
        self.json_mode = LLM_JSON_MODE

    def chat(self, system, user):
        """One completion with retries. Returns a dict with the reply and call metadata."""
        last_err = None
        for attempt in range(LLM_MAX_RETRIES):
            kw = dict(model=LLM_MODEL, temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            if self.json_mode:
                kw["response_format"] = {"type": "json_object"}
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(**kw)
                msg = r.choices[0].message
                return dict(content=msg.content or "",
                            reasoning=(getattr(msg, "reasoning_content", None) or "")[:4000],
                            finish_reason=r.choices[0].finish_reason,
                            usage=r.usage.model_dump() if r.usage else None,
                            latency_s=round(time.time() - t0, 2), json_mode=self.json_mode,
                            transport_retries=attempt)
            except openai.BadRequestError as e:
                if self.json_mode:          # endpoint does not support response_format: retry without it
                    self.json_mode = False
                    last_err = e
                    continue
                raise
            except _RETRYABLE as e:
                last_err = e
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError(f"LLM call failed after {LLM_MAX_RETRIES} attempts: {last_err!r}")

    @staticmethod
    def parse(text):
        text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
        s, e = text.find("{"), text.rfind("}")
        if s < 0 or e < s:
            return None
        try:
            return json.loads(text[s:e + 1])
        except json.JSONDecodeError:
            return None

    def json(self, system, user, validate):
        """Ask, parse, validate; one re-ask on invalid JSON. Returns (value or None, list of attempt logs)."""
        attempts = []
        for _ in range(2):
            try:
                c = self.chat(system, user)
            except Exception as e:
                attempts.append(dict(error=repr(e)))
                return None, attempts
            obj = self.parse(c["content"])
            val = validate(obj) if obj is not None else None
            attempts.append(dict(raw_reply=c["content"], reasoning=c["reasoning"], finish_reason=c["finish_reason"],
                                 usage=c["usage"], latency_s=c["latency_s"], json_mode=c["json_mode"],
                                 transport_retries=c["transport_retries"],
                                 parsed=obj is not None, valid=val is not None))
            if val is not None:
                return val, attempts
        return None, attempts


def run_llm_test(pending, worker, desc):
    """Run worker(rid) -> (rid, result) over records in parallel; yields results in completion order."""
    with ThreadPoolExecutor(max_workers=LLM_CONCURRENCY) as ex:
        futs = [ex.submit(worker, rid) for rid in pending]
        for f in tqdm(as_completed(futs), total=len(futs), desc=desc):
            yield f.result()


JUDGE = LLMJudge()
print("LLM judge:", LLM_MODEL, "@", LLM_API_BASE)

# ====================================================================================================
# # Smoke test: confirms the key, endpoint, model id and JSON output bef
# ====================================================================================================
# Smoke test: confirms the key, endpoint, model id and JSON output before the real run.
_val, _att = JUDGE.json("You answer with JSON only.", 'Return the JSON {"ok": true}.',
                        lambda o: o if isinstance(o, dict) and o.get("ok") is True else None)
print("smoke test:", "PASS" if _val else "FAIL")
print(json.dumps(_att, indent=1, default=_jd)[:1500])
assert _val, "LLM judge smoke test failed: check LLM_API_KEY, LLM_API_BASE and LLM_MODEL (see the log above)."

# ====================================================================================================
# MQM_W = {"minor": 1, "major": 5, "critical": 10}
# ====================================================================================================
MQM_W = {"minor": 1, "major": 5, "critical": 10}
MQM_CATS = {"accuracy", "fluency", "terminology", "style"}

MQM_SYSTEM = "You are an expert translation evaluator using the MQM framework. You answer with JSON only."
MQM_USER = """Evaluate the English candidate, which is an automatic transcript of a spoken translation of the Hindi source.

Hindi source:
{src}

English reference translation:
{ref}

English candidate:
{hyp}

List every translation error in the candidate. For each error give:
- "span": the erroneous words copied from the candidate ("" if the error is missing content)
- "category": one of "accuracy", "fluency", "terminology", "style"
- "severity":
  - "critical": meaning reversed or wrong (negation lost or added, wrong number, amount, name, date or entity, wrong person doing the action), or content that would mislead the listener
  - "major": content omitted or added, or meaning partly lost
  - "minor": a small imperfection that does not change the meaning
- "explanation": at most 15 words saying what is wrong

Do NOT count as errors: missing punctuation or capitalisation, number formats that are equivalent (25,000 = 25k = twenty-five thousand; lakh/crore = the same value), valid paraphrases, and an abandoned value the speaker corrected if the corrected value is rendered.

Answer with JSON only: {{"errors": [{{"span": "...", "category": "...", "severity": "...", "explanation": "..."}}]}}
If there are no errors answer {{"errors": []}}."""


def _valid_mqm(o):
    errs = o.get("errors") if isinstance(o, dict) else None
    if not isinstance(errs, list):
        return None
    clean = []
    for e in errs:
        if not isinstance(e, dict):
            return None
        sev = str(e.get("severity", "")).lower().strip()
        cat = str(e.get("category", "")).lower().strip()
        if sev not in MQM_W:
            return None
        clean.append(dict(span=str(e.get("span", ""))[:200], category=cat if cat in MQM_CATS else "other",
                          severity=sev, explanation=str(e.get("explanation", ""))[:200]))
    return clean


def mqm_worker(rid):
    t = TXT[rid]
    if not t["hyp_raw"]:
        return rid, dict(prompt=None, attempts=[], errors=None, note="empty output")
    prompt = MQM_USER.format(src=t["src"], ref=t["ref_raw"], hyp=t["hyp_raw"])
    errors, attempts = JUDGE.json(MQM_SYSTEM, prompt, _valid_mqm)
    return rid, dict(prompt=prompt, attempts=attempts, errors=errors, note="")


TR = "T3_mqm"
pending = [r["id"] for r in RECORDS if todo(r["id"], "t3_mqm_per100", TR)]
print(f"T3: {len(pending)} records")
for i, (rid, res) in enumerate(run_llm_test(pending, mqm_worker, "MQM")):
    t = TXT[rid]
    errors, fail, note = res["errors"], False, res["note"]
    if errors is None:
        fail = bool(t["hyp_raw"])          # empty output is scored by rule, not a judge failure
        note = note or "judge reply invalid after re-ask"
        errors = [dict(span="", category="accuracy", severity="critical", explanation=f"[scored by rule: {note}]")]
    n_ref = max(1, len(t["ref_lex"].split()))
    wsum = sum(MQM_W[e["severity"]] for e in errors)
    score = 100.0 * wsum / n_ref
    counts = {s: sum(e["severity"] == s for e in errors) for s in MQM_W}
    STORE.update(rid, t3_mqm_per100=score, t3_has_critical=int(counts["critical"] > 0), t3_counts=counts,
                 t3_judge_fail=int(fail), t3_empty_output=int(not t["hyp_raw"]))
    trace(TR).put(rid, dict(
        judge=LLM_MODEL, note=note, judge_failed=fail,
        errors=[dict(**e, weight=MQM_W[e["severity"]]) for e in errors],
        counts=counts, weight_sum=wsum, ref_word_count=n_ref,
        formula=f"100 x {wsum} / {n_ref} = {score:.3f}", mqm_per100=r4(score),
        prompt=res["prompt"], llm_calls=res["attempts"]))
    if i % 10 == 0:
        save_all()
save_all()

# ====================================================================================================
# INTENT_FIELDS = ["speech_act", "negation", "condition", "roles", "corr
# ====================================================================================================
INTENT_FIELDS = ["speech_act", "negation", "condition", "roles", "corrected_value"]

INTENT_SYSTEM = "You check whether a translation preserves the speaker's intent. You answer with JSON only."
INTENT_USER = """Hindi source (what the speaker said):
{src}

English reference translation:
{ref}

English candidate (transcript of the system's spoken translation):
{hyp}

Compare the candidate with the source and reference. For each field answer true if the candidate preserves it, or if it does not apply to this text; answer false otherwise.
- "speech_act": what is asked, requested, refused, confirmed, stated or corrected stays the same (a question stays a question, a refusal stays a refusal)
- "negation": every negation is kept and no negation is added
- "condition": every condition (if / unless / otherwise / in case) is kept and attached to the right action
- "roles": who does what to whom is unchanged
- "corrected_value": where the speaker corrects themselves, the corrected value is given as fact, not the abandoned one

Ignore wording, punctuation, number format (25,000 = 25k) and fluency; judge only intent.
Answer with JSON only, one object per field with a boolean "ok" and a "reason" of at most 15 words:
{{"speech_act": {{"ok": true, "reason": "..."}}, "negation": {{"ok": true, "reason": "..."}}, "condition": {{"ok": true, "reason": "..."}}, "roles": {{"ok": true, "reason": "..."}}, "corrected_value": {{"ok": true, "reason": "..."}}}}"""


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def _valid_intent(o):
    if not isinstance(o, dict):
        return None
    out = {}
    for f in INTENT_FIELDS:
        v = o.get(f)
        if isinstance(v, dict):
            ok, reason = _as_bool(v.get("ok")), str(v.get("reason", ""))[:200]
        else:                       # tolerate a bare boolean
            ok, reason = _as_bool(v), ""
        if ok is None:
            return None
        out[f] = dict(ok=ok, reason=reason)
    return out


def intent_worker(rid):
    t = TXT[rid]
    if not t["hyp_raw"]:
        return rid, dict(prompt=None, attempts=[], fields=None, note="empty output")
    prompt = INTENT_USER.format(src=t["src"], ref=t["ref_raw"], hyp=t["hyp_raw"])
    fields, attempts = JUDGE.json(INTENT_SYSTEM, prompt, _valid_intent)
    return rid, dict(prompt=prompt, attempts=attempts, fields=fields, note="")


TR = "I1_intent"
pending = [r["id"] for r in RECORDS if todo(r["id"], "i1_pass", TR)]
print(f"I1: {len(pending)} records")
for i, (rid, res) in enumerate(run_llm_test(pending, intent_worker, "Intent")):
    fields, note, fail = res["fields"], res["note"], False
    if fields is None:
        fail = bool(TXT[rid]["hyp_raw"])
        note = note or "judge reply invalid after re-ask"
        fields = {f: dict(ok=False, reason=f"[scored by rule: {note}]") for f in INTENT_FIELDS}
    passed = all(v["ok"] for v in fields.values())
    STORE.update(rid, i1_pass=int(passed), i1_fields={f: v["ok"] for f, v in fields.items()}, i1_judge_fail=int(fail))
    trace(TR).put(rid, dict(judge=LLM_MODEL, note=note, judge_failed=fail, passed=passed,
                            failed_fields=[f for f, v in fields.items() if not v["ok"]],
                            fields=fields, prompt=res["prompt"], llm_calls=res["attempts"]))
    if i % 10 == 0:
        save_all()
save_all()

# ====================================================================================================
# from transformers import AutoModelForSequenceClassification
# ====================================================================================================
from transformers import AutoModelForSequenceClassification

TR = "I2_nli"
pending = [r["id"] for r in RECORDS if todo(r["id"], "i2_pairs", TR)]
print(f"I2: {len(pending)} records")
if pending:
    nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, torch_dtype=torch.float16).to(DEVICE).eval()
    LABELS = [nli.config.id2label[i].lower() for i in range(nli.config.num_labels)]
    CONTRA = LABELS.index("contradiction")

    @torch.inference_mode()
    def nli_probs(premises, hypotheses):
        enc = nli_tok(premises, hypotheses, truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEVICE)
        return torch.softmax(nli(**enc).logits.float(), dim=-1).cpu().numpy()

    for rid in tqdm(pending, desc="NLI"):
        t = TXT[rid]
        pairs = [(r_, h_) for r_, h_ in zip(t["ref_sents_raw"], t["hyp_segs_raw"]) if r_.strip()]
        full_idx = [k for k, (r_, h_) in enumerate(pairs) if h_.strip()]
        pair_tr = [dict(ref=r_, hyp=h_, skipped="empty output piece" if not h_.strip() else None,
                        ref_to_hyp=None, hyp_to_ref=None, p_contradiction=None, contradiction=False)
                   for r_, h_ in pairs]
        n_contra = 0
        if full_idx:
            refs = [pairs[k][0] for k in full_idx]
            hyps = [pairs[k][1] for k in full_idx]
            fwd, bwd = nli_probs(refs, hyps), nli_probs(hyps, refs)
            for n, k in enumerate(full_idx):
                pc = float(max(fwd[n, CONTRA], bwd[n, CONTRA]))
                flag = pc > 0.5
                n_contra += int(flag)
                pair_tr[k].update(ref_to_hyp={l: r4(p) for l, p in zip(LABELS, fwd[n])},
                                  hyp_to_ref={l: r4(p) for l, p in zip(LABELS, bwd[n])},
                                  p_contradiction=r4(pc), contradiction=flag)
        STORE.update(rid, i2_pairs=len(pairs), i2_contradictions=n_contra)
        trace(TR).put(rid, dict(model=NLI_MODEL, threshold=0.5, n_pairs=len(pairs),
                                n_contradictions=n_contra, pairs=pair_tr))
    save_all()
    del nli
    free_gpu()
    delete_hf_weights(NLI_MODEL)

# ====================================================================================================
# import spacy
# ====================================================================================================
import spacy

NLP_SM = spacy.load(SPACY_NEG_MODEL, disable=["ner", "lemmatizer"])
NEG_WORDS = {"not", "n't", "no", "never", "none", "nothing", "nobody", "neither", "nor",
             "without", "cannot", "nowhere"}


def neg_cues(text):
    if not text.strip():
        return []
    cues = []
    for tok in NLP_SM(text):
        by = [b for b, ok in (("dep=neg", tok.dep_ == "neg"), ("word_list", tok.lower_ in NEG_WORDS)) if ok]
        if by:
            cues.append(dict(token=tok.text, index=tok.i, head=tok.head.text, found_by=by))
    return cues


TR = "I3_negation"
for r in RECORDS:
    rid = r["id"]
    if not todo(rid, "i3_neg_ref_sents", TR):
        continue
    t = TXT[rid]
    neg_ref, flips, pair_tr = 0, 0, []
    for r_, h_ in zip(t["ref_sents_raw"], t["hyp_segs_raw"]):
        rc, hc = neg_cues(r_), neg_cues(h_)
        a, b = len(rc), len(hc)
        neg_ref += int(a > 0)
        flips += int(a != b)
        pair_tr.append(dict(ref=r_, hyp=h_, ref_cues=rc, hyp_cues=hc, ref_count=a, hyp_count=b,
                            flip=a != b, direction=None if a == b else ("negation lost" if a > b else "negation added")))
    STORE.update(rid, i3_neg_ref_sents=neg_ref, i3_flips=flips)
    trace(TR).put(rid, dict(negated_ref_sentences=neg_ref, flips=flips, pairs=pair_tr))
save_all()
print("I3 done")

# ====================================================================================================
# import dateparser
# ====================================================================================================
import dateparser
from rapidfuzz.distance import JaroWinkler

NLP_NER = spacy.load(SPACY_NER_MODEL)
NAME_LABELS = {"PERSON": "names", "NORP": "names", "GPE": "places", "LOC": "places", "FAC": "places",
               "ORG": "organisations", "PRODUCT": "products"}
HONORIFICS = r"\b(mr|mrs|ms|miss|dr|shri|shrimati|smt|sri|ji|sahab|saheb|madam|sir)\b\.?"
AMOUNT_CUES = {"rupee", "rupees", "rs", "inr", "₹", "paise", "lakh", "lakhs", "crore", "crores"}
ID_CUES = {"number", "no", "otp", "pin", "code", "account", "phone", "mobile", "pnr", "id", "ifsc",
           "card", "policy", "ticket", "booking", "reference", "aadhaar", "pan"}
GENERIC_ACRONYMS = ID_CUES | {"upi", "kyc", "emi", "atm", "sms", "neft", "rtgs", "imps", "gst"}  # not named entities
DATE_BASE = datetime(2026, 1, 1)


def _norm_name(s):
    s = re.sub(HONORIFICS, " ", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"^the\s+", "", re.sub(r"\s+", " ", s).strip())
    return s


def _norm_datetime(text, label):
    try:
        d = dateparser.parse(text, settings={"RELATIVE_BASE": DATE_BASE, "PREFER_DATES_FROM": "future",
                                             "TIMEZONE": "UTC", "RETURN_AS_TIMEZONE_AWARE": False})
    except Exception as e:      # e.g. tzlocal errors on unusual system timezone settings
        d = None
    if d is None:
        return "txt:" + re.sub(r"\s+", " ", text.lower()).strip(), "dateparser failed: kept as text"
    return (d.strftime("%H:%M") if label == "TIME" else d.date().isoformat()), "dateparser"


def extract_entities(text):
    """Return (entities, canonical text). Each entity: group, cat, value, text, char span, rule."""
    text = canonicalize_numbers(text or "", convert_small=True)
    doc = NLP_NER(text)
    ents, blocked, money = [], [], []
    for e in doc.ents:
        if e.label_ in NAME_LABELS:
            v = _norm_name(e.text)
            if v and not re.fullmatch(r"[\d\s]+", v) and v not in GENERIC_ACRONYMS:
                ents.append(dict(group="name", cat=NAME_LABELS[e.label_], value=v, text=e.text,
                                 span=[e.start_char, e.end_char], rule=f"spaCy {e.label_}"))
        elif e.label_ in ("DATE", "TIME"):
            # long digit runs spaCy sometimes folds into a DATE ("987654321 tomorrow") are IDs, not dates
            date_text = re.sub(r"\d{5,}", " ", e.text).strip(" ,.-")
            if re.fullmatch(r"\d+", date_text):
                # a bare number is a date only if it is a plausible year with no ID cue before it ("OTP 4821")
                cue_before = set(re.findall(r"\w+", text[max(0, e.start_char - 30):e.start_char].lower())[-3:]) & ID_CUES
                if not (len(date_text) == 4 and 1900 <= int(date_text) <= 2100) or cue_before:
                    continue        # left for the number / digit-string pass
            blocked.append((e.start_char, e.end_char))
            if not re.search(r"[A-Za-z0-9]", date_text):
                continue
            v, how = _norm_datetime(date_text, e.label_)
            ents.append(dict(group="datetime", cat="dates_times", value=v, text=date_text,
                             span=[e.start_char, e.end_char], rule=f"spaCy {e.label_} + {how}"))
        elif e.label_ == "MONEY":
            money.append((e.start_char, e.end_char))
    for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text):
        a, b = m.span()
        s = m.group()
        if len(s) < 5 and any(s0 <= a < e0 for s0, e0 in blocked):   # short numbers inside a date belong to it
            continue
        before = re.findall(r"[\w₹]+", text[max(0, a - 40):a].lower())[-4:]
        after = re.findall(r"[\w₹]+", text[b:b + 20].lower())[:2]
        in_money = any(s0 <= a < e0 for s0, e0 in money)
        amt_after, amt_before = set(after) & AMOUNT_CUES, (before[-1] if before and before[-1] in AMOUNT_CUES else None)
        id_cue = set(before) & ID_CUES
        if in_money or amt_after or amt_before:
            why = "inside spaCy MONEY" if in_money else f"amount cue '{(sorted(amt_after) or [amt_before])[0]}'"
            cat, val = "amounts", _fmt(float(s)) if "." in s else str(int(s))
        elif "." not in s and len(s) >= 7:
            cat, val, why = "digit_strings", s, "digit run of 7+ digits"
        elif "." not in s and len(s) >= 4 and id_cue:
            cat, val, why = "digit_strings", s, f"4+ digits after cue '{sorted(id_cue)[0]}'"
        else:
            cat, val, why = "numbers", _fmt(float(s)) if "." in s else str(int(s)), "plain number"
        ents.append(dict(group="numeric", cat=cat, value=val, text=s, span=[a, b], rule=why))
    return ents, text


def name_sim(a, b):
    """(similarity, how). Whole-string Jaro-Winkler; if one name has fewer words, also the best
    same-length word window of the longer one (handles NER spans that merge two entities,
    e.g. 'sharmaa of hdfc bank' vs 'hdfc bank')."""
    full = JaroWinkler.normalized_similarity(a, b)
    sa, sb = a.split(), b.split()
    if len(sa) == len(sb) or not sa or not sb:
        return full, "whole"
    short, long_ = (sa, sb) if len(sa) < len(sb) else (sb, sa)
    k = len(short)
    win = max(JaroWinkler.normalized_similarity(" ".join(short), " ".join(long_[i:i + k]))
              for i in range(len(long_) - k + 1))
    return (win, "word window") if win > full else (full, "whole")


def match_entities(ref_ents, hyp_ents):
    """One-to-one greedy matching. Returns (ref matched flags, hyp matched flags, list of (i, j, sim, how))."""
    cand = []
    for i, r in enumerate(ref_ents):
        for j, h in enumerate(hyp_ents):
            if r["group"] != h["group"]:
                continue
            if r["group"] == "name":
                sim, how = name_sim(r["value"], h["value"])
                if sim >= NAME_MATCH_JW:
                    cand.append((sim, i, j, how))
            elif r["value"] == h["value"]:
                cand.append((1.0, i, j, "exact value"))
    cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_r, used_h, matches = set(), set(), []
    for sim, i, j, how in cand:
        if i not in used_r and j not in used_h:
            used_r.add(i); used_h.add(j); matches.append((i, j, sim, how))
    return ([i in used_r for i in range(len(ref_ents))], [j in used_h for j in range(len(hyp_ents))], matches)


def best_near_miss(e, others):
    """For an unmatched entity, the closest same-group candidate (helps spot spelling / ASR / NER-span issues)."""
    same = [o for o in others if o["group"] == e["group"]]
    if not same:
        return None
    if e["group"] == "name":
        s, v = max((name_sim(e["value"], o["value"])[0], o["value"]) for o in same)
        return dict(value=v, similarity=r4(s))
    return dict(candidates=[o["value"] for o in same][:5])


print(extract_entities("Please send five lakh rupees to account number nine eight seven six five four three two one "
                       "by tomorrow, Mr. Sharma from HDFC Bank in Varanasi.")[0])

# ====================================================================================================
# TR = "E_entities"
# ====================================================================================================
TR = "E_entities"
for r in tqdm(RECORDS, desc="Entities"):
    rid = r["id"]
    if not todo(rid, "e_ref_n", TR):
        continue
    ref_e, ref_canon = extract_entities(" ".join(r["ref_sents"]))
    hyp_e, hyp_canon = extract_entities(STORE.get(rid).get("hyp_text", ""))
    ref_ok, hyp_ok, matches = match_entities(ref_e, hyp_e)
    per_cat = {}
    for e, ok in zip(ref_e, ref_ok):
        c = per_cat.setdefault(e["cat"], [0, 0])
        c[0] += 1; c[1] += int(ok)
    STORE.update(rid, e_ref_n=len(ref_e), e_hyp_n=len(hyp_e), e_matched=len(matches), e_per_category=per_cat)
    trace(TR).put(rid, dict(
        ref_text_canonical=ref_canon, hyp_text_canonical=hyp_canon,
        n_ref=len(ref_e), n_hyp=len(hyp_e), n_matched=len(matches),
        recall=r4(len(matches) / len(ref_e)) if ref_e else None,
        precision=r4(len(matches) / len(hyp_e)) if hyp_e else None,
        per_category={c: dict(ref=n, matched=m) for c, (n, m) in per_cat.items()},
        ref_entities=[dict(**e, matched=ok) for e, ok in zip(ref_e, ref_ok)],
        hyp_entities=[dict(**e, matched=ok) for e, ok in zip(hyp_e, hyp_ok)],
        matches=[dict(cat=ref_e[i]["cat"], ref=ref_e[i]["text"], hyp=hyp_e[j]["text"],
                      ref_value=ref_e[i]["value"], hyp_value=hyp_e[j]["value"], similarity=r4(s), matched_by=how)
                 for i, j, s, how in matches],
        missed_ref_entities=[dict(cat=e["cat"], text=e["text"], value=e["value"], nearest=best_near_miss(e, hyp_e))
                             for e, ok in zip(ref_e, ref_ok) if not ok],
        spurious_hyp_entities=[dict(cat=e["cat"], text=e["text"], value=e["value"], nearest=best_near_miss(e, ref_e))
                               for e, ok in zip(hyp_e, hyp_ok) if not ok],
    ))
save_all()
print("E1/E2 done")

# ====================================================================================================
# from silero_vad import load_silero_vad, get_speech_timestamps
# ====================================================================================================
from silero_vad import load_silero_vad, get_speech_timestamps

VAD = load_silero_vad()


def vad_segments(wav, sr):
    w16 = soxr.resample(wav, sr, 16000) if sr != 16000 else wav
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(w16, dtype=np.float32)), VAD,
                               sampling_rate=16000, return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def cached_vad(rid, kind):
    """kind = 'in' (Hindi input) or 'out' (English output); cached on disk."""
    p = OUT / "vad" / f"{rid}.{kind}.json"
    if p.exists():
        return [tuple(x) for x in read_json(p)]
    path = REC[rid]["audio"] if kind == "in" else STORE.get(rid)["out_wav"]
    segs = vad_segments(load_audio(path, 16000), 16000)
    write_json(p, segs)
    return segs


def laal_detail(words, src_dur, ref_len):
    """LAAL with every term. words = [(word, end time)] sorted by end time."""
    if not words or src_dur <= 0:
        return None, dict(note="no output words" if not words else "zero input duration")
    delays = [d for _, d in words]
    gamma = max(len(delays), ref_len) / src_dur
    tau = next((i + 1 for i, d in enumerate(delays) if d >= src_dur), len(delays))
    terms = [delays[i] - i / gamma for i in range(tau)]
    val = float(np.mean(terms))
    rows = [dict(i=i + 1, word=w, end_s=r4(d, 3), ideal_s=r4(i / gamma, 3) if i < tau else None,
                 lag_term_s=r4(terms[i], 3) if i < tau else None, in_tau=i < tau)
            for i, (w, d) in enumerate(words)]
    return val, dict(gamma_words_per_s=r4(gamma), tau=tau, n_output_words=len(delays), ref_len_words=ref_len,
                     formula=f"mean of {tau} lag terms = {val:.3f} s", words=rows)


TR = "L_latency"
for r in tqdm(RECORDS, desc="Latency"):
    rid = r["id"]
    if not (todo(rid, "l1_laal", TR) or todo(rid, "start_offset")):
        continue
    t, s = TXT[rid], STORE.get(rid)
    vin, vout = cached_vad(rid, "in"), cached_vad(rid, "out")
    words = sorted(((w["w"], w["end"]) for w in t["words"] if w.get("end") is not None), key=lambda x: x[1])
    src_dur = s["input_dur_s"]
    if r["hi_words"]:
        src_last, src_last_from = r["hi_words"][-1]["end"], "dataset Hindi word timings"
    elif vin:
        src_last, src_last_from = vin[-1][1], "input VAD"
    else:
        src_last, src_last_from = src_dur, "input duration (no VAD speech found)"
    l1, l1_tr = laal_detail(words, src_dur, len(t["ref_lex"].split()))
    l2 = (words[-1][1] - src_last) if words else None
    so = (vout[0][0] - vin[0][0]) if (vin and vout) else None
    STORE.update(rid, l1_laal=l1, l2_end_offset=l2, start_offset=so)
    trace(TR).put(rid, dict(
        input_dur_s=r4(src_dur, 3), input_vad=[[r4(a, 3), r4(b, 3)] for a, b in vin],
        output_vad=[[r4(a, 3), r4(b, 3)] for a, b in vout],
        L1_laal_s=r4(l1, 3), L1_detail=l1_tr,
        L2_end_offset_s=r4(l2, 3), L2_detail=dict(last_english_word_end_s=r4(words[-1][1], 3) if words else None,
                                                  last_hindi_speech_end_s=r4(src_last, 3), hindi_end_from=src_last_from),
        start_offset_s=r4(so, 3), start_offset_detail=dict(first_english_onset_s=r4(vout[0][0], 3) if vout else None,
                                                    first_hindi_onset_s=r4(vin[0][0], 3) if vin else None),
        rtf_mean_on_this_gpu=r4(s.get("rtf_mean")), timeline_mode=TIMELINE_MODE))
save_all()
print("L1, L2 and start offset done")

# ====================================================================================================
# # ================= L3 context-aware lag: IndicTrans2 contextual align
# ====================================================================================================
# ================= L3 context-aware lag: IndicTrans2 contextual alignment =================
# Same alignment method as the Part 1 silence-schedule notebook (dataset side), applied to the
# model's OUTPUT words, so the metric measures the behaviour the fine-tune is trained toward.
import hashlib
from rapidfuzz.distance import Levenshtein as _Lev

# Explicit punctuation set: a \w regex would also strip Devanagari vowel signs.
_PUNCT = set(".,;:!?\"'()[]{}<>«»“”‘’—–-…।॥/\\|*")


def _strip_p(w):
    return "".join(ch for ch in w if ch not in _PUNCT)


def _hn(w):
    return _strip_p(w).lower()


def _merge_punct_only(items):
    """Glue punctuation-only tokens (e.g. a lone '।') onto the previous word."""
    out = []
    for w, s, e in items:
        w = (w or "").strip()
        if not w:
            continue
        if not _hn(w):
            if out:
                out[-1] = (out[-1][0] + w, out[-1][1], out[-1][2])
            continue
        out.append((w, s, e))
    return out


def _hw_items(raw):
    """Manifest hi_words as [{w, start, end}] or [w, start, end] -> [(w, start, end)]."""
    out = []
    for x in raw or []:
        if isinstance(x, dict):
            w, s, e = x.get("w", x.get("word", "")), x.get("start"), x.get("end")
        else:
            w, s, e = x[0], x[1], x[2]
        if s is None or e is None:
            continue
        out.append((str(w), float(s), float(e)))
    return _merge_punct_only(out)


def _gold_tokens(text):
    return [w for w, _, _ in _merge_punct_only([(t, 0.0, 0.0) for t in (text or "").split()])]


def transfer_times(gold, asr):
    """Give each manifest Hindi word the time of its Whisper match (word-level edit alignment).
    Unmatched manifest words share the time span of the Whisper words they replaced, or the gap they fall in."""
    G, A = [_hn(w) for w in gold], [_hn(w) for w, _, _ in asr]
    times, matched = [None] * len(gold), 0
    for op in _Lev.opcodes(G, A):
        tag, i1, i2, j1, j2 = op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end
        if tag == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = (asr[j1 + k][1], asr[j1 + k][2])
            matched += i2 - i1
        elif tag in ("replace", "delete"):
            if j2 > j1:
                a, b = asr[j1][1], asr[j2 - 1][2]
            else:
                a = asr[j1 - 1][2] if j1 > 0 else (asr[0][1] if asr else 0.0)
                b = asr[j1][1] if j1 < len(asr) else a
            b = max(a, b)
            n = i2 - i1
            for k in range(n):
                times[i1 + k] = (a + k * (b - a) / n, a + (k + 1) * (b - a) / n)
    return times, matched


def hindi_timed_words(r):
    """[(word, start, end)] for the Hindi input, plus where the words and times came from."""
    if r["hi_words"]:
        items = _hw_items(r["hi_words"])
        if items:
            return items, "manifest hi_words", {}
    p = OUT / "asr" / f"{r['id']}.hi.json"
    if not p.exists():
        return [], "none (no manifest hi_words, no Hindi ASR)", {}
    asr = _merge_punct_only([(w["w"], w["start"], w["end"]) for w in read_json(p)["words"]
                             if w.get("start") is not None and w.get("end") is not None])
    if not asr:
        return [], "none (Hindi ASR found no words)", {}
    gold = _gold_tokens(r["hi_text"])
    if gold:
        times, matched = transfer_times(gold, asr)
        cov = matched / len(gold)
        info = dict(manifest_words=len(gold), whisper_words=len(asr), exact_matches=matched,
                    transfer_coverage=r4(cov, 3))
        if cov >= L3_MIN_TRANSFER_COVERAGE and all(t is not None for t in times):
            return [(w, a, b) for w, (a, b) in zip(gold, times)], "manifest hi_text + Whisper-hi timings", info
        return asr, f"Whisper-hi words (manifest text matched only {cov:.0%})", info
    return asr, "Whisper-hi words", dict(whisper_words=len(asr))


# ---------------- IndicTrans2 scorer (loaded lazily, freed after the cell) ----------------
_IT = {}


def _load_it():
    if _IT:
        return _IT
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    try:
        from IndicTransToolkit import IndicProcessor
    except Exception:
        try:
            from IndicTransToolkit.IndicTransToolkit import IndicProcessor
        except Exception:
            from IndicTransToolkit.processor import IndicProcessor
    tok = AutoTokenizer.from_pretrained(L3_IT_MODEL, trust_remote_code=True, token=HF_TOKEN_IT)
    model = AutoModelForSeq2SeqLM.from_pretrained(L3_IT_MODEL, trust_remote_code=True, token=HF_TOKEN_IT,
                                                  torch_dtype=getattr(torch, L3_DTYPE)).to(DEVICE).eval()
    start = model.config.decoder_start_token_id
    if start is None:
        start = model.generation_config.decoder_start_token_id
    assert start is not None, "IndicTrans2: no decoder_start_token_id"
    _IT.update(tok=tok, model=model, ip=IndicProcessor(inference=True), start=start)
    return _IT


def _tgt_ids(text):
    tok = _IT["tok"]
    try:
        with tok.as_target_tokenizer():
            return tok(text, add_special_tokens=False)["input_ids"]
    except AttributeError:
        return tok(text, add_special_tokens=False)["input_ids"]


def _target_spans(words):
    """Token range of each English word, from cumulative prefixes (proportional fallback if the tokenizer disagrees)."""
    spans, prev = [], 0
    for i in range(len(words)):
        n = len(_tgt_ids(" ".join(words[:i + 1])))
        spans.append((prev, n))
        prev = n
    full = _tgt_ids(" ".join(words))
    fallback = prev != len(full) or any(b <= a for a, b in spans)
    if fallback:
        T = len(full)
        spans = [(round(i * T / len(words)), max(round((i + 1) * T / len(words)), round(i * T / len(words)) + 1))
                 for i in range(len(words))]
        spans = [(min(a, T - 1), min(b, T)) for a, b in spans]
    return full, spans, fallback


def _preprocess(prefixes):
    ip = _IT["ip"]
    try:
        return ip.preprocess_batch(prefixes, src_lang="hin_Deva", tgt_lang="eng_Latn")
    except Exception:
        out = []
        for p in prefixes:
            try:
                out += ip.preprocess_batch([p], src_lang="hin_Deva", tgt_lang="eng_Latn")
            except Exception:
                out += [p if p.strip() else " "]
        return out


@torch.inference_mode()
def _score_chunk(hi_words, en_words):
    """(n+1, m) matrix: log-prob of each English word given Hindi prefix 0..n (teacher-forced)."""
    it = _load_it()
    tok, model = it["tok"], it["model"]
    n = len(hi_words)
    proc = _preprocess([" ".join(hi_words[:k]) for k in range(n + 1)])
    full, spans, fallback = _target_spans(en_words)
    T = len(full)
    tgt = torch.tensor([full], dtype=torch.long, device=DEVICE)
    dec = torch.cat([torch.full((1, 1), it["start"], dtype=torch.long, device=DEVICE), tgt[:, :-1]], 1)
    out = np.full((n + 1, len(en_words)), -1e9, dtype=np.float32)
    for i in range(0, n + 1, L3_BATCH):
        chunk = proc[i:i + L3_BATCH]
        b = len(chunk)
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=L3_MAX_TOKENS).to(DEVICE)
        logits = model(**enc, decoder_input_ids=dec.repeat(b, 1), use_cache=False).logits[:, :T, :].float()
        # gather - logsumexp: same as log_softmax + gather, without a second vocab-sized tensor
        tlp = logits.gather(-1, tgt.expand(b, -1).unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
        for j, (a, bb) in enumerate(spans):
            out[i:i + b, j] = tlp[:, a:bb].sum(1).cpu().numpy()
        del logits, tlp
    return out, fallback


def l3_chunks(n, m):
    """One block if it fits, else K proportional blocks; each Hindi block gets L3_CHUNK_OVERLAP words of context on both sides."""
    if n <= L3_MAX_WORDS and m <= L3_MAX_WORDS:
        return [(0, m, 0, n)]
    K = int(math.ceil(max(n / L3_MAX_WORDS, m / L3_MAX_WORDS)))
    out = []
    for k in range(K):
        e0, e1 = round(k * m / K), round((k + 1) * m / K)
        h0 = max(0, round(k * n / K) - L3_CHUNK_OVERLAP)
        h1 = min(n, round((k + 1) * n / K) + L3_CHUNK_OVERLAP)
        if e1 > e0 and h1 > h0:
            out.append((e0, e1, h0, h1))
    return out


def l3_score_matrices(rid, hi_words, en_words):
    """Score matrices per chunk, cached in l3_scores/<rid>.npz (retuning the policy then needs no GPU)."""
    key = hashlib.md5(json.dumps([L3_IT_MODEL, hi_words, en_words, L3_MAX_WORDS, L3_CHUNK_OVERLAP],
                                 ensure_ascii=False).encode("utf-8")).hexdigest()
    p = OUT / "l3_scores" / f"{rid}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        z = np.load(p, allow_pickle=False)
        if str(z["key"]) == key:
            meta = json.loads(str(z["meta"]))
            return [(e0, e1, h0, h1, z[f"c{k}"].astype(np.float32), fb) for k, (e0, e1, h0, h1, fb) in enumerate(meta)], True
    res = []
    for e0, e1, h0, h1 in l3_chunks(len(hi_words), len(en_words)):
        S, fb = _score_chunk(hi_words[h0:h1], en_words[e0:e1])
        res.append((e0, e1, h0, h1, S, fb))
    np.savez_compressed(p, key=np.array(key), meta=np.array(json.dumps([[a, b, c, d, f] for a, b, c, d, _, f in res])),
                        **{f"c{k}": x[4].astype(np.float16) for k, x in enumerate(res)})
    return res, False


def l3_arrivals(S, prior_local):
    """Part 1 arrival rule. Per English word: change point = Hindi word with the largest log-prob jump,
    searched in an asymmetric window around the prior (Hindi SOV -> English SVO), minus a distance penalty.
    arrival = change point + L3_CP_OFFSET. k_suf (Hibiki-style sufficiency point) is kept as a diagnostic."""
    n, m = S.shape[0] - 1, S.shape[1]
    res = []
    for j in range(m):
        col = S[:, j]
        jump = col[1:] - col[:-1]
        jf = min(max(float(prior_local[j]), 1.0), float(n))
        lo = max(1, int(round(jf)) - L3_WIN_BACK)
        hi = min(n, int(round(jf)) + L3_WIN_FWD)
        ks = np.arange(lo, hi + 1)
        diff = ks - jf
        pen = np.where(diff >= 0, L3_PRIOR_LAMBDA_FWD * diff, L3_PRIOR_LAMBDA_BACK * (-diff))
        cp = int(ks[int(np.argmax(jump[lo - 1:hi] - pen))])
        gain = float(col[n] - col[0])
        eps = max(L3_EPS_NATS, L3_EPS_FRAC * max(gain, 0.0))
        hit = np.where(col[1:] >= col[n] - eps)[0]
        ksuf = int(hit[0]) + 1 if len(hit) else n
        a = min(n, cp + L3_CP_OFFSET)
        a = min(max(int(round((1.0 - L3_KSUF_BLEND) * a + L3_KSUF_BLEND * ksuf)), 1), n)
        res.append(dict(cp=cp, arrival=a, jump=float(jump[cp - 1]), ksuf=ksuf, gain=gain, prior=jf,
                        at_edge=bool((cp == lo and lo > 1) or (cp == hi and hi < n))))
    return res


def l3_align(rid, hw, ew):
    """Global (1-based Hindi index) arrival info for every English output word."""
    n, m = len(hw), len(ew)
    hi_words, en_words = [w for w, _, _ in hw], [w for w, _, _ in ew]
    # Prior = rank position. Deliberately NOT the output word's time: that would centre the search
    # on what the model did and pull the measured lag toward zero.
    prior = [(j + 0.5) * n / m for j in range(m)]
    mats, cached = l3_score_matrices(rid, hi_words, en_words)
    al = [None] * m
    for e0, e1, h0, h1, S, fb in mats:
        for t, a in enumerate(l3_arrivals(S, [prior[e0 + t] - h0 for t in range(e1 - e0)])):
            if al[e0 + t] is None:
                al[e0 + t] = dict(a, cp=a["cp"] + h0, arrival=a["arrival"] + h0, ksuf=a["ksuf"] + h0,
                                  prior=r4(a["prior"] + h0, 2), span_fallback=bool(fb))
    chunks = [[e0, e1, h0, h1] for e0, e1, h0, h1, _, _ in mats]
    return al, chunks, cached


def hindi_units(r, hw):
    """Sentence units over the Hindi words: manifest sentences if their word counts add up,
    else Hindi end punctuation, else pauses > L3_UNIT_PAUSE_S. Returns ([(i0, i1)], source), i1 exclusive."""
    n = len(hw)
    counts = [len(_gold_tokens(s)) for s in r.get("hi_sents") or []]
    if counts and sum(counts) == n and len(counts) > 0:
        out, i = [], 0
        for c in counts:
            out.append((i, i + c)); i += c
        return out, "manifest sentences"
    ends = [i for i, (w, _, _) in enumerate(hw) if (w.rstrip("\"'”’)")[-1:] or "x") in "।?!."]
    if ends:
        src = "Hindi punctuation"
    else:
        ends = [i for i in range(n - 1) if hw[i + 1][1] - hw[i][2] > L3_UNIT_PAUSE_S]
        src = f"pauses > {L3_UNIT_PAUSE_S} s"
    if not ends or ends[-1] != n - 1:
        ends.append(n - 1)
    out, i = [], 0
    for e in ends:
        if e >= i:
            out.append((i, e + 1)); i = e + 1
    return out, src


def l3_lag(hw, ew, al):
    """Per-word excess delay over what the Hindi word order requires."""
    rows, need, vals = [], None, []
    n_ant = n_late = 0
    for j, ((w, s, e), a) in enumerate(zip(ew, al)):
        weak = j > 0 and a["jump"] < L3_MIN_JUMP_NATS
        own = None if weak else hw[a["arrival"] - 1][2]          # need time (change point + offset, as in training)
        content = None if weak else hw[a["cp"] - 1][2]           # end of the Hindi word that carries the content
        row = dict(j=j, word=w, start_s=r4(s, 3), end_s=r4(e, 3),
                   change_point=a["cp"], change_point_hi=hw[a["cp"] - 1][0],
                   arrival=a["arrival"], arrival_hi=hw[a["arrival"] - 1][0],
                   jump_nats=r4(a["jump"], 3), gain_nats=r4(a["gain"], 3), k_suf=a["ksuf"],
                   prior=a["prior"], at_window_edge=a["at_edge"], weak_jump=weak,
                   content_heard_s=r4(content, 3), own_need_s=r4(own, 3))
        if weak and need is None:
            row.update(need_s=None, excess_s=None, flag="not scored (weak jump, no earlier requirement)")
            rows.append(row)
            continue
        if not weak and s < content - L3_ANTICIPATION_TOL_S:
            n_ant += 1
            vals.append(0.0)
            row.update(need_s=r4(need, 3), excess_s=None,
                       flag="anticipated (said before its Hindi content was heard)")
            rows.append(row)
            continue
        if not weak:
            need = own if need is None else max(need, own)
        ex = s - need
        vals.append(max(0.0, ex))
        if ex > L3_LATE_S:
            n_late += 1
            flag = f"late > {L3_LATE_S:g} s"
        elif ex < 0 and not weak and s < own:
            flag = "ok (after its content, before the training target)"
        elif ex < 0:
            flag = "ok (said earlier than word order requires)"
        else:
            flag = "ok"
        if weak:
            flag += " [weak jump: carried running need]"
        row.update(need_s=r4(need, 3), excess_s=r4(ex, 3), flag=flag)
        rows.append(row)
    return rows, vals, n_ant, n_late


def l3_wait_for_end(hw, al, ew, units):
    """A unit (>= L3_UNIT_MIN_WORDS words) waited for its end if its first aligned English word
    starts after the unit's last Hindi word ends."""
    res = []
    for i0, i1 in units:
        if i1 - i0 < L3_UNIT_MIN_WORDS:
            continue
        starts = [ew[j][1] for j, a in enumerate(al)
                  if i0 < a["cp"] <= i1 and not (j > 0 and a["jump"] < L3_MIN_JUMP_NATS)]
        unit_end = hw[i1 - 1][2]
        if not starts:
            res.append(dict(hi_words=[i0 + 1, i1], text=" ".join(w for w, _, _ in hw[i0:i1]),
                            unit_end_s=r4(unit_end, 3), first_en_start_s=None, waited=None,
                            note="no English word aligned to this unit"))
            continue
        first = min(starts)
        res.append(dict(hi_words=[i0 + 1, i1], text=" ".join(w for w, _, _ in hw[i0:i1]),
                        unit_end_s=r4(unit_end, 3), first_en_start_s=r4(first, 3), waited=bool(first > unit_end)))
    return res


# ====================================================================================================
# TR = "L3_context_lag"
# ====================================================================================================
TR = "L3_context_lag"
pending = [r for r in RECORDS if todo(r["id"], "l3_ctx_lag", TR)]
print(f"L3: {len(pending)} records")
_l3_cfg = dict(aligner=f"IndicTrans2 prefix log-prob ({L3_IT_MODEL}, {L3_DTYPE})",
               win_back=L3_WIN_BACK, win_fwd=L3_WIN_FWD, prior_lambda_back=L3_PRIOR_LAMBDA_BACK,
               prior_lambda_fwd=L3_PRIOR_LAMBDA_FWD, min_jump_nats=L3_MIN_JUMP_NATS, cp_offset=L3_CP_OFFSET,
               ksuf_blend=L3_KSUF_BLEND, anticipation_tol_s=L3_ANTICIPATION_TOL_S, late_s=L3_LATE_S)
for i, r in enumerate(tqdm(pending, desc="L3 context lag")):
    rid = r["id"]
    hw, hi_src, hi_info = hindi_timed_words(r)
    ew = [(w["w"].strip(), float(w["start"]), float(w["end"])) for w in TXT[rid]["words"]
          if w.get("start") is not None and w.get("end") is not None and _strip_p(w["w"].strip())]
    base = dict(hindi_timing_source=hi_src, hindi_timing_info=hi_info, n_hindi_words=len(hw),
                n_output_words=len(ew), policy=_l3_cfg)
    if not hw or not ew:
        STORE.update(rid, l3_ctx_lag=None, l3_scored_words=None, l3_anticipated=None, l3_late_words=None,
                     l3_units=None, l3_units_waited=None, l3_hi_timing_source=hi_src)
        trace(TR).put(rid, dict(base, note="no Hindi word timings" if not hw else "no output words"))
        continue
    al, chunks, cached = l3_align(rid, hw, ew)
    rows, vals, n_ant, n_late = l3_lag(hw, ew, al)
    units, unit_src = hindi_units(r, hw)
    wfe = l3_wait_for_end(hw, al, ew, units)
    wfe_eval = [u for u in wfe if u["waited"] is not None]
    enough = len(vals) >= L3_MIN_SCORED_WORDS
    lag = float(np.mean(vals)) if enough else None
    STORE.update(rid, l3_ctx_lag=lag,
                 l3_scored_words=len(vals) if enough else None,
                 l3_anticipated=n_ant if enough else None,
                 l3_late_words=n_late if enough else None,
                 l3_units=len(wfe_eval), l3_units_waited=sum(u["waited"] for u in wfe_eval),
                 l3_hi_timing_source=hi_src)
    m = len(ew)
    trace(TR).put(rid, dict(
        base,
        L3_context_lag_s=r4(lag, 3),
        note="" if enough else f"fewer than {L3_MIN_SCORED_WORDS} scored words: L3 not reported",
        formula=f"mean of max(0, excess) over {len(vals)} scored words = {lag:.3f} s" if enough else None,
        scored_words=len(vals), anticipated_words=n_ant, late_words=n_late,
        anticipation_rate=r4(n_ant / len(vals), 3) if vals else None,
        diagnostics=dict(
            weak_jump_share=r4(sum(x["weak_jump"] for x in rows) / m, 3),
            window_edge_share=r4(sum(x["at_window_edge"] for x in rows) / m, 3),
            mean_abs_cp_minus_ksuf_words=r4(np.mean([abs(a["cp"] - a["ksuf"]) for a in al]), 2),
            low_gain_share=r4(np.mean([a["gain"] < L3_MIN_JUMP_NATS for a in al]), 3),
            span_fallback=any(a["span_fallback"] for a in al),
            chunks=chunks, scores_cached=cached),
        hindi_words=[[k + 1, w, r4(s, 3), r4(e, 3)] for k, (w, s, e) in enumerate(hw)],
        words=rows,
        units_source=unit_src, units=wfe,
        wait_for_end=dict(evaluated=len(wfe_eval), waited=sum(u["waited"] for u in wfe_eval))))
    if i % 10 == 0:
        save_all()
save_all()
if _IT:
    _IT.clear()
    free_gpu()
    delete_hf_weights(L3_IT_MODEL)
print("L3 done")


# ====================================================================================================
# def trimmed_output(rid):
# ====================================================================================================
def trimmed_output(rid):
    """(English output at 16 kHz with silences > LONG_PAUSE_S shortened to TRIM_KEEP_S or None, trim log)."""
    segs = cached_vad(rid, "out")
    w = load_audio(STORE.get(rid)["out_wav"], 16000)
    info = dict(output_dur_s=r4(len(w) / 16000, 3), speech_segments=[[r4(a, 3), r4(b, 3)] for a, b in segs],
                gaps_shortened=[], trimmed_dur_s=0.0, note="")
    if not segs:
        info["note"] = "no speech detected in output: not scored"
        return None, info
    pieces, prev_end = [], None
    for a, b in segs:
        if prev_end is not None:
            gap = a - prev_end
            if gap > LONG_PAUSE_S:
                pieces.append(np.zeros(int(TRIM_KEEP_S * 16000), np.float32))
                info["gaps_shortened"].append(dict(at_s=r4(prev_end, 3), gap_s=r4(gap, 3), kept_s=TRIM_KEEP_S))
            else:
                pieces.append(w[int(prev_end * 16000):int(a * 16000)])
        pieces.append(w[int(a * 16000):int(b * 16000)])
        prev_end = b
    out = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
    info["trimmed_dur_s"] = r4(len(out) / 16000, 3)
    if len(out) < 8000:
        info["note"] = "less than 0.5 s of speech: not scored"
        return None, info
    return out, info

# ====================================================================================================
# A1 UTMOS
# ====================================================================================================
TR = "A1_utmos"
pending = [r["id"] for r in RECORDS if todo(r["id"], "a1_utmos", TR)]
print(f"A1: {len(pending)} records")
if pending:
    UTMOS = torch.hub.load(*UTMOS_HUB, trust_repo=True, skip_validation=True).to(DEVICE).eval()
    for rid in tqdm(pending, desc="UTMOS"):
        w, info = trimmed_output(rid)
        score = None
        if w is not None:
            with torch.inference_mode():
                score = float(UTMOS(torch.from_numpy(w).unsqueeze(0).to(DEVICE), 16000).item())
        STORE.update(rid, a1_utmos=score)
        trace(TR).put(rid, dict(model=":".join(UTMOS_HUB), utmos=r4(score), **info))
    save_all()
    del UTMOS
    free_gpu()

# ====================================================================================================
# from torchmetrics.functional.audio.dnsmos import deep_noise_suppressio
# ====================================================================================================
from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos

TR = "A2_dnsmos"
pending = [r["id"] for r in RECORDS if todo(r["id"], "a2_dnsmos_ovrl", TR)]
print(f"A2: {len(pending)} records")
for rid in tqdm(pending, desc="DNSMOS"):
    w, info = trimmed_output(rid)
    if w is None:
        STORE.update(rid, a2_dnsmos_ovrl=None, a2_dnsmos_sig=None, a2_dnsmos_bak=None)
        trace(TR).put(rid, dict(p808=None, sig=None, bak=None, ovrl=None, **info))
        continue
    p808, sig, bak, ovr = dnsmos(torch.from_numpy(w), 16000, False, device="cpu").tolist()
    STORE.update(rid, a2_dnsmos_ovrl=ovr, a2_dnsmos_sig=sig, a2_dnsmos_bak=bak)
    trace(TR).put(rid, dict(p808=r4(p808), sig=r4(sig), bak=r4(bak), ovrl=r4(ovr), **info))
save_all()

# ====================================================================================================
# TR = "A3_pauses"
# ====================================================================================================
TR = "A3_pauses"
for r in RECORDS:
    rid = r["id"]
    if not todo(rid, "a3_long_pauses_per_min", TR):
        continue
    segs = cached_vad(rid, "out")
    src_dur = STORE.get(rid).get("input_dur_s")
    if not segs:
        STORE.update(rid, a3_long_pauses_per_min=None, a3_long_pauses=None)
        trace(TR).put(rid, dict(note="no speech detected in output", gaps=[]))
        continue
    gaps = []
    for (a0, b0), (a1, b1) in zip(segs, segs[1:]):
        g = a1 - b0
        gaps.append(dict(start_s=r4(b0, 3), end_s=r4(a1, 3), gap_s=r4(g, 3), long=g > LONG_PAUSE_S,
                         when="during input" if src_dur and b0 < src_dur else "after input end"))
    n_long = sum(g["long"] for g in gaps)
    minutes = (segs[-1][1] - segs[0][0]) / 60
    rate = (n_long / minutes) if minutes > 0 else None
    STORE.update(rid, a3_long_pauses=n_long, a3_long_pauses_per_min=rate)
    trace(TR).put(rid, dict(threshold_s=LONG_PAUSE_S, speech_span_min=r4(minutes), n_long=n_long,
                            long_pauses_per_min=r4(rate), total_long_pause_s=r4(sum(g["gap_s"] for g in gaps if g["long"]), 3),
                            gaps=gaps))
save_all()
print("A3 done")

# ====================================================================================================
# rows = [STORE.get(r["id"]) for r in RECORDS]
# ====================================================================================================
rows = [STORE.get(r["id"]) for r in RECORDS]
rng = np.random.default_rng(SEED)


def _mean(key):
    return lambda rs: float(np.mean([x[key] for x in rs]))


def _p90(key):
    return lambda rs: float(np.percentile([x[key] for x in rs], 90))


def _ratio(num, den):
    return lambda rs: (sum(x[num] for x in rs) / max(1, sum(x[den] for x in rs)))


def _chrf(rs):
    return CHRF_PP.corpus_score([x["hyp_lex"] for x in rs], [[x["ref_lex"] for x in rs]]).score


METRICS = [
    # name, KPI, required keys, statistic, direction
    ("T1_metricx",                  "translation", ["t1_metricx"], _mean("t1_metricx"), "lower"),
    ("T2_chrf++",                   "translation", ["hyp_lex", "ref_lex"], _chrf, "higher"),
    ("T3_mqm_per100_words",         "translation", ["t3_mqm_per100"], _mean("t3_mqm_per100"), "lower"),
    ("T3_critical_error_rate",      "translation", ["t3_has_critical"], _mean("t3_has_critical"), "lower"),
    ("I1_intent_pass_rate",         "intent", ["i1_pass"], _mean("i1_pass"), "higher"),
    ("I2_nli_contradiction_rate",   "intent", ["i2_pairs"], _ratio("i2_contradictions", "i2_pairs"), "lower"),
    ("I3_negation_flip_rate",       "intent", ["i3_neg_ref_sents"], _ratio("i3_flips", "i3_neg_ref_sents"), "lower"),
    ("E1_entity_recall",            "entity", ["e_ref_n"], _ratio("e_matched", "e_ref_n"), "higher"),
    ("E2_entity_precision",         "entity", ["e_hyp_n"], _ratio("e_matched", "e_hyp_n"), "higher"),
    ("L1_laal_s",                   "latency", ["l1_laal"], _mean("l1_laal"), "lower"),
    ("L1_laal_p90_s",               "latency", ["l1_laal"], _p90("l1_laal"), "lower"),
    ("L2_end_offset_s",             "latency", ["l2_end_offset"], _mean("l2_end_offset"), "lower"),
    ("L2_end_offset_p90_s",         "latency", ["l2_end_offset"], _p90("l2_end_offset"), "lower"),
    ("L3_context_lag_s",            "latency", ["l3_ctx_lag"], _mean("l3_ctx_lag"), "lower"),
    ("L3_context_lag_p90_s",        "latency", ["l3_ctx_lag"], _p90("l3_ctx_lag"), "lower"),
    ("L3_anticipation_rate",        "latency", ["l3_ctx_lag", "l3_scored_words"], _ratio("l3_anticipated", "l3_scored_words"), "info"),
    ("L3_wait_for_end_rate",        "latency", ["l3_units"], _ratio("l3_units_waited", "l3_units"), "lower"),
    ("diag_start_offset_s",         "latency", ["start_offset"], _mean("start_offset"), "lower"),
    ("diag_start_offset_p90_s",     "latency", ["start_offset"], _p90("start_offset"), "lower"),
    ("A1_utmos",                    "audio", ["a1_utmos"], _mean("a1_utmos"), "higher"),
    ("A2_dnsmos_ovrl",              "audio", ["a2_dnsmos_ovrl"], _mean("a2_dnsmos_ovrl"), "higher"),
    ("A3_long_pauses_per_min",      "audio", ["a3_long_pauses_per_min"], _mean("a3_long_pauses_per_min"), "lower"),
]


def summarise(recs, with_ci=True):
    out, membership = {}, {}
    for name, kpi, keys, stat, direction in METRICS:
        rs = [x for x in recs if all(x.get(k) is not None for k in keys)]
        membership[name] = dict(required_keys=keys, n_included=len(rs),
                                left_out=[x["id"] for x in recs if not all(x.get(k) is not None for k in keys)])
        if not rs:
            out[name] = dict(kpi=kpi, value=None, ci95=None, n=0, better=direction)
            continue
        val = stat(rs)
        ci = None
        if with_ci:
            boots = [stat([rs[i] for i in rng.integers(0, len(rs), len(rs))]) for _ in range(N_BOOTSTRAP)]
            ci = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
        out[name] = dict(kpi=kpi, value=round(float(val), 4), ci95=ci, n=len(rs), better=direction)
    return out, membership


overall, membership = summarise(rows)

# per-category entity recall (point estimates)
cat_tot = {}
for x in rows:
    for c, (n, m) in (x.get("e_per_category") or {}).items():
        t = cat_tot.setdefault(c, [0, 0]); t[0] += n; t[1] += m
entity_recall_by_category = {c: dict(recall=round(m / n, 4) if n else None, n=n) for c, (n, m) in cat_tot.items()}

# per-field intent failure rates (point estimates)
i1 = [x["i1_fields"] for x in rows if x.get("i1_fields")]
intent_field_fail_rate = {f: round(1 - float(np.mean([d[f] for d in i1])), 4) for f in INTENT_FIELDS} if i1 else {}

# MQM error counts by category and severity (from the T3 trace)
mqm_breakdown = {}
for rid, tr in trace("T3_mqm").data.items():
    for e in tr.get("errors", []):
        k = f'{e["category"]}/{e["severity"]}'
        mqm_breakdown[k] = mqm_breakdown.get(k, 0) + 1

# L3 alignment health (point estimates from the L3 trace)
_l3t = [tr for tr in trace("L3_context_lag").data.values() if tr.get("diagnostics")]
l3_alignment_health = dict(
    records_aligned=len(_l3t),
    hindi_timing_sources={s: sum(1 for x in rows if x.get("l3_hi_timing_source") == s)
                          for s in sorted({x.get("l3_hi_timing_source") for x in rows if x.get("l3_hi_timing_source")})},
    mean_weak_jump_share=r4(nanmean([t["diagnostics"]["weak_jump_share"] for t in _l3t])),
    mean_window_edge_share=r4(nanmean([t["diagnostics"]["window_edge_share"] for t in _l3t])),
    mean_abs_cp_minus_ksuf_words=r4(nanmean([t["diagnostics"]["mean_abs_cp_minus_ksuf_words"] for t in _l3t])),
    late_word_share=r4(sum(x.get("l3_late_words") or 0 for x in rows) / max(1, sum(x.get("l3_scored_words") or 0 for x in rows))),
) if _l3t else {}

# per-slice point estimates
slices = sorted({x.get("slice", "all") for x in rows})
by_slice = {}
if len(slices) > 1:
    for sl in slices:
        sub = [x for x in rows if x.get("slice", "all") == sl]
        by_slice[sl] = {k: v["value"] for k, v in summarise(sub, with_ci=False)[0].items()} | {"n_records": len(sub)}

consolidated = dict(
    run_name=RUN_NAME, created=datetime.now().isoformat(timespec="seconds"),
    model_repo=MODEL_REPO_ID, model_revision=MODEL_REVISION,
    testset_repo=TESTSET_REPO_ID, testset_revision=TESTSET_REVISION, n_records=len(rows),
    settings=dict(timeline_mode=TIMELINE_MODE, s2st_dtype=S2ST_DTYPE, asr=f"{ASR_BACKEND}:{ASR_MODEL}",
                  metricx=METRICX_MODEL, llm_judge=f"{LLM_MODEL} @ {LLM_API_BASE}", llm_temperature=LLM_TEMPERATURE,
                  nli=NLI_MODEL, ner=SPACY_NER_MODEL,
                  l3_aligner=f"{L3_IT_MODEL} ({L3_DTYPE})", l3_cp_offset=L3_CP_OFFSET, l3_min_jump_nats=L3_MIN_JUMP_NATS,
                  l3_window=[L3_WIN_BACK, L3_WIN_FWD], l3_anticipation_tol_s=L3_ANTICIPATION_TOL_S, utmos=":".join(UTMOS_HUB), n_bootstrap=N_BOOTSTRAP),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    rtf_mean=nanmean([x.get("rtf_mean") for x in rows]),
    judge_failures=dict(t3=int(sum(x.get("t3_judge_fail", 0) for x in rows)),
                        i1=int(sum(x.get("i1_judge_fail", 0) for x in rows))),
    metrics=overall,
    entity_recall_by_category=entity_recall_by_category,
    intent_field_fail_rate=intent_field_fail_rate,
    mqm_error_counts=dict(sorted(mqm_breakdown.items())),
    l3_alignment_health=l3_alignment_health,
    by_slice=by_slice,
    files=dict(per_record=str(PER_RECORD_PATH),
               traces=sorted(str(p) for p in TRACE_DIR.glob("*.jsonl"))),
)
write_json(CONSOLIDATED_PATH, consolidated)
write_json(TRACE_DIR / "consolidation.json", dict(metrics=membership))
save_all()

table = pd.DataFrame([dict(metric=k, kpi=v["kpi"], value=v["value"],
                           ci95_low=v["ci95"][0] if v["ci95"] else None,
                           ci95_high=v["ci95"][1] if v["ci95"] else None,
                           n=v["n"], better=v["better"]) for k, v in overall.items()])
print(f"Saved {CONSOLIDATED_PATH}\n      {PER_RECORD_PATH}\n      traces in {TRACE_DIR}")
print(f"Mean real-time factor on {consolidated['gpu']}: {consolidated['rtf_mean']}")
print("LLM judge failures:", consolidated["judge_failures"])
display(table)
display(pd.DataFrame(entity_recall_by_category).T)
if l3_alignment_health:
    display(pd.Series(l3_alignment_health, name="L3 alignment health", dtype=object))
if intent_field_fail_rate:
    display(pd.Series(intent_field_fail_rate, name="I1 field failure rate"))

# ====================================================================================================
# def show_trace(stage, rid, max_chars=6000):
# ====================================================================================================
def show_trace(stage, rid, max_chars=6000):
    rec = JsonlStore(TRACE_DIR / f"{stage}.jsonl").data.get(rid)
    if rec is None:
        print(f"no trace for {rid} in {stage}")
        return
    s = json.dumps(rec, ensure_ascii=False, indent=1, default=_jd)
    print(s if len(s) <= max_chars else s[:max_chars] + f"\n... ({len(s) - max_chars} more characters)")


def trace_table(stage, field):
    """One row per item of list field `field` in every record's trace, with the record id."""
    out = []
    for rid, rec in JsonlStore(TRACE_DIR / f"{stage}.jsonl").data.items():
        for item in rec.get(field) or []:
            out.append({"id": rid, **(item if isinstance(item, dict) else {"value": item})})
    return pd.DataFrame(out)


if RECORDS:
    show_trace("E_entities", RECORDS[0]["id"])
    display(trace_table("E_entities", "missed_ref_entities").head(30))
    display(trace_table("T3_mqm", "errors").head(30))
    l3w = trace_table("L3_context_lag", "words")
    if len(l3w):
        display(l3w[l3w["flag"].str.startswith("late")].head(30))          # every word the model held back > 1 s
        display(l3w[l3w["flag"].str.startswith("anticipated")].head(30))   # every word said before its content
    nli_pairs = trace_table("I2_nli", "pairs")
    if len(nli_pairs):
        display(nli_pairs[nli_pairs["contradiction"]].head(30))

# ====================================================================================================
# Package the deliverables for scp
# ====================================================================================================
import tarfile
_tar = Path(OUT_ROOT).parent / f"{RUN_NAME}_results.tar.gz"
with tarfile.open(_tar, "w:gz") as tf:
    tf.add(OUT_ROOT, arcname=RUN_NAME)
print(f"\nALL DONE. Deliverables: {OUT_ROOT}\n          packed into {_tar} ({_tar.stat().st_size / 1e6:.1f} MB)")
