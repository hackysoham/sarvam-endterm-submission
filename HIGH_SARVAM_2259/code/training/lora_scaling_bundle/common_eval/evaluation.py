"""Run the team's s2st_eval pipeline (evaluation/run_eval.py) on a checkpoint.

run_eval.py is kept unchanged and runs in its own virtualenv (it pins
packages that clash with the training environment), as a separate process.

Flow for ``evaluate``:
  1. resolve the checkpoint: "base" (unchanged model), "best"
     (checkpoints/best_validation.json), "latest", or a step directory;
  2. build a self-contained model folder that run_eval.py loads as a local
     checkpoint: model.safetensors (merged LoRA or the base weights), Mimi,
     tokenizer and a config.json whose ``moshi_name``/``mimi_name``/
     ``tokenizer_name`` point at those files. Without this, run_eval.py falls
     back to the names in Kyutai's config and silently downloads Kyutai's
     original Hibiki-Zero weights instead of ours;
  3. launch run_eval.py with the HF token / LLM key in the child's
     environment only (never on the command line, never written to disk),
     tee its output to <out_root>/logs/.

Secrets come from the cluster input exactly as run_eval.py expects:
HF_TOKEN / LLM_API_KEY environment variables if set, otherwise a hidden prompt
on the terminal. ``train --evaluate-after`` asks for them BEFORE training so
the unattended evaluation after the epoch does not stall on a prompt.
"""

from __future__ import annotations

import gc
import getpass
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

SECRET_NAMES = ("HF_TOKEN", "LLM_API_KEY")
OPTIONAL_SECRET_NAMES = ("HF_TOKEN_IT", "HF_TOKEN_MODEL")


class EvaluationError(RuntimeError):
    pass


def evaluation_section(config: Mapping[str, Any]) -> dict[str, Any]:
    return dict(config.get("evaluation") or {})


def _eval_dir(config: Mapping[str, Any]) -> Path:
    return Path(evaluation_section(config).get("eval_dir") or "evaluation").expanduser().resolve()


def _test_ids_module(config: Mapping[str, Any]):
    """evaluation/test_ids.py: the same code run_eval.py uses (single source)."""
    import importlib.util

    path = _eval_dir(config) / "test_ids.py"
    spec = importlib.util.spec_from_file_location("s2st_eval_test_ids", path)
    if spec is None or spec.loader is None:
        raise EvaluationError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def disjoint_sources(config: Mapping[str, Any]) -> dict[str, str]:
    """Train and validation manifests the test IDs must not overlap."""
    sources = {"train": str(Path(config["data"]["training_manifest"]).expanduser())}
    validation = dict(config.get("validation") or {})
    if validation.get("manifest"):
        sources["validation"] = str(Path(validation["manifest"]).expanduser())
    return sources


def test_id_info(config: Mapping[str, Any]) -> dict[str, Any]:
    """Load the test IDs, assert they overlap neither train nor validation."""
    section = evaluation_section(config)
    path = section.get("test_ids")
    if not path:
        raise EvaluationError("evaluation.test_ids must point at the test split (e.g. splits/test_real.jsonl)")
    module = _test_ids_module(config)
    ids = module.load_ids(Path(path).expanduser())
    sources = disjoint_sources(config)
    try:
        module.assert_disjoint(ids, sources)
    except SystemExit as exc:  # run_eval's helper exits; turn it into an error here
        raise EvaluationError(str(exc)) from None
    n = int(section.get("n_records", 0) or 0)
    used = ids[:n] if n > 0 else ids
    return {
        "path": str(Path(path).expanduser()),
        "count_in_file": len(ids),
        "count_evaluated": len(used),
        "sha256": module.ids_sha256(ids),
        "ids_evaluated": used,
        "disjoint_from": sources,
    }


# --------------------------------------------------------------------------- secrets
def collect_secrets(
    *,
    environ: Mapping[str, str] | None = None,
    prompt: Callable[[str], str] = getpass.getpass,
    isatty: Callable[[], bool] = lambda: sys.stdin.isatty(),
) -> dict[str, str]:
    """HF token + LLM key from the environment, else a hidden terminal prompt."""
    environ = os.environ if environ is None else environ
    prompts = {
        "HF_TOKEN": "Hugging Face token for evaluation (read team2-2-59/sarvam-midterm-dataset): ",
        "LLM_API_KEY": "LLM API key (opencode endpoint): ",
    }
    secrets: dict[str, str] = {}
    for name in SECRET_NAMES:
        value = (environ.get(name) or "").strip()
        if not value:
            if not isatty():
                raise EvaluationError(
                    f"{name} is not set and there is no terminal to ask on; "
                    "run inside tmux on the GPU node, or export it in this shell"
                )
            value = prompt(prompts[name]).strip()
        if not value:
            raise EvaluationError(f"{name} is empty")
        secrets[name] = value
    if not secrets["HF_TOKEN"].startswith("hf_"):
        raise EvaluationError("that does not look like a Hugging Face token (hf_...)")
    for name in OPTIONAL_SECRET_NAMES:
        value = (environ.get(name) or "").strip()
        if value:
            secrets[name] = value
    if "HF_TOKEN_IT" not in secrets and isatty():
        value = prompt(
            "Hugging Face token for the gated IndicTrans2 model "
            "(ai4bharat/indictrans2-indic-en-1B; Enter = reuse the evaluation token): "
        ).strip()
        if value:
            secrets["HF_TOKEN_IT"] = value
    return secrets


IT_MODEL = "ai4bharat/indictrans2-indic-en-1B"


def collect_push_token(
    *,
    environ: Mapping[str, str] | None = None,
    prompt: Callable[[str], str] = getpass.getpass,
    isatty: Callable[[], bool] = lambda: sys.stdin.isatty(),
) -> str:
    """Write token for the Hub push. Never read from ~/.hf_token (shared
    account: that file may hold someone else's token)."""
    environ = os.environ if environ is None else environ
    value = (environ.get("HF_PUSH_TOKEN") or "").strip()
    if not value:
        if not isatty():
            raise EvaluationError("HF_PUSH_TOKEN is not set and there is no terminal to ask on")
        value = prompt("Hugging Face WRITE token for the Hub push (team2-2-59/sarvam_endterm_model): ").strip()
    if not value.startswith("hf_"):
        raise EvaluationError("the push token does not look like a Hugging Face token (hf_...)")
    return value


def _can_write(whoami: Mapping[str, Any], repo_id: str) -> bool:
    token = (whoami.get("auth") or {}).get("accessToken") or {}
    role = token.get("role")
    if role in ("write", "admin"):
        return True
    if role != "fineGrained":
        return False
    owner = repo_id.split("/")[0]
    for scope in (token.get("fineGrained") or {}).get("scoped") or []:
        entity = scope.get("entity") or {}
        name = entity.get("name")
        perms = set(scope.get("permissions") or [])
        if "repo.write" in perms and name in (repo_id, owner):
            return True
    return False


def preflight_tokens(
    config: Mapping[str, Any],
    secrets: Mapping[str, str] | None,
    push_token: str | None,
    *,
    api: Any | None = None,
) -> list[str]:
    """Check every token against what it will be used for, before training."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    done: list[str] = []
    if secrets:
        section = evaluation_section(config)
        repo = str(section.get("dataset_repo"))
        revision = str(section.get("dataset_revision") or "main")
        try:
            api.dataset_info(repo, revision=revision, token=secrets["HF_TOKEN"])
        except Exception as exc:
            raise EvaluationError(
                f"evaluation token cannot read {repo}@{revision[:8]} ({type(exc).__name__})"
            ) from None
        done.append(f"evaluation token reads {repo}")
        it_token = secrets.get("HF_TOKEN_IT") or secrets["HF_TOKEN"]
        try:
            api.auth_check(IT_MODEL, token=it_token)
        except Exception as exc:
            raise EvaluationError(
                f"IndicTrans2 token cannot read the gated {IT_MODEL} ({type(exc).__name__}); "
                "accept the licence on that model page with the token's account"
            ) from None
        done.append(f"IndicTrans2 token reads {IT_MODEL}")
    if push_token:
        repo_id = str((config.get("hub") or {}).get("repo_id") or "")
        try:
            info = api.whoami(token=push_token)
            repo = api.repo_info(repo_id, repo_type="model", token=push_token)
        except Exception as exc:
            raise EvaluationError(
                f"push token cannot see {repo_id} ({type(exc).__name__})"
            ) from None
        if getattr(repo, "private", None) is not True:
            raise EvaluationError(f"{repo_id} is not private; refusing to push there")
        if not _can_write(info, repo_id):
            raise EvaluationError(f"push token has no write permission on {repo_id}")
        done.append(f"push token can write {repo_id} (private)")
    return done


def check_ready(config: Mapping[str, Any]) -> None:
    """Fail fast (before training) if the post-training evaluation cannot run."""
    section = evaluation_section(config)
    problems = []
    eval_dir = Path(section.get("eval_dir") or "evaluation").expanduser().resolve()
    if not (eval_dir / "run_eval.py").is_file():
        problems.append(f"run_eval.py not found in {eval_dir}")
    if not section.get("python") and not (eval_dir / ".venv").is_dir():
        problems.append(f"evaluation venv missing: run `bash setup.sh` in {eval_dir} on the login node")
    if not section.get("out_root"):
        problems.append("evaluation.out_root is not set")
    repo = str(section.get("dataset_repo") or "")
    if not repo or "REPLACE" in repo:
        problems.append("evaluation.dataset_repo is not set (Part A repo with Hindi wavs + manifest)")
    if problems:
        raise EvaluationError("Evaluation is not ready: " + "; ".join(problems))
    test_id_info(config)  # raises on a missing file or any train/validation overlap


# --------------------------------------------------------------------------- checkpoint
def resolve_checkpoint_choice(config: Mapping[str, Any], choice: str) -> Path | None:
    """None means the unchanged base model."""
    if choice == "base":
        return None
    root = Path(config["checkpoint"]["output_dir"]).expanduser() / "checkpoints"
    if choice == "best":
        pointer = root / "best_validation.json"
        if not pointer.is_file():
            raise EvaluationError(f"No best-validation pointer at {pointer}")
        best = json.loads(pointer.read_text(encoding="utf-8"))
        if int(best.get("global_step", 1)) == 0:
            # Validation never beat the base: score the final checkpoint, the
            # same one the Hub push uploads in this case (trainer._hub_checkpoint).
            return resolve_checkpoint_choice(config, "latest")
        step_dir = root / best["checkpoint"]
        if not step_dir.is_dir():
            raise EvaluationError(
                f"Best checkpoint {step_dir.name} was not saved (keep validation.every_steps "
                "equal to checkpoint_every_steps)"
            )
        return step_dir
    if choice == "latest":
        pointer = root / "latest.txt"
        if not pointer.is_file():
            raise EvaluationError(f"No latest checkpoint pointer at {pointer}")
        return root / pointer.read_text(encoding="utf-8").strip()
    path = Path(choice).expanduser()
    if not path.is_dir():
        raise EvaluationError(f"Checkpoint directory not found: {path}")
    return path


def _place(source: Path, destination: Path) -> str:
    """Hard link if possible (no extra disk), else symlink, else copy."""
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        pass
    try:
        destination.symlink_to(source.resolve())
        return "symlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def build_model_folder(
    config: Mapping[str, Any], weights: Path, folder: Path, *, source: str
) -> Path:
    """Folder run_eval.py can load with --model-repo <folder>."""
    assets = config["assets"]
    folder.mkdir(parents=True, exist_ok=True)
    weights = Path(weights)
    if weights.resolve() != (folder / "model.safetensors").resolve():
        _place(weights, folder / "model.safetensors")
    mimi = Path(assets["mimi_checkpoint"]).expanduser()
    tokenizer = Path(assets["tokenizer"]).expanduser()
    _place(mimi, folder / mimi.name)
    _place(tokenizer, folder / tokenizer.name)
    upstream = json.loads(Path(assets["upstream_config"]).expanduser().read_text(encoding="utf-8"))
    upstream["moshi_name"] = "model.safetensors"
    upstream["mimi_name"] = mimi.name
    upstream["tokenizer_name"] = tokenizer.name
    (folder / "config.json").write_text(json.dumps(upstream, indent=2) + "\n", encoding="utf-8")
    (folder / "MODEL_SOURCE.json").write_text(
        json.dumps(
            {
                "source": source,
                "base_checkpoint_repo": assets.get("base_checkpoint_repo"),
                "base_checkpoint_revision": assets.get("base_checkpoint_revision"),
                "created_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return folder


def prepare_model_folder(
    config: Mapping[str, Any], choice: str, *, exporter: Callable[..., Any] | None = None
) -> tuple[Path, str]:
    """Return (model folder, description). Merges LoRA for fine-tuned checkpoints."""
    section = evaluation_section(config)
    models_root = Path(
        section.get("models_dir")
        or Path(config["checkpoint"]["output_dir"]).expanduser() / "eval_models"
    ).expanduser()
    checkpoint = resolve_checkpoint_choice(config, choice)
    if checkpoint is None:
        folder = models_root / "base"
        build_model_folder(
            config, Path(config["assets"]["base_checkpoint"]).expanduser(), folder,
            source="unchanged base checkpoint",
        )
        return folder, "base"
    folder = models_root / checkpoint.name
    merged = folder / "model.safetensors"
    if not merged.is_file():
        if exporter is None:
            from .export import export_merged_checkpoint as exporter
        folder.mkdir(parents=True, exist_ok=True)
        exporter(config, checkpoint, merged)
        _free_gpu()
    build_model_folder(config, merged, folder, source=f"merged LoRA from {checkpoint}")
    # optional sampling override kept next to the adapter (e.g. {"temp": 0.6}); re-applied on every rebuild
    override = Path(checkpoint) / "LM_GEN_OVERRIDE.json"
    if override.is_file():
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        cfg.setdefault("lm_gen_config", {}).update(json.loads(override.read_text(encoding="utf-8")))
        (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return folder, checkpoint.name


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# --------------------------------------------------------------------------- run
def eval_command(config: Mapping[str, Any], model_folder: Path, run_name: str) -> list[str]:
    section = evaluation_section(config)
    eval_dir = Path(section.get("eval_dir") or "evaluation").expanduser().resolve()
    args = [
        "--model-repo", str(model_folder),
        "--run-name", run_name,
        "--out-root", str(Path(section["out_root"]).expanduser()),
        "--cache-dir", str(Path(section.get("cache_dir") or eval_dir / "cache").expanduser()),
        "--gpu-profile", str(section.get("gpu_profile", "large")),
        "--n-records", str(int(section.get("n_records", 50))),
    ]
    if section.get("dataset_repo"):
        args += ["--dataset-repo", str(section["dataset_repo"])]
    if section.get("dataset_revision"):
        args += ["--dataset-revision", str(section["dataset_revision"])]
    if section.get("manifest"):
        args += ["--manifest", str(section["manifest"])]
    if section.get("test_ids"):
        args += ["--test-ids", str(Path(section["test_ids"]).expanduser())]
        sources = list(disjoint_sources(config).values())
        if sources:
            args += ["--disjoint-from", *sources]
    args += [str(a) for a in section.get("extra_args") or []]
    python = section.get("python")
    if python:  # explicit interpreter (tests, or a venv elsewhere)
        return [str(python), str(eval_dir / "run_eval.py"), *args]
    # Default: the pipeline's own venv + its env.sh (cuDNN path for faster-whisper).
    return ["bash", "-c", 'source ./env.sh && exec python run_eval.py "$@"', "run_eval", *args]


def run_evaluation(
    config: Mapping[str, Any],
    *,
    checkpoint: str = "best",
    run_name: str | None = None,
    secrets: Mapping[str, str] | None = None,
    exporter: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    section = evaluation_section(config)
    if not section.get("out_root"):
        raise EvaluationError("evaluation.out_root must be set (persistent storage for results)")
    eval_dir = Path(section.get("eval_dir") or "evaluation").expanduser().resolve()
    if not (eval_dir / "run_eval.py").is_file():
        raise EvaluationError(f"run_eval.py not found in {eval_dir}")
    if not section.get("python") and not (eval_dir / ".venv").is_dir():
        raise EvaluationError(f"Evaluation venv missing: run `bash setup.sh` in {eval_dir} (login node)")
    ids = test_id_info(config)  # assert test IDs are disjoint before any work
    secrets = dict(secrets) if secrets is not None else collect_secrets()

    folder, label = prepare_model_folder(config, checkpoint, exporter=exporter)
    # The test-ID hash is part of the run name, so results for different test
    # sets never mix (run_eval resumes by run name).
    tag = ids["sha256"][:8]
    run_name = run_name or (
        f"baseline_{tag}" if label == "base"
        else f"{config['experiment'].get('name', 'run')}_{label}_{tag}"
    )
    command = eval_command(config, folder, run_name)
    out_root = Path(section["out_root"]).expanduser()
    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"eval_{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.out"
    child_env = {**os.environ, **secrets, "PYTHONUNBUFFERED": "1"}
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"evaluate {label} -> {run_name}; model folder {folder}\n")
        process = subprocess.Popen(
            command,
            cwd=str(eval_dir),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = process.wait()
    results_dir = out_root / run_name
    tarball = out_root / f"{run_name}_results.tar.gz"
    summary = {
        "checkpoint": label,
        "test_ids": {k: v for k, v in ids.items() if k != "ids_evaluated"},
        "run_name": run_name,
        "model_folder": str(folder),
        "exit_code": code,
        "log": str(log_path),
        "results_dir": str(results_dir),
        "results_tarball": str(tarball) if tarball.is_file() else None,
        "consolidated_results": (
            str(results_dir / "consolidated_results.json")
            if (results_dir / "consolidated_results.json").is_file()
            else None
        ),
    }
    if code != 0:
        raise EvaluationError(f"run_eval.py exited with code {code}; see {log_path}")
    return summary


def run_before_after(
    config: Mapping[str, Any],
    *,
    checkpoint: str = "best",
    secrets: Mapping[str, str] | None = None,
    exporter: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Score the base and the fine-tuned checkpoint on the SAME test IDs and save
    both (gate G2: scores before and after fine-tuning).

    The test split is only used here, for final numbers; checkpoint and
    hyperparameter choices come from the validation split.
    """
    section = evaluation_section(config)
    ids = test_id_info(config)
    secrets = dict(secrets) if secrets is not None else collect_secrets()
    before = run_evaluation(config, checkpoint="base", secrets=secrets, exporter=exporter)
    after = run_evaluation(config, checkpoint=checkpoint, secrets=secrets, exporter=exporter)
    assert before["test_ids"]["sha256"] == after["test_ids"]["sha256"]

    def load(result):
        path = result.get("consolidated_results")
        return json.loads(Path(path).read_text(encoding="utf-8")) if path else None

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_ids": ids,
        "before": {"checkpoint": "base", **before, "consolidated": load(before)},
        "after": {"checkpoint": after["checkpoint"], **after, "consolidated": load(after)},
        "note": "same test IDs for both runs; test split used only for these final numbers",
    }
    out = Path(section["out_root"]).expanduser() / f"before_after_{ids['sha256'][:8]}.json"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return {
        "before_after": str(out),
        "before": before["run_name"],
        "after": after["run_name"],
        "results_tarballs": [before.get("results_tarball"), after.get("results_tarball")],
    }
