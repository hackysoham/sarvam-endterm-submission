import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

from sarvam_lora_sft.evaluation import (
    EvaluationError,
    build_model_folder,
    collect_secrets,
    resolve_checkpoint_choice,
    run_evaluation,
)

SECRET_HF = "hf_TESTSECRET123"
SECRET_LLM = "sk-LLMSECRET456"

FAKE_RUN_EVAL = r'''
import argparse, json, os, sys, tarfile
from pathlib import Path
p = argparse.ArgumentParser()
for a in ("--model-repo", "--run-name", "--out-root", "--cache-dir", "--gpu-profile", "--n-records",
          "--dataset-repo", "--dataset-revision", "--manifest", "--test-ids"):
    p.add_argument(a)
p.add_argument("--disjoint-from", nargs="*", default=[])
a = p.parse_args()
out = Path(a.out_root) / a.run_name
(out / "traces").mkdir(parents=True, exist_ok=True)
(out / "audio_out").mkdir(exist_ok=True)
cfg = json.loads((Path(a.model_repo) / "config.json").read_text())
seen = dict(argv=sys.argv[1:], model_config=cfg,
            has_hf=os.environ.get("HF_TOKEN") == "%s", has_llm=os.environ.get("LLM_API_KEY") == "%s")
(out / "consolidated_results.json").write_text(json.dumps(seen))
(out / "per_record_results.jsonl").write_text("{}\n")
with tarfile.open(Path(a.out_root) / f"{a.run_name}_results.tar.gz", "w:gz") as tf:
    tf.add(out, arcname=a.run_name)
print("consolidated table printed here")
''' % (SECRET_HF, SECRET_LLM)


def _setup(tmp_path):
    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir()
    (eval_dir / "run_eval.py").write_text(FAKE_RUN_EVAL, encoding="utf-8")
    # the real helper, shared by run_eval.py and the wrapper
    shutil.copy(Path(__file__).resolve().parents[2] / "evaluation" / "test_ids.py", eval_dir)
    data = tmp_path / "data"
    data.mkdir()
    (data / "test_real.jsonl").write_text(
        "".join(json.dumps({"id": f"t{i}"}) + "\n" for i in range(10)), encoding="utf-8")
    (data / "train_pairs.jsonl").write_text(
        "".join(json.dumps({"id": f"a{i}"}) + "\n" for i in range(5)), encoding="utf-8")
    (data / "val_pairs.jsonl").write_text(json.dumps({"id": "v0"}) + "\n", encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "model.safetensors").write_bytes(b"BASE")
    (assets / "mimi-pytorch-e351c8d8@125.safetensors").write_bytes(b"MIMI")
    (assets / "tokenizer_spm_48k_multi6_2.model").write_bytes(b"TOK")
    (assets / "config.json").write_text(json.dumps({
        "model_type": "hibiki",
        "moshi_name": "hibiki-pytorch-77f82164@110.safetensors",
        "mimi_name": "mimi-pytorch-e351c8d8@125.safetensors",
        "tokenizer_name": "tokenizer_spm_48k_multi6_2.model",
    }))
    config = {
        "experiment": {"name": "sarvam_lora_v1"},
        "assets": {
            "base_checkpoint": str(assets / "model.safetensors"),
            "upstream_config": str(assets / "config.json"),
            "mimi_checkpoint": str(assets / "mimi-pytorch-e351c8d8@125.safetensors"),
            "tokenizer": str(assets / "tokenizer_spm_48k_multi6_2.model"),
            "base_checkpoint_repo": "team2-2-59/sarvam_endterm_model",
            "base_checkpoint_revision": "rev",
        },
        "checkpoint": {"output_dir": str(tmp_path / "run")},
        "data": {"training_manifest": str(data / "train_pairs.jsonl")},
        "validation": {"manifest": str(data / "val_pairs.jsonl")},
        "evaluation": {
            "eval_dir": str(eval_dir),
            "python": sys.executable,
            "out_root": str(tmp_path / "eval_runs"),
            "dataset_repo": "team/test-split",
            "manifest": "test/manifest.jsonl",
            "n_records": 7,
            "test_ids": str(data / "test_real.jsonl"),
        },
    }
    return config


def test_secrets_come_from_env_or_hidden_prompt():
    env = {"HF_TOKEN": SECRET_HF, "LLM_API_KEY": SECRET_LLM}
    assert collect_secrets(environ=env, isatty=lambda: False) == env
    asked = []

    def prompt(text):
        asked.append(text)
        return SECRET_HF if "Hugging" in text else SECRET_LLM

    got = collect_secrets(environ={}, prompt=prompt, isatty=lambda: True)
    assert got["HF_TOKEN"] == SECRET_HF and got["LLM_API_KEY"] == SECRET_LLM
    assert got["HF_TOKEN_IT"] == SECRET_HF
    assert len(asked) == 3
    with pytest.raises(EvaluationError, match="no terminal"):
        collect_secrets(environ={}, isatty=lambda: False)
    with pytest.raises(EvaluationError, match="hf_"):
        collect_secrets(environ={"HF_TOKEN": "abc", "LLM_API_KEY": "x"}, isatty=lambda: False)


def test_model_folder_points_config_at_our_weights(tmp_path):
    config = _setup(tmp_path)
    folder = build_model_folder(
        config, tmp_path / "assets" / "model.safetensors", tmp_path / "folder", source="base"
    )
    cfg = json.loads((folder / "config.json").read_text())
    # Without this rewrite run_eval.py would download Kyutai's original weights.
    assert cfg["moshi_name"] == "model.safetensors"
    assert (folder / cfg["moshi_name"]).read_bytes() == b"BASE"
    assert (folder / cfg["mimi_name"]).read_bytes() == b"MIMI"
    assert (folder / cfg["tokenizer_name"]).read_bytes() == b"TOK"
    assert cfg["model_type"] == "hibiki"


def test_best_checkpoint_resolution(tmp_path):
    config = _setup(tmp_path)
    ckpts = tmp_path / "run" / "checkpoints"
    (ckpts / "step_00000200").mkdir(parents=True)
    (ckpts / "best_validation.json").write_text(json.dumps({"checkpoint": "step_00000200"}))
    assert resolve_checkpoint_choice(config, "best") == ckpts / "step_00000200"
    assert resolve_checkpoint_choice(config, "base") is None
    (ckpts / "best_validation.json").write_text(json.dumps({"checkpoint": "step_00000300"}))
    with pytest.raises(EvaluationError, match="was not saved"):
        resolve_checkpoint_choice(config, "best")
    # best = step 0 (base never beaten) -> latest, matching the Hub push
    (ckpts / "step_00000300").mkdir()
    (ckpts / "latest.txt").write_text("step_00000300")
    (ckpts / "best_validation.json").write_text(json.dumps({"global_step": 0, "checkpoint": "step_00000000"}))
    assert resolve_checkpoint_choice(config, "best") == ckpts / "step_00000300"


def test_baseline_eval_passes_secrets_only_through_env(tmp_path):
    config = _setup(tmp_path)
    secrets = {"HF_TOKEN": SECRET_HF, "LLM_API_KEY": SECRET_LLM}
    result = run_evaluation(config, checkpoint="base", secrets=secrets)
    assert result["run_name"].startswith("baseline_") and result["exit_code"] == 0
    assert result["test_ids"]["count_evaluated"] == 7
    seen = json.loads(open(result["consolidated_results"]).read())
    assert seen["has_hf"] and seen["has_llm"]
    argv = " ".join(seen["argv"])
    assert SECRET_HF not in argv and SECRET_LLM not in argv
    assert "--dataset-repo team/test-split" in argv and "--n-records 7" in argv
    assert "--manifest test/manifest.jsonl" in argv
    assert "--test-ids" in argv and "--disjoint-from" in argv
    assert "train_pairs.jsonl" in argv and "val_pairs.jsonl" in argv
    assert seen["model_config"]["moshi_name"] == "model.safetensors"
    log = open(result["log"], encoding="utf-8").read()
    assert "consolidated table printed here" in log
    assert SECRET_HF not in log and SECRET_LLM not in log
    with tarfile.open(result["results_tarball"]) as tf:
        assert f"{result['run_name']}/consolidated_results.json" in tf.getnames()


def test_finetuned_eval_merges_once_then_reuses(tmp_path):
    config = _setup(tmp_path)
    ckpts = tmp_path / "run" / "checkpoints"
    (ckpts / "step_00000200").mkdir(parents=True)
    (ckpts / "best_validation.json").write_text(json.dumps({"checkpoint": "step_00000200"}))
    calls = []

    def fake_export(cfg, checkpoint, out):
        calls.append(checkpoint)
        out.write_bytes(b"MERGED")

    secrets = {"HF_TOKEN": SECRET_HF, "LLM_API_KEY": SECRET_LLM}
    first = run_evaluation(config, checkpoint="best", secrets=secrets, exporter=fake_export)
    assert first["run_name"].startswith("sarvam_lora_v1_step_00000200_")
    folder = tmp_path / "run" / "eval_models" / "step_00000200"
    assert (folder / "model.safetensors").read_bytes() == b"MERGED"
    run_evaluation(config, checkpoint="best", run_name="again", secrets=secrets, exporter=fake_export)
    assert len(calls) == 1  # merged file reused


def test_failed_eval_raises_with_log_path(tmp_path):
    config = _setup(tmp_path)
    (tmp_path / "evaluation" / "run_eval.py").write_text("import sys; print('boom'); sys.exit(3)")
    with pytest.raises(EvaluationError, match="exited with code 3"):
        run_evaluation(config, checkpoint="base", secrets={"HF_TOKEN": SECRET_HF, "LLM_API_KEY": SECRET_LLM})


def test_check_ready_fails_before_training(tmp_path):
    from sarvam_lora_sft.evaluation import check_ready

    config = _setup(tmp_path)
    check_ready(config)
    config["evaluation"]["dataset_repo"] = "REPLACE_WITH_TEST_SPLIT_REPO"
    with pytest.raises(EvaluationError, match="dataset_repo is not set"):
        check_ready(config)
    del config["evaluation"]["python"]
    with pytest.raises(EvaluationError, match="venv missing"):
        check_ready(config)


def test_test_ids_overlapping_train_or_val_abort_before_secrets(tmp_path):
    from sarvam_lora_sft.evaluation import check_ready

    config = _setup(tmp_path)
    test_file = Path(config["evaluation"]["test_ids"])
    test_file.write_text(test_file.read_text() + json.dumps({"id": "v0"}) + "\n")
    with pytest.raises(EvaluationError, match="TEST/validation OVERLAP"):
        check_ready(config)
    with pytest.raises(EvaluationError, match="OVERLAP"):
        run_evaluation(config, checkpoint="base", secrets=None)  # fails before any prompt
    del config["evaluation"]["test_ids"]
    with pytest.raises(EvaluationError, match="test_ids must point"):
        check_ready(config)


def test_before_after_scores_base_and_best_on_same_ids(tmp_path):
    from sarvam_lora_sft.evaluation import run_before_after

    config = _setup(tmp_path)
    ckpts = tmp_path / "run" / "checkpoints"
    (ckpts / "step_00000200").mkdir(parents=True)
    (ckpts / "best_validation.json").write_text(json.dumps({"checkpoint": "step_00000200"}))
    secrets = {"HF_TOKEN": SECRET_HF, "LLM_API_KEY": SECRET_LLM}
    out = run_before_after(config, secrets=secrets,
                           exporter=lambda cfg, ck, path: path.write_bytes(b"MERGED"))
    report = json.loads(Path(out["before_after"]).read_text())
    assert report["test_ids"]["ids_evaluated"] == [f"t{i}" for i in range(7)]
    assert report["before"]["checkpoint"] == "base"
    assert report["after"]["checkpoint"] == "step_00000200"
    assert report["before"]["test_ids"]["sha256"] == report["after"]["test_ids"]["sha256"]
    for side in ("before", "after"):
        argv = report[side]["consolidated"]["argv"]
        assert argv[argv.index("--test-ids") + 1] == config["evaluation"]["test_ids"]
    assert all(Path(t).is_file() for t in out["results_tarballs"])
    assert SECRET_HF not in Path(out["before_after"]).read_text()


def test_run_eval_test_id_helper(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation"))
    try:
        import test_ids as helper
    finally:
        sys.path.pop(0)
    ids = tmp_path / "ids.txt"
    ids.write_text("b\na\n\nc\n")
    assert helper.load_ids(ids) == ["b", "a", "c"]          # file order kept
    dup = tmp_path / "dup.txt"
    dup.write_text("a\na\n")
    with pytest.raises(ValueError, match="duplicate"):
        helper.load_ids(dup)
    other = tmp_path / "train.jsonl"
    other.write_text(json.dumps({"id": "c", "x": 1}) + "\n")
    with pytest.raises(SystemExit, match="TEST/train OVERLAP: 1"):
        helper.assert_disjoint(["a", "c"], {"train": other})
    helper.assert_disjoint(["a", "b"], {"train": other})
    assert helper.ids_sha256(["a", "b"]) != helper.ids_sha256(["b", "a"])
