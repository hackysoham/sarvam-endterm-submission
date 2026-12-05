from pathlib import Path

import pytest
import yaml

from sarvam_lora_sft.config import ConfigError, apply_cli_overrides, load_config


def _config():
    return {
        "experiment": {"name": "test", "seed": 9},
        "assets": {},
        "data": {
            "sample_rate": 24000,
            "frame_rate": 12.5,
            "frame_samples": 1920,
            "augmentation": {"enabled": False},
        },
        "model": {},
        "lora": {
            "enabled": True,
            "scope": "all_supported_lm_linear",
            "rank": 16,
            "scaling": 2.0,
        },
        "training": {
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "max_steps": 100,
            "learning_rate": 2e-6,
            "max_grad_norm": 1.0,
        },
        "loss": {},
        "checkpoint": {},
    }


def test_environment_variables_expand_recursively(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PAIR_DIR", str(tmp_path / "pairs"))
    data = _config()
    data["data"]["training_manifest"] = "${PAIR_DIR}/pairs.jsonl"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    resolved = load_config(config_path)

    assert Path(resolved["data"]["training_manifest"]) == (
        tmp_path / "pairs" / "pairs.jsonl"
    )
    assert resolved["_config_path"] == str(config_path.resolve())


def test_missing_environment_variable_fails_loudly(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("NOT_SET_FOR_TEST", raising=False)
    data = _config()
    data["assets"]["base_checkpoint"] = "${NOT_SET_FOR_TEST}"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="NOT_SET_FOR_TEST"):
        load_config(config_path)


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda c: c["data"].update(sample_rate=16000), "24 kHz"),
        (lambda c: c["lora"].update(rank=0), "lora.rank"),
        (lambda c: c["training"].update(max_steps=0), "training.max_steps"),
        (lambda c: c["data"]["augmentation"].update(enabled=True), "augmentation.variants"),
        (lambda c: c["training"].update(lr_schedule="linear"), "lr_schedule"),
        (lambda c: c.update(wandb={"mode": "cloud"}), "wandb.mode"),
        (lambda c: c.update(validation={"enabled": True}), "holdout_pairs"),
    ],
)
def test_invalid_invariants_fail(tmp_path: Path, mutator, message):
    data = _config()
    mutator(data)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_config(config_path)


def test_cli_overrides_do_not_mutate_original():
    original = _config()

    updated = apply_cli_overrides(original, max_steps=20, limit=4, resume="run/latest")

    assert original["training"]["max_steps"] == 100
    assert updated["training"]["max_steps"] == 20
    assert updated["data"]["limit"] == 4
    assert updated["checkpoint"]["resume"] == "run/latest"


@pytest.mark.parametrize(
    "section, key",
    [
        ("model", "expected"),
        ("model", "freeze_mimi"),
        ("data", "num_workers"),
        ("data", "max_context_frames"),
        ("training", "activation_checkpointing"),
        ("checkpoint", "save_adapters_only"),
        ("checkpoint", "save_optimizer_state"),
        ("lora", "zero_init_b"),
    ],
)
def test_inert_options_are_rejected(tmp_path, section, key):
    data = _config()
    data[section][key] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="Unsupported/informational"):
        load_config(config_path)


def test_unset_model_asset_variables_can_be_deferred_for_data_validation(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("ASSET_NOT_SET", raising=False)
    data = _config()
    data["assets"]["base_checkpoint"] = "${ASSET_NOT_SET}"
    data["assets"]["upstream_config"] = "${ASSET_NOT_SET}"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match="ASSET_NOT_SET"):
        load_config(config_path)
    resolved = load_config(config_path, allow_unset_assets=True)
    assert resolved["assets"]["base_checkpoint"] == "${ASSET_NOT_SET}"


def test_validate_cli_defers_only_model_asset_variables(
    tmp_path, monkeypatch, capsys
):
    from sarvam_lora_sft import cli

    monkeypatch.delenv("ASSET_NOT_SET", raising=False)
    data = _config()
    data["assets"]["base_checkpoint"] = "${ASSET_NOT_SET}"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "write_dataset_audit",
        lambda config: {"error_count": 0, "asset": config["assets"]["base_checkpoint"]},
    )

    assert cli.main(["validate", "--config", str(config_path)]) == 0
    assert "${ASSET_NOT_SET}" in capsys.readouterr().out


def test_model_commands_still_require_asset_environment_variables(
    tmp_path, monkeypatch, capsys
):
    from sarvam_lora_sft import cli

    monkeypatch.delenv("ASSET_NOT_SET", raising=False)
    data = _config()
    data["assets"]["base_checkpoint"] = "${ASSET_NOT_SET}"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    assert cli.main(["prepare-tokens", "--config", str(config_path)]) == 2
    assert "ASSET_NOT_SET" in capsys.readouterr().err
