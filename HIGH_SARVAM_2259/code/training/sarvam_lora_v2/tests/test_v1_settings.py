"""v1: Kyutai-matched loss, OneCycle schedule, AdamW betas, overrides."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from test_trainer import _fixture

from sarvam_lora_sft.augment import DEFAULT_AUGMENT_CONFIG
from sarvam_lora_sft.config import apply_cli_overrides
from sarvam_lora_sft.losses import compute_training_loss
from sarvam_lora_sft.trainer import _loss_kwargs, _make_optimizer_and_scheduler

KYUTAI_CODEBOOK_WEIGHTS = [100 / 115] + [1 / 115] * 15


def _output_and_tokens(time=12, vocab=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    output = SimpleNamespace(
        text_logits=torch.randn(1, 1, time, vocab, generator=g),
        text_mask=torch.ones(1, 1, time, dtype=torch.bool),
        logits=torch.randn(1, 16, time, vocab, generator=g),
        mask=torch.ones(1, 16, time, dtype=torch.bool),
    )
    tokens = torch.randint(4, vocab, (1, 33, time), generator=g)
    tokens[0, 0, [0, 1, 5, 6]] = 3  # PAD
    tokens[0, 0, [2, 7]] = 0  # EPAD
    return output, tokens


def _moshi_finetune_reference(output, tokens):
    """Kyutai moshi-finetune loss.py, re-implemented directly:
    text: weights=1, PAD/EPAD *= 0.5, sum(w*ce)/sum(w)
    audio: weights=1, codebook 0 *= 100, sum(w*ce)/sum(w) over all audio tokens
    total = text + audio
    """
    text_t = tokens[0, 0]
    text_ce = F.cross_entropy(output.text_logits[0, 0], text_t, reduction="none")
    tw = torch.ones_like(text_ce)
    tw[(text_t == 3) | (text_t == 0)] *= 0.5
    text = (text_ce * tw).sum() / tw.sum()
    audio_t = tokens[0, 1:17]
    audio_ce = F.cross_entropy(
        output.logits[0].reshape(-1, output.logits.shape[-1]), audio_t.reshape(-1), reduction="none"
    ).reshape(16, -1)
    aw = torch.ones_like(audio_ce)
    aw[0] *= 100
    audio = (audio_ce * aw).sum() / aw.sum()
    return text + audio


def test_v1_loss_equals_kyutai_moshi_finetune_formula():
    output, tokens = _output_and_tokens()
    loss_config = {
        "text_weight": 1.0,
        "audio_weight": 1.0,
        "codebook_weights": KYUTAI_CODEBOOK_WEIGHTS,
        "text_padding_weight": 0.5,
        "text_padding_ids": [3, 0],
    }
    ours = compute_training_loss(output, tokens, **_loss_kwargs(loss_config))
    torch.testing.assert_close(ours.total, _moshi_finetune_reference(output, tokens))


def test_padding_weight_now_covers_epad_too():
    output, tokens = _output_and_tokens()
    pad_only = compute_training_loss(output, tokens, text_padding_weight=0.5, pad_token_id=3)
    pad_and_epad = compute_training_loss(output, tokens, text_padding_weight=0.5, pad_token_id=(3, 0))
    assert not torch.allclose(pad_only.text_loss, pad_and_epad.text_loss)
    # Default (no padding weight) is unchanged by the new argument type.
    plain = compute_training_loss(output, tokens)
    torch.testing.assert_close(
        plain.text_loss,
        F.cross_entropy(output.text_logits[0, 0], tokens[0, 0]),
    )


def test_onecycle_schedule_matches_kyutai_and_betas_are_applied(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    config["training"].update(
        learning_rate=1e-5, lr_schedule="onecycle", pct_start=0.05, adam_betas=[0.9, 0.95]
    )
    optimizer, scheduler = _make_optimizer_and_scheduler(loaded, config, 2550)
    lrs, beta1, beta2 = [], [], []
    for _ in range(2550):
        lrs.append(optimizer.param_groups[0]["lr"])
        beta1.append(optimizer.param_groups[0]["betas"][0])
        beta2.append(optimizer.param_groups[0]["betas"][1])
        optimizer.step()
        scheduler.step()
    assert lrs[0] == pytest.approx(1e-5 / 25)
    assert max(lrs) == pytest.approx(1e-5)
    assert lrs.index(max(lrs)) == 127  # peak at 5% of the run
    assert lrs[-1] < 1e-9
    # Kyutai uses OneCycleLR defaults: beta2 stays 0.95, beta1 cycles
    # 0.95 -> 0.85 (at the LR peak) -> 0.95.
    assert set(beta2) == {0.95}
    assert beta1[0] == pytest.approx(0.95)
    assert beta1[127] == pytest.approx(0.85)
    assert beta1[-1] == pytest.approx(0.95)


def test_augmentation_gain_range_matches_decision():
    assert DEFAULT_AUGMENT_CONFIG["params"]["gain"] == {"min_db": -24.0, "max_db": 6.0}


def test_cli_overrides_for_batch_timing_and_lr_sweep():
    base = {
        "training": {"micro_batch_size": 4, "gradient_accumulation_steps": 4, "learning_rate": 1e-5},
        "checkpoint": {"output_dir": "/runs/a", "resume": None},
        "data": {},
    }
    updated = apply_cli_overrides(
        base, micro_batch_size=8, gradient_accumulation_steps=2, learning_rate=3e-5, output_dir="/runs/b"
    )
    assert updated["training"]["micro_batch_size"] == 8
    assert updated["training"]["gradient_accumulation_steps"] == 2
    assert updated["training"]["learning_rate"] == 3e-5
    assert updated["checkpoint"]["output_dir"] == "/runs/b"
    assert base["training"]["micro_batch_size"] == 4


def _env(monkeypatch, tmp_path):
    for name in (
        "SARVAM_CHECKPOINT", "SARVAM_CONFIG", "MIMI_CHECKPOINT", "SARVAM_TOKENIZER",
        "PART_A_REVISION", "PART_A_MANIFEST", "TRAIN_MANIFEST", "PART_A_AUDIO_ROOT",
        "TRAIN_AUDIO_ROOT", "MIMI_TOKEN_CACHE_DIR",
    ):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("RUN_OUTPUT_DIR", str(tmp_path))
    for name in ("S2ST_EVAL_DIR", "EVAL_OUT_ROOT", "EVAL_CACHE_DIR", "EVAL_DATASET_REPO",
                 "VAL_MANIFEST", "VAL_PART_A_MANIFEST", "EVAL_TEST_IDS"):
        monkeypatch.setenv(name, str(tmp_path / name))


def test_v1_config_holds_every_finalized_decision(monkeypatch, tmp_path):
    from pathlib import Path
    from sarvam_lora_sft.config import load_config

    _env(monkeypatch, tmp_path)
    configs = Path(__file__).resolve().parents[1] / "configs"
    c = load_config(configs / "v1" / "sarvam_lora_v1.yaml")
    assert c["loss"]["codebook_weights"] == pytest.approx(KYUTAI_CODEBOOK_WEIGHTS)  # [1]
    assert c["loss"]["text_padding_weight"] == 0.5 and c["loss"]["text_padding_ids"] == [3, 0]  # [2]
    assert (c["loss"]["text_weight"], c["loss"]["audio_weight"]) == (1.0, 1.0)  # [3]
    assert c["lora"]["scaling"] == 2.0 and c["lora"]["scope"] == "all_supported_lm_linear"  # [4][5]
    assert c["lora"]["rank"] == 64  # [9]
    t = c["training"]
    assert t["micro_batch_size"] * t["gradient_accumulation_steps"] == 16  # [8][10]
    assert t["weight_decay"] == 0.1  # [11]
    assert t["lr_schedule"] == "onecycle" and t["pct_start"] == 0.05  # [12][13]
    assert t["adam_betas"] == [0.9, 0.95]  # [19]
    assert t["max_grad_norm"] == 1.0  # [20]
    assert c["data"]["augmentation"]["enabled"] is True  # [16]
    assert c["loss"]["critical_token_weighting"]["enabled"] is False

    twin = load_config(configs / "v1" / "sarvam_lora_v1_critical.yaml")
    assert twin["loss"]["critical_token_weighting"]["enabled"] is True
    for section in ("data", "training", "validation", "lora", "model", "assets"):
        assert twin[section] == c[section], section
    assert twin["checkpoint"]["output_dir"] != c["checkpoint"]["output_dir"]


def test_end_to_end_training_with_all_v1_settings(tmp_path, monkeypatch):
    import json

    from test_training_extras import _multi_pair_fixture
    from sarvam_lora_sft.trainer import prepare_tokens, train

    config, loaded, _, _ = _multi_pair_fixture(tmp_path, count=6)
    config["training"].update(
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        max_steps=4,
        learning_rate=1e-3,
        lr_schedule="onecycle",
        pct_start=0.05,
        adam_betas=[0.9, 0.95],
        weight_decay=0.1,
    )
    config["loss"] = {
        "text_weight": 1.0,
        "audio_weight": 1.0,
        "text_padding_weight": 0.5,
        "text_padding_ids": [3, 0],
        "codebook_weights": KYUTAI_CODEBOOK_WEIGHTS,
    }
    config["validation"] = {"enabled": True, "holdout_pairs": 1, "every_steps": 2}
    config["data"]["augmentation"] = {"enabled": True, "variants": 2, "seed": 1}
    monkeypatch.setattr("sarvam_lora_sft.trainer._save", lambda *a, **k: None)
    prepare_tokens(config, loaded=loaded)
    result = train(config, loaded=loaded)
    steps = [
        json.loads(line)
        for line in (tmp_path / "run" / "logs" / "train.jsonl").read_text().splitlines()
    ]
    assert [s["global_step"] for s in steps] == [1, 2, 3, 4]
    assert all(math.isfinite(s["total_loss"]) for s in steps)
    assert result["last_validation"]["global_step"] == 4
