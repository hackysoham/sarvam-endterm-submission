import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from sarvam_lora_sft.config import ConfigError, load_config
from sarvam_lora_sft.critical_tokens import (
    TAG_CRITICAL,
    TAG_NUMBER,
    CriticalWeighting,
    frame_tags,
    frame_weights,
    weighting_from_config,
    word_tags,
)
from sarvam_lora_sft.losses import compute_training_loss
from sarvam_lora_sft.text_alignment import AlignedWord


def _output(batch=1, time=6, vocab=7, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return SimpleNamespace(
        text_logits=torch.randn(batch, 1, time, vocab, generator=generator),
        text_mask=torch.ones(batch, 1, time, dtype=torch.bool),
        logits=torch.randn(batch, 16, time, vocab, generator=generator),
        mask=torch.ones(batch, 16, time, dtype=torch.bool),
    )


def _tokens(batch=1, time=6, vocab=7, seed=1):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab, (batch, 33, time), generator=generator)
    tokens[:, 0, 0] = 3  # one PAD text target
    return tokens


@pytest.mark.parametrize("padding_weight", [None, 0.5])
def test_unit_weights_reproduce_native_loss_exactly(padding_weight):
    output, tokens = _output(), _tokens()
    native = compute_training_loss(output, tokens, text_padding_weight=padding_weight)
    ones = compute_training_loss(
        output,
        tokens,
        text_padding_weight=padding_weight,
        text_token_weights=torch.ones(1, 6),
        text_critical_mask=torch.zeros(1, 6, dtype=torch.bool),
    )
    assert torch.equal(native.total, ones.total)
    assert torch.equal(native.text_loss, ones.text_loss)
    assert torch.equal(ones.native_total, ones.total)
    assert native.native_total is native.total


def test_weights_scale_only_the_weighted_positions():
    output, tokens = _output(), _tokens()
    weights = torch.ones(1, 6)
    weights[0, 4] = 2.0
    mask = torch.zeros(1, 6, dtype=torch.bool)
    mask[0, 4] = True
    result = compute_training_loss(
        output, tokens, text_token_weights=weights, text_critical_mask=mask
    )
    per_position = torch.nn.functional.cross_entropy(
        output.text_logits[0, 0], tokens[0, 0], reduction="none"
    )
    expected = (per_position * weights[0]).sum() / weights[0].sum()
    torch.testing.assert_close(result.text_loss, expected)
    torch.testing.assert_close(result.native_text_loss, per_position.mean())
    torch.testing.assert_close(result.critical_text_loss, per_position[4])
    assert result.critical_count == 1
    # Audio terms are identical, so only the text term separates the totals.
    torch.testing.assert_close(
        result.total - result.native_total, result.text_loss - result.native_text_loss
    )


def test_gradient_flows_through_weighted_text_loss():
    output, tokens = _output(), _tokens()
    output.text_logits.requires_grad_(True)
    result = compute_training_loss(
        output, tokens, text_token_weights=torch.full((1, 6), 1.5)
    )
    result.total.backward()
    assert output.text_logits.grad is not None
    assert torch.isfinite(output.text_logits.grad).all()


@pytest.mark.parametrize(
    "word,expected",
    [
        ("not", TAG_CRITICAL),
        ("can't", TAG_CRITICAL),
        ("Unless,", TAG_CRITICAL),
        ("25,000", TAG_NUMBER),
        ("1.5", TAG_NUMBER),
        ("lakh", TAG_NUMBER),
        ("crores.", TAG_NUMBER),
        ("twenty-five", TAG_NUMBER),
        ("may", TAG_NUMBER | TAG_CRITICAL),
        ("Rahul", 0),
        ("the", 0),
        ("am", 0),
    ],
)
def test_word_tags(word, expected):
    assert word_tags(word) == expected


def test_frame_tags_mark_only_word_piece_frames():
    words = [
        AlignedWord("I", 0.0, 0.1, 1, (10,)),
        AlignedWord("cannot", 0.2, 0.4, 3, (11, 12)),
        AlignedWord("pay", 0.5, 0.6, 6, (13,)),
        AlignedWord("5000", 0.7, 0.9, 8, (14, 15, 16)),
    ]
    tags = frame_tags(words, 12)
    assert tags.tolist() == [0, 0, 0, 2, 2, 0, 0, 0, 1, 1, 1, 0]
    weights = frame_weights(tags, CriticalWeighting(enabled=True, w_max=2.0))
    assert weights.tolist() == [1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 2, 1]
    assert frame_weights(tags, CriticalWeighting(enabled=False)).eq(1).all()
    capped = CriticalWeighting(enabled=True, w_max=1.5, beta_number=3.0)
    assert capped.weight_for(TAG_NUMBER | TAG_CRITICAL) == 1.5


def test_entity_weight_and_bad_options_are_rejected():
    with pytest.raises(ValueError, match="entity_tags_file"):
        weighting_from_config({"critical_token_weighting": {"enabled": True, "beta_entity": 0.5}})
    with pytest.raises(ValueError, match="w_max"):
        weighting_from_config({"critical_token_weighting": {"enabled": True, "w_max": 0.5}})


def _env(monkeypatch, tmp_path):
    for name in (
        "SARVAM_CHECKPOINT", "SARVAM_CONFIG", "MIMI_CHECKPOINT", "SARVAM_TOKENIZER",
        "PART_A_REVISION", "PART_A_MANIFEST", "TRAIN_MANIFEST", "PART_A_AUDIO_ROOT",
        "TRAIN_AUDIO_ROOT", "MIMI_TOKEN_CACHE_DIR",
    ):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("RUN_OUTPUT_DIR", str(tmp_path / "runs"))


def test_shipped_configs_differ_only_in_the_loss_and_names(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    root = Path(__file__).resolve().parents[1] / "configs" / "v1"
    native = load_config(root / "sarvam_lora_r32.yaml")
    critical = load_config(root / "sarvam_lora_r32_critical.yaml")
    assert native["loss"]["critical_token_weighting"]["enabled"] is False
    assert critical["loss"]["critical_token_weighting"]["enabled"] is True
    assert native["checkpoint"]["output_dir"] != critical["checkpoint"]["output_dir"]
    for section in ("data", "training", "validation", "lora", "model", "assets"):
        assert native[section] == critical[section], section
    assert native["experiment"]["seed"] == critical["experiment"]["seed"]
    assert native["wandb"]["group"] == critical["wandb"]["group"]


def test_config_rejects_unknown_weighting_option(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    root = Path(__file__).resolve().parents[1] / "configs" / "v1"
    data = yaml.safe_load((root / "sarvam_lora_r32_critical.yaml").read_text(encoding="utf-8"))
    data["loss"]["critical_token_weighting"]["beta_names"] = 1.0
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="beta_names"):
        load_config(path)


def test_compare_runs_plots_both_runs(tmp_path):
    from sarvam_lora_sft.cli import main

    for label, offset in (("native", 0.0), ("critical", -0.2)):
        run = tmp_path / label
        (run / "logs").mkdir(parents=True)
        (run / "run_metadata.json").write_text(json.dumps({"run_id": label}), encoding="utf-8")
        rows = [
            {
                "run_id": label,
                "global_step": step,
                "total_loss": 5 - step / 100 + offset,
                "native_total_loss": 5 - step / 100,
                "text_loss": 2 - step / 200,
                "native_text_loss": 2 - step / 200 + offset,
                "audio_loss": 3 - step / 200,
                "critical_text_loss": 3 - step / 100 + offset,
            }
            for step in (0, 50, 100)
        ]
        (run / "logs" / "validation.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    out = tmp_path / "compare.png"
    code = main(
        ["compare-runs", "--run", f"native={tmp_path / 'native'}",
         "--run", f"critical={tmp_path / 'critical'}", "--out", str(out)]
    )
    assert code == 0
    assert out.stat().st_size > 1000


def test_entity_tags_only_tag_matching_words(tmp_path):
    import json
    from types import SimpleNamespace

    from sarvam_lora_sft.critical_tokens import (
        TAG_ENTITY, CriticalWeighting, frame_tags, frame_weights, load_entity_tags,
        weighting_from_config,
    )

    path = tmp_path / "ents.json"
    path.write_text(json.dumps({"pairs": {"p1": [[1, "delhi"], [2, "wrongword"]]}}), encoding="utf-8")
    tags = load_entity_tags(str(path))
    assert tags == {"p1": {1: "delhi", 2: "wrongword"}}
    words = [SimpleNamespace(text=t, frame_start=i * 2, piece_ids=(7,)) for i, t in enumerate(["go", "Delhi,", "now"])]
    frames = frame_tags(words, 8, tags["p1"])
    assert frames[2] & TAG_ENTITY          # "Delhi," matches "delhi"
    assert not frames[4] & TAG_ENTITY      # index 2 text mismatch -> never tagged
    w = frame_weights(frames, CriticalWeighting(enabled=True, w_max=2.0, beta_entity=1.0))
    assert float(w[2]) == 2.0 and float(w[0]) == 1.0
    cfg = {"critical_token_weighting": {"enabled": True, "beta_entity": 1.0, "entity_tags_file": str(path)}}
    assert weighting_from_config(cfg).beta_entity == 1.0
