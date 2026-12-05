import json
import math

import numpy as np
import pytest
import torch

from test_trainer import _fixture

from sarvam_lora_sft.augment_cache import augmentation_settings, choose_variant
from sarvam_lora_sft.trainer import _learning_rate_lambda, _split_validation, prepare_tokens, train
from sarvam_lora_sft.data import iter_training_pairs


def _multi_pair_fixture(tmp_path, count=6):
    config, loaded, mimi, target = _fixture(tmp_path)
    manifest = tmp_path / "pairs.jsonl"
    row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    rows = []
    for index in range(count):
        copy = json.loads(json.dumps(row))
        copy["pair"]["id"] = f"pair-{index + 1}"
        rows.append(json.dumps(copy))
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return config, loaded, mimi, target


class _NoisyMimi:
    """Encodes the waveform energy so augmented sources give different codes."""

    def __init__(self):
        self.calls = 0

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def encode(self, waveform):
        self.calls += 1
        frames = (waveform.shape[-1] + 1919) // 1920
        padded = torch.nn.functional.pad(waveform, (0, frames * 1920 - waveform.shape[-1]))
        energy = padded.view(1, frames, 1920).abs().mean(-1)
        codes = (energy * 20).long().clamp(0, 7)  # fake LM has an 8-way vocab
        return codes.unsqueeze(1).expand(1, 16, frames).contiguous()


def test_cosine_schedule_warms_up_then_decays_to_floor():
    factor = _learning_rate_lambda(2, "cosine", 10, 0.1)
    assert factor(0) == pytest.approx(0.5)
    assert factor(1) == pytest.approx(1.0)
    assert factor(2) == pytest.approx(1.0)
    assert factor(6) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    assert factor(10) == pytest.approx(0.1)
    constant = _learning_rate_lambda(2)
    assert constant(0) == pytest.approx(0.5) and constant(50) == 1.0


def test_holdout_split_is_seeded_disjoint_and_stable(tmp_path):
    config, _, _, _ = _multi_pair_fixture(tmp_path)
    config["validation"] = {"enabled": True, "holdout_pairs": 2}
    pairs = list(iter_training_pairs(config))
    train_a, val_a = _split_validation(config, pairs, limited=False)
    train_b, val_b = _split_validation(config, list(reversed(pairs)), limited=False)
    assert len(val_a) == 2 and len(train_a) == 4
    assert {p.pair_id for p in val_a} == {p.pair_id for p in val_b}
    assert not {p.pair_id for p in val_a} & {p.pair_id for p in train_a}


def test_variant_choice_is_deterministic_and_covers_clean_and_augmented():
    settings = augmentation_settings(
        {"experiment": {"seed": 1}, "data": {"augmentation": {"enabled": True, "variants": 2, "seed": 9}}}
    )
    picks = [choose_variant(settings, epoch, f"p{i}") for epoch in range(3) for i in range(50)]
    assert set(picks) == {0, 1, 2}
    assert picks == [choose_variant(settings, epoch, f"p{i}") for epoch in range(3) for i in range(50)]
    disabled = augmentation_settings({"data": {"augmentation": {"enabled": False}}})
    assert choose_variant(disabled, 0, "p0") == 0


def test_prepare_and_train_with_augmentation_validation_and_curves(tmp_path, monkeypatch):
    config, loaded, _, _ = _multi_pair_fixture(tmp_path)
    # Louder source so augmentation visibly changes the encoded codes.
    import soundfile as sf

    source = tmp_path / "source" / "source.wav"
    t = np.arange(1920 * 3) / 24_000
    sf.write(source, (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), 24_000, subtype="PCM_16")
    loaded.mimi = _NoisyMimi()
    config["data"]["augmentation"] = {"enabled": True, "variants": 2, "seed": 5}
    config["validation"] = {"enabled": True, "holdout_pairs": 2, "every_steps": 2}
    config["training"].update(max_steps=4, lr_schedule="cosine", min_lr_ratio=0.1)
    config["wandb"] = {"enabled": False}
    monkeypatch.setattr("sarvam_lora_sft.trainer._save", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="run prepare-tokens"):
        train(config, loaded=loaded)

    prepared = prepare_tokens(config, loaded=loaded)
    assert prepared["train_pairs"] == 4 and prepared["validation_pairs"] == 2
    assert prepared["augmented_variants_written"] == 8  # 4 train pairs x 2 variants
    again = prepare_tokens(config, loaded=loaded)
    assert again["augmented_variants_written"] == 0
    assert again["augmented_variants_reused"] == 8

    logged = []

    class FakeTracker:
        def __init__(self, *args, **kwargs):
            self.url = None

        def log(self, metrics, *, step):
            logged.append((step, dict(metrics)))

        def log_image(self, *args, **kwargs):
            logged.append(("image", args[0]))

        def summary(self, values):
            pass

        def finish(self):
            pass

    monkeypatch.setattr("sarvam_lora_sft.trainer.Tracker", FakeTracker)
    result = train(config, loaded=loaded)

    run_dir = tmp_path / "run"
    steps = [json.loads(line) for line in (run_dir / "logs" / "train.jsonl").read_text().splitlines()]
    assert [row["global_step"] for row in steps] == [1, 2, 3, 4]
    assert all(row["grad_norm"] is not None for row in steps)
    assert all(len(row["augmentation_variants"]) == 1 for row in steps)
    used = {pid for row in steps for pid in row["pair_ids"]}
    validation_ids = set(json.loads((run_dir / "training_summary.json").read_text())["validation_pair_ids"])
    assert used and not used & validation_ids
    validations = [json.loads(line) for line in (run_dir / "logs" / "validation.jsonl").read_text().splitlines()]
    assert [row["global_step"] for row in validations] == [0, 2, 4]
    assert all(row["pairs"] == 2 for row in validations)
    assert result["last_validation"]["global_step"] == 4
    assert (run_dir / "curves" / "loss_curves.png").stat().st_size > 1000
    assert any(isinstance(step, int) and "val/total_loss" in m for step, m in logged)
    assert any(isinstance(step, int) and "train/total_loss" in m for step, m in logged)
    assert ("image", "curves/loss_curves") in logged
    lrs = [row["learning_rate"] for row in steps]
    assert lrs[-1] < lrs[0] or lrs[-1] < max(lrs)


def test_wandb_tracker_logs_offline(tmp_path, monkeypatch):
    from sarvam_lora_sft.tracking import Tracker

    monkeypatch.setenv("WANDB_SILENT", "true")
    tracker = Tracker(
        {"experiment": {"name": "t"}, "wandb": {"enabled": True, "mode": "offline", "project": "p"}},
        run_id="abc123def456",
        output_dir=tmp_path,
    )
    tracker.log({"train/total_loss": 1.5, "skip": float("nan")}, step=1)
    tracker.finish()
    assert list(tmp_path.glob("wandb/offline-run-*"))


def test_disabled_tracker_is_a_no_op(tmp_path):
    from sarvam_lora_sft.tracking import Tracker

    tracker = Tracker({"wandb": {"enabled": False}}, run_id="x", output_dir=tmp_path)
    tracker.log({"a": 1.0}, step=1)
    tracker.finish()
    assert not (tmp_path / "wandb").exists()


def test_prune_keeps_newest_and_best(tmp_path):
    from sarvam_lora_sft.trainer import _prune_checkpoints

    root = tmp_path / "run" / "checkpoints"
    for step in (50, 100, 150, 200, 250):
        (root / f"step_{step:08d}").mkdir(parents=True)
    config = {"checkpoint": {"output_dir": str(tmp_path / "run"), "keep_last": 2}}
    removed = _prune_checkpoints(config, protect_steps={100})
    assert sorted(removed) == ["step_00000050", "step_00000150"]
    assert sorted(p.name for p in root.iterdir()) == [
        "step_00000100",
        "step_00000200",
        "step_00000250",
    ]
    config["checkpoint"]["keep_last"] = None
    assert _prune_checkpoints(config, protect_steps=set()) == []


@pytest.mark.parametrize("weighted", [False, True])
def test_train_logs_native_and_critical_metrics(tmp_path, monkeypatch, weighted):
    config, loaded, _, _ = _multi_pair_fixture(tmp_path, count=5)
    config["validation"] = {"enabled": True, "holdout_pairs": 1, "every_steps": 1}
    config["training"]["max_steps"] = 2
    config["loss"] = {"critical_token_weighting": {"enabled": weighted, "w_max": 2.0}}
    # The fixture's only word is "hi"; tag it as a number so weighting applies.
    monkeypatch.setattr("sarvam_lora_sft.critical_tokens.word_tags", lambda word: 1)
    monkeypatch.setattr("sarvam_lora_sft.trainer._save", lambda *args, **kwargs: None)
    prepare_tokens(config, loaded=loaded)
    train(config, loaded=loaded)

    run_dir = tmp_path / "run"
    steps = [json.loads(line) for line in (run_dir / "logs" / "train.jsonl").read_text().splitlines()]
    validations = [
        json.loads(line) for line in (run_dir / "logs" / "validation.jsonl").read_text().splitlines()
    ]
    for row in steps + validations:
        assert row["native_total_loss"] is not None
        assert row["critical_token_count"] > 0
        assert row["critical_text_loss"] is not None
        if weighted:
            assert row["total_loss"] != pytest.approx(row["native_total_loss"], abs=1e-9)
        else:
            assert row["total_loss"] == pytest.approx(row["native_total_loss"], abs=1e-12)
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    expected = "native+critical_token_weighting" if weighted else "native"
    assert metadata["loss_objective"]["name"] == expected
