from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from torch import nn
import pytest
import yaml
from contextlib import contextmanager

from sarvam_lora_sft.data import load_mono_float32_wav
from sarvam_lora_sft.hub_upload import TRAINING_ARTIFACT_FILES
from sarvam_lora_sft.modeling import LoadedHibiki
from sarvam_lora_sft.manifest import WordSpan
from sarvam_lora_sft.text_alignment import TextAlignmentConfig
from sarvam_lora_sft.trainer import (
    _alignment_from_cache,
    _autocast_context,
    _asset_overrides,
    _load_model,
    _epoch_batches,
    _make_optimizer_and_scheduler,
    _pair_usage_from_log,
    _read_resume,
    _write_training_run_log,
    inspect_sample,
    prepare_tokens,
    train,
    write_timeline_svg,
)


@dataclass
class _Piece:
    id: int
    begin: int
    end: int


@dataclass
class _Proto:
    pieces: tuple[_Piece, ...]


class _Tokenizer:
    def encode(self, text, *, out_type):
        assert text == "hi"
        assert out_type == "immutable_proto"
        return _Proto((_Piece(4, 0, 2),))

    def eos_id(self):
        return 2


class _Mimi:
    def __init__(self):
        self.inputs = []

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def encode(self, waveform):
        self.inputs.append(waveform.detach().clone())
        frames = (waveform.shape[-1] + 1919) // 1920
        return torch.ones((1, 16, frames), dtype=torch.long, device=waveform.device)


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.delays = [0] * 17
        self.lora_A = nn.Linear(8, 17, bias=False)
        self.lora_B = nn.Linear(8, 17, bias=False)

    def forward(self, tokens):
        batch, _, time = tokens.shape
        adapter_logits = (self.lora_A.weight + self.lora_B.weight).view(17, 8)
        text = adapter_logits[0].view(1, 1, 1, 8).expand(batch, 1, time, 8)
        audio = adapter_logits[1:].view(1, 16, 1, 8).expand(batch, 16, time, 8)
        return SimpleNamespace(
            text_logits=text,
            text_mask=torch.ones((batch, 1, time), dtype=torch.bool, device=tokens.device),
            logits=audio,
            mask=torch.ones((batch, 16, time), dtype=torch.bool, device=tokens.device),
        )


def _write_wav(path, values):
    sf.write(path, np.asarray(values, dtype=np.float32), 24_000, subtype="PCM_16")


def _fixture(tmp_path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    _write_wav(source_root / "source.wav", np.full(1920, 0.1, dtype=np.float32))
    target_values = np.zeros(5760, dtype=np.float32)
    target_values[1920:] = 0.2
    _write_wav(target_root / "target.wav", target_values)
    assets_root = tmp_path / "assets"
    assets_root.mkdir()
    for filename in (
        "base.safetensors",
        "mimi.safetensors",
        "tokenizer.model",
        "config.json",
    ):
        (assets_root / filename).write_bytes(filename.encode("ascii"))

    part_a = tmp_path / "part_a.jsonl"
    part_a.write_text(
        json.dumps(
            {
                "id": "a-1",
                "audio": "source.wav",
                "hi_words": [{"start": 0.1, "end": 0.3, "text": "namaste"}],
                "sentence": {"start": 0.05, "end": 0.35},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pair = {
        "pair": {"id": "pair-1", "part_a_id": "a-1"},
        "audio": {"source": "source.wav", "target": "target.wav"},
        "target": {
            "text": "hi",
            "words": [{"word": "hi", "start": 0.08, "end": 0.16}],
        },
        "bulbul": {
            "model": "bulbul:v3",
            "voice": "shubh",
            "language_code": "en-IN",
            "sample_rate": 24000,
            "pace": 1.0,
            "temperature": 0.6,
        },
    }
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text(json.dumps(pair) + "\n", encoding="utf-8")
    field_map = {
        "pair_id": "pair.id",
        "part_a_record_id": "pair.part_a_id",
        "source_revision": None,
        "source_audio": "audio.source",
        "target_audio": "audio.target",
        "target_text": "target.text",
        "target_words": "target.words",
        "span_start": "start",
        "span_end": "end",
        "span_text": "word",
        "bulbul_model": "bulbul.model",
        "bulbul_voice": "bulbul.voice",
        "bulbul_language_code": "bulbul.language_code",
        "bulbul_sample_rate": "bulbul.sample_rate",
        "bulbul_pace": "bulbul.pace",
        "bulbul_temperature": "bulbul.temperature",
    }
    config = {
        "experiment": {"name": "cpu-test", "seed": 3},
        "assets": {
            "base_checkpoint": str(assets_root / "base.safetensors"),
            "upstream_config": str(assets_root / "config.json"),
            "mimi_checkpoint": str(assets_root / "mimi.safetensors"),
            "tokenizer": str(assets_root / "tokenizer.model"),
            "base_checkpoint_repo": "test/base",
            "base_checkpoint_revision": "base-rev",
            "expected_support_assets_revision": "23b3e0b41782026c81dd5283a034107b01f9e513",
            "expected_hibiki_revision": "871e89d078202c7d9d18d0924bd76cf161cd6606",
        },
        "data": {
            "part_a_manifest": str(part_a),
            "part_a_revision": "rev-test",
            "training_manifest": str(manifest),
            "cache_dir": str(tmp_path / "cache"),
            "audio_roots": {"source": str(source_root), "target": str(target_root)},
            "field_map": field_map,
            "sample_rate": 24000,
            "frame_rate": 12.5,
            "frame_samples": 1920,
            "timeline": {
                "text_eos_policy": "after_target_audio",
                "expected_max_target_audio_delay": 0,
            },
            "shuffle": False,
            "augmentation": {"enabled": False},
        },
        "model": {"device": "cpu", "dtype": "bfloat16"},
        "lora": {"rank": 2, "scaling": 1.0, "trainable_dtype": "float32"},
        "training": {
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_steps": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0,
            "warmup_steps": 1,
            "max_grad_norm": 1.0,
            "precision": "bf16",
        },
        "loss": {},
        "checkpoint": {"output_dir": str(tmp_path / "run"), "resume": None},
    }
    mimi = _Mimi()
    loaded = LoadedHibiki(
        checkpoint_info=None,
        lm=_LM(),
        mimi=mimi,
        tokenizer=_Tokenizer(),
    )
    return config, loaded, mimi, target_root / "target.wav"


def test_dry_run_runs_loss_and_backward_without_optimizer_step_and_preserves_target(
    tmp_path, monkeypatch
):
    config, loaded, mimi, target_path = _fixture(tmp_path)
    prepared = prepare_tokens(config, limit=1, loaded=loaded)
    assert prepared["written"] == prepared["cache_misses"] == 1
    assert prepared["cache_hits"] == 0
    reused = prepare_tokens(config, limit=1, loaded=loaded)
    assert reused["written"] == 0
    assert reused["cache_hits"] == 1
    assert len(mimi.inputs) == 2
    before = loaded.lm.lora_A.weight.detach().clone()
    expected_waveform = load_mono_float32_wav(target_path)
    backward_seen = []
    context_state = {"active": False}

    @contextmanager
    def tracking_context():
        context_state["active"] = True
        try:
            yield
        finally:
            context_state["active"] = False

    monkeypatch.setattr(
        "sarvam_lora_sft.trainer._autocast_context",
        lambda device, precision: tracking_context(),
    )
    loaded.lm.lora_A.weight.register_hook(
        lambda gradient: backward_seen.append((gradient, context_state["active"]))
    )

    result = train(config, dry_run=True, limit=1, loaded=loaded)

    assert result["dry_run"] is True
    assert result["optimizer_step_performed"] is False
    assert np.isfinite(result["loss"])
    assert result["memory"]["allocated"] == 0
    # Mimi receives the complete target file without trimming its initial silence.
    torch.testing.assert_close(mimi.inputs[0], expected_waveform)
    assert torch.all(mimi.inputs[0][..., :1920] == 0)
    # Only the temporary source encode is extended; its right tail is real zero audio.
    assert mimi.inputs[1].shape[-1] == 4 * 1920
    assert torch.all(mimi.inputs[1][..., 1920:] == 0)
    # Training consumes cached encodings and does not invoke Mimi again.
    assert len(mimi.inputs) == 2
    # Backpropagation occurred, but the dry run never mutates optimizer weights.
    assert len(backward_seen) == 1
    assert backward_seen[0][1] is True
    assert loaded.lm.lora_A.weight.grad is None
    torch.testing.assert_close(loaded.lm.lora_A.weight, before)
    assert not (tmp_path / "run" / "checkpoints").exists()


def test_cache_invalidates_when_local_mimi_bytes_change_under_same_revision(tmp_path):
    config, loaded, mimi, _ = _fixture(tmp_path)
    prepare_tokens(config, limit=1, loaded=loaded)
    assert len(mimi.inputs) == 2

    Path(config["assets"]["mimi_checkpoint"]).write_bytes(b"replacement mimi weights")
    result = prepare_tokens(config, limit=1, loaded=loaded)

    assert result["cache_misses"] == 1
    assert result["written"] == 1
    assert len(mimi.inputs) == 4


def test_context_limit_fails_without_truncating_cached_stream(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    prepare_tokens(config, limit=1, loaded=loaded)
    config["model"]["max_context_frames"] = 3

    with pytest.raises(ValueError, match="exceeding model.max_context_frames"):
        train(config, dry_run=True, limit=1, loaded=loaded)


def test_float16_training_config_is_rejected_explicitly(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    config["training"]["precision"] = "float16"

    with pytest.raises(ValueError, match="float16 precision is not supported"):
        train(config, dry_run=True, limit=1, loaded=loaded)


def test_loader_receives_bf16_base_and_fp32_trainable_dtype(tmp_path, monkeypatch):
    config, loaded, _, _ = _fixture(tmp_path)
    seen = {}
    monkeypatch.setattr(
        "sarvam_lora_sft.trainer._asset_overrides",
        lambda config: {"moshi_weights": "base", "mimi_weights": "mimi",
                        "tokenizer": "tokenizer", "config_path": "config"},
    )

    def fake_loader(**kwargs):
        seen.update(kwargs)
        return loaded

    monkeypatch.setattr("sarvam_lora_sft.trainer.load_hibiki_zero_model", fake_loader)
    _load_model(config, torch.device("cpu"))

    assert seen["dtype"] is torch.bfloat16
    assert seen["lora_dtype"] is torch.float32
    optimizer, _ = _make_optimizer_and_scheduler(loaded, config, 1)
    assert optimizer.param_groups[0]["params"]
    assert all(
        parameter.dtype is torch.float32
        for parameter in optimizer.param_groups[0]["params"]
    )


def test_asset_overrides_reject_checkpoint_hash_mismatch_before_loading(tmp_path):
    config, _, _, _ = _fixture(tmp_path)
    config["assets"]["expected_sha256"] = {
        "base_checkpoint": "0" * 64,
    }

    with pytest.raises(ValueError, match="SHA-256 mismatch for assets.base_checkpoint"):
        _asset_overrides(config)


def test_optimizer_rejects_non_fp32_trainable_adapters(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    loaded.lm.lora_A.weight.data = loaded.lm.lora_A.weight.data.to(torch.bfloat16)

    with pytest.raises(ValueError, match="Optimizer parameters must be FP32"):
        _make_optimizer_and_scheduler(loaded, config, 1)


def test_cuda_bf16_autocast_is_selected(monkeypatch):
    seen = {}

    @contextmanager
    def fake_autocast(**kwargs):
        seen.update(kwargs)
        yield

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    with _autocast_context(torch.device("cuda"), "bf16"):
        pass

    assert seen == {"device_type": "cuda", "dtype": torch.bfloat16}


def test_cached_train_step_writes_full_jsonl_metrics_without_mimi_reencode(
    tmp_path, monkeypatch
):
    config, loaded, mimi, _ = _fixture(tmp_path)
    prepare_tokens(config, limit=1, loaded=loaded)
    encode_count = len(mimi.inputs)
    monkeypatch.setattr("sarvam_lora_sft.trainer._save", lambda *args, **kwargs: None)

    result = train(config, limit=1, max_steps=1, loaded=loaded)

    assert result["cache_hits"] == 1
    assert result["cache_misses"] == 0
    assert len(mimi.inputs) == encode_count
    log_path = tmp_path / "run" / "logs" / "train.jsonl"
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    production_log = tmp_path / "run" / "training_run.jsonl"
    production_records = [
        json.loads(line)
        for line in production_log.read_text(encoding="utf-8").splitlines()
    ]
    assert record["global_step"] == 1
    assert len(record["codebook_losses"]) == 16
    assert len(record["codebook_counts"]) == 16
    assert record["text_count"] > 0
    assert record["audio_loss"] > 0
    assert record["throughput"]["samples"] == 1
    assert record["memory_bytes"]["allocated"] == 0
    assert record["pair_ids"] == ["pair-1"]
    assert record["run_id"]
    assert len(production_records) == 1
    assert production_records[0]["pair_ids"] == ["pair-1"]
    assert (tmp_path / "run" / "run_metadata.json").is_file()
    run_metadata = json.loads(
        (tmp_path / "run" / "run_metadata.json").read_text(encoding="utf-8")
    )
    training_summary = json.loads(
        (tmp_path / "run" / "training_summary.json").read_text(encoding="utf-8")
    )
    assert run_metadata["run_id"] == record["run_id"]
    assert training_summary["all_manifest_pairs_used_this_invocation"] is True
    assert training_summary["all_manifest_pairs_used_for_run"] is True
    assert training_summary["pair_ids_used_for_run"] == ["pair-1"]
    assert result["training_summary_path"].endswith("training_summary.json")


def test_cached_alignment_uses_saved_word_layout_after_collision_shift():
    pair = SimpleNamespace(
        pair_id="pair-collision",
        target_text="one two",
        target_words=(
            WordSpan(0.0, 0.1, "one"),
            WordSpan(0.08, 0.2, "two"),
        ),
    )
    entry = SimpleNamespace(
        text_tokens=torch.tensor([0, 10, 3, 11, 3, 3], dtype=torch.long),
        text_frame_indices=torch.arange(6, dtype=torch.long),
        target_lengths=torch.tensor([6], dtype=torch.long),
        target_word_layout=torch.tensor([[1, 1], [3, 1]], dtype=torch.long),
    )
    stream_config = SimpleNamespace(
        text_alignment=TextAlignmentConfig(collision_policy="shift_forward")
    )

    alignment = _alignment_from_cache(pair, entry, stream_config)

    assert [word.frame_start for word in alignment.words] == [1, 3]
    assert [word.piece_ids for word in alignment.words] == [(10,), (11,)]


def test_hub_upload_runs_only_after_final_checkpoint_exists(tmp_path, monkeypatch):
    config, loaded, _, _ = _fixture(tmp_path)
    prepare_tokens(config, limit=1, loaded=loaded)
    _write_training_artifact_sidecars(config)
    uploaded = []

    def fake_save_checkpoint(**kwargs):
        step = kwargs["trainer_state"]["global_step"]
        checkpoint_dir = Path(kwargs["output_dir"]) / "checkpoints" / f"step_{step:08d}"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "adapter.safetensors").write_bytes(b"adapter")
        (checkpoint_dir / "resolved_config.json").write_text("{}", encoding="utf-8")
        (checkpoint_dir / "metadata.json").write_text(
            json.dumps({"global_step": step}), encoding="utf-8"
        )
        return checkpoint_dir

    def fake_upload(checkpoint_dir, *, repo_id, adapter_directory, training_artifacts, selection=None):
        checkpoint_dir = Path(checkpoint_dir)
        assert checkpoint_dir.is_dir()
        assert (checkpoint_dir / "adapter.safetensors").is_file()
        assert (checkpoint_dir / "resolved_config.json").is_file()
        assert (checkpoint_dir / "metadata.json").is_file()
        assert repo_id == "team2-2-59/sarvam_endterm_model"
        assert adapter_directory == "lora_adapters/sarvam_global_lora_r32"
        assert set(training_artifacts) == set(TRAINING_ARTIFACT_FILES)
        assert all(path.is_file() for path in training_artifacts.values())
        uploaded.append(checkpoint_dir)
        return {"path_in_repo": "test/path", "training_artifacts_uploaded": True}

    monkeypatch.setattr("sarvam_lora_sft.checkpoint.save_checkpoint", fake_save_checkpoint)
    monkeypatch.setattr("sarvam_lora_sft.hub_upload.upload_adapter_checkpoint", fake_upload)

    result = train(config, max_steps=1, loaded=loaded, push_to_hub=True)

    assert result["global_step"] == 1
    assert result["hub_upload"] == {
        "path_in_repo": "test/path",
        "training_artifacts_uploaded": True,
    }
    assert uploaded == [tmp_path / "run" / "checkpoints" / "step_00000001"]


def test_hub_destination_comes_from_config(tmp_path, monkeypatch):
    config, loaded, _, _ = _fixture(tmp_path)
    config["hub"] = {
        "repo_id": "owner/private-repo",
        "adapter_directory": "custom/adapters",
    }
    prepare_tokens(config, limit=1, loaded=loaded)
    _write_training_artifact_sidecars(config)
    captured = {}

    def fake_save_checkpoint(**kwargs):
        step = kwargs["trainer_state"]["global_step"]
        checkpoint_dir = Path(kwargs["output_dir"]) / "checkpoints" / f"step_{step:08d}"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "adapter.safetensors").write_bytes(b"adapter")
        (checkpoint_dir / "resolved_config.json").write_text("{}", encoding="utf-8")
        (checkpoint_dir / "metadata.json").write_text(
            json.dumps({"global_step": step}), encoding="utf-8"
        )
        return checkpoint_dir

    def fake_upload(checkpoint_dir, *, repo_id, adapter_directory, training_artifacts, selection=None):
        captured.update(repo_id=repo_id, adapter_directory=adapter_directory)
        captured["training_artifact_names"] = set(training_artifacts)
        return {
            "path_in_repo": "custom/adapters/step_00000001",
            "training_artifacts_uploaded": True,
        }

    monkeypatch.setattr("sarvam_lora_sft.checkpoint.save_checkpoint", fake_save_checkpoint)
    monkeypatch.setattr("sarvam_lora_sft.hub_upload.upload_adapter_checkpoint", fake_upload)
    result = train(config, max_steps=1, loaded=loaded, push_to_hub=True)

    assert captured == {
        "repo_id": "owner/private-repo",
        "adapter_directory": "custom/adapters",
        "training_artifact_names": set(TRAINING_ARTIFACT_FILES),
    }
    assert result["hub_upload"]["path_in_repo"] == "custom/adapters/step_00000001"


def _write_training_artifact_sidecars(config):
    manifest = Path(config["data"]["training_manifest"])
    manifest.with_name(f"{manifest.stem}.summary.json").write_text(
        "{}\n", encoding="utf-8"
    )


def test_train_cache_miss_fails_with_prepare_command(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)

    with pytest.raises(ValueError, match="prepare-tokens --config"):
        train(config, limit=1, loaded=loaded)


def test_hub_push_rejects_limited_training_before_start(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="requires the complete training manifest"):
        train(config, limit=1, push_to_hub=True, loaded=loaded)


def test_resume_rejects_changed_base_asset_before_loading_adapter(tmp_path):
    _, loaded, _, _ = _fixture(tmp_path)
    optimizer = torch.optim.AdamW(
        [loaded.lm.lora_A.weight, loaded.lm.lora_B.weight], lr=1e-3
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    checkpoint = tmp_path / "resume"
    checkpoint.mkdir()
    saved = {
        "model": {
            "base_checkpoint_revision": "base-rev",
            "mimi_checkpoint_revision": "support-rev",
            "tokenizer_revision": "support-rev",
            "asset_sha256": {"base_checkpoint": "old"},
        },
        "data": {
            "training_manifest_sha256": "train",
            "part_a_manifest_sha256": "part-a",
            "part_a_revision": "rev-test",
        },
    }
    (checkpoint / "metadata.json").write_text(
        json.dumps({"run_metadata": saved}), encoding="utf-8"
    )
    expected = json.loads(json.dumps(saved))
    expected["model"]["asset_sha256"]["base_checkpoint"] = "new"

    with pytest.raises(ValueError, match="model.asset_sha256"):
        _read_resume(
            checkpoint,
            loaded,
            optimizer,
            scheduler,
            torch.device("cpu"),
            expected,
        )


def test_inspect_contiguous_range_reports_part_a_bounds_and_target_timestamps(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    manifest = config["data"]["training_manifest"]
    records = [json.loads(line) for line in open(manifest, encoding="utf-8")]
    second = json.loads(json.dumps(records[0]))
    second["pair"]["id"] = "pair-2"
    second["pair"]["part_a_id"] = "a-2"
    with open(manifest, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(second) + "\n")
    part_a_path = config["data"]["part_a_manifest"]
    with open(part_a_path, "a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "id": "a-2",
                    "audio": "source.wav",
                    "hi_words": [{"start": 0.2, "end": 0.6, "text": "suno"}],
                }
            )
            + "\n"
        )

    samples = inspect_sample(config, index=0, count=2, loaded=loaded)

    assert [sample["pair_id"] for sample in samples] == ["pair-1", "pair-2"]
    sample = samples[0]
    assert sample["source"]["hindi_speech_bounds"] == {
        "start_seconds": 0.1,
        "end_seconds": 0.3,
        "source": "hi_words",
        "word_count": 1,
    }
    assert sample["target"]["duration_seconds"] == pytest.approx(0.24)
    assert sample["target"]["first_word_timestamp_seconds"] == {
        "start": 0.08,
        "end": 0.16,
    }
    assert sample["target"]["text_token_count"] == 1
    assert sample["target"]["mimi_frames"] == 3
    assert sample["target"]["leading_near_silence_seconds"] == pytest.approx(0.08)
    assert sample["target"]["first_active_sample"] == 1920
    assert sample["source"]["extended_conditioning_frames"] == 4
    assert sample["combined_frames"] == 4

    svg = write_timeline_svg(samples, tmp_path / "range.svg").read_text(encoding="utf-8")
    assert "hi_words" not in svg
    assert "Pair pair-1" in svg
    assert "Pair pair-2" in svg
    assert "near-silent 0.080s" in svg
    assert "first word at 0.080s" in svg


def test_inspect_cli_accepts_contiguous_count_and_pair_id():
    from sarvam_lora_sft.cli import _parser

    args = _parser().parse_args(
        ["inspect-sample", "--config", "run.yaml", "--index", "0", "--count", "10"]
    )
    assert args.index == 0
    assert args.count == 10

    by_id = _parser().parse_args(
        ["inspect-sample", "--config", "run.yaml", "--pair-id", "pair-1"]
    )
    assert by_id.pair_id == "pair-1"
    assert by_id.count == 1


def test_length_bucket_sampler_is_deterministic_and_groups_near_lengths():
    lengths = [40, 4, 39, 5, 41, 6]
    first = _epoch_batches(
        lengths, batch_size=2, shuffle=True, seed=19, epoch=3, bucket_size=6
    )
    second = _epoch_batches(
        lengths, batch_size=2, shuffle=True, seed=19, epoch=3, bucket_size=6
    )

    assert first == second
    assert sorted(index for batch in first for index in batch) == list(range(6))


def test_configured_training_pass_covers_2000_pairs_in_250_optimizer_steps():
    project_root = Path(__file__).resolve().parents[1]
    project_config = yaml.safe_load(
        (project_root / "configs" / "v1" / "sarvam_lora_r32.yaml").read_text(
            encoding="utf-8"
        )
    )
    training = project_config["training"]
    assert training["micro_batch_size"] == 1
    assert training["gradient_accumulation_steps"] == 8
    assert training["max_steps"] == 250
    lengths = [100] * 2_000
    batches = _epoch_batches(
        lengths, batch_size=1, shuffle=True, seed=42, epoch=0
    )
    accumulation = 8
    assert len(batches) == 2_000
    assert (len(batches) + accumulation - 1) // accumulation == 250
    assert sorted(index for batch in batches for index in batch) == list(range(2_000))


def test_pair_usage_summary_aggregates_run_id_and_ignores_dry_runs(tmp_path):
    log = tmp_path / "train.jsonl"
    log.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                {
                    "run_id": "run-a",
                    "global_step": 1,
                    "dry_run": False,
                    "pair_ids": ["p1", "stale"],
                },
                {
                    "run_id": "smoke",
                    "global_step": 1,
                    "dry_run": False,
                    "pair_ids": ["p3"],
                },
                {
                    "run_id": "run-a",
                    "global_step": 2,
                    "dry_run": True,
                    "pair_ids": ["p4"],
                },
                {
                    "run_id": "run-a",
                    "global_step": 2,
                    "dry_run": False,
                    "pair_ids": ["p2", "p3"],
                },
                {
                    "run_id": "run-a",
                    "global_step": 1,
                    "dry_run": False,
                    "pair_ids": ["p1"],
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    usage = _pair_usage_from_log(log, "run-a")
    production_log = tmp_path / "run-only.jsonl"
    _write_training_run_log(log, production_log, "run-a")
    production_rows = [
        json.loads(line)
        for line in production_log.read_text(encoding="utf-8").splitlines()
    ]

    assert usage == {"p1": 1, "p2": 1, "p3": 1}
    assert [row["global_step"] for row in production_rows] == [1, 2]
    assert production_rows[0]["pair_ids"] == ["p1"]


def test_hub_push_picks_best_validation_checkpoint(tmp_path):
    from sarvam_lora_sft.trainer import _hub_checkpoint

    config = {"checkpoint": {"output_dir": str(tmp_path)}}
    root = tmp_path / "checkpoints"
    for step in (100, 200, 300):
        (root / f"step_{step:08d}").mkdir(parents=True)
    # no validation -> final step
    path, sel = _hub_checkpoint(config, 300)
    assert path.name == "step_00000300" and sel["selected_by"] == "final_step"
    pointer = root / "best_validation.json"
    pointer.write_text(json.dumps({"global_step": 200, "checkpoint": "step_00000200", "total_loss": 1.0}))
    path, sel = _hub_checkpoint(config, 300)
    assert path.name == "step_00000200"
    assert sel["selected_by"] == "best_validation" and sel["final_step"] == 300
    # validation never beat the base (step 0): push final and say so
    pointer.write_text(json.dumps({"global_step": 0, "checkpoint": "step_00000000", "total_loss": 0.5}))
    path, sel = _hub_checkpoint(config, 300)
    assert path.name == "step_00000300" and "never improved" in sel["reason"]
    # best pointer to a pruned/missing dir -> refuse
    pointer.write_text(json.dumps({"global_step": 150, "checkpoint": "step_00000150", "total_loss": 0.9}))
    with pytest.raises(RuntimeError, match="best checkpoint is missing"):
        _hub_checkpoint(config, 300)
