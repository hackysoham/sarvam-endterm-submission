import json

from sarvam_lora_sft.trainer import _load_best_validation


def _log(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_resume_keeps_pre_resume_best(tmp_path):
    _log(tmp_path / "logs" / "validation.jsonl", [
        {"run_id": "r", "global_step": 0, "total_loss": 6.0},
        {"run_id": "r", "global_step": 150, "total_loss": 1.9},
        {"run_id": "r", "global_step": 300, "total_loss": 2.0},
        {"run_id": "r", "global_step": 450, "total_loss": 1.5},   # after the checkpoint: crashed segment
        {"run_id": "other", "global_step": 150, "total_loss": 0.1},
        {"run_id": "r", "global_step": 150, "total_loss": 0.5, "dry_run": True},
    ])
    best = _load_best_validation(tmp_path, "r", 300)
    assert best["global_step"] == 150 and best["total_loss"] == 1.9


def test_resume_falls_back_to_pointer_and_none(tmp_path):
    assert _load_best_validation(tmp_path, "r", 300) is None
    pointer = tmp_path / "checkpoints" / "best_validation.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({"run_id": "r", "global_step": 150, "total_loss": 1.9}))
    assert _load_best_validation(tmp_path, "r", 300)["global_step"] == 150
    assert _load_best_validation(tmp_path, "other", 300) is None
