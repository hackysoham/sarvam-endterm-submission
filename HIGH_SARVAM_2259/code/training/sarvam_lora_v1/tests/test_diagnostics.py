import json

import pytest

from test_trainer import _fixture
from test_training_extras import _multi_pair_fixture

from sarvam_lora_sft.diagnostics import check_markers, choose_learning_rate, lr_sweep
from sarvam_lora_sft.trainer import prepare_tokens


def _r(lr, loss, unstable=False):
    return {"learning_rate": lr, "val_total_loss": loss, "unstable": unstable}


def test_choose_lowest_loss():
    d = choose_learning_rate([_r(2e-6, 5.0), _r(1e-5, 4.5), _r(3e-5, 4.8)])
    assert d["learning_rate"] == 1e-5 and d["advice"] == "inside tested range"


def test_prefer_lower_lr_when_within_one_percent():
    d = choose_learning_rate([_r(2e-6, 5.0), _r(1e-5, 4.52), _r(3e-5, 4.50)])
    assert d["learning_rate"] == 1e-5
    assert d["best_raw"] == 3e-5


def test_edge_winners_suggest_extending_the_range():
    high = choose_learning_rate([_r(2e-6, 5.0), _r(1e-5, 4.8), _r(3e-5, 4.0)])
    assert high["learning_rate"] == 3e-5 and "also test 6e-05" in high["advice"]
    low = choose_learning_rate([_r(2e-6, 4.0), _r(1e-5, 4.8), _r(3e-5, 5.0)])
    assert low["learning_rate"] == 2e-6 and "also test 1e-06" in low["advice"]


def test_unstable_values_are_never_chosen():
    d = choose_learning_rate([_r(2e-6, 5.0), _r(1e-5, 4.9), _r(3e-5, 1.0, unstable=True)])
    assert d["learning_rate"] == 1e-5
    with pytest.raises(ValueError):
        choose_learning_rate([_r(1e-5, None)])


def test_lr_sweep_runs_each_value_from_scratch_and_writes_summary(tmp_path, monkeypatch):
    config, loaded, _, _ = _multi_pair_fixture(tmp_path, count=6)
    config["validation"] = {"enabled": True, "holdout_pairs": 2, "every_steps": 50}
    config["training"].update(lr_schedule="onecycle", pct_start=0.05)
    monkeypatch.setattr("sarvam_lora_sft.trainer._save", lambda *a, **k: None)
    prepare_tokens(config, loaded=loaded)
    initial = loaded.lm.state_dict()

    def fresh():
        loaded.lm.load_state_dict(initial)
        return loaded

    summary = lr_sweep(config, values=[1e-4, 1e-3], steps=3, loaded_factory=fresh)
    assert [r["learning_rate"] for r in summary["results"]] == [1e-4, 1e-3]
    assert all(r["val_total_loss"] is not None for r in summary["results"])
    assert summary["base_model_val_total_loss"] is not None
    assert summary["decision"]["learning_rate"] in (1e-4, 1e-3)
    written = json.loads((tmp_path / "run" / "lr_sweep" / "sweep_summary.json").read_text())
    assert written["decision"] == summary["decision"]
    # Each value trained in its own folder and validated at its last step.
    for result in summary["results"]:
        rows = [
            json.loads(line)
            for line in (tmp_path / "run" / "lr_sweep" / f"lr_{result['learning_rate']:g}" / "logs" / "validation.jsonl").read_text().splitlines()
        ]
        assert rows[-1]["global_step"] == 3


def test_check_markers_reports_eos_probability(tmp_path):
    config, loaded, _, _ = _fixture(tmp_path)
    prepare_tokens(config, loaded=loaded)
    summary = check_markers(config, limit=1, loaded=loaded)
    assert summary["pairs"] == 1
    assert 0.0 <= summary["median_p_eos_at_our_end_frame"] <= 1.0
    row = summary["rows"][0]
    assert row["eos_frame"] == 3  # 5760-sample target = 3 frames; EOS right after
    assert row["eos_rank_at_end"] >= 1
    assert (tmp_path / "run" / "diagnostics" / "marker_check.json").is_file()


def test_stream_summary_subtracts_generation_delay():
    from sarvam_lora_sft.overfit_check import summarise_stream

    # steps 0-1 return None (delay 2); PAD/EPAD; first word at step 6; EOS at step 10
    tokens = [None, None, 3, 3, 3, 0, 57, 3, 58, 3, 2]
    assert summarise_stream(tokens, max_delay=2, eos_id=2) == {
        "first_word_s": round(4 * 0.08, 3),
        "eos_s": round(8 * 0.08, 3),
    }
    assert summarise_stream([None, 3, 3], max_delay=2, eos_id=2) == {
        "first_word_s": None,
        "eos_s": None,
    }
