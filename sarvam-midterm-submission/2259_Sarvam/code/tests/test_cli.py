"""The CLI must run translation (Phase 3) only when asked for."""
import sys

import yaml

import src.cli as cli

CFG = {"t2t": {"enabled": False, "name": "indictrans_llm", "params": {"mt_batch_size": 16}}}


def _run_cli(tmp_path, monkeypatch, *flags, cfg=CFG):
    (tmp_path / "in").mkdir()
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    seen = {}
    monkeypatch.setattr(cli, "run", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["cli", str(tmp_path / "in"), str(tmp_path / "out"),
                                      "--config", str(cfg_path), *flags])
    cli.main()
    return seen


def test_no_flag_skips_translation_even_if_config_names_a_model(tmp_path, monkeypatch):
    seen = _run_cli(tmp_path, monkeypatch, "--staged")
    assert seen["t2t_name"] is None


def test_with_t2t_flag_enables_translation(tmp_path, monkeypatch):
    seen = _run_cli(tmp_path, monkeypatch, "--staged", "--with-t2t")
    assert seen["t2t_name"] == "indictrans_llm"
    assert seen["t2t_params"] == {"mt_batch_size": 16}


def test_config_enabled_true_enables_translation(tmp_path, monkeypatch):
    cfg = {"t2t": {**CFG["t2t"], "enabled": True}}
    seen = _run_cli(tmp_path, monkeypatch, "--staged", cfg=cfg)
    assert seen["t2t_name"] == "indictrans_llm"
