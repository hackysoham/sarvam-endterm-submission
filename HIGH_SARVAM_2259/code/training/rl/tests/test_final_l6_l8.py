"""L6 (private repo), L7 (compare_final on v10 vs v2_best), L8 (shell checks on 04/05 run in test_shell_l5)."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
# patterns built by concatenation so this file does not match itself
BANNED = [re.compile(p) for p in (r"update_repo_" + "visibility", r"update_repo_" + "settings",
                                  r"private\s*=\s*" + "False", r"private\s*:\s*" + "false",
                                  r"\.private\s*=\s*" + "False")]


def code_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".sh", ".env", ".yaml", ".yml") and ".pydeps" not in p.parts \
                and "__pycache__" not in p.parts and p.parent.name != "tests":
            yield p


def test_l6_no_visibility_change_anywhere():
    hits = [f"{p.relative_to(ROOT)}: {b.pattern}" for p in code_files()
            for b in BANNED if b.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert not hits, hits


def test_l6_hub_asserts_private_identity():
    src = (ROOT / "rl/hub.py").read_text(encoding="utf-8")
    assert "private=True" in src and ".private is not True" in src
    assert "FAIL: results repo is public" in src


class FakeApi:
    def __init__(self, private):
        self.private, self.uploads = private, []

    def create_repo(self, *a, **k):
        assert k.get("private") is True and k.get("exist_ok") is True

    def repo_info(self, *a, **k):
        return SimpleNamespace(private=self.private)

    def upload_file(self, **k):
        self.uploads.append(k)

    upload_folder = upload_file


@pytest.mark.parametrize("vis", [False, None])
def test_l6_public_or_unknown_repo_blocks_uploads(monkeypatch, tmp_path, capsys, vis):
    from rl import hub
    fake = FakeApi(vis)
    monkeypatch.setenv("HF_TOKEN_RESULTS", "hf_" + "x" * 34)
    monkeypatch.setenv("RL_ROOT", str(tmp_path))
    monkeypatch.setattr(hub, "api", lambda name: fake)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: fake)
    with pytest.raises(SystemExit) as e:
        hub.ensure_private()
    assert e.value.code != 0
    assert "FAIL: results repo is public" in capsys.readouterr().out
    f = tmp_path / "x.txt"
    f.write_text("ok")
    assert hub.upload(str(f), "x.txt") is False
    assert fake.uploads == []


def test_l6_private_repo_allows_upload(monkeypatch, tmp_path, capsys):
    from rl import hub
    fake = FakeApi(True)
    monkeypatch.setenv("HF_TOKEN_RESULTS", "hf_" + "x" * 34)
    monkeypatch.setenv("RL_ROOT", str(tmp_path))
    monkeypatch.setattr(hub, "api", lambda name: fake)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: fake)
    hub.ensure_private()
    assert "private=True" in capsys.readouterr().out
    f = tmp_path / "x.txt"
    f.write_text("ok")
    pytest.importorskip("fcntl")
    assert hub.upload(str(f), "x.txt") is True and len(fake.uploads) == 1


def test_l7_compare_final_v10_vs_v9best(tmp_path):
    from rl.compare_final import run
    v2_path = ROOT / "inputs/per_record_results_65_dep40.jsonl"
    base_path = ROOT / "inputs/per_record_results_base.jsonl"
    if not v2_path.is_file() or not base_path.is_file():
        pytest.skip("official per-record eval inputs are not shipped with the submission")
    res = run(FIX / "per_record_results_v10.jsonl", v2_path, base_path, tmp_path, label="v10", n_boot=300)
    v2 = res["comparisons"]["v2_best"]
    assert v2["n_shared"] == 1000
    m = v2["slices"]["overall"]["metrics"]
    assert m["metricx (T1, lower=better)"]["diff"] == pytest.approx(0.70, abs=0.01)
    assert m["L3 context lag s"]["diff"] == pytest.approx(1.61, abs=0.01)
    assert m["metricx (T1, lower=better)"]["verdict"] == "A worse"
    lo, hi = m["metricx (T1, lower=better)"]["ci95"]
    assert lo < 0.70 < hi
    assert "chrF++ sentence mean (T2)" in res["contradicts_val"]
    assert set(v2["slices"]) == {"overall", "real", "synthetic"}
    assert "batched" in res["comparisons"]["base"]["note"]
    assert (tmp_path / "final_comparison.md").read_text(encoding="utf-8").startswith("# Final test comparison: v10")
