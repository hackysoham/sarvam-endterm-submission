"""L14: v9_best from namang34/sarvam-hibiki-v9-lora-dep040-ta060 (read-only, pinned commit, HF_TOKEN_RESULTS),
local copies only if sha256-identical, no guessed LoRA scaling, stop-and-ask on anything unexpected."""
import hashlib
import json
from types import SimpleNamespace

import pytest

SHA = "a" * 40


class FakeHfApi:
    calls = []

    def __init__(self, token=None):
        self.token = token

    def __getattr__(self, name):
        def f(*a, **k):
            FakeHfApi.calls.append((name, a, k))
            return SimpleNamespace(private=True, sha=SHA)
        return f


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub
    from rl import hub as h
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setenv("HF_TOKEN_MAIN", "hf_" + "m" * 34)
    monkeypatch.setenv("HF_TOKEN_RESULTS", "hf_" + "r" * 34)
    FakeHfApi.calls = []
    return h


def test_l14_v9_repo_read_only_and_pinned(hub, monkeypatch, tmp_path):
    a = hub.api("HF_TOKEN_RESULTS")
    a.repo_info(hub.V9_REPO, repo_type="model")                                   # resolves the commit
    a.list_repo_tree(hub.V9_REPO, repo_type="model", revision=SHA, recursive=True)
    with pytest.raises(hub.HubRefused):
        a.list_repo_tree(hub.V9_REPO, repo_type="model", revision="main")          # unpinned
    for m in ("upload_file", "upload_folder", "create_commit"):
        with pytest.raises(hub.HubRefused):
            getattr(a, m)(repo_id=hub.V9_REPO, path_or_fileobj="x", path_in_repo="x", folder_path=".")
    with pytest.raises(hub.HubRefused):
        a.delete_file("x", repo_id=hub.V9_REPO)
    with pytest.raises(hub.HubRefused):
        a.repo_info("someone/else", repo_type="model")                              # reads limited to 3 repos
    import huggingface_hub
    got = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *x, **k: got.append((x, k)) or "p")
    hub.download_v9("adapter.safetensors", revision=SHA, local_dir=str(tmp_path))
    assert got[0][0][0] == hub.V9_REPO and got[0][1]["revision"] == SHA and got[0][1]["token"].startswith("hf_r")
    with pytest.raises(hub.HubRefused):
        hub.download_v9("adapter.safetensors", revision="main", local_dir=str(tmp_path))
    from rl.safety import UnsafeWrite
    with pytest.raises(UnsafeWrite):
        hub.download_v9("adapter.safetensors", revision=SHA, local_dir="/etc")      # outside the write roots


def _hub_json(tmp_path, monkeypatch, weights, problems=()):
    from rl import common, v9hub
    monkeypatch.setattr(v9hub, "ROOT", tmp_path)
    monkeypatch.setattr(common, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir(exist_ok=True)
    d = {"repo": "namang34/sarvam-hibiki-v9-lora-dep040-ta060", "revision": SHA, "files": [], "metadata": {},
         "problems": list(problems), "weights": weights, "meta_dir": str(tmp_path / "meta"), "sampling_in_repo": {}}
    (tmp_path / "configs/v9_hub.json").write_text(json.dumps(d))
    return d


def test_l14_resolve_local_identical_download_or_ask(tmp_path, monkeypatch):
    from rl import v9hub
    data = b"adapter-bytes" * 100
    w = {"path": "adapter.safetensors", "size": len(data), "lfs_sha256": hashlib.sha256(data).hexdigest(),
         "kind": "adapter"}
    _hub_json(tmp_path, monkeypatch, w)
    same = tmp_path / "local_same.safetensors"
    same.write_bytes(data)
    other = tmp_path / "local_other.safetensors"
    other.write_bytes(b"X" * len(data))
    monkeypatch.delenv("V9_SOURCE", raising=False)
    assert v9hub.resolve({"dep040_adapters": [str(other), str(same)]})["path"] == str(same)
    with pytest.raises(v9hub.V9SourceProblem, match="differ"):
        v9hub.resolve({"dep040_adapters": [str(other)]})                          # stop and ask
    monkeypatch.setenv("V9_SOURCE", "hub")
    assert v9hub.resolve({"dep040_adapters": [str(other)]})["path"] is None       # user chose: download
    monkeypatch.delenv("V9_SOURCE")
    assert v9hub.resolve({"dep040_adapters": []})["path"] is None                 # nothing local: download
    _hub_json(tmp_path, monkeypatch, None, problems=["cannot identify ONE weights file"])
    with pytest.raises(v9hub.V9SourceProblem, match="ask the user"):
        v9hub.resolve({})


def test_l14_inspect_classifies_and_pins(hub, monkeypatch, tmp_path):
    from rl import common, v9hub
    monkeypatch.setattr(v9hub, "ROOT", tmp_path)
    monkeypatch.setattr(v9hub, "scratch", lambda: tmp_path / "ssd")
    (tmp_path / "configs").mkdir()
    tree = [SimpleNamespace(path="adapter_model.safetensors", size=300 << 20, lfs={"sha256": "b" * 64}),
            SimpleNamespace(path="SCALED_FROM.json", size=100, lfs=None),
            SimpleNamespace(path="config.json", size=100, lfs=None),
            SimpleNamespace(path="sub", size=None, lfs=None)]
    monkeypatch.setattr(FakeHfApi, "list_repo_tree", lambda self, *a, **k: tree, raising=False)
    files = {"SCALED_FROM.json": {"scale": 0.65, "depth_scale": 0.4},
             "config.json": {"lm_gen_config": {"temp": 0.6, "temp_text": 0.8, "top_k": 250}}}

    def fake_dl(path, revision, local_dir):
        assert revision == SHA
        p = tmp_path / "dl" / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(files[path]))
        return str(p)
    monkeypatch.setattr(hub, "download_v9", fake_dl)
    d = v9hub.inspect()
    assert d["revision"] == SHA and d["weights"]["kind"] == "adapter" and not d["problems"]
    assert d["sampling_in_repo"]["config.json:lm_gen_config"]["temp"] == 0.6
    # two unnamed small safetensors -> cannot identify -> problem (ask), no guessing
    tree[:] = [SimpleNamespace(path="a.safetensors", size=10, lfs={"sha256": "c" * 64}),
               SimpleNamespace(path="b.safetensors", size=10, lfs={"sha256": "d" * 64})]
    assert v9hub.inspect()["problems"]
    assert common  # noqa


def test_l14_lora_scaling_never_guessed(tmp_path, monkeypatch):
    from rl import weights
    lf = tmp_path / "lf"
    (lf / "configs/variants").mkdir(parents=True)
    monkeypatch.setenv("OFFICIAL_EVAL_ROOT", str(lf))
    ad = tmp_path / "hub" / "adapter.safetensors"
    ad.parent.mkdir()
    ad.write_bytes(b"x")
    with pytest.raises(SystemExit, match="Not guessing"):
        weights._scaling_for(ad)
    (lf / "configs/variants/v9_eval.yaml").write_text("experiment:\n  name: v9\nlora:\n  rank: 64\n  scaling: 2.0\n")
    assert weights._scaling_for(ad)[0] == 2.0
    (ad.parent / "adapter_config.json").write_text(json.dumps({"lora": {"scaling": 1.0}}))
    with pytest.raises(SystemExit, match="disagree"):
        weights._scaling_for(ad)
    (ad.parent / "adapter_config.json").write_text(json.dumps({"lora": {"scaling": 2.0}}))
    v, src = weights._scaling_for(ad)
    assert v == 2.0 and "adapter_config.json" in src and "v9_eval.yaml" in src


def test_l14_yaml_scan_without_pyyaml(tmp_path, monkeypatch):
    import builtins
    from rl import weights
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (_ for _ in ()).throw(ImportError()) if n == "yaml"
                        else real(n, *a, **k))
    y = tmp_path / "v.yaml"
    y.write_text("model:\n  scaling: 9\nlora:\n  rank: 64\n  scaling: 2.0  # x\ntrain:\n  scaling: 7\n")
    assert weights._yaml_lora_scaling(y) == 2.0


def test_l14_explicit_repo_file_choice(hub, monkeypatch, tmp_path):
    """The user's choice V9_REPO_FILE=merged/model.safetensors picks it; companions + config recorded."""
    from rl import v9hub
    monkeypatch.setattr(v9hub, "ROOT", tmp_path)
    monkeypatch.setattr(v9hub, "scratch", lambda: tmp_path / "ssd")
    (tmp_path / "configs").mkdir()
    tree = [SimpleNamespace(path="adapter.safetensors", size=567 << 20, lfs={"sha256": "a" * 64}),
            SimpleNamespace(path="merged/model.safetensors", size=5973 << 20, lfs={"sha256": "9" * 64}),
            SimpleNamespace(path="merged/mimi-pytorch-e351c8d8@125.safetensors", size=367 << 20, lfs={"sha256": "0" * 64}),
            SimpleNamespace(path="merged/tokenizer_spm_48k_multi6_2.model", size=1 << 20, lfs={"sha256": "c" * 64}),
            SimpleNamespace(path="merged/config.json", size=100, lfs=None)]
    monkeypatch.setattr(FakeHfApi, "list_repo_tree", lambda self, *a, **k: tree, raising=False)

    def fake_dl(path, revision, local_dir):
        p = tmp_path / "ssd" / "v9_hub" / SHA / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"card": 2048, "n_q": 32, "delays": [0], "lm_gen_config": {"temp": 0.6}}))
        return str(p)
    monkeypatch.setattr(hub, "download_v9", fake_dl)
    monkeypatch.delenv("V9_REPO_FILE", raising=False)
    assert v9hub.inspect()["problems"]                                   # ambiguous without a decision
    monkeypatch.setenv("V9_REPO_FILE", "merged/model.safetensors")
    d = v9hub.inspect()
    assert not d["problems"] and d["weights"]["kind"] == "merged"
    assert d["merged_config"].replace("\\", "/").endswith("merged/config.json")
    assert sorted(d["companions"]) == ["merged/mimi-pytorch-e351c8d8@125.safetensors",
                                       "merged/tokenizer_spm_48k_multi6_2.model"]
    monkeypatch.setenv("V9_REPO_FILE", "merged/nope.safetensors")
    assert v9hub.inspect()["problems"]
