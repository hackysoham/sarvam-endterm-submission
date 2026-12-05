"""Safety additions: L9 Hub write/delete/read-only guards, L10 write roots, L11 disk guard,
L12 audio-vs-text timing, L13 provenance / reproducibility statement."""
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".py", ".sh") and ".pydeps" not in p.parts
        and "__pycache__" not in p.parts and p.parent.name != "tests"]


# ---------------------------------------------------------------- L9 Hub
class FakeHfApi:
    calls = []

    def __init__(self, token=None):
        self.token = token

    def __getattr__(self, name):
        def f(*a, **k):
            FakeHfApi.calls.append((name, a, k))
            return SimpleNamespace(private=True)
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


def test_l9_writes_only_to_results_repo(hub):
    a = hub.api("HF_TOKEN_RESULTS")
    a.upload_file(path_or_fileobj="x", path_in_repo="x", repo_id="team2-2-59/sarvam_endterm_model", repo_type="model")
    a.create_repo("team2-2-59/sarvam_endterm_model", repo_type="model", private=True, exist_ok=True)
    assert [c[0] for c in FakeHfApi.calls] == ["upload_file", "create_repo"]
    for repo in ("team2-2-59/sarvam-midterm-dataset", "kyutai/hibiki-zero-3b-pytorch-bf16"):
        with pytest.raises(hub.HubRefused):
            a.upload_file(path_or_fileobj="x", path_in_repo="x", repo_id=repo, repo_type="model")
        with pytest.raises(hub.HubRefused):
            a.upload_folder(folder_path=".", repo_id=repo)
    with pytest.raises(hub.HubRefused):
        a.create_repo("team2-2-59/sarvam_endterm_model", repo_type="model", exist_ok=True)       # not private
    with pytest.raises(hub.HubRefused):
        a.upload_file(path_or_fileobj="x", path_in_repo="x", repo_id="team2-2-59/sarvam_endterm_model", repo_type="dataset")
    assert len(FakeHfApi.calls) == 2


@pytest.mark.parametrize("method", ["delete_repo", "delete_file", "delete_folder", "delete_files", "delete_branch",
                                    "delete_tag", "update_repo_visibility", "update_repo_settings", "move_repo",
                                    "super_squash_history", "create_branch"])
@pytest.mark.parametrize("tok", ["HF_TOKEN_RESULTS", "HF_TOKEN_MAIN"])
def test_l9_deletes_and_unlisted_methods_refused(hub, method, tok):
    with pytest.raises(hub.HubRefused):
        getattr(hub.api(tok), method)("team2-2-59/sarvam_endterm_model")
    assert FakeHfApi.calls == []


def test_l9_main_dataset_read_only_and_pinned(hub, monkeypatch):
    m = hub.api("HF_TOKEN_MAIN")
    with pytest.raises(hub.HubRefused):
        m.upload_file(path_or_fileobj="x", path_in_repo="x", repo_id="team2-2-59/sarvam-midterm-dataset")
    with pytest.raises(hub.HubRefused):
        m.create_repo("team2-2-59/sarvam_endterm_model", private=True)
    with pytest.raises(hub.HubRefused):
        m.list_repo_files("team2-2-59/sarvam-midterm-dataset", repo_type="dataset")             # no revision
    with pytest.raises(hub.HubRefused):
        m.dataset_info("team2-2-59/sarvam-midterm-dataset", revision="main")
    m.dataset_info("team2-2-59/sarvam-midterm-dataset", revision=hub.MAIN_REVISION)
    assert [c[0] for c in FakeHfApi.calls] == ["dataset_info"]
    import huggingface_hub
    got = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: got.append((a, k)) or "p")
    hub.download("manifest.jsonl", cache_dir=os.environ["RL_SCRATCH"])
    assert got[0][0][0] == "team2-2-59/sarvam-midterm-dataset" and got[0][1]["revision"] == hub.MAIN_REVISION
    monkeypatch.setattr(hub, "MAIN_REVISION", "main")
    with pytest.raises(hub.HubRefused):
        hub.download("manifest.jsonl")


def test_l9_code_has_no_delete_calls_and_one_hub_entry_point():
    bad, direct = [], []
    for p in CODE:
        t = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\bdelete_(repo|file|files|folder)\b", t):
            bad.append(str(p.relative_to(ROOT)))
        if p.name != "hub.py" and re.search(r"\bHfApi\s*\(|hf_hub_download\s*\(|snapshot_download|upload_(file|folder)\s*\(", t):
            direct.append(str(p.relative_to(ROOT)))
    assert not bad, bad
    # vendor/ build_align_map / tag_entities may download public models; they never touch our repos
    assert [d for d in direct if not d.startswith("vendor")] == [], direct


# ---------------------------------------------------------------- L10 write roots
def test_l10_write_roots(tmp_path, monkeypatch):
    from rl import safety
    root, scratch, outside = tmp_path / "rl_job", tmp_path / "ssd", tmp_path / "team"
    for d in (root, scratch, outside):
        d.mkdir()
    monkeypatch.setenv("RL_ROOT", str(root))
    monkeypatch.setenv("RL_SCRATCH", str(scratch))
    assert safety.check_write(root / "a/b.json")
    assert safety.check_write(scratch / "models/x")
    for bad in (outside / "x", tmp_path / "x", root / ".." / "team" / "x"):
        with pytest.raises(safety.UnsafeWrite):
            safety.check_write(bad)
    from rl.common import write_json
    with pytest.raises(safety.UnsafeWrite):
        write_json(outside / "x.json", {})
    write_json(root / "ok.json", {"a": 1})


def test_l10_linked_inputs_never_written_through(tmp_path, monkeypatch):
    from rl import safety
    from rl.common import write_json
    root, team = tmp_path / "rl_job", tmp_path / "team"
    root.mkdir(); team.mkdir()
    monkeypatch.setenv("RL_ROOT", str(root))
    monkeypatch.setenv("RL_SCRATCH", str(root))
    src = team / "v2_best.json"
    src.write_text('{"weights": "original"}')
    hl = root / "hard.json"
    os.link(src, hl)
    write_json(hl, {"weights": "changed"})                       # breaks the link, original untouched
    assert json.loads(src.read_text())["weights"] == "original"
    assert json.loads(hl.read_text())["weights"] == "changed"
    sl = root / "soft.json"
    try:
        sl.symlink_to(src)
    except OSError:
        pytest.skip("no symlink permission on this machine")
    with pytest.raises(safety.UnsafeWrite):
        safety.check_write(sl)                                  # writing THROUGH the link is refused
    safety.prepare_write(sl)                                     # replacing our link is fine
    assert src.read_text() == '{"weights": "original"}' and not sl.exists()


def _segments(line):
    code = line.split(" #", 1)[0] if not line.lstrip().startswith("#") else ""
    code = re.sub(r"'[^']*'", "''", code)             # inline python / literal strings are not shell writes
    for tok in ("2>/dev/null", ">/dev/null", ">&2", "2>&1"):
        code = code.replace(tok, " ")
    code = code.replace(">(", "; ")                    # process substitution: the inner command is checked itself
    return [seg.strip() for seg in re.split(r"&&|\|\||;|\||(?<![\w$])(?:then|do|else)(?!\w)|[{}()]\s", code) if seg.strip()]


def test_l10_shell_writes_stay_in_roots():
    import shlex
    allowed = ("$RL_ROOT", "$RL_SCRATCH", "$DATA_S", "$MODEL_DIR", "$STAGE", "$(summary_file", "/dev/null", "$RL_LOG")
    bad = []
    for p in sorted((ROOT / "scripts").glob("*.sh")):
        if p.name == "save_rl_secrets.sh":      # writes ~/.rl_secrets by design (mktemp + chmod 600 + mv), nothing else
            continue
        text = p.read_text(encoding="utf-8").replace("\\\n", " ")   # join continuation lines
        heredoc_end = None
        for i, line in enumerate(text.splitlines(), 1):
            if heredoc_end is not None:                  # body of <<'PY' ... PY is python, not shell
                if line.strip() == heredoc_end:
                    heredoc_end = None
                continue
            m = re.search(r"<<-?\s*'?\"?(\w+)'?\"?", line)
            if m:
                heredoc_end = m.group(1)
            for seg in _segments(line):
                try:
                    words = shlex.split(seg)
                except ValueError:
                    words = seg.split()
                if words and words[0] in ("cp", "mv", "ln", "rm", "mkdir", "touch", "tee"):
                    args = [w for w in words[1:] if not w.startswith("-")]
                    targets = args if words[0] in ("rm", "mkdir", "touch", "tee") else args[-1:]
                    bad += [f"{p.name}:{i}: {words[0]} {t}" for t in targets if not t.startswith(allowed)]
                for m in re.finditer(r">>?\s*(\S+)", seg):
                    t = m.group(1).strip('"')
                    if not t.startswith(allowed + ("&",)):
                        bad.append(f"{p.name}:{i}: redirect to {t}")
    assert not bad, " / ".join(bad)


def test_l10_env_sh_pins_scratch():
    t = (ROOT / "scripts/env.sh").read_text(encoding="utf-8")
    assert '"/mnt/localssd/$USER/rl"|"/mnt/localssd/$USER/rl/"*)' in t and "in_roots()" in t
    assert '"/mnt/localssd/$USER/"*|"$HOME"/*)' in t                    # RL_ROOT: GPU-node SSD (default) or home


def test_l10_discovery_skips_own_folders(tmp_path, monkeypatch):
    from rl import weights
    own, team = tmp_path / "rl_job", tmp_path / "lora_runs"
    (own / "weights/start").mkdir(parents=True)
    (team / "ckpt").mkdir(parents=True)
    monkeypatch.setenv("RL_ROOT", str(own))
    monkeypatch.setenv("RL_SCRATCH", str(tmp_path / "rl"))
    seen = {str(d) for d, _ in weights._walk([tmp_path])}
    assert str(team / "ckpt") in seen and not any(s.startswith(str(own)) for s in seen)


# ---------------------------------------------------------------- L11 disk guard
def test_l11_disk_guard(tmp_path, monkeypatch):
    from rl import safety
    home = tmp_path / "home"
    root = home / "rl_job"
    (root / "weights/start").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("RL_ROOT", str(root))
    monkeypatch.setattr(safety, "_quota_free_bytes", lambda p: 20 * safety.GB)
    monkeypatch.setattr(safety, "WEIGHT_MIN_BYTES", 10)
    safety.disk_guard(root / "weights/start", 10 * safety.GB, home_copy=True)            # 10 + 5 margin <= 20
    with pytest.raises(safety.DiskGuard, match="DISK GUARD"):
        safety.disk_guard(root / "weights/start", 16 * safety.GB, home_copy=True)       # 16 + 5 > 20 quota
    for name in ("a.safetensors", "b.safetensors"):
        (root / "weights" / name).write_bytes(b"x" * 20)
    os.link(root / "weights/a.safetensors", root / "weights/start/a_link.safetensors")   # same inode counted once
    assert len(safety.home_weight_copies()) == 2
    with pytest.raises(safety.DiskGuard, match="merged-weight copies"):
        safety.disk_guard(root / "weights/final", 1, home_copy=True)
    safety.disk_guard(root / "weights/final", 1, home_copy=False)                        # SSD-style copy: no count


def test_l11_disk_guard_wired_before_weight_writes():
    prep = (ROOT / "scripts/01_prep.sh").read_text(encoding="utf-8")
    i_guard = prep.index('disk_guard "$RL_ROOT/weights/start"')
    i_cp = prep.index('cp "$MODEL_DIR/model.safetensors"')
    assert i_guard < i_cp and "--home-copy" in prep[i_guard:i_cp]
    w = (ROOT / "rl/weights.py").read_text(encoding="utf-8")
    assert w.index("disk_guard(") < w.index("save_file(sd")


# ---------------------------------------------------------------- L12 audio vs text timing
def test_l12_audio_offsets():
    from rl.timing import audio_offsets
    rms = [(k, 0.0) for k in range(5)] + [(k, 0.05) for k in range(5, 40)] + [(k, 0.0) for k in range(40, 60)]
    o = audio_offsets(rms, n_frames=30)
    assert o["audio_first_s"] == pytest.approx(5 * 0.08 + 0.0248)
    assert o["audio_end_offset_s"] == pytest.approx(40 * 0.08 + 0.0248 - 30 * 0.08)
    assert audio_offsets([(0, 0.0), (1, 5e-4)], 10)["audio_end_offset_s"] is None    # below the 1e-3 threshold


def test_l12_agreement_flags_text_only_gains():
    from rl.timing import agreement, preference_key
    ref = dict(first_word_s=2.0, audio_first_s=2.1, end_offset_s=3.0, audio_end_offset_s=3.4)
    both = dict(first_word_s=1.8, audio_first_s=1.9, end_offset_s=2.0, audio_end_offset_s=2.5)    # 1.0 vs 0.9
    text_only = dict(first_word_s=1.8, audio_first_s=2.1, end_offset_s=2.0, audio_end_offset_s=3.0)  # 1.0 vs 0.4
    worse = dict(first_word_s=2.0, audio_first_s=2.1, end_offset_s=3.2, audio_end_offset_s=3.6)
    a, b, c = agreement(both, ref), agreement(text_only, ref), agreement(worse, ref)
    assert a["agree"] and not a["flag"]
    assert b["flag"] and b["end"]["audio_improvement_s"] == pytest.approx(0.4) and b["start"]["flag"]
    assert not c["flag"]                                   # no text gain claimed -> nothing to disagree with
    ranked = sorted([{"n": "t", "timing_agreement": b}, {"n": "a", "timing_agreement": a}], key=preference_key)
    assert ranked[0]["n"] == "a"


def test_l12_fast_suite_records_rms_per_frame():
    t = (ROOT / "vendor/fast_suite.py").read_text(encoding="utf-8")
    assert "rms[i].append((k," in t and "SPEECH_RMS = " in t or "SPEECH_RMS =" in t


# ---------------------------------------------------------------- L13 provenance
def test_l13_provenance(monkeypatch, tmp_path):
    from rl import provenance
    monkeypatch.setenv("SEED", "20261204")
    monkeypatch.setenv("HF_TOKEN_RESULTS", "hf_" + "s" * 34)
    d = provenance.collect("test")
    assert d["seeds"]["SEED"] == "20261204" and len(d["code_sha256"]) == 64 and d["code_files"] > 10
    assert "not bit-reproducible on GPU" in d["reproducibility"]
    text = json.dumps(d)
    assert "hf_" + "s" * 34 not in text and not re.search(r"TOKEN|SECRET", " ".join(d["rl_env"]))
    assert d["rl_env"]["RESULTS_REPO"] == "team2-2-59/sarvam_endterm_model"
    assert provenance.code_sha()[0] == d["code_sha256"]                 # stable
    readme = (ROOT / "rl/report.py").read_text(encoding="utf-8")
    assert "NOT_BIT_REPRODUCIBLE" in readme
    assert 'rl.provenance "$1"' in (ROOT / "scripts/env.sh").read_text(encoding="utf-8")


def test_deadlines_are_ist_not_machine_local():
    """rl.env deadlines are IST; the cluster runs UTC: both parsers must agree on the same instant."""
    import subprocess
    import shutil
    from rl.common import parse_deadline
    ist = parse_deadline("2026-12-04T20:30+05:30")
    assert parse_deadline("2026-12-04 20:30") == ist == parse_deadline("2026-12-04T15:00Z")
    env = (ROOT / "configs/rl.env").read_text(encoding="utf-8")
    vals = re.findall(r'^DEADLINE_[A-Z_]+="([^"]+)"', env, re.M)
    assert vals and all(v.endswith("+05:30") for v in vals)
    if os.name == "nt":
        pytest.skip("POSIX bash deadline check is not reliable on Windows")
    bash = shutil.which("bash")
    if bash:
        script = ('. <(sed -n "/^deadline_ok()/,/^}/p" scripts/env.sh); '
                  'TZ=UTC; export TZ; deadline_ok "2026-12-04 20:30" && echo future || echo past; '
                  'deadline_ok "2000-01-01T00:00+05:30" && echo future || echo past')
        r = subprocess.run([bash, "-c", script], cwd=ROOT, capture_output=True, text=True)
        assert r.stdout.split()[-1] == "past"
