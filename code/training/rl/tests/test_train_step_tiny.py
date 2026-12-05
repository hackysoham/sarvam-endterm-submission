"""L3b: one full Trainer.step() on the tiny moshi LM with a fake generator (CPU): rollouts -> rewards ->
dynamic sampling -> advantages -> ref / teacher-forced passes -> loss -> AdamW; then checkpoint round trip."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("moshi.models.lm")
pytest.importorskip("sacrebleu")

from test_parity_tiny import tiny_lm  # noqa: E402
from test_rewards_p4 import clip as make_clip  # noqa: E402

WORDS = ["the", "meeting", "is", "not", "on", "monday", "today"]


class FakeTok:
    def id_to_piece(self, i):
        return "▁" + WORDS[i % len(WORDS)]


class FakeGen:
    """Returns random token streams shaped like RecordingGenerator.run(); text ids 0/3 are pads."""

    def __init__(self, B, dq):
        self.B, self.dq = B, dq

    def run(self, wavs, seed):
        rng = np.random.default_rng(seed)
        out = []
        for _ in wavs:
            s = int(rng.integers(40, 60))
            text = rng.choice([0, 3, 10, 11, 12, 13, 14, 15, 16], size=s, p=[.35, .25] + [.4 / 7] * 7).astype(np.int32)
            texts = [(k + 2, FakeTok().id_to_piece(int(t))) for k, t in enumerate(text) if t not in (0, 3)]
            out.append(dict(texts=texts, rms=[], stop="model_finished", steps=s, n_frames=s - 10, text=text,
                            audio=rng.integers(0, 40, (self.dq, s)).astype(np.int16),
                            in_codes=rng.integers(0, 40, (self.dq, s)).astype(np.int16)))
        return out


def make_trainer(tmp_path, monkeypatch, lr=1e-2):
    from rl import policy, rollout
    from rl.train import Trainer
    monkeypatch.setattr(rollout, "load_wav", lambda path, prepend=None: np.zeros(24000 * 7, np.float32))
    lm = tiny_lm()
    tr = object.__new__(Trainer)
    tr.torch, tr.run_dir, tr.lm = torch, tmp_path / "run", lm
    tr.lora_names = policy.attach(lm, seed=0)
    tr.gen_config = dict(temp=0.6, temp_text=0.8, top_k=20, top_k_text=20)
    tr.G, tr.n_clips, tr.micro = 4, 3, 3
    tr.generator = FakeGen(12, lm.dep_q)
    tr.cond = (None, None)
    tr.params = policy.lora_parameters(lm)
    tr.opt = torch.optim.AdamW(tr.params, lr=lr, weight_decay=0.0)
    tr.base_lr, tr.lr_factor, tr.seed = lr, 1.0, 1
    clips = []
    for i in range(6):
        c = make_clip()
        c.update(id=f"c{i}", audio=f"c{i}.wav")
        clips.append(c)
    tr.order = rollout.ClipOrder(clips, 1)
    tr.noise = rollout.Noise(tmp_path / "missing.json")
    tr.beta_audio, tr.text_only, tr.weights, tr.beta_r1, tr.q_thres = 0.02, False, {}, 1, None
    tr.old_pass, tr.update, tr.ref_stats, tr.trips, tr.dev = True, 0, {}, 0, torch.device("cpu")
    return tr


def test_full_update_and_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_ROOT", str(tmp_path))
    monkeypatch.setenv("RL_SCRATCH", str(tmp_path))
    tr = make_trainer(tmp_path, monkeypatch)
    before = [p.detach().clone() for p in tr.params]
    m, prompts = tr.step()
    assert m["groups_kept"] >= 1 and len(prompts) >= 3
    pol = m["policy"]
    assert pol["ratio_logdev_max"] < 1e-5            # independent old pass == new pass (B = 0, same weights)
    assert abs(pol["kl_audio"]) < 1e-9 and np.isfinite(pol["pg"]) and pol["grad_norm"] > 0
    assert sum(not torch.equal(a, p) for a, p in zip(before, tr.params)) > 0       # LR > 0 moved weights
    assert set(m["perf"]) == {"gen_s", "oldlp_s", "reflp_s", "bwd_s", "reward_s"}
    assert 0 <= m["rollout"]["pad_frac"] <= 1 and sum(m["adv_share"].values()) == pytest.approx(1.0)
    # second update now has KL > 0 (adapter moved) and still finite loss
    tr.update += 1
    m2, _ = tr.step()
    assert m2["policy"]["kl_audio"] > 0 and np.isfinite(m2["policy"]["pg"])
    assert tr.check_abort(m) is None                    # first call records the update-0 reference
    # checkpoint round trip
    tr.update += 1
    monkeypatch.setattr("rl.safety.disk_guard", lambda *a, **k: None)
    d = tr.save()
    snap = [p.detach().clone() for p in tr.params]
    for p in tr.params:
        p.data.zero_()
    tr.load(d)
    assert all(torch.equal(a, p) for a, p in zip(snap, tr.params)) and tr.update == 2


def test_lr_zero_keeps_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("RL_ROOT", str(tmp_path))
    monkeypatch.setenv("RL_SCRATCH", str(tmp_path))
    tr = make_trainer(tmp_path, monkeypatch, lr=0.0)
    before = [p.detach().clone() for p in tr.params]
    tr.step()
    assert all(torch.equal(a, p) for a, p in zip(before, tr.params))
