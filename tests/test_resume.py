"""--resume: A days then B days is the same as A + B days, bit for bit, without replaying."""

import math

import pytest

import lab08_core as core
from conftest import reference_q, same_bits
from shoplearn import checkpoint
from shoplearn.training import Settings


def train(cli, out, days, *extra, fee=200, seed=0, resume=None):
    args = ["train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra]
    if resume is not None:
        args += ["--resume", resume]
    code, _, stderr = cli(*args)
    assert code == 0, stderr


@pytest.mark.parametrize("first, second", [
    (1, 1), (1, 299), (99, 1), (99, 2), (100, 100), (150, 350), (2500, 500),
])
def test_split_run_equals_one_run(cli, tmp_path, first, second):
    whole, part = tmp_path / "whole.json", tmp_path / "part.json"
    train(cli, whole, first + second)
    train(cli, part, first)
    train(cli, part, second, resume=part)          # --out may be the resumed file
    assert part.read_bytes() == whole.read_bytes()  # q, visits, shop and generators alike
    assert same_bits(checkpoint.load(part).q, reference_q(Settings(fee=200, seed=0),
                                                          first + second))


def test_many_sessions_equal_one_run(cli, tmp_path):
    path = tmp_path / "run.json"
    train(cli, path, 37, fee=50, seed=11)
    for days in (63, 100, 1, 799):
        train(cli, path, days, fee=50, seed=11, resume=path)
    loaded = checkpoint.load(path)
    assert loaded.days_trained == 1000
    assert same_bits(loaded.q, reference_q(Settings(fee=50, seed=11), 1000))


def test_resume_keeps_non_default_settings(cli, tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    train(cli, first, 250, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.05)
    train(cli, second, 250, resume=first)                 # saved values apply
    settings = Settings(fee=200, seed=0, alpha=0.3, half_life=math.inf, epsilon=0.05)
    assert checkpoint.load(second).settings == settings
    assert same_bits(checkpoint.load(second).q, reference_q(settings, 500))


def test_resume_accepts_matching_optional_settings(cli, tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    train(cli, first, 120, "--alpha", 0.4)
    train(cli, second, 30, "--alpha", 0.4, "--half-life", 50, "--epsilon", 0.2, resume=first)
    assert checkpoint.load(second).days_trained == 150


def test_resume_leaves_the_input_checkpoint_alone(cli, tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    train(cli, first, 200)
    before = first.read_bytes()
    train(cli, second, 200, resume=first)
    assert first.read_bytes() == before


def test_resume_does_not_replay_earlier_days(cli, tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    train(cli, path, 5000)

    steps, resets = [], []
    real_step, real_reset = core.InventoryEnv.step, core.InventoryEnv.reset
    monkeypatch.setattr(core.InventoryEnv, "step",
                        lambda self, a: steps.append(a) or real_step(self, a))
    monkeypatch.setattr(core.InventoryEnv, "reset",
                        lambda self, **kw: resets.append(kw) or real_reset(self, **kw))
    train(cli, path, 7, resume=path)
    assert len(steps) == 7            # only the new days are lived
    assert resets == []               # and the shop is not restarted from its seed
    assert checkpoint.load(path).days_trained == 5007
