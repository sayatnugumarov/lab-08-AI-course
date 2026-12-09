"""train: the table is the one run_q_learning produces, the checkpoint keeps it exactly."""

import math

import pytest

from conftest import reference_q, run_module, same_bits
from shoplearn import checkpoint
from shoplearn.training import Learner, Settings


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 1),
    (Settings(fee=200, seed=0), 99),
    (Settings(fee=200, seed=3), 100),      # ends exactly on an episode boundary
    (Settings(fee=200, seed=7), 1234),     # crosses twelve boundaries
    (Settings(fee=50, seed=1, alpha=0.3, half_life=math.inf, epsilon=0.0), 500),
    (Settings(fee=400, seed=2, alpha=1.0, half_life=5.0, epsilon=1.0), 300),
])
def test_fresh_training_matches_run_q_learning(settings, days):
    learner = Learner.start(settings)
    learner.train(days)
    assert same_bits(learner.q, reference_q(settings, days))
    assert learner.days_trained == days


def test_checkpoint_round_trip_is_exact(tmp_path):
    learner = Learner.start(Settings(fee=200, seed=5, half_life=math.inf))
    learner.train(777)
    path = tmp_path / "run.json"
    checkpoint.save(learner, path)
    back = checkpoint.load(path)
    assert same_bits(back.q, learner.q)
    assert (back.visits == learner.visits).all()
    assert back.settings == learner.settings
    assert back.days_trained == 777
    assert back.env.get_state() == learner.env.get_state()
    assert back.agent_rng.bit_generator.state == learner.agent_rng.bit_generator.state


def test_cli_train_writes_the_reference_table(cli, tmp_path):
    out = tmp_path / "run.json"
    code, stdout, _ = cli("train", "--fee", 200, "--days", 450, "--seed", 4, "--out", out)
    assert code == 0 and "450" in stdout
    assert same_bits(checkpoint.load(out).q, reference_q(Settings(fee=200, seed=4), 450))


def test_same_command_writes_the_same_file(cli, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for out in (a, b):
        assert cli("train", "--fee", 100, "--days", 321, "--seed", 9, "--out", out)[0] == 0
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("args", [
    ["--days", 10, "--seed", 0],                        # --fee missing
    ["--fee", 200, "--seed", 0],                        # --days missing
    ["--fee", 200, "--days", 10],                       # --seed missing
    ["--fee", -1, "--days", 10, "--seed", 0],
    ["--fee", 2.5, "--days", 10, "--seed", 0],
    ["--fee", 200, "--days", 0, "--seed", 0],
    ["--fee", 200, "--days", 10, "--seed", -3],
    ["--fee", 200, "--days", 10, "--seed", 0, "--alpha", 0],
    ["--fee", 200, "--days", 10, "--seed", 0, "--alpha", 1.5],
    ["--fee", 200, "--days", 10, "--seed", 0, "--half-life", 0],
    ["--fee", 200, "--days", 10, "--seed", 0, "--half-life", "nan"],
    ["--fee", 200, "--days", 10, "--seed", 0, "--epsilon", -0.1],
    ["--fee", 200, "--days", 10, "--seed", 0, "--epsilon", "x"],
])
def test_bad_arguments_fail_cleanly(cli, tmp_path, args):
    out = tmp_path / "run.json"
    code, stdout, stderr = cli("train", *args, "--out", out)
    assert code != 0
    assert "error" in stderr and "Traceback" not in stderr
    assert not out.exists()


def test_missing_out_fails_cleanly(cli):
    code, _, stderr = cli("train", "--fee", 200, "--days", 10, "--seed", 0)
    assert code != 0 and "--out" in stderr


def test_unwritable_out_fails_without_traceback(tmp_path):
    out = tmp_path / "no-such-dir" / "run.json"
    done = run_module("train", "--fee", 200, "--days", 10, "--seed", 0, "--out", out)
    assert done.returncode != 0
    assert done.stderr.startswith("shoplearn: error:") and "Traceback" not in done.stderr
    assert not out.exists()


def test_half_life_inf_is_accepted(cli, tmp_path):
    out = tmp_path / "run.json"
    code, _, _ = cli("train", "--fee", 0, "--days", 50, "--seed", 0, "--half-life", "inf",
                     "--out", out)
    assert code == 0
    assert checkpoint.load(out).settings.half_life == math.inf
