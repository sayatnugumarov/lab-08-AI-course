"""evaluate: one JSON object whose numbers agree with lab08_core."""

import hashlib
import json

import numpy as np
import pytest

import lab08_core as core
from conftest import reference_q, run_module
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings

REQUIRED = {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"}


@pytest.fixture
def trained(cli, tmp_path):
    out = tmp_path / "run.json"
    assert cli("train", "--fee", 200, "--days", 2000, "--seed", 1, "--out", out)[0] == 0
    return out


def test_prints_exactly_one_json_object_with_the_required_keys(cli, trained):
    code, stdout, stderr = cli("evaluate", trained)
    assert code == 0 and stderr == ""
    report = json.loads(stdout)          # fails if anything else is printed
    assert REQUIRED <= report.keys()
    assert report["days_trained"] == 2000 and report["fee"] == 200 and report["seed"] == 1


def test_numbers_agree_with_lab08_core(cli, trained):
    report = json.loads(cli("evaluate", trained)[1])
    settings = Settings(fee=200, seed=1)
    q = reference_q(settings, 2000)
    params = settings.params

    expected = core.run_q_learning(params, GAMMA, 2000, 1, epsilon_greedy, q_update)
    assert report["score"] == expected.score
    assert report["optimum"] == core.run_value_iteration(params, GAMMA, bellman_backup).score
    assert report["regret"] == report["optimum"] - report["score"]
    assert report["policy"] == core.greedy_policy(q, core.legal_mask(params)).probs.argmax(1).tolist()
    want = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert report["q_sha256"] == want


def test_policy_has_one_legal_order_per_stock_level(cli, trained):
    policy = json.loads(cli("evaluate", trained)[1])["policy"]
    assert len(policy) == 11
    assert all(isinstance(order, int) and 0 <= order <= 10 - stock
               for stock, order in enumerate(policy))


def test_regret_is_not_negative(cli, trained):
    assert json.loads(cli("evaluate", trained)[1])["regret"] >= -1e-6


def test_same_checkpoint_same_report(cli, trained):
    assert cli("evaluate", trained)[1] == cli("evaluate", trained)[1]


def test_missing_checkpoint_fails_without_traceback(tmp_path):
    done = run_module("evaluate", tmp_path / "absent.json")
    assert done.returncode != 0 and done.stdout == ""
    assert "not found" in done.stderr and "Traceback" not in done.stderr


def test_missing_file_argument_fails(cli):
    code, _, stderr = cli("evaluate")
    assert code != 0 and "FILE" in stderr
