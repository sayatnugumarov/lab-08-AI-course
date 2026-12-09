"""compare: one JSON object, one entry per route, numbers from compare_strategies."""

import json

import pytest

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA

ROUTES = ["order-up-to sweep", "value iteration", "Q-learning"]


@pytest.fixture(scope="module")
def report():
    from shoplearn.evaluation import compare
    return json.loads(json.dumps(compare(200, 500, 2)))


def test_cli_prints_one_json_object(cli):
    code, stdout, stderr = cli("compare", "--fee", 0, "--days", 200, "--n-seeds", 2)
    assert code == 0 and stderr == ""
    data = json.loads(stdout)
    assert (data["fee"], data["days"], data["n_seeds"]) == (0, 200, 2)
    assert [r["route"] for r in data["routes"]] == ROUTES


def test_matches_compare_strategies(report):
    cmp = core.compare_strategies(core.ShopParams(order_fixed_cost=200), GAMMA,
                                  backup=bellman_backup, choose_action=epsilon_greedy,
                                  update=q_update, q_steps=500, seeds=(0, 1))
    assert report["optimum"] == cmp.optimum
    for got, want in zip(report["routes"], cmp.rows(), strict=True):
        assert got["route"] == want["route"]
        assert got["runs"] == want["runs"]
        assert got["regret_mean"] == want["regret_mean"]
        assert got["score_sd"] == want["score_sd"]


def test_value_iteration_has_no_regret(report):
    vi = report["routes"][1]
    assert vi["runs"] == 1 and abs(vi["regret_mean"]) < 1e-9


@pytest.mark.parametrize("args", [
    ["--fee", 200, "--days", 100, "--n-seeds", 1],
    ["--fee", 200, "--days", 0, "--n-seeds", 2],
    ["--fee", -5, "--days", 100, "--n-seeds", 2],
    ["--days", 100, "--n-seeds", 2],
])
def test_bad_arguments_fail_cleanly(cli, args):
    code, stdout, stderr = cli("compare", *args)
    assert code != 0 and stdout == "" and "error" in stderr
