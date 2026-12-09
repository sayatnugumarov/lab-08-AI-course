"""The Lab 07 functions still pass the supplied checks, and value iteration still finds the optimum."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


def test_bellman_backup_passes_supplied_check():
    core.check_bellman_backup(bellman_backup)


def test_bellman_backup_with_delivery_fee():
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))


def test_q_learning_functions_pass_supplied_check():
    core.check_q_learning(epsilon_greedy, q_update)


def test_value_iteration_beats_every_order_up_to_level():
    params = core.ShopParams(order_fixed_cost=200)
    vi = core.run_value_iteration(params, GAMMA, bellman_backup)
    for level in range(params.n_states):
        score = core.score_policy(params, core.order_up_to_policy(params, level), GAMMA)
        assert score <= vi.score + 1e-6


def test_epsilon_greedy_never_picks_an_illegal_order():
    params = core.ShopParams()
    mask = core.legal_mask(params)
    q = np.where(mask, 0.0, -np.inf)
    rng = np.random.default_rng(1)
    for state in range(params.n_states):
        for _ in range(50):
            assert mask[state, epsilon_greedy(q, state, 1.0, mask, rng)]
