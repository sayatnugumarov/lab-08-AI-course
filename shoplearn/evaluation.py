"""What ``evaluate`` and ``compare`` report: scores computed with lab08_core's scoring rule."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.checkpoint import settings_to_dict
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Learner


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of the table: sha256 of its little-endian float64 bytes."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def optimum(params: core.ShopParams) -> float:
    """The score of value iteration run with our ``bellman_backup``: the best any policy gets."""
    return core.run_value_iteration(params, GAMMA, bellman_backup).score


def evaluate(learner: Learner) -> dict[str, Any]:
    """Score the greedy policy of the learner's table against the optimum.

    Returns:
        A JSON-ready dict with the keys the assignment asks for (``days_trained``, ``fee``,
        ``seed``, ``score``, ``optimum``, ``regret``, ``policy``, ``q_sha256``) and, for the
        reader, the other settings, ``gamma`` and the policy in words.
    """
    params = learner.settings.params
    policy = core.greedy_policy(learner.q, learner.mask)
    score = core.score_policy(params, policy, GAMMA)
    best = optimum(params)
    settings = settings_to_dict(learner.settings)
    return {
        "days_trained": learner.days_trained,
        "fee": settings["fee"],
        "seed": settings["seed"],
        "score": score,
        "optimum": best,
        "regret": best - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(learner.q),
        "rule": core.describe_policy(policy),
        "alpha": settings["alpha"],
        "half_life": settings["half_life"],
        "epsilon": settings["epsilon"],
        "gamma": GAMMA,
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The three routes of Lab 07 on the shop with this fee, over seeds ``0 .. n_seeds - 1``.

    Q-learning gets ``days`` days per seed; the sweep keeps its default number of episodes.
    Each route's entry is its ``Comparison.rows()`` dict without the wall-clock time, so the
    same command always prints the same text.
    """
    params = core.ShopParams(order_fixed_cost=fee)
    result = core.compare_strategies(params, GAMMA, backup=bellman_backup,
                                     choose_action=epsilon_greedy, update=q_update,
                                     q_steps=days, seeds=tuple(range(n_seeds)))
    routes = [{key: value for key, value in row.items() if key != "seconds_per_run"}
              for row in result.rows()]
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": routes}
