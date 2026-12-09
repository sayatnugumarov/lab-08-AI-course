"""The three functions written in Lab 07, copied unchanged from ``lab07_three_routes.ipynb``.

``bellman_backup`` drives value iteration, ``epsilon_greedy`` and ``q_update`` drive Q-learning.
Their signatures are the ones ``lab08_core`` expects (``BackupFn``, ``ChooseFn``, ``UpdateFn``).
"""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    # ✏️ write this
    expected_next = (p_next @ v).T
    q = reward + gamma * expected_next
    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    # ✏️ write this
    legal = np.flatnonzero(mask[state])            # orders that fit, e.g. [0, 1, ..., 7] at stock 3
    if rng.random() < epsilon:                     # explore
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])  # exploit: best legal order


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    # ✏️ write this
    best_next = np.max(q[next_state, mask[next_state]])   # best Q among orders that fit tomorrow
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
