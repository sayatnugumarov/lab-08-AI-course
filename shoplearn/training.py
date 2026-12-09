"""Q-learning on the shop as a learner whose whole state can be saved and restored.

``Learner.train`` runs the same loop as ``lab08_core.run_q_learning`` (same seeds, same step-size
schedule, same reset at the end of a 100-day episode), but the loop's state lives on the object
instead of in local variables. Training A days and then B more days on the same learner is the
same computation as training A + B days in one call, so a learner restored from a checkpoint
continues exactly where it stopped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Settings:
    """What defines a training run. Two sessions of one run must share all of it.

    Attributes:
        fee: Delivery fee, ``ShopParams.order_fixed_cost`` (integer >= 0).
        seed: Seed of the run (integer >= 0).
        alpha: Step size of a pair's first update, in (0, 1].
        half_life: Visits after which a pair's step size has halved (> 0, ``inf`` allowed).
        epsilon: Probability of a random legal order, in [0, 1].
    """

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings outside the ranges of the assignment.

        Raises:
            ValueError: Naming the first setting that is out of range.
        """
        if not _is_int(self.fee) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if not _is_int(self.seed) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not isinstance(self.alpha, float) or not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if (not isinstance(self.half_life, float) or math.isnan(self.half_life)
                or self.half_life <= 0.0):
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not isinstance(self.epsilon, float) or not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> core.ShopParams:
        """The shop of this run: the lecture shop with this delivery fee."""
        return core.ShopParams(order_fixed_cost=self.fee)


class Learner:
    """Everything Q-learning needs to take its next step, and nothing it could recompute.

    Attributes:
        settings: The run's settings.
        q: Action values, shape ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: Updates made so far to each (state, action) pair; sets the step size.
        env: The shop, mid-episode, with its demand generator.
        agent_rng: The generator of the agent's exploration.
        days_trained: Days trained over all sessions.
    """

    def __init__(self, settings: Settings, q: np.ndarray, visits: np.ndarray,
                 env: core.InventoryEnv, agent_rng: np.random.Generator,
                 days_trained: int) -> None:
        """Assemble a learner from its parts (use ``start`` for a new run)."""
        self.settings = settings
        self.mask = core.legal_mask(settings.params)
        self.q = q
        self.visits = visits
        self.env = env
        self.agent_rng = agent_rng
        self.days_trained = days_trained

    @classmethod
    def start(cls, settings: Settings) -> Learner:
        """A learner before its first day, set up exactly as ``run_q_learning`` sets up its loop."""
        params = settings.params
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = core.InventoryEnv(params)
        mask = core.legal_mask(params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape)
        env.reset(seed=env_seed)
        return cls(settings, q, visits, env, agent_rng, days_trained=0)

    @property
    def state(self) -> int:
        """The stock on the shelf this morning: the state the next day starts from."""
        return self.env.get_state()["stock"]

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop, updating ``q`` after each.

        The body is the loop of ``lab08_core.run_q_learning``. The episode is reset as soon as
        it is truncated, so between calls the shop is always in the middle of an episode.
        """
        if not _is_int(days) or days < 1:
            raise ValueError(f"days must be an integer >= 1, got {days!r}")
        s = self.settings
        q, visits, mask, env, rng = self.q, self.visits, self.mask, self.env, self.agent_rng
        state = self.state
        for _ in range(days):
            action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
            next_state, reward, terminated, truncated, _ = env.step(action)
            step = s.alpha / (1.0 + visits[state, action] / s.half_life)
            visits[state, action] += 1
            q_update(q, state, action, reward, next_state, step, GAMMA, mask)
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()  # seed=None keeps the demand stream going
        self.days_trained += days
