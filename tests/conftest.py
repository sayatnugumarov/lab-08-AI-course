"""Shared helpers: the reference table from lab08_core, and ways to run the program."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from shoplearn.cli import main
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings

ROOT = Path(__file__).resolve().parents[1]


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``lab08_core.run_q_learning`` ends with, caught through its ``update`` hook."""
    seen: dict[str, np.ndarray] = {}

    def update(q, *rest):
        seen["q"] = q
        q_update(q, *rest)

    core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy, update,
                        alpha=settings.alpha, alpha_half_life=settings.half_life,
                        epsilon=settings.epsilon)
    return seen["q"]


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two tables are identical bit for bit (``-inf`` included)."""
    a64 = np.ascontiguousarray(a, dtype="<f8")
    b64 = np.ascontiguousarray(b, dtype="<f8")
    return a64.shape == b64.shape and a64.tobytes() == b64.tobytes()


@pytest.fixture
def cli(capsys):
    """Run ``python -m shoplearn ARGS`` in-process; return ``(exit code, stdout, stderr)``."""

    def run(*args: object) -> tuple[int, str, str]:
        try:
            code = main([str(a) for a in args])
        except SystemExit as exc:  # argparse exits on a bad argument
            code = exc.code
        out, err = capsys.readouterr()
        return code, out, err

    return run


def run_module(*args: object, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    """Run ``python -m shoplearn ARGS`` in a fresh interpreter, as a user would."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, timeout=300)
