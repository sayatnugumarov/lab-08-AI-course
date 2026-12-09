"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every failure the user can cause (a bad argument, a bad checkpoint, a file that cannot be
written) ends with a one-line message on standard error and a non-zero exit code, never with a
traceback, and never with a written ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

from shoplearn import checkpoint, evaluation
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Learner,
                                Settings)

EXIT_ERROR = 1  # a checkpoint or file problem (argparse uses 2 for a bad argument)


class UsageError(Exception):
    """A request that cannot be carried out with the given arguments."""


# --- argument types: each returns the value or raises ArgumentTypeError with the reason ------


def _integer(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer, got {text!r}") from None


def nonnegative_int(text: str) -> int:
    """An integer >= 0 (``--fee``, ``--seed``)."""
    value = _integer(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be an integer >= 0, got {text!r}")
    return value


def positive_int(text: str) -> int:
    """An integer >= 1 (``--days``)."""
    value = _integer(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {text!r}")
    return value


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("must be a number, got nan")
    return value


def alpha_value(text: str) -> float:
    """A number in (0, 1] (``--alpha``)."""
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text!r}")
    return value


def half_life_value(text: str) -> float:
    """A number > 0, ``inf`` allowed (``--half-life``)."""
    value = _number(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text!r}")
    return value


def epsilon_value(text: str) -> float:
    """A number in [0, 1] (``--epsilon``)."""
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text!r}")
    return value


# --- commands ------------------------------------------------------------------------------


def _resumed(args: argparse.Namespace) -> Learner:
    """Load ``--resume`` and check that the settings given on the command line match it.

    ``--fee`` and ``--seed`` are required and must match; ``--alpha``, ``--half-life`` and
    ``--epsilon`` may be left out (the saved values apply), but if given must match too.

    Raises:
        CheckpointError: If the checkpoint cannot be used.
        UsageError: Listing every setting that differs from the checkpoint.
    """
    learner = checkpoint.load(args.resume)
    saved = learner.settings
    given = {"--fee": (args.fee, saved.fee), "--seed": (args.seed, saved.seed),
             "--alpha": (args.alpha, saved.alpha),
             "--half-life": (args.half_life, saved.half_life),
             "--epsilon": (args.epsilon, saved.epsilon)}
    wrong = [f"{flag} {value} (checkpoint has {kept})"
             for flag, (value, kept) in given.items() if value is not None and value != kept]
    if wrong:
        raise UsageError(f"settings do not match the checkpoint {args.resume}: "
                         + ", ".join(wrong))
    return learner


def cmd_train(args: argparse.Namespace) -> int:
    """Train for ``--days`` days, from scratch or from ``--resume``, and write ``--out``.

    Nothing is written unless every check has passed and training has finished.
    """
    if args.resume is not None:
        learner = _resumed(args)
    else:
        learner = Learner.start(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    learner.train(args.days)
    checkpoint.save(learner, args.out)
    print(f"trained {args.days} days ({learner.days_trained} in total), "
          f"checkpoint written to {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Print one JSON object describing the policy saved in the checkpoint."""
    report = evaluation.evaluate(checkpoint.load(args.file))
    print(json.dumps(report, allow_nan=False))
    return 0


def at_least_two(text: str) -> int:
    """An integer >= 2 (``--n-seeds``: one seed shows no spread)."""
    value = _integer(text)
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be an integer >= 2, got {text!r}")
    return value


def cmd_compare(args: argparse.Namespace) -> int:
    """Print one JSON object comparing the three routes of Lab 07."""
    report = evaluation.compare(args.fee, args.days, args.n_seeds)
    print(json.dumps(report, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The parser of all three commands."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn", allow_abbrev=False,
        description="Q-learning for the Lab 07 shop, with checkpoints that resume exactly.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    train = commands.add_parser("train", allow_abbrev=False,
                                help="train Q-learning and write a checkpoint")
    train.add_argument("--fee", type=nonnegative_int, required=True,
                       help="delivery fee (order_fixed_cost), integer >= 0")
    train.add_argument("--days", type=positive_int, required=True,
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", type=nonnegative_int, required=True,
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, metavar="FILE",
                       help="checkpoint to write (may be the --resume file)")
    train.add_argument("--resume", metavar="FILE", default=None,
                       help="continue from this checkpoint; --fee and --seed must match it")
    train.add_argument("--alpha", type=alpha_value, default=None,
                       help=f"first step size in (0, 1] (default {DEFAULT_ALPHA}; "
                            "with --resume the saved value)")
    train.add_argument("--half-life", type=half_life_value, default=None,
                       help=f"step-size half-life in visits, > 0 or inf "
                            f"(default {DEFAULT_HALF_LIFE:g})")
    train.add_argument("--epsilon", type=epsilon_value, default=None,
                       help=f"exploration in [0, 1] (default {DEFAULT_EPSILON}; "
                            "with --resume the saved value)")
    train.set_defaults(handler=cmd_train)

    evaluate = commands.add_parser("evaluate", allow_abbrev=False,
                                   help="score the greedy policy of a checkpoint (prints JSON)")
    evaluate.add_argument("file", metavar="FILE", help="checkpoint written by train")
    evaluate.set_defaults(handler=cmd_evaluate)

    compare = commands.add_parser("compare", allow_abbrev=False,
                                  help="compare the three routes of Lab 07 (prints JSON)")
    compare.add_argument("--fee", type=nonnegative_int, required=True,
                         help="delivery fee (order_fixed_cost), integer >= 0")
    compare.add_argument("--days", type=positive_int, required=True,
                         help="days of Q-learning per seed, integer >= 1")
    compare.add_argument("--n-seeds", type=at_least_two, required=True,
                         help="seeds 0 .. K-1, K >= 2")
    compare.set_defaults(handler=cmd_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (checkpoint.CheckpointError, UsageError) as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
    except OSError as exc:
        where = f": {exc.filename}" if exc.filename else ""
        print(f"shoplearn: error: {exc.strerror or exc}{where}", file=sys.stderr)
    return EXIT_ERROR
