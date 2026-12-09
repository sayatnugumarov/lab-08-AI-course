"""Writing a learner to a file and reading it back, bit for bit.

The checkpoint is one JSON object::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "body": {...}}

``body`` holds the settings, ``days_trained``, the table ``q`` (``null`` where an order does not
fit), the visit counts, the shop's ``get_state()`` and the state of the agent's generator.
``sha256`` is the hash of ``body`` written canonically, so a file that was cut off or edited is
refused instead of silently resumed. JSON writes a float with the shortest text that reads back
as the same float, so ``q`` survives the round trip exactly.

The file is written to a temporary file next to the target and then renamed over it: a run that
fails never leaves a half-written checkpoint, and ``--out`` may name the file being resumed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.training import Learner, Settings

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that is missing, damaged, or of a version this program does not read."""


def _float_out(value: float) -> float | str:
    return "inf" if value == math.inf else value


def _float_in(value: Any) -> float:
    if value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {value!r}")
    return float(value)


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed in a checkpoint")


def _digest(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def settings_to_dict(settings: Settings) -> dict[str, Any]:
    """The settings as JSON values (``inf`` as the string ``"inf"``)."""
    return {"fee": settings.fee, "seed": settings.seed, "alpha": settings.alpha,
            "half_life": _float_out(settings.half_life), "epsilon": settings.epsilon}


def to_body(learner: Learner) -> dict[str, Any]:
    """Everything the learner needs to continue, as plain JSON values."""
    mask = learner.mask
    return {
        "settings": settings_to_dict(learner.settings),
        "days_trained": learner.days_trained,
        "q": [[float(learner.q[s, a]) if mask[s, a] else None for a in range(mask.shape[1])]
              for s in range(mask.shape[0])],
        "visits": learner.visits.astype(np.int64).tolist(),
        "env": learner.env.get_state(),
        "agent_rng": learner.agent_rng.bit_generator.state,
    }


def from_body(body: dict[str, Any]) -> Learner:
    """Rebuild a learner from ``to_body``'s value.

    Raises:
        CheckpointError: If anything in ``body`` is missing, of the wrong type or inconsistent.
    """
    try:
        raw = body["settings"]
        settings = Settings(fee=raw["fee"], seed=raw["seed"], alpha=_float_in(raw["alpha"]),
                            half_life=_float_in(raw["half_life"]),
                            epsilon=_float_in(raw["epsilon"]))
        params = settings.params
        mask = core.legal_mask(params)

        days = body["days_trained"]
        if isinstance(days, bool) or not isinstance(days, int) or days < 0:
            raise ValueError(f"days_trained must be an integer >= 0, got {days!r}")

        rows = body["q"]
        if len(rows) != mask.shape[0] or any(len(row) != mask.shape[1] for row in rows):
            raise ValueError(f"q must be a {mask.shape[0]} x {mask.shape[1]} table")
        q = np.full(mask.shape, -np.inf)
        for s, row in enumerate(rows):
            for a, value in enumerate(row):
                if mask[s, a]:
                    q[s, a] = _float_in(value)
                    if not math.isfinite(q[s, a]):
                        raise ValueError(f"q[{s}][{a}] must be finite")
                elif value is not None:
                    raise ValueError(f"q[{s}][{a}] is an order that does not fit; must be null")

        visits = np.array(body["visits"])
        if (visits.shape != mask.shape or visits.dtype.kind not in "iu" or (visits < 0).any()
                or visits[~mask].any()):
            raise ValueError("visits must be a table of non-negative counts, 0 where illegal")
        if int(visits.sum()) != days:
            raise ValueError(f"visits add up to {int(visits.sum())}, not to days_trained {days}")

        env = core.InventoryEnv(params)
        env.set_state(body["env"])
        env_state = env.get_state()
        if env_state["stock"] is None or env_state["rng"] is None:
            raise ValueError("the shop was saved before its first reset")
        if env_state["day"] >= params.horizon:
            raise ValueError("the shop was saved at the end of an episode")

        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = body["agent_rng"]
    except KeyError as exc:
        raise CheckpointError(f"missing field {exc}") from exc
    except (IndexError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(str(exc)) from exc
    return Learner(settings, q, visits.astype(float), env, agent_rng, days_trained=days)


def save(learner: Learner, path: str | os.PathLike[str]) -> None:
    """Write ``learner`` to ``path`` atomically (all or nothing).

    Raises:
        OSError: If the file cannot be written; ``path`` is then unchanged.
    """
    body = to_body(learner)
    document = {"format": FORMAT, "version": VERSION, "sha256": _digest(body), "body": body}
    target = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                               dir=target.parent if str(target.parent) else ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, allow_nan=False, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> Learner:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: If the file is missing, unreadable, not a checkpoint, of another
            version, fails its checksum, or holds an inconsistent learner.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        document = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"damaged checkpoint {path}: not valid JSON ({exc.msg} "
                              f"at line {exc.lineno}); the file may be truncated") from None
    except (ValueError, RecursionError) as exc:
        raise CheckpointError(f"damaged checkpoint {path}: {exc}") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    version = document.get("version")
    if version != VERSION:
        raise CheckpointError(f"{path} has checkpoint format version {version!r}; "
                              f"this program reads version {VERSION} only")
    body = document.get("body")
    if not isinstance(body, dict) or document.get("sha256") != _digest(body):
        raise CheckpointError(f"damaged checkpoint {path}: checksum does not match its contents")
    try:
        return from_body(body)
    except CheckpointError as exc:
        raise CheckpointError(f"damaged checkpoint {path}: {exc}") from None
