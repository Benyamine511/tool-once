"""Deterministic canonicalization of tool-call arguments into stable keys.

Two calls that mean the same thing (same session, same tool, same arguments, in any
dict / set / keyword order) must produce the same SHA-256 key. Anything that cannot be
canonicalized deterministically is rejected with `TypeError` instead of being hashed
through `repr()` (which may embed memory addresses).
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import enum
import hashlib
import json
import math
import uuid
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal
from pathlib import PurePath
from typing import Any

__all__ = [
    "KEY_SCHEMA_VERSION",
    "MAX_CANONICAL_DEPTH",
    "canonical_json",
    "canonicalize",
    "compute_key",
]

MAX_CANONICAL_DEPTH = 128
"""Maximum nesting depth accepted by :func:`canonicalize` (DoS guard)."""

KEY_SCHEMA_VERSION = 1
"""Bumped if the canonical encoding ever changes, so old keys never silently collide."""

_TAG_PREFIX = "$"


def _depth_error(max_depth: int) -> ValueError:
    return ValueError(f"tool-once: argument nesting depth exceeds max_depth={max_depth}")


def _qualname(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def _escape_key(k: str) -> str:
    # User keys that look like internal tags get one more "$" so they never collide.
    return _TAG_PREFIX + k if k.startswith(_TAG_PREFIX) else k


def _sort_token(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _float(value: float) -> Any:
    if math.isnan(value):
        return {"$float": "nan"}
    if math.isinf(value):
        return {"$float": "inf" if value > 0 else "-inf"}
    if value == 0.0:
        return 0.0  # normalizes -0.0
    return value


_BIG_INT_BITS = 4096
"""Integers wider than this are hex-encoded (JSON int-to-str conversion is size limited)."""

_CONTAINERS = (Mapping, list, tuple, set, frozenset)


def _cycle_error() -> ValueError:
    return ValueError("tool-once: circular reference detected in tool arguments")


def _canon(value: Any, depth: int, max_depth: int, active: set[int] | None = None) -> Any:
    if depth > max_depth:
        raise _depth_error(max_depth)

    # Enum first: IntEnum / StrEnum are also int / str.
    if isinstance(value, enum.Enum):
        return {"$enum": [_qualname(value), value.name]}
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        if value.bit_length() > _BIG_INT_BITS:
            return {"$bigint": format(value, "x")}
        return int(value)
    if isinstance(value, float):
        return _float(value)
    if isinstance(value, _CONTAINERS) or (
        dataclasses.is_dataclass(value) and not isinstance(value, type)
    ):
        # Cycle guard: only containers on the current path count, shared refs are fine.
        if active is None:
            active = set()
        ident = id(value)
        if ident in active:
            raise _cycle_error()
        active.add(ident)
        try:
            return _canon_container(value, depth, max_depth, active)
        finally:
            active.discard(ident)
    return _canon_scalar(value, depth, max_depth, active)


def _canon_container(value: Any, depth: int, max_depth: int, active: set[int]) -> Any:
    nxt = depth + 1
    if isinstance(value, Mapping):
        if all(isinstance(k, str) for k in value):
            return {_escape_key(k): _canon(v, nxt, max_depth, active) for k, v in value.items()}
        pairs = [
            [_canon(k, nxt, max_depth, active), _canon(v, nxt, max_depth, active)]
            for k, v in value.items()
        ]
        pairs.sort(key=lambda kv: _sort_token(kv[0]))
        return {"$map": pairs}
    if isinstance(value, (list, tuple)):
        return [_canon(v, nxt, max_depth, active) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_canon(v, nxt, max_depth, active) for v in value]
        items.sort(key=_sort_token)
        return {"$set": items}
    fields = {
        f.name: _canon(getattr(value, f.name), nxt, max_depth, active)
        for f in dataclasses.fields(value)
    }
    return {"$dataclass": [_qualname(value), fields]}


def _canon_scalar(value: Any, depth: int, max_depth: int, active: set[int] | None) -> Any:
    nxt = depth + 1
    if isinstance(value, dt.datetime):
        if value.utcoffset() is not None:
            # Aware datetimes for the same instant are equal in Python: same key.
            value = value.astimezone(dt.timezone.utc)
        return {"$datetime": value.isoformat()}
    if isinstance(value, dt.date):
        return {"$date": value.isoformat()}
    if isinstance(value, dt.time):
        return {"$time": value.isoformat()}
    if isinstance(value, dt.timedelta):
        return {"$timedelta": [value.days, value.seconds, value.microseconds]}
    if isinstance(value, uuid.UUID):
        return {"$uuid": str(value)}
    if isinstance(value, Decimal):
        return {"$decimal": str(value.normalize()) if value.is_finite() else str(value)}
    if isinstance(value, PurePath):
        return {"$path": value.as_posix()}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"$bytes": base64.b64encode(bytes(value)).decode("ascii")}
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        return {"$model": [_qualname(value), _canon(dump(), nxt, max_depth, active)]}
    raise TypeError(
        f"tool-once: cannot canonicalize argument of type {_qualname(value)!r}; "
        "pass ignore_args=(...) or a custom key_fn"
    )


def canonicalize(value: Any, *, max_depth: int = MAX_CANONICAL_DEPTH) -> Any:
    """Return a JSON-compatible, order-independent representation of `value`.

    Raises `ValueError` when nesting exceeds `max_depth` (never `RecursionError`)
    and `TypeError` for types that have no deterministic encoding.
    """
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1")
    try:
        return _canon(value, 1, max_depth)
    except RecursionError:
        raise _depth_error(max_depth) from None


def canonical_json(value: Any, *, max_depth: int = MAX_CANONICAL_DEPTH) -> str:
    """Canonical JSON text of `value` (sorted keys, compact separators)."""
    canon = canonicalize(value, max_depth=max_depth)
    return json.dumps(
        canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def compute_key(
    session_id: str,
    tool_name: str,
    args: Iterable[Any],
    kwargs: Mapping[str, Any],
    *,
    ignore_args: Iterable[str] = (),
    key_fn: Callable[..., Any] | None = None,
) -> str:
    """Return the SHA-256 hex idempotency key of one tool call.

    `ignore_args` drops keyword arguments (e.g. a per-attempt request id) from the key.
    `key_fn(*args, **kwargs)` replaces the arguments entirely by a business key.
    """
    args_t = tuple(args)
    if key_fn is not None:
        material: Any = {"key_fn": key_fn(*args_t, **dict(kwargs))}
    else:
        ignored = frozenset(ignore_args)
        material = {
            "args": list(args_t),
            "kwargs": {k: v for k, v in kwargs.items() if k not in ignored},
        }
    payload = {
        "v": KEY_SCHEMA_VERSION,
        "session": str(session_id),
        "tool": str(tool_name),
        "call": material,
    }
    text = canonical_json(payload)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
