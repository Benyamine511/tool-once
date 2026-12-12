from __future__ import annotations

import datetime as dt
import enum
import random
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from tool_once.canonical import MAX_CANONICAL_DEPTH, canonicalize, compute_key


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class Level(enum.IntEnum):
    LOW = 1


@dataclass
class Point:
    x: int
    y: int


class FakeModel:
    """Duck-typed Pydantic-like object (no pydantic import)."""

    def __init__(self, **data: Any) -> None:
        self._data = data

    def model_dump(self) -> dict[str, Any]:
        return dict(self._data)


def key(*args: Any, **kwargs: Any) -> str:
    return compute_key("s1", "tool", args, kwargs)


def test_key_is_sha256_hex() -> None:
    k = key(1, a=2)
    assert len(k) == 64
    int(k, 16)


def test_dict_order_does_not_matter() -> None:
    assert key(payload={"a": 1, "b": 2}) == key(payload={"b": 2, "a": 1})


def test_nested_dict_order_does_not_matter() -> None:
    a = {"x": [{"k": 1, "j": 2}], "y": {"z": {"q": 1, "p": 2}}}
    b = {"y": {"z": {"p": 2, "q": 1}}, "x": [{"j": 2, "k": 1}]}
    assert canonicalize(a) == canonicalize(b)


def test_kwargs_order_does_not_matter() -> None:
    assert key(a=1, b=2) == key(b=2, a=1)


def test_different_values_give_different_keys() -> None:
    assert key(to="a@x.io") != key(to="b@x.io")


def test_list_order_matters() -> None:
    assert key([1, 2]) != key([2, 1])


def test_list_and_tuple_are_equivalent() -> None:
    assert key([1, (2, 3)]) == key((1, [2, 3]))


def test_set_order_does_not_matter() -> None:
    assert key({3, 1, 2}) == key({2, 3, 1}) == key(frozenset({1, 2, 3}))


def test_set_differs_from_list() -> None:
    assert key({1, 2}) != key([1, 2])


def test_session_and_tool_name_are_part_of_key() -> None:
    base = compute_key("s1", "tool", (1,), {})
    assert compute_key("s2", "tool", (1,), {}) != base
    assert compute_key("s1", "other", (1,), {}) != base


def test_bool_int_float_str_are_distinct() -> None:
    keys = {key(True), key(1), key(1.5), key("1"), key(None)}
    assert len(keys) == 5


def test_negative_zero_normalized() -> None:
    assert key(-0.0) == key(0.0)


def test_nan_and_inf_tagged_deterministically() -> None:
    assert key(float("nan")) == key(float("nan"))
    assert key(float("inf")) != key(float("-inf"))
    assert key(float("inf")) != key("inf")


def test_rich_types() -> None:
    u = uuid.UUID("12345678-1234-5678-1234-567812345678")
    when = dt.datetime(2026, 12, 12, 9, 0, tzinfo=dt.timezone.utc)
    value = {
        "u": u,
        "when": when,
        "day": dt.date(2026, 12, 12),
        "amount": Decimal("10.50"),
        "path": PurePosixPath("/tmp/x"),
        "raw": b"\x00\xff",
        "color": Color.RED,
        "level": Level.LOW,
        "point": Point(1, 2),
        "model": FakeModel(b=2, a=1),
    }
    c1 = canonicalize(value)
    c2 = canonicalize(dict(reversed(list(value.items()))))
    assert c1 == c2
    assert key(u) == key(uuid.UUID(str(u)))
    assert key(u) != key(str(u))
    assert key(dt.date(2026, 1, 1)) != key(dt.datetime(2026, 1, 1))
    assert key(Decimal("10.5")) == key(Decimal("10.50"))
    assert key(Path("a") / "b") == key(Path("a/b"))
    assert key(b"x") != key("x")
    assert key(Color.RED) != key("red")
    assert key(Level.LOW) != key(1)
    assert key(Point(1, 2)) != key({"x": 1, "y": 2})
    assert key(FakeModel(a=1, b=2)) == key(FakeModel(b=2, a=1))


def test_tag_like_user_keys_do_not_collide() -> None:
    assert key({"$set": [1]}) != key({1})
    assert key({"$uuid": "x"}) != key(uuid.UUID(int=0))


def test_non_string_dict_keys() -> None:
    assert key({1: "a", 2: "b"}) == key({2: "b", 1: "a"})
    assert key({1: "a"}) != key({"1": "a"})


def test_unsupported_type_raises_type_error() -> None:
    class Opaque:
        pass

    with pytest.raises(TypeError, match="Opaque"):
        key(Opaque())


def test_ignore_args() -> None:
    a = compute_key("s", "t", (), {"to": "x", "request_id": "r1"}, ignore_args=("request_id",))
    b = compute_key("s", "t", (), {"to": "x", "request_id": "r2"}, ignore_args=("request_id",))
    assert a == b


def test_custom_key_fn() -> None:
    def by_order_id(order_id: str, **_: Any) -> str:
        return order_id

    a = compute_key("s", "t", ("o-1",), {"note": "hi"}, key_fn=by_order_id)
    b = compute_key("s", "t", ("o-1",), {"note": "different"}, key_fn=by_order_id)
    c = compute_key("s", "t", ("o-2",), {"note": "hi"}, key_fn=by_order_id)
    assert a == b != c


def test_deep_nesting_raises_value_error_not_recursion_error() -> None:
    deep: Any = []
    for _ in range(10_000):
        deep = [deep]
    with pytest.raises(ValueError, match="depth"):
        canonicalize(deep)
    assert MAX_CANONICAL_DEPTH == 128


def test_huge_max_depth_still_raises_value_error() -> None:
    deep: Any = {}
    for _ in range(50_000):
        deep = {"a": deep}
    with pytest.raises(ValueError, match="depth"):
        canonicalize(deep, max_depth=10_000_000)


def test_self_referencing_structure_raises_value_error() -> None:
    loop: list[Any] = []
    loop.append(loop)
    with pytest.raises(ValueError, match="circular reference"):
        canonicalize(loop)


def test_depth_at_limit_is_accepted() -> None:
    value: Any = 0
    for _ in range(MAX_CANONICAL_DEPTH - 1):
        value = [value]
    canonicalize(value)


def _random_value(rng: random.Random, depth: int = 0) -> Any:
    kind = rng.randrange(7 if depth < 4 else 4)
    if kind == 0:
        return rng.randint(-1000, 1000)
    if kind == 1:
        return rng.choice(["a", "b", "été", "", "x" * 5])
    if kind == 2:
        return rng.choice([None, True, False, 1.25, -0.0])
    if kind == 3:
        return uuid.UUID(int=rng.getrandbits(128))
    if kind == 4:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    if kind == 5:
        return {
            f"k{rng.randrange(20)}": _random_value(rng, depth + 1) for _ in range(rng.randrange(5))
        }
    return frozenset(rng.randint(0, 50) for _ in range(rng.randrange(5)))


def _shuffled(value: Any, rng: random.Random) -> Any:
    if isinstance(value, dict):
        items = [(k, _shuffled(v, rng)) for k, v in value.items()]
        rng.shuffle(items)
        return dict(items)
    if isinstance(value, list):
        return [_shuffled(v, rng) for v in value]
    if isinstance(value, frozenset):
        items2 = list(value)
        rng.shuffle(items2)
        return set(items2)
    return value


def test_randomized_equivalence() -> None:
    rng = random.Random(1234)
    for _ in range(500):
        value = _random_value(rng)
        assert key(value) == key(_shuffled(value, rng))
