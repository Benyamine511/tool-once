"""Adversarial canonicalization tests: type collisions, special floats, cycles, big ints."""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
import uuid
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from tool_once import canonicalize, compute_key


def key(*args: Any, **kwargs: Any) -> str:
    return compute_key("s", "tool", args, kwargs)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (True, 1),
        (False, 0),
        (1, 1.0),
        (0, 0.0),
        (float("inf"), float("-inf")),
        (float("nan"), float("inf")),
        (b"abc", "abc"),
        (b"", ""),
        (None, 0),
        (None, ""),
        ("1", 1),
        ([], {}),
        ({1: "a"}, {"1": "a"}),
        ({"$set": [1]}, {1}),
        (Decimal("1"), 1),
        (Decimal("1.5"), 1.5),
        (uuid.UUID(int=1), str(uuid.UUID(int=1))),
        (PurePosixPath("/tmp/a"), "/tmp/a"),
        (dt.date(2026, 1, 1), "2026-01-01"),
        (dt.timedelta(seconds=1), 1),
    ],
)
def test_distinct_types_never_collide(a: Any, b: Any) -> None:
    assert key(a) != key(b)
    assert key(x=a) != key(x=b)
    assert key([a]) != key([b])


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (-0.0, 0.0),
        (float("nan"), float("nan")),
        (Decimal("1.0"), Decimal("1.00")),
        ((1, 2), [1, 2]),  # JSON tool arguments have no tuples
        ({1, 2}, frozenset({2, 1})),
        ({"b": 1, "a": 2}, {"a": 2, "b": 1}),
    ],
)
def test_equivalent_values_share_a_key(a: Any, b: Any) -> None:
    assert key(a) == key(b)


def test_aware_datetimes_for_the_same_instant_share_a_key() -> None:
    utc = dt.datetime(2026, 1, 1, 10, 0, tzinfo=dt.timezone.utc)
    plus2 = utc.astimezone(dt.timezone(dt.timedelta(hours=2)))
    assert utc == plus2
    assert key(utc) == key(plus2)


def test_aware_datetimes_for_different_instants_differ() -> None:
    utc = dt.datetime(2026, 1, 1, 10, 0, tzinfo=dt.timezone.utc)
    same_wall_plus2 = utc.replace(tzinfo=dt.timezone(dt.timedelta(hours=2)))
    assert key(utc) != key(same_wall_plus2)


def test_naive_and_aware_datetimes_differ() -> None:
    utc = dt.datetime(2026, 1, 1, 10, 0, tzinfo=dt.timezone.utc)
    assert key(utc) != key(utc.replace(tzinfo=None))


class Color(enum.Enum):
    RED = 1


class Shade(enum.Enum):
    RED = 1


class Level(enum.IntEnum):
    ONE = 1


@dataclasses.dataclass
class Address:
    city: str
    zip_code: str


@dataclasses.dataclass
class Customer:
    name: str
    address: Address
    tags: list[str]


class FakeModel:
    """Duck-typed Pydantic v2 model."""

    def __init__(self, **data: Any) -> None:
        self._data = data

    def model_dump(self) -> dict[str, Any]:
        return dict(self._data)


def test_rich_types_are_deterministic_and_distinct() -> None:
    cust = Customer("Ada", Address("Paris", "75001"), ["vip"])
    same = Customer("Ada", Address("Paris", "75001"), ["vip"])
    other = Customer("Ada", Address("Lyon", "69001"), ["vip"])
    assert key(cust) == key(same)
    assert key(cust) != key(other)
    assert key(Color.RED) != key(Shade.RED)
    assert key(Level.ONE) != key(1)
    assert key(FakeModel(a=1, b=[1, 2])) == key(FakeModel(b=[1, 2], a=1))
    assert key(FakeModel(a=1)) != key({"a": 1})
    assert key(uuid.UUID(int=7)) == key(uuid.UUID(int=7))
    assert key(Path("a") / "b") == key(PurePosixPath("a/b"))


def test_self_referencing_list_raises_value_error() -> None:
    a: list[Any] = []
    a.append(a)
    with pytest.raises(ValueError, match="circular reference"):
        key(a)


def test_self_referencing_dict_raises_value_error() -> None:
    d: dict[str, Any] = {}
    d["self"] = d
    with pytest.raises(ValueError, match="circular reference"):
        key(d)
    with pytest.raises(ValueError, match="circular reference"):
        canonicalize({"outer": [d]})


def test_shared_but_acyclic_references_are_fine() -> None:
    shared = [1, 2]
    assert canonicalize([shared, shared]) == [[1, 2], [1, 2]]
    assert key({"a": shared, "b": shared}) == key({"a": [1, 2], "b": [1, 2]})


def test_huge_integers_are_hashed_not_rejected() -> None:
    big = 10**5000
    assert key(big) == key(10**5000)
    assert key(big) != key(big + 1)
    assert key(-big) != key(big)
    assert key(2**64) != key(str(2**64))
