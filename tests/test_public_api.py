from __future__ import annotations

import pickle
from pathlib import Path

import pytest

import tool_once
from tool_once import (
    CachedToolError,
    CassetteStore,
    DuplicateLoopError,
    DuplicateToolCallError,
    IdempotencySession,
    ReplayMissError,
    ToolCallInProgressError,
    ToolOnceError,
    ToolStats,
    idempotent_tool,
)


def test_version_and_exports() -> None:
    assert tool_once.__version__ == "0.1.0"
    for name in tool_once.__all__:
        assert hasattr(tool_once, name), name


def test_package_is_typed() -> None:
    assert (Path(tool_once.__file__).parent / "py.typed").exists()


@pytest.mark.parametrize(
    "exc",
    [
        DuplicateToolCallError("t", "s", "0123456789abcdef"),
        DuplicateLoopError("t", "s", "0123456789abcdef", 5, 4),
        ToolCallInProgressError("t", "s", "0123456789abcdef", 1.5),
        ReplayMissError("t", "s", "0123456789abcdef"),
        CachedToolError("t", "s", "0123456789abcdef", "pkg.Err", "boom"),
    ],
)
def test_exceptions_pickle_round_trip(exc: ToolOnceError) -> None:
    clone = pickle.loads(pickle.dumps(exc))
    assert type(clone) is type(exc)
    assert str(clone) == str(exc)


def test_replay_first_call_is_not_a_duplicate(tmp_path: Path) -> None:
    cassette = tmp_path / "c.json"

    def make(mode: str) -> tuple[object, list[int]]:
        calls: list[int] = []
        store = CassetteStore(cassette, mode=mode)  # type: ignore[arg-type]

        @idempotent_tool(store, name="pay", on_duplicate="raise", max_duplicates=0)
        def pay(amount: int) -> str:
            calls.append(amount)
            return f"paid {amount}"

        return pay, calls

    pay, record_calls = make("record")
    with IdempotencySession("r"):
        assert pay(3) == "paid 3"  # type: ignore[operator]
    assert record_calls == [3]
    replay, replay_calls = make("replay")
    session = IdempotencySession("r")
    with session:
        assert replay(3) == "paid 3"  # type: ignore[operator]
        with pytest.raises(DuplicateLoopError):
            replay(3)  # type: ignore[operator]
    assert replay_calls == []
    assert session.stats() == ToolStats(replayed=1, loop_breaks=1)


def test_invalid_options() -> None:
    with pytest.raises(ValueError, match="on_duplicate"):
        idempotent_tool(on_duplicate="ignore")(lambda: 1)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="ttl"):
        idempotent_tool(ttl=0)(lambda: 1)
    with pytest.raises(ValueError, match="max_duplicates"):
        IdempotencySession("s", max_duplicates=-1)
    with pytest.raises(ValueError, match="session_id"):
        IdempotencySession("")
