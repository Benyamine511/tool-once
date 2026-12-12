"""Adversarial guard tests: async torture, cancellation, falsy results, mutation, sessions."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tool_once import (
    CassetteStore,
    IdempotencySession,
    IdempotencyStore,
    MemoryStore,
    SQLiteStore,
    current_session,
    idempotent_tool,
)


@pytest.fixture(params=["memory", "sqlite"])
def real_store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    if request.param == "memory":
        yield MemoryStore()
    else:
        s = SQLiteStore(tmp_path / "torture.db")
        try:
            yield s
        finally:
            s.close()


# --- cancellation -------------------------------------------------------------


@pytest.mark.parametrize("cache_all", [False, True])
def test_cancelled_owner_releases_the_key(real_store: IdempotencyStore, cache_all: bool) -> None:
    calls: list[str] = []
    cache: tuple[type[BaseException], ...] = (BaseException,) if cache_all else ()

    @idempotent_tool(real_store, name="slow", cache_exceptions=cache, wait_timeout=2.0)
    async def slow(x: int) -> str:
        calls.append("start")
        await asyncio.sleep(0.3)
        return f"done-{x}"

    async def main() -> tuple[str, str]:
        a = asyncio.create_task(slow(1))
        await asyncio.sleep(0.02)
        b = asyncio.create_task(slow(1))  # waits on A's IN_PROGRESS record
        await asyncio.sleep(0.02)
        a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await a
        rb = await asyncio.wait_for(b, timeout=2.0)
        rc = await asyncio.wait_for(slow(1), timeout=2.0)
        return rb, rc

    rb, rc = asyncio.run(main())
    assert (rb, rc) == ("done-1", "done-1")
    assert len(calls) == 2  # cancelled attempt + one real execution, never poisoned
    assert slow.stats().executed == 1


def test_keyboard_interrupt_is_never_cached(real_store: IdempotencyStore) -> None:
    calls: list[int] = []

    @idempotent_tool(real_store, name="ki", cache_exceptions=(BaseException,))
    def tool() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return "ok"

    with pytest.raises(KeyboardInterrupt):
        tool()
    assert tool() == "ok"
    assert len(calls) == 2


# --- event loop never blocked ---------------------------------------------------


def test_waiting_coroutine_does_not_block_the_event_loop(real_store: IdempotencyStore) -> None:
    @idempotent_tool(real_store, name="hold", wait_timeout=5.0)
    async def hold() -> int:
        await asyncio.sleep(0.1)
        return 42

    async def unrelated() -> float:
        t0 = time.perf_counter()
        for _ in range(5):
            await asyncio.sleep(0.01)
        return time.perf_counter() - t0

    async def main() -> tuple[int, int, float]:
        a = asyncio.create_task(hold())
        await asyncio.sleep(0.005)
        return await asyncio.gather(a, hold(), unrelated())

    ra, rb, elapsed = asyncio.run(main())
    assert ra == rb == 42
    assert elapsed < 0.08
    assert hold.stats().executed == 1
    assert hold.stats().in_progress_waits == 1


def test_fifty_concurrent_coroutines_run_the_side_effect_once(
    real_store: IdempotencyStore,
) -> None:
    calls: list[int] = []

    @idempotent_tool(real_store, name="g50", wait_timeout=10.0)
    async def charge(order: str) -> dict[str, Any]:
        calls.append(1)
        await asyncio.sleep(0.05)
        return {"order": order, "charged": True}

    async def main() -> list[dict[str, Any]]:
        return await asyncio.gather(*(charge("o-1") for _ in range(50)))

    results = asyncio.run(main())
    assert len(calls) == 1
    assert all(r == {"order": "o-1", "charged": True} for r in results)
    assert charge.stats().executed == 1
    assert charge.stats().replayed == 49


# --- sessions -------------------------------------------------------------------


def test_one_session_object_shared_by_concurrent_tasks() -> None:
    session = IdempotencySession("shared")

    async def worker(delay: float) -> IdempotencySession | None:
        async with session:
            await asyncio.sleep(delay)
            inner = current_session()
        assert current_session() is None
        return inner

    async def main() -> list[IdempotencySession | None]:
        return list(await asyncio.gather(worker(0.02), worker(0.04), worker(0.01)))

    assert asyncio.run(main()) == [session, session, session]
    assert current_session() is None


def test_one_session_object_shared_by_threads() -> None:
    session = IdempotencySession("shared-threads")
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker(i: int) -> None:
        try:
            with session:
                barrier.wait()
                time.sleep(0.001 * (8 - i))
                assert current_session() is session
            assert current_session() is None
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_nested_sessions_are_isolated_across_tasks() -> None:
    store = MemoryStore()
    calls: list[str] = []

    @idempotent_tool(store, name="send")
    async def send(to: str) -> str:
        calls.append(f"{current_session()!r}:{to}")
        await asyncio.sleep(0.01)
        return to

    async def agent(run: str) -> list[str | None]:
        seen: list[str | None] = []
        async with IdempotencySession(run, store):
            await send("bob")
            await send("bob")
            async with IdempotencySession(f"{run}/child", store):
                await send("bob")
                child = asyncio.create_task(send("bob"))
                await child
                s = current_session()
                seen.append(s.session_id if s else None)
            s = current_session()
            seen.append(s.session_id if s else None)
        return seen

    async def main() -> list[list[str | None]]:
        return await asyncio.gather(*(agent(f"run-{i}") for i in range(5)))

    seen = asyncio.run(main())
    assert seen == [[f"run-{i}/child", f"run-{i}"] for i in range(5)]
    # one execution per session: 5 runs + 5 child sessions
    assert len(calls) == 10
    assert len(set(calls)) == 10


def test_exiting_sessions_out_of_order_is_an_error() -> None:
    a = IdempotencySession("a")
    b = IdempotencySession("b")
    a.__enter__()
    b.__enter__()
    with pytest.raises(RuntimeError, match="order"):
        a.__exit__(None, None, None)
    b.__exit__(None, None, None)
    a.__exit__(None, None, None)
    assert current_session() is None


# --- falsy results -------------------------------------------------------------


@pytest.mark.parametrize("value", [None, False, 0, 0.0, "", [], {}])
def test_falsy_results_are_replayed_without_re_execution(
    real_store: IdempotencyStore, value: Any
) -> None:
    calls: list[int] = []

    @idempotent_tool(real_store, name=f"falsy-{type(value).__name__}")
    def tool() -> Any:
        calls.append(1)
        return value

    assert tool() == value
    for _ in range(3):
        again = tool()
        assert again == value
        assert type(again) is type(value)
    assert len(calls) == 1


def test_falsy_results_are_replayed_from_a_cassette(tmp_path: Path) -> None:
    path = tmp_path / "falsy.json"
    values: list[Any] = [None, False, 0, "", [], {}]
    rec = CassetteStore(path, mode="record")

    @idempotent_tool(rec, name="falsy")
    def tool(i: int) -> Any:
        return values[i]

    assert [tool(i) for i in range(len(values))] == values

    rep = CassetteStore(path, mode="replay")

    @idempotent_tool(rep, name="falsy")
    def poisoned(i: int) -> Any:
        raise AssertionError("must not run in replay")

    assert [poisoned(i) for i in range(len(values))] == values


# --- cache mutation isolation ---------------------------------------------------


def test_memory_store_results_are_isolated_from_caller_mutation() -> None:
    calls: list[int] = []

    @idempotent_tool(MemoryStore(), name="items")
    def items() -> dict[str, list[int]]:
        calls.append(1)
        return {"items": [1, 2]}

    first = items()
    first["items"].append(999)
    second = items()
    assert second == {"items": [1, 2]}
    second["items"].append(7)
    assert items() == {"items": [1, 2]}
    assert len(calls) == 1


def test_memory_store_falls_back_to_reference_for_uncopyable_results() -> None:
    lock = threading.Lock()

    @idempotent_tool(MemoryStore(), name="lock")
    def get_lock() -> Any:
        return {"lock": lock}

    assert get_lock()["lock"] is lock
    assert get_lock()["lock"] is lock


def test_cassette_replay_results_are_isolated_from_caller_mutation(tmp_path: Path) -> None:
    path = tmp_path / "c.json"

    @idempotent_tool(CassetteStore(path, mode="record"), name="items")
    def items() -> dict[str, list[int]]:
        return {"items": [1, 2]}

    items()

    @idempotent_tool(CassetteStore(path, mode="replay"), name="items")
    def replayed() -> dict[str, list[int]]:
        raise AssertionError("must not run")

    replayed()["items"].append(999)
    assert replayed() == {"items": [1, 2]}


# --- ignore_args reaches **kwargs ------------------------------------------------


def test_ignore_args_applies_to_var_keyword_arguments() -> None:
    calls: list[int] = []

    @idempotent_tool(MemoryStore(), ignore_args=("trace_id",))
    def send(to: str, **meta: Any) -> str:
        calls.append(1)
        return to

    send("bob", trace_id="t1", priority=1)
    send("bob", trace_id="t2", priority=1)
    assert len(calls) == 1
    send("bob", trace_id="t3", priority=2)
    assert len(calls) == 2


def test_var_keyword_key_matches_explicit_keyword() -> None:
    @idempotent_tool(MemoryStore(), name="same")
    def a(x: int, **kw: Any) -> int:
        return x

    @idempotent_tool(MemoryStore(), name="same")
    def b(x: int, y: int = 0) -> int:
        return x

    assert a.key_for(1, y=2) == b.key_for(1, y=2)
    assert a.key_for(1, y=2) != a.key_for(1, y=3)


# --- result fidelity: dict order survives persistent stores --------------------------


def test_replayed_results_keep_the_tool_dict_order(tmp_path: Path) -> None:
    def make() -> dict[str, Any]:
        return {"zeta": 1, "alpha": {"y": 2, "b": 3}, "mid": [{"k2": 1, "k1": 2}]}

    expected = json.dumps(make())
    with SQLiteStore(tmp_path / "order.db") as store:
        tool = idempotent_tool(store, name="order")(make)
        assert json.dumps(tool()) == expected
        assert json.dumps(tool()) == expected
    path = tmp_path / "order.json"
    idempotent_tool(CassetteStore(path, mode="record"), name="order")(make)()
    replay = idempotent_tool(CassetteStore(path, mode="replay"), name="order")(make)
    assert json.dumps(replay()) == expected


def test_lone_surrogate_results_round_trip(tmp_path: Path) -> None:
    value = {"text": "bad \ud800 surrogate", "emoji": "\U0001f600"}
    with SQLiteStore(tmp_path / "s.db") as store:
        tool = idempotent_tool(store, name="sur")(lambda: value)
        assert tool() == value
        assert tool() == value
    path = tmp_path / "s.json"
    idempotent_tool(CassetteStore(path, mode="record"), name="sur")(lambda: value)()
    replay = idempotent_tool(CassetteStore(path, mode="replay"), name="sur")(lambda: None)
    assert replay() == value


# --- sync callables that hand back lazy objects ---------------------------------------


def test_sync_tool_returning_a_coroutine_is_rejected_not_cached() -> None:
    calls: list[int] = []

    async def really_send(to: str) -> str:
        calls.append(1)
        return to

    def send(to: str) -> Any:  # a sync wrapper that returns an un-awaited coroutine
        return really_send(to)

    tool = idempotent_tool(MemoryStore(), name="lazy")(send)
    with pytest.raises(TypeError, match="awaitable"):
        tool("bob")
    with pytest.raises(TypeError, match="awaitable"):
        tool("bob")  # nothing was cached as "completed"
    assert calls == []  # the coroutine was closed, never half-run


def test_sync_tool_returning_a_generator_is_rejected_not_cached() -> None:
    def rows(n: int) -> Any:
        yield from range(n)

    tool = idempotent_tool(MemoryStore(), name="gen")(rows)
    with pytest.raises(TypeError, match="generator"):
        tool(3)
    with pytest.raises(TypeError, match="generator"):
        tool(3)


def test_guard_acall_awaits_a_sync_wrapper_returning_a_coroutine() -> None:
    from tool_once import IdempotencyGuard

    calls: list[int] = []

    async def really_send(to: str) -> str:
        calls.append(1)
        return to

    guard: IdempotencyGuard[[str], Any] = IdempotencyGuard(
        lambda to: really_send(to), MemoryStore(), name="lazy-ok"
    )

    async def main() -> list[Any]:
        return [await guard.acall("bob"), await guard.acall("bob")]

    assert asyncio.run(main()) == ["bob", "bob"]
    assert calls == [1]


def test_memory_store_copies_nested_and_cyclic_results_safely() -> None:
    cyclic: list[Any] = [1]
    cyclic.append(cyclic)
    deep: Any = 0
    for _ in range(200):
        deep = [deep]
    store = MemoryStore()

    @idempotent_tool(store, name="weird")
    def weird(kind: str) -> Any:
        return {"cyclic": cyclic, "deep": deep, "tuple": (1, [2]), "set": {3}}[kind]

    for kind in ("cyclic", "deep", "tuple", "set"):
        first = weird(kind)
        again = weird(kind)
        assert again is not first or kind == "set"
    again_cyclic = weird("cyclic")
    assert again_cyclic[1] is again_cyclic  # cycle preserved by the deepcopy fallback
    t = weird("tuple")
    t[1].append(99)
    assert weird("tuple") == (1, [2])
