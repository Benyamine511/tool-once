from __future__ import annotations

import asyncio
import inspect
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import FakeClock
from tool_once import (
    CachedToolError,
    DuplicateLoopError,
    DuplicateToolCallError,
    IdempotencyGuard,
    IdempotencySession,
    MemoryStore,
    SQLiteStore,
    ToolCallInProgressError,
    ToolStats,
    current_session,
    idempotent_tool,
)


class Counter:
    def __init__(self) -> None:
        self.n = 0
        self.lock = threading.Lock()

    def bump(self) -> int:
        with self.lock:
            self.n += 1
            return self.n


# --- basic sync ---------------------------------------------------------------


def test_sync_dedup_returns_first_result() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore())
    def send_email(to: str, body: str) -> dict[str, Any]:
        return {"message_id": calls.bump(), "to": to}

    first = send_email("a@x.io", "hi")
    second = send_email("a@x.io", "hi")
    assert calls.n == 1
    assert first == second == {"message_id": 1, "to": "a@x.io"}
    assert send_email.stats() == ToolStats(executed=1, replayed=1)


def test_different_args_execute_separately() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore())
    def create_ticket(title: str) -> int:
        return calls.bump()

    assert create_ticket("a") == 1
    assert create_ticket("b") == 2
    assert create_ticket("a") == 1


def test_positional_and_keyword_calls_share_a_key() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore())
    def charge(customer: str, amount: int, currency: str = "EUR") -> int:
        return calls.bump()

    charge("c1", 10)
    charge(customer="c1", amount=10)
    charge("c1", amount=10, currency="EUR")
    assert calls.n == 1
    charge("c1", 10, "USD")
    assert calls.n == 2


def test_bare_decorator() -> None:
    calls = Counter()

    @idempotent_tool
    def tool(x: int) -> int:
        calls.bump()
        return x * 2

    assert tool(2) == tool(2) == 4
    assert calls.n == 1


def test_metadata_and_signature_preserved() -> None:
    @idempotent_tool()
    def tool(city: str, days: int = 3) -> str:
        """Forecast for a city."""
        return city

    assert tool.__name__ == "tool"
    assert tool.__doc__ == "Forecast for a city."
    assert str(inspect.signature(tool)) == "(city: 'str', days: 'int' = 3) -> 'str'"
    assert not inspect.iscoroutinefunction(tool)


def test_name_override_shares_key_across_functions() -> None:
    store = MemoryStore()
    calls = Counter()

    @idempotent_tool(store, name="payments.charge")
    def v1(amount: int) -> int:
        return calls.bump()

    @idempotent_tool(store, name="payments.charge")
    def v2(amount: int) -> int:
        return calls.bump()

    assert v1(5) == v2(5) == 1


def test_ignore_args_and_key_fn() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore(), ignore_args=("request_id",))
    def notify(user: str, request_id: str) -> int:
        return calls.bump()

    assert notify("u", "r1") == notify("u", request_id="r2") == 1

    @idempotent_tool(MemoryStore(), key_fn=lambda order_id, **_: order_id)
    def refund(order_id: str, reason: str = "") -> int:
        return calls.bump()

    assert refund("o-1", reason="late") == refund("o-1", reason="broken") == 2


def test_method_with_ignored_self() -> None:
    class Mailer:
        def __init__(self) -> None:
            self.sent = 0

        @idempotent_tool(MemoryStore(), ignore_args=("self",))
        def send(self, to: str) -> int:
            self.sent += 1
            return self.sent

    m = Mailer()
    assert m.send("a") == m.send("a") == 1  # type: ignore[call-arg, arg-type]


def test_bind_error_does_not_execute() -> None:
    calls = Counter()

    @idempotent_tool()
    def tool(x: int) -> int:
        return calls.bump()

    with pytest.raises(TypeError):
        tool(1, 2)  # type: ignore[call-arg]
    assert calls.n == 0


# --- TTL ----------------------------------------------------------------------


def test_ttl_expiration_allows_re_execution() -> None:
    clock = FakeClock()
    calls = Counter()

    @idempotent_tool(MemoryStore(clock=clock), ttl=30.0)
    def poll(x: int) -> int:
        return calls.bump()

    assert poll(1) == 1
    clock.advance(29.0)
    assert poll(1) == 1
    clock.advance(2.0)
    assert poll(1) == 2


def test_session_default_ttl() -> None:
    clock = FakeClock()
    calls = Counter()

    @idempotent_tool()
    def poll(x: int) -> int:
        return calls.bump()

    with IdempotencySession("s", MemoryStore(clock=clock), default_ttl=10.0):
        poll(1)
        clock.advance(11.0)
        poll(1)
    assert calls.n == 2


# --- on_duplicate / loop breaker ----------------------------------------------


def test_on_duplicate_raise() -> None:
    @idempotent_tool(MemoryStore(), on_duplicate="raise")
    def pay(amount: int) -> str:
        return "paid"

    assert pay(10) == "paid"
    with pytest.raises(DuplicateToolCallError) as info:
        pay(10)
    assert info.value.tool_name.endswith("pay")


def test_loop_breaker_raises_after_max_duplicates_without_leaking_args() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore(), max_duplicates=2)
    def call_api(api_key: str, query: str) -> int:
        return calls.bump()

    secret = "sk-very-secret-value"
    for _ in range(3):  # 1 execution + 2 tolerated duplicates
        call_api(secret, "q")
    with pytest.raises(DuplicateLoopError) as info:
        call_api(secret, "q")
    err = info.value
    assert err.duplicate_count == 3
    assert err.max_duplicates == 2
    assert secret not in str(err)
    assert secret not in repr(err.__reduce__())
    assert len(err.key_prefix) == 12
    assert calls.n == 1
    assert call_api.stats() == ToolStats(executed=1, replayed=2, loop_breaks=1)


def test_session_level_max_duplicates() -> None:
    @idempotent_tool()
    def search(q: str) -> str:
        return q

    session = IdempotencySession("agent-1", max_duplicates=1)
    with session:
        search("x")
        search("x")
        with pytest.raises(DuplicateLoopError):
            search("x")
    assert session.stats().loop_breaks == 1


# --- failures -----------------------------------------------------------------


def test_transient_error_does_not_poison_cache() -> None:
    attempts = Counter()

    @idempotent_tool(MemoryStore())
    def flaky(x: int) -> str:
        if attempts.bump() == 1:
            raise ConnectionError("network blip")
        return "ok"

    with pytest.raises(ConnectionError):
        flaky(1)
    assert flaky(1) == "ok"
    assert flaky(1) == "ok"
    assert attempts.n == 2
    assert flaky.stats() == ToolStats(executed=1, replayed=1, failed=1)


def test_cached_exception_is_replayed_without_execution() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore(), cache_exceptions=(ValueError,))
    def validate(card: str) -> str:
        calls.bump()
        raise ValueError("card declined")

    for _ in range(3):
        with pytest.raises(ValueError, match="card declined"):
            validate("4242")
    assert calls.n == 1


def test_cached_exception_subclass_round_trips_through_sqlite(tmp_path: Path) -> None:
    class Declined(ValueError):
        pass

    path = tmp_path / "e.db"
    calls = Counter()

    def make(store: SQLiteStore) -> Any:
        @idempotent_tool(store, name="pay", cache_exceptions=(ValueError,))
        def pay(amount: int) -> str:
            calls.bump()
            raise Declined("insufficient funds")

        return pay

    # Two separate stores on the same file, like two processes: both must be closed.
    with SQLiteStore(path) as first, SQLiteStore(path) as second:
        with pytest.raises(Declined):
            make(first)(5)
        with pytest.raises(Declined, match="insufficient funds"):
            make(second)(5)
    assert calls.n == 1


def test_unresolvable_cached_exception_becomes_cached_tool_error() -> None:
    store = MemoryStore()

    @idempotent_tool(store, name="t", cache_exceptions=(KeyError,))
    def a(x: int) -> int:
        raise KeyError("missing")

    @idempotent_tool(store, name="t")
    def b(x: int) -> int:
        return 1

    with pytest.raises(KeyError):
        a(1)
    with pytest.raises(CachedToolError, match="KeyError"):
        b(1)


def test_in_progress_timeout() -> None:
    started = threading.Event()
    release = threading.Event()

    @idempotent_tool(MemoryStore(), wait_timeout=0.05)
    def slow(x: int) -> int:
        started.set()
        release.wait(5)
        return x

    t = threading.Thread(target=slow, args=(1,))
    t.start()
    started.wait(5)
    try:
        with pytest.raises(ToolCallInProgressError):
            slow(1)
    finally:
        release.set()
        t.join()
    assert slow(1) == 1


# --- async --------------------------------------------------------------------


def test_async_dedup_and_coroutine_detection() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore())
    async def fetch(url: str) -> str:
        await asyncio.sleep(0)
        return f"{url}#{calls.bump()}"

    assert inspect.iscoroutinefunction(fetch)

    async def main() -> tuple[str, str]:
        return await fetch("u"), await fetch("u")

    a, b = asyncio.run(main())
    assert a == b == "u#1"


def test_async_transient_error_and_cached_error() -> None:
    attempts = Counter()

    @idempotent_tool(MemoryStore(), cache_exceptions=(PermissionError,))
    async def act(kind: str) -> str:
        n = attempts.bump()
        if kind == "transient" and n == 1:
            raise TimeoutError("slow")
        if kind == "denied":
            raise PermissionError("nope")
        return "ok"

    async def main() -> None:
        with pytest.raises(TimeoutError):
            await act("transient")
        assert await act("transient") == "ok"
        for _ in range(2):
            with pytest.raises(PermissionError):
                await act("denied")

    asyncio.run(main())
    assert attempts.n == 3


def test_async_cancellation_releases_lock() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore())
    async def slow(x: int) -> int:
        n = calls.bump()
        if n == 1:
            await asyncio.sleep(10)
        return n

    async def main() -> int:
        task = asyncio.create_task(slow(1))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return await slow(1)

    assert asyncio.run(main()) == 2


def test_async_in_progress_timeout() -> None:
    @idempotent_tool(MemoryStore(), wait_timeout=0.05)
    async def slow(x: int) -> int:
        await asyncio.sleep(0.5)
        return x

    async def main() -> None:
        t = asyncio.create_task(slow(1))
        await asyncio.sleep(0.01)
        with pytest.raises(ToolCallInProgressError):
            await slow(1)
        assert await t == 1

    asyncio.run(main())


# --- concurrency --------------------------------------------------------------


def test_20_threads_execute_side_effect_exactly_once() -> None:
    calls = Counter()
    n = 20
    barrier = threading.Barrier(n)

    @idempotent_tool(MemoryStore())
    def create_order(sku: str, qty: int) -> dict[str, Any]:
        time.sleep(0.05)
        return {"order": calls.bump(), "sku": sku}

    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        r = create_order("sku-1", 2)
        with lock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls.n == 1
    assert len(results) == n
    assert all(r == {"order": 1, "sku": "sku-1"} for r in results)
    stats = create_order.stats()
    assert stats.executed == 1
    assert stats.replayed == n - 1
    assert stats.in_progress_waits >= 1


def test_20_threads_with_sqlite_store(tmp_path: Path) -> None:
    calls = Counter()
    n = 20
    barrier = threading.Barrier(n)
    store = SQLiteStore(tmp_path / "race.db")

    @idempotent_tool(store)
    def create_order(sku: str) -> int:
        time.sleep(0.02)
        return calls.bump()

    results: list[int] = []

    def worker() -> None:
        barrier.wait()
        results.append(create_order("sku"))

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    store.close()
    assert calls.n == 1
    assert results == [1] * n


def test_20_coroutines_execute_side_effect_exactly_once() -> None:
    calls = Counter()

    @idempotent_tool(MemoryStore())
    async def create_order(sku: str) -> int:
        await asyncio.sleep(0.05)
        return calls.bump()

    async def main() -> list[int]:
        return list(await asyncio.gather(*(create_order("sku") for _ in range(20))))

    results = asyncio.run(main())
    assert calls.n == 1
    assert results == [1] * 20
    assert create_order.stats().executed == 1
    assert create_order.stats().replayed == 19


# --- sessions -----------------------------------------------------------------


def test_sessions_are_isolated_across_threads() -> None:
    calls = Counter()
    store = MemoryStore()

    @idempotent_tool()
    def book(room: str) -> int:
        time.sleep(0.02)
        return calls.bump()

    results: dict[str, list[int]] = {"a": [], "b": []}

    def agent(sid: str) -> None:
        with IdempotencySession(sid, store):
            results[sid].append(book("r1"))
            results[sid].append(book("r1"))

    threads = [threading.Thread(target=agent, args=(sid,)) for sid in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls.n == 2
    assert results["a"][0] == results["a"][1]
    assert results["b"][0] == results["b"][1]
    assert results["a"][0] != results["b"][0]


def test_sessions_are_isolated_across_async_tasks() -> None:
    calls = Counter()
    store = MemoryStore()

    @idempotent_tool()
    async def book(room: str) -> int:
        await asyncio.sleep(0.01)
        return calls.bump()

    async def agent(sid: str) -> tuple[int, int, ToolStats]:
        async with IdempotencySession(sid, store) as session:
            assert current_session() is session
            a = await book("r1")
            b = await book("r1")
            return a, b, session.stats()

    async def main() -> list[tuple[int, int, ToolStats]]:
        return list(await asyncio.gather(agent("a"), agent("b")))

    out = asyncio.run(main())
    assert calls.n == 2
    for a, b, stats in out:
        assert a == b
        assert stats == ToolStats(executed=1, replayed=1)


def test_session_context_is_restored() -> None:
    assert current_session() is None
    outer = IdempotencySession("outer")
    inner = IdempotencySession("inner")
    with outer:
        assert current_session() is outer
        with inner:
            assert current_session() is inner
        assert current_session() is outer
    assert current_session() is None


def test_explicit_session_parameter_wins() -> None:
    pinned = IdempotencySession("pinned")
    calls = Counter()

    @idempotent_tool(session=pinned)
    def tool(x: int) -> int:
        return calls.bump()

    with IdempotencySession("a"):
        tool(1)
    with IdempotencySession("b"):
        tool(1)
    assert calls.n == 1
    assert pinned.stats() == ToolStats(executed=1, replayed=1)


def test_stats_as_dict() -> None:
    assert ToolStats(executed=2).as_dict() == {
        "executed": 2,
        "replayed": 0,
        "in_progress_waits": 0,
        "loop_breaks": 0,
        "failed": 0,
    }


# --- programmatic guard ---------------------------------------------------------


def test_idempotency_guard_wraps_dynamic_handlers() -> None:
    calls = Counter()

    def handler(**arguments: Any) -> dict[str, Any]:  # e.g. an MCP / OpenAI tool handler
        calls.bump()
        return {"ok": True, **arguments}

    guard = IdempotencyGuard(handler, name="mcp.create_issue", store=MemoryStore())
    tool_call_args = {"title": "Bug", "labels": ["p1"]}
    assert guard(**tool_call_args) == guard(**dict(reversed(list(tool_call_args.items()))))
    assert calls.n == 1
    assert guard.name == "mcp.create_issue"
    assert guard.stats().replayed == 1
    assert guard.key_for(**tool_call_args) == guard.key_for(labels=["p1"], title="Bug")


def test_idempotency_guard_async_handler() -> None:
    calls = Counter()

    async def handler(query: str) -> int:
        return calls.bump()

    guard = IdempotencyGuard(handler, name="search")
    assert guard.is_async

    async def main() -> tuple[int, int]:
        return await guard.acall("x"), await guard("x")

    assert asyncio.run(main()) == (1, 1)
