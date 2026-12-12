"""A realistic agent workflow with retries, LLM duplicate loops and per-attempt trace ids."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest

from tool_once import (
    DuplicateLoopError,
    IdempotencySession,
    MemoryStore,
    SQLiteStore,
    idempotent_tool,
)


class SideEffects:
    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []

    def count(self, kind: str) -> int:
        return sum(1 for k, _ in self.log if k == kind)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_agent_workflow_has_zero_duplicate_side_effects(tmp_path: Path, backend: str) -> None:
    store: Any = MemoryStore() if backend == "memory" else SQLiteStore(tmp_path / "wf.db")
    try:
        fx = SideEffects()
        trace = (f"trace-{i}" for i in itertools.count())
        flaky = {"send_email": 2, "charge_card": 1}  # transient failures to inject

        def maybe_fail(tool: str) -> None:
            if flaky.get(tool, 0) > 0:
                flaky[tool] -= 1
                raise TimeoutError(f"{tool} upstream timeout")

        @idempotent_tool(store, name="plan")
        def plan(goal: str) -> list[str]:
            fx.log.append(("plan", goal))
            return ["send_email", "create_ticket", "charge_card"]

        @idempotent_tool(store, name="send_email", ignore_args=("trace_id",))
        def send_email(to: str, subject: str, trace_id: str) -> dict[str, str]:
            maybe_fail("send_email")
            fx.log.append(("send_email", to))
            return {"message_id": f"m-{to}"}

        @idempotent_tool(store, name="create_ticket", ignore_args=("trace_id",), max_duplicates=3)
        def create_ticket(title: str, trace_id: str) -> dict[str, str]:
            fx.log.append(("create_ticket", title))
            return {"ticket": "T-1"}

        @idempotent_tool(store, name="charge_card", ignore_args=("trace_id",))
        def charge_card(order: str, cents: int, trace_id: str) -> dict[str, Any]:
            maybe_fail("charge_card")
            fx.log.append(("charge_card", (order, cents)))
            return {"charged": cents}

        def with_retries(fn: Any, *args: Any, attempts: int = 4) -> Any:
            for attempt in range(attempts):
                try:
                    return fn(*args, trace_id=next(trace))
                except TimeoutError:
                    if attempt == attempts - 1:
                        raise
            raise AssertionError("unreachable")  # pragma: no cover

        with IdempotencySession("run-1", store) as session:
            steps = plan("refund customer 42")
            assert plan("refund customer 42") == steps  # LLM re-plans identically
            assert with_retries(send_email, "c42@example.com", "Your refund") == {
                "message_id": "m-c42@example.com"
            }
            # the LLM forgets it already sent the email and calls it again, new trace id
            assert with_retries(send_email, "c42@example.com", "Your refund") == {
                "message_id": "m-c42@example.com"
            }
            assert with_retries(create_ticket, "Refund 42") == {"ticket": "T-1"}
            assert with_retries(charge_card, "o-42", 1999) == {"charged": 1999}
            assert with_retries(charge_card, "o-42", 1999) == {"charged": 1999}
            # the agent gets stuck re-creating the same ticket in a loop
            for _ in range(3):  # 3 tolerated duplicates after the original
                assert with_retries(create_ticket, "Refund 42") == {"ticket": "T-1"}
            with pytest.raises(DuplicateLoopError):
                with_retries(create_ticket, "Refund 42")  # the 4th duplicate breaks the loop
            stats = session.stats()

        assert fx.count("plan") == 1
        assert fx.count("send_email") == 1
        assert fx.count("create_ticket") == 1
        assert fx.count("charge_card") == 1
        assert stats.failed == 3  # 2 email timeouts + 1 charge timeout, all retried cleanly
        assert stats.loop_breaks == 1

        # a new conversation is a new scope: the same email is legitimately sent again
        with IdempotencySession("run-2", store):
            with_retries(send_email, "c42@example.com", "Your refund")
        assert fx.count("send_email") == 2
    finally:
        if isinstance(store, SQLiteStore):
            store.close()
