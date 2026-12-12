from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from tool_once import (
    CassetteStore,
    IdempotencySession,
    ReplayMissError,
    idempotent_tool,
)
from tool_once.stores import CachedError


def build_tools(store: CassetteStore, *, poisoned: bool) -> dict[str, Any]:
    executed: list[str] = []

    def guard(name: str) -> None:
        executed.append(name)
        if poisoned:
            raise AssertionError(f"side effect {name} must never run in replay mode")

    @idempotent_tool(store, name="search_docs")
    def search_docs(query: str) -> list[str]:
        guard("search_docs")
        return [f"doc:{query}"]

    @idempotent_tool(store, name="create_ticket", cache_exceptions=(PermissionError,))
    def create_ticket(title: str, api_token: str) -> dict[str, Any]:
        guard("create_ticket")
        if title == "forbidden":
            raise PermissionError("project is read-only")
        return {"id": "T-1", "title": title}

    @idempotent_tool(store, name="send_email")
    async def send_email(to: str, body: str) -> str:
        guard("send_email")
        await asyncio.sleep(0)
        return f"sent:{to}"

    return {
        "search_docs": search_docs,
        "create_ticket": create_ticket,
        "send_email": send_email,
        "executed": executed,
    }


SECRET = "ghp_SECRET_TOKEN_123"


def agent_run(tools: dict[str, Any]) -> list[Any]:
    out: list[Any] = []
    with IdempotencySession("run-42"):
        out.append(tools["search_docs"]("refund policy"))
        out.append(tools["create_ticket"]("Refund #9", api_token=SECRET))
        out.append(tools["create_ticket"]("Refund #9", api_token=SECRET))  # agent retry
        try:
            tools["create_ticket"]("forbidden", api_token=SECRET)
        except PermissionError as exc:
            out.append(f"error:{exc}")
        out.append(asyncio.run(tools["send_email"]("a@x.io", "done")))
    return out


def test_record_then_replay_never_runs_side_effects(tmp_path: Path) -> None:
    cassette = tmp_path / "cassettes" / "refund.json"

    recorder = build_tools(CassetteStore(cassette, mode="record"), poisoned=False)
    recorded = agent_run(recorder)
    assert recorder["executed"] == ["search_docs", "create_ticket", "create_ticket", "send_email"]

    data = json.loads(cassette.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert [e["tool_name"] for e in data["entries"]] == [
        "search_docs",
        "create_ticket",
        "create_ticket",
        "send_email",
    ]
    assert SECRET not in cassette.read_text(encoding="utf-8")

    replayer = build_tools(CassetteStore(cassette, mode="replay"), poisoned=True)
    replayed = agent_run(replayer)
    assert replayer["executed"] == []
    assert replayed == recorded
    assert replayed[1] == {"id": "T-1", "title": "Refund #9"}
    assert replayed[3] == "error:project is read-only"


def test_replay_miss_on_unrecorded_call(tmp_path: Path) -> None:
    cassette = tmp_path / "c.json"
    agent_run(build_tools(CassetteStore(cassette, mode="record"), poisoned=False))

    tools = build_tools(CassetteStore(cassette, mode="replay"), poisoned=True)
    with IdempotencySession("run-42"), pytest.raises(ReplayMissError) as info:
        tools["create_ticket"]("A different ticket", api_token=SECRET)
    assert info.value.tool_name == "create_ticket"
    assert SECRET not in str(info.value)
    assert tools["executed"] == []


def test_replay_is_session_scoped(tmp_path: Path) -> None:
    cassette = tmp_path / "c.json"
    agent_run(build_tools(CassetteStore(cassette, mode="record"), poisoned=False))
    tools = build_tools(CassetteStore(cassette, mode="replay"), poisoned=True)
    with IdempotencySession("another-run"), pytest.raises(ReplayMissError):
        tools["search_docs"]("refund policy")


def test_replay_mode_rejects_writes(tmp_path: Path) -> None:
    cassette = tmp_path / "c.json"
    agent_run(build_tools(CassetteStore(cassette, mode="record"), poisoned=False))
    store = CassetteStore(cassette, mode="replay")
    with pytest.raises(RuntimeError):
        store.complete("k", "t", 1)
    with pytest.raises(RuntimeError):
        store.fail("k", "t", CachedError("builtins.ValueError", "x"))


def test_bad_cassette_version(tmp_path: Path) -> None:
    cassette = tmp_path / "c.json"
    cassette.write_text('{"version": 99, "entries": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        CassetteStore(cassette, mode="replay")


def test_bad_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        CassetteStore(tmp_path / "c.json", mode="live")  # type: ignore[arg-type]


def test_record_rejects_non_json_result_and_releases(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path / "c.json", mode="record")
    calls: list[int] = []

    @idempotent_tool(store)
    def tool(x: int) -> object:
        calls.append(x)
        return object()

    with pytest.raises(TypeError, match="JSON"):
        tool(1)
    with pytest.raises(TypeError):
        tool(1)
    assert calls == [1, 1]
