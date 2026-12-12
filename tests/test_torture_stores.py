"""Adversarial store tests: corruption, injection, secrets, memory bounds, big cassettes."""

from __future__ import annotations

import gc
import json
import pickle
import sqlite3
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from tool_once import (
    CassetteStore,
    DuplicateLoopError,
    DuplicateToolCallError,
    IdempotencySession,
    MemoryStore,
    ReplayMissError,
    SQLiteStore,
    ToolCallInProgressError,
    ToolOnceError,
    idempotent_tool,
)

# --- corrupted files ------------------------------------------------------------


def test_corrupted_sqlite_file_raises_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "garbage.db"
    path.write_bytes(b"this is definitely not sqlite" * 200)
    with pytest.raises(sqlite3.DatabaseError, match=r"tool-once: .*not a usable SQLite database"):
        SQLiteStore(path, busy_timeout=1.0)


def test_sqlite_path_that_is_a_directory_raises_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.DatabaseError, match="tool-once"):
        SQLiteStore(tmp_path, busy_timeout=1.0)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{not json",
        "[]",
        "null",
        '{"entries": []}',
        '{"version": 99, "entries": []}',
        '{"version": 1}',
        '{"version": 1, "entries": {}}',
        '{"version": 1, "entries": [42]}',
        '{"version": 1, "entries": [{"key": "k"}]}',
        '{"version": 1, "entries": [{"key": "k", "tool_name": "t", "session_id": "s",'
        ' "status": "exploded"}]}',
        '{"version": 1, "entries": [{"key": "k", "tool_name": "t", "session_id": "s",'
        ' "status": "failed", "error": "boom"}]}',
    ],
)
def test_corrupted_cassette_raises_value_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="tool-once: invalid cassette"):
        CassetteStore(path, mode="replay")


def test_binary_garbage_cassette_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "bin.json"
    path.write_bytes(b"\xff\xfe\x00garbage\x80")
    with pytest.raises(ValueError, match="tool-once: invalid cassette"):
        CassetteStore(path, mode="replay")


# --- malicious identifiers --------------------------------------------------------

EVIL = [
    "'; DROP TABLE tool_once_records; --",
    "'; DROP TABLE tool_calls; --",
    "x\x00y",
    "\U0001f4a3\u202e\u200b\u00e9",
    "\ud800lone-surrogate",
    "a" * 10_000,
    "",
]


@pytest.mark.parametrize("evil", EVIL)
def test_sqlite_survives_malicious_session_and_tool_names(tmp_path: Path, evil: str) -> None:
    db = tmp_path / "evil.db"
    calls: list[int] = []
    with SQLiteStore(db) as store:

        @idempotent_tool(store, name=evil or "empty-name")
        def tool(arg: str) -> dict[str, str]:
            calls.append(1)
            return {"echo": arg}

        with IdempotencySession(evil or "s", store):
            assert tool(evil) == {"echo": evil}
            assert tool(evil) == {"echo": evil}
        assert len(calls) == 1
    con = sqlite3.connect(db)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        count = con.execute("SELECT COUNT(*) FROM tool_once_records").fetchone()[0]
    finally:
        con.close()
    assert tables == {"tool_once_records"}
    assert count == 1


@pytest.mark.parametrize("evil", EVIL)
def test_cassette_survives_malicious_identifiers(tmp_path: Path, evil: str) -> None:
    path = tmp_path / "evil.json"

    @idempotent_tool(CassetteStore(path, mode="record"), name=evil or "n")
    def tool(arg: str) -> str:
        return arg

    with IdempotencySession(evil or "s"):
        assert tool(evil) == evil

    @idempotent_tool(CassetteStore(path, mode="replay"), name=evil or "n")
    def replay(arg: str) -> str:
        raise AssertionError("must not run")

    with IdempotencySession(evil or "s"):
        assert replay(evil) == evil


# --- secrets never leak -----------------------------------------------------------

SECRETS = ("sk-live-SUPERSECRET999", "MyP@ssw0rd!")


def _assert_clean(*texts: str) -> None:
    for text in texts:
        for secret in SECRETS:
            assert secret not in text


def _exc_texts(exc: BaseException) -> list[str]:
    return [str(exc), repr(exc), repr(exc.args), repr(pickle.loads(pickle.dumps(exc)))] + [
        repr(v) for v in vars(exc).values()
    ]


def test_secrets_never_appear_in_errors_reprs_or_files(tmp_path: Path) -> None:
    kwargs = {"api_key": SECRETS[0], "password": SECRETS[1]}
    store = SQLiteStore(tmp_path / "s.db")
    texts: list[str] = []

    @idempotent_tool(store, name="login", on_duplicate="raise")
    def login(user: str, api_key: str, password: str) -> str:
        return "token-ok"

    login("ada", **kwargs)
    with pytest.raises(DuplicateToolCallError) as dup:
        login("ada", **kwargs)
    texts += _exc_texts(dup.value)

    @idempotent_tool(store, name="loop", max_duplicates=1)
    def loop(api_key: str, password: str) -> str:
        return "x"

    loop(**kwargs)
    loop(**kwargs)
    with pytest.raises(DuplicateLoopError) as lp:
        loop(**kwargs)
    texts += _exc_texts(lp.value)

    started = threading.Event()
    release = threading.Event()

    @idempotent_tool(MemoryStore(), name="slow", wait_timeout=0.05)
    def slow(api_key: str, password: str) -> str:
        started.set()
        release.wait(5)
        return "done"

    t = threading.Thread(target=slow, kwargs=kwargs)
    t.start()
    started.wait(5)
    with pytest.raises(ToolCallInProgressError) as inprog:
        slow(**kwargs)
    release.set()
    t.join()
    texts += _exc_texts(inprog.value)

    cassette = tmp_path / "secret.json"

    @idempotent_tool(CassetteStore(cassette, mode="record"), name="pay")
    def pay(amount: int, api_key: str, password: str) -> dict[str, int]:
        return {"amount": amount}

    pay(10, **kwargs)

    @idempotent_tool(CassetteStore(cassette, mode="replay"), name="pay")
    def pay_replay(amount: int, api_key: str, password: str) -> dict[str, int]:
        raise AssertionError("must not run")

    assert pay_replay(10, **kwargs) == {"amount": 10}
    with pytest.raises(ReplayMissError) as miss:
        pay_replay(11, **kwargs)
    texts += _exc_texts(miss.value)

    class Opaque:
        def __repr__(self) -> str:
            return f"Opaque({SECRETS[0]})"

    with pytest.raises(TypeError) as bad:
        login("ada", api_key=Opaque(), password=SECRETS[1])  # type: ignore[arg-type]
    texts += _exc_texts(bad.value)

    texts += [repr(login.guard), repr(store), cassette.read_text(encoding="utf-8")]
    texts.append(json.dumps(CassetteStore(cassette, mode="replay").entries))
    store.close()
    for f in tmp_path.glob("s.db*"):
        texts.append(f.read_bytes().decode("latin-1"))
    _assert_clean(*texts)
    assert all(isinstance(e, ToolOnceError) for e in (dup.value, lp.value, inprog.value))


# --- memory bounds and scale ----------------------------------------------------------


def test_memory_store_stays_bounded_over_20k_unique_calls() -> None:
    store = MemoryStore(max_entries=500)

    @idempotent_tool(store, name="unique")
    def tool(i: int) -> dict[str, Any]:
        return {"i": i, "payload": "x" * 200}

    for i in range(2_000):  # warm-up
        tool(i)
    gc.collect()
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        for i in range(2_000, 22_000):
            tool(i)
            assert len(store) <= 500
        gc.collect()
        retained, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(store) == 500
    assert retained - base < 512 * 1024
    assert tool.stats().executed == 22_000


def test_memory_store_never_evicts_in_progress_records() -> None:
    store = MemoryStore(max_entries=2)
    rec, ok = store.acquire("held", tool_name="t", session_id="s")
    assert ok
    assert rec.token is not None
    for i in range(10):
        r, acquired = store.acquire(f"k{i}", tool_name="t", session_id="s")
        assert acquired
        assert r.token is not None
        store.complete(f"k{i}", r.token, i)
    assert store.get("held") is not None
    assert len(store) == 2


def test_cassette_with_500_calls_replays_without_execution(tmp_path: Path) -> None:
    path = tmp_path / "big.json"

    @idempotent_tool(CassetteStore(path, mode="record"), name="lookup")
    def lookup(i: int, query: str) -> dict[str, Any]:
        return {"i": i, "answer": query.upper()}

    expected = [lookup(i, f"q{i}") for i in range(500)]
    assert len(json.loads(path.read_text(encoding="utf-8"))["entries"]) == 500

    executions: list[int] = []

    @idempotent_tool(CassetteStore(path, mode="replay"), name="lookup")
    def poisoned(i: int, query: str) -> dict[str, Any]:
        executions.append(i)
        raise AssertionError("poisoned: must never run in replay")

    assert [poisoned(i, f"q{i}") for i in range(500)] == expected
    assert executions == []
    with pytest.raises(ReplayMissError):
        poisoned(7, "q7-modified")
    assert executions == []


# --- concurrent first open of a fresh database ------------------------------------------


class _LockedWalSwitch(sqlite3.Connection):
    """Simulates the SQLITE_BUSY that a concurrent switch to WAL returns without waiting."""

    failures_left = 0
    raised = 0

    def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
        if "journal_mode" in sql and _LockedWalSwitch.failures_left > 0:
            _LockedWalSwitch.failures_left -= 1
            _LockedWalSwitch.raised += 1
            raise sqlite3.OperationalError("database is locked")
        return super().execute(sql, parameters)


def _patch_connect(monkeypatch: pytest.MonkeyPatch, failures: int) -> None:
    real_connect = sqlite3.connect
    _LockedWalSwitch.failures_left = failures
    _LockedWalSwitch.raised = 0

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        return real_connect(*args, factory=_LockedWalSwitch, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)


def test_locked_wal_switch_on_first_open_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_connect(monkeypatch, failures=3)
    with SQLiteStore(tmp_path / "race.db", busy_timeout=5.0) as store:

        @idempotent_tool(store, name="t")
        def tool() -> int:
            return 1

        assert tool() == 1
    assert _LockedWalSwitch.raised == 3


def test_wal_switch_locked_past_busy_timeout_raises_operational_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_connect(monkeypatch, failures=10**9)
    t0 = time.monotonic()
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        SQLiteStore(tmp_path / "race.db", busy_timeout=0.3)
    assert time.monotonic() - t0 < 3.0
