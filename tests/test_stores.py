from __future__ import annotations

import gc
import multiprocessing as mp
import sqlite3
import threading
import time
import warnings
from pathlib import Path

import pytest

from tests.conftest import FakeClock
from tool_once.stores import (
    CachedError,
    IdempotencyStore,
    MemoryStore,
    RecordStatus,
    SQLiteStore,
)

K = "k" * 64


def acquire(store: IdempotencyStore, key: str = K) -> tuple[str | None, bool]:
    rec, acquired = store.acquire(key, tool_name="t", session_id="s")
    return rec.token, acquired


def test_first_acquire_owns_the_key(store: IdempotencyStore) -> None:
    rec, acquired = store.acquire(K, tool_name="t", session_id="s")
    assert acquired
    assert rec.status is RecordStatus.IN_PROGRESS
    assert rec.token


def test_second_acquire_sees_in_progress(store: IdempotencyStore) -> None:
    acquire(store)
    rec, acquired = store.acquire(K, tool_name="t", session_id="s")
    assert not acquired
    assert rec.status is RecordStatus.IN_PROGRESS


def test_complete_then_replay_counts_hits(store: IdempotencyStore) -> None:
    token, _ = acquire(store)
    assert token is not None
    assert store.complete(K, token, {"id": 42})
    rec, acquired = store.acquire(K, tool_name="t", session_id="s")
    assert not acquired
    assert rec.status is RecordStatus.COMPLETED
    assert rec.result == {"id": 42}
    assert rec.hits == 1
    rec2, _ = store.acquire(K, tool_name="t", session_id="s")
    assert rec2.hits == 2
    got = store.get(K)
    assert got is not None
    assert got.tool_name == "t"
    assert got.session_id == "s"


def test_complete_with_wrong_token_is_ignored(store: IdempotencyStore) -> None:
    token, _ = acquire(store)
    assert not store.complete(K, "not-the-owner", "x")
    rec = store.get(K)
    assert rec is not None
    assert rec.status is RecordStatus.IN_PROGRESS
    assert token is not None
    assert store.complete(K, token, "ok")


def test_release_frees_the_key(store: IdempotencyStore) -> None:
    token, _ = acquire(store)
    assert token is not None
    assert store.release(K, token)
    assert store.get(K) is None
    _, acquired = acquire(store)
    assert acquired


def test_fail_caches_error(store: IdempotencyStore) -> None:
    token, _ = acquire(store)
    assert token is not None
    err = CachedError(exc_type="builtins.ValueError", message="bad", args=("bad",))
    assert store.fail(K, token, err)
    rec, acquired = store.acquire(K, tool_name="t", session_id="s")
    assert not acquired
    assert rec.status is RecordStatus.FAILED
    assert rec.error == err


def test_ttl_expiry(store: IdempotencyStore, clock: FakeClock) -> None:
    token, _ = acquire(store)
    assert token is not None
    store.complete(K, token, 1, ttl=10.0)
    clock.advance(9.0)
    assert not acquire(store)[1]
    clock.advance(2.0)
    assert acquire(store)[1]


def test_no_ttl_never_expires(store: IdempotencyStore, clock: FakeClock) -> None:
    token, _ = acquire(store)
    assert token is not None
    store.complete(K, token, 1)
    clock.advance(10**9)
    assert not acquire(store)[1]


def test_stale_in_progress_is_taken_over(store: IdempotencyStore, clock: FakeClock) -> None:
    old_token, _ = acquire(store)
    clock.advance(4.0)
    assert not acquire(store)[1]
    clock.advance(2.0)
    new_token, acquired = acquire(store)
    assert acquired
    assert new_token != old_token
    assert old_token is not None
    assert not store.complete(K, old_token, "late")
    assert new_token is not None
    assert store.complete(K, new_token, "fresh")
    rec = store.get(K)
    assert rec is not None
    assert rec.result == "fresh"


def test_wait_wakes_up_on_completion(store: IdempotencyStore) -> None:
    token, _ = acquire(store)
    assert token is not None

    def finisher() -> None:
        time.sleep(0.05)
        store.complete(K, token, "done")

    t = threading.Thread(target=finisher)
    t.start()
    rec = store.wait(K, 5.0)
    t.join()
    assert rec is not None
    assert rec.status is RecordStatus.COMPLETED


def test_wait_times_out(store: IdempotencyStore) -> None:
    acquire(store)
    start = time.monotonic()
    rec = store.wait(K, 0.05)
    assert time.monotonic() - start < 2.0
    assert rec is not None
    assert rec.status is RecordStatus.IN_PROGRESS


def test_delete_and_clear(store: IdempotencyStore) -> None:
    acquire(store, "a" * 64)
    acquire(store, "b" * 64)
    assert store.delete("a" * 64)
    assert not store.delete("a" * 64)
    store.clear()
    assert store.get("b" * 64) is None


# --- MemoryStore specifics -------------------------------------------------


def _complete(store: IdempotencyStore, key: str, value: object = 1) -> None:
    rec, acquired = store.acquire(key, tool_name="t", session_id="s")
    assert acquired
    assert rec.token is not None
    store.complete(key, rec.token, value)


def test_memory_lru_eviction() -> None:
    store = MemoryStore(max_entries=3)
    for k in "abc":
        _complete(store, k)
    store.acquire("a", tool_name="t", session_id="s")  # touch "a"
    _complete(store, "d")
    assert store.get("b") is None
    assert store.get("a") is not None
    assert len(store) == 3


def test_memory_never_evicts_in_progress() -> None:
    store = MemoryStore(max_entries=2)
    store.acquire("a", tool_name="t", session_id="s")
    store.acquire("b", tool_name="t", session_id="s")
    store.acquire("c", tool_name="t", session_id="s")
    for k in "abc":
        rec = store.get(k)
        assert rec is not None
        assert rec.status is RecordStatus.IN_PROGRESS


def test_memory_rejects_bad_config() -> None:
    with pytest.raises(ValueError, match="max_entries"):
        MemoryStore(max_entries=0)
    with pytest.raises(ValueError, match="in_progress_ttl"):
        MemoryStore(in_progress_ttl=0)


# --- SQLiteStore specifics -------------------------------------------------


def test_sqlite_uses_wal(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "w.db")
    try:
        _complete(store, "x")
    finally:
        store.close()
    con = sqlite3.connect(tmp_path / "w.db")
    try:
        assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        con.close()


def test_sqlite_persists_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "p.db"
    s1 = SQLiteStore(path)
    _complete(s1, "x", {"ticket": "T-1", "tags": ["a", "b"]})
    s1.close()
    s2 = SQLiteStore(path)
    try:
        rec, acquired = s2.acquire("x", tool_name="t", session_id="s")
        assert not acquired
        assert rec.result == {"ticket": "T-1", "tags": ["a", "b"]}
        assert rec.hits == 1
    finally:
        s2.close()


def test_sqlite_recovers_stale_lock_after_crash(tmp_path: Path) -> None:
    path = tmp_path / "c.db"
    clock = FakeClock()
    crashed = SQLiteStore(path, in_progress_ttl=30.0, clock=clock)
    crashed.acquire("x", tool_name="t", session_id="s")
    crashed.close()  # process "dies" before complete()

    clock.advance(10.0)
    fresh = SQLiteStore(path, in_progress_ttl=30.0, clock=clock)
    try:
        assert not fresh.acquire("x", tool_name="t", session_id="s")[1]
        clock.advance(25.0)
        rec, acquired = fresh.acquire("x", tool_name="t", session_id="s")
        assert acquired
        assert rec.token is not None
        assert fresh.complete("x", rec.token, "recovered")
    finally:
        fresh.close()


def test_sqlite_rejects_non_json_result(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "j.db")
    try:
        rec, _ = store.acquire("x", tool_name="t", session_id="s")
        assert rec.token is not None
        with pytest.raises(TypeError, match="JSON"):
            store.complete("x", rec.token, object())
        got = store.get("x")
        assert got is not None
        assert got.status is RecordStatus.IN_PROGRESS
    finally:
        store.close()


def _proc_acquire(path: str, barrier: object, out: object) -> None:
    store = SQLiteStore(path)
    try:
        barrier.wait()  # type: ignore[attr-defined]
        _, acquired = store.acquire("shared", tool_name="t", session_id="s")
        out.put(acquired)  # type: ignore[attr-defined]
    finally:
        store.close()


def test_sqlite_cross_process_single_owner(tmp_path: Path) -> None:
    path = str(tmp_path / "x.db")
    SQLiteStore(path).close()
    ctx = mp.get_context("spawn")
    n = 4
    barrier = ctx.Barrier(n)
    out = ctx.Queue()
    procs = [ctx.Process(target=_proc_acquire, args=(path, barrier, out)) for _ in range(n)]
    for p in procs:
        p.start()
    results = [out.get(timeout=60) for _ in range(n)]
    for p in procs:
        p.join(timeout=60)
    assert sorted(results) == [False, False, False, True]


def test_unclosed_sqlite_store_is_closed_by_garbage_collection(tmp_path: Path) -> None:
    path = tmp_path / "gc.db"

    def leak() -> None:
        store = SQLiteStore(path)
        store.acquire("x", tool_name="t", session_id="s")
        # no close(): the finalizer must close the connection when `store` is collected

    leak()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        gc.collect()
    assert [w for w in caught if issubclass(w.category, ResourceWarning)] == []
    # the file is still usable afterwards
    with SQLiteStore(path) as store:
        assert not store.acquire("x", tool_name="t", session_id="s")[1]


def test_sqlite_store_close_is_idempotent(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "idem.db")
    store.close()
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.acquire("x", tool_name="t", session_id="s")
