"""Storage backends: in-memory, SQLite (cross-process) and JSON cassette (CI replay)."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import enum
import json
import os
import sqlite3
import tempfile
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from tool_once.exceptions import ReplayMissError

__all__ = [
    "CachedError",
    "CassetteStore",
    "IdempotencyStore",
    "MemoryStore",
    "RecordStatus",
    "SQLiteStore",
    "ToolCallRecord",
]

Clock = Callable[[], float]


class RecordStatus(str, enum.Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclasses.dataclass(frozen=True)
class CachedError:
    """A serializable snapshot of an exception listed in cache_exceptions."""

    exc_type: str
    message: str
    args: tuple[Any, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"exc_type": self.exc_type, "message": self.message, "args": list(self.args)}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> CachedError:
        return cls(str(data["exc_type"]), str(data["message"]), tuple(data.get("args") or ()))


@dataclasses.dataclass(frozen=True)
class ToolCallRecord:
    key: str
    tool_name: str
    session_id: str
    status: RecordStatus
    token: str | None = None
    result: Any = None
    error: CachedError | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    expires_at: float | None = None
    hits: int = 0


@runtime_checkable
class IdempotencyStore(Protocol):
    """Storage contract. All operations must be atomic per key."""

    def acquire(self, key: str, *, tool_name: str, session_id: str) -> tuple[ToolCallRecord, bool]:
        """Claim `key`. Returns (record, True) when the caller now owns execution,
        otherwise (existing record, False); a replayed finished record has hits += 1."""
        ...

    def complete(self, key: str, token: str, result: Any, *, ttl: float | None = None) -> bool: ...

    def fail(
        self, key: str, token: str, error: CachedError, *, ttl: float | None = None
    ) -> bool: ...

    def release(self, key: str, token: str) -> bool: ...

    def get(self, key: str) -> ToolCallRecord | None: ...

    def wait(self, key: str, timeout: float) -> ToolCallRecord | None:
        """Block until `key` is no longer a live IN_PROGRESS record or `timeout` elapses."""
        ...

    def delete(self, key: str) -> bool: ...

    def clear(self) -> None: ...


def _new_token() -> str:
    return uuid.uuid4().hex


def _dumps_result(result: Any) -> str:
    # ensure_ascii=True: lone surrogates and control characters round-trip losslessly
    # through SQLite TEXT and UTF-8 files; dict order is preserved (no sort_keys).
    try:
        return json.dumps(result, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"tool-once: tool result of type {type(result).__qualname__!r} is not JSON "
            f"serializable; persistent stores need JSON results ({exc})"
        ) from None


_IMMUTABLE = (str, int, float, bool, bytes, type(None))


def _detach(value: Any) -> Any:
    """Deep copy of a cached result so callers can never mutate the cache.

    Falls back to the original reference for objects that cannot be deep-copied
    (locks, sockets, ...): those are the caller's responsibility.
    """
    if isinstance(value, _IMMUTABLE):
        return value
    try:
        return _json_copy(value, 0)
    except _NotPlainJSON:
        pass
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


class _NotPlainJSON(Exception):
    pass


def _json_copy(value: Any, depth: int) -> Any:
    # Fast path for the common case (plain JSON-like results): ~10x cheaper than
    # copy.deepcopy. Anything else, or deep / cyclic data, goes to copy.deepcopy.
    if depth > 64:
        raise _NotPlainJSON
    cls = type(value)
    if cls in _IMMUTABLE:
        return value
    if cls is dict:
        return {k: _json_copy(v, depth + 1) for k, v in value.items()}
    if cls is list:
        return [_json_copy(v, depth + 1) for v in value]
    if cls is tuple:
        return tuple(_json_copy(v, depth + 1) for v in value)
    raise _NotPlainJSON


def _detach_record(rec: ToolCallRecord) -> ToolCallRecord:
    if isinstance(rec.result, _IMMUTABLE):
        return rec
    return dataclasses.replace(rec, result=_detach(rec.result))


def _db_text(value: str) -> str:
    """Text SQLite can store: lone surrogates are backslash-escaped (keys stay exact)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    return value


def _check_ttl(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} must be > 0")


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------


class MemoryStore:
    """Thread-safe in-process store with TTL expiry and LRU eviction.

    Concurrent callers of the same key are parked on a `threading.Condition` and
    woken as soon as the owner completes, fails or releases.
    """

    def __init__(
        self,
        max_entries: int = 10_000,
        in_progress_ttl: float = 60.0,
        *,
        clock: Clock = time.time,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        _check_ttl("in_progress_ttl", in_progress_ttl)
        self.max_entries = max_entries
        self.in_progress_ttl = in_progress_ttl
        self._clock = clock
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._data: OrderedDict[str, ToolCallRecord] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def _live(self, key: str, now: float) -> ToolCallRecord | None:
        rec = self._data.get(key)
        if rec is None:
            return None
        if (
            rec.status is not RecordStatus.IN_PROGRESS
            and rec.expires_at is not None
            and now >= rec.expires_at
        ):
            del self._data[key]
            return None
        return rec

    def _stale(self, rec: ToolCallRecord, now: float) -> bool:
        return (
            rec.status is RecordStatus.IN_PROGRESS and now - rec.updated_at > self.in_progress_ttl
        )

    def _evict(self) -> None:
        excess = len(self._data) - self.max_entries
        if excess <= 0:
            return
        # Oldest first; stop as soon as enough victims are found (O(excess), not O(n)).
        victims: list[str] = []
        for k, rec in self._data.items():
            if rec.status is not RecordStatus.IN_PROGRESS:
                victims.append(k)
                if len(victims) >= excess:
                    break
        for k in victims:
            del self._data[k]

    def acquire(self, key: str, *, tool_name: str, session_id: str) -> tuple[ToolCallRecord, bool]:
        with self._lock:
            now = self._clock()
            rec = self._live(key, now)
            if rec is None or self._stale(rec, now):
                new = ToolCallRecord(
                    key=key,
                    tool_name=tool_name,
                    session_id=session_id,
                    status=RecordStatus.IN_PROGRESS,
                    token=_new_token(),
                    created_at=now,
                    updated_at=now,
                )
                self._data[key] = new
                self._data.move_to_end(key)
                self._evict()
                return new, True
            self._data.move_to_end(key)
            if rec.status is RecordStatus.IN_PROGRESS:
                return rec, False
            rec = dataclasses.replace(rec, hits=rec.hits + 1)
            self._data[key] = rec
            return _detach_record(rec), False

    def _finish(self, key: str, token: str, **changes: Any) -> bool:
        with self._cond:
            rec = self._data.get(key)
            if rec is None or rec.status is not RecordStatus.IN_PROGRESS or rec.token != token:
                return False
            self._data[key] = dataclasses.replace(rec, token=None, **changes)
            self._cond.notify_all()
            return True

    def _expiry(self, ttl: float | None, now: float) -> float | None:
        return None if ttl is None else now + ttl

    def complete(self, key: str, token: str, result: Any, *, ttl: float | None = None) -> bool:
        now = self._clock()
        return self._finish(
            key,
            token,
            status=RecordStatus.COMPLETED,
            result=_detach(result),
            updated_at=now,
            expires_at=self._expiry(ttl, now),
        )

    def fail(self, key: str, token: str, error: CachedError, *, ttl: float | None = None) -> bool:
        now = self._clock()
        return self._finish(
            key,
            token,
            status=RecordStatus.FAILED,
            error=error,
            updated_at=now,
            expires_at=self._expiry(ttl, now),
        )

    def release(self, key: str, token: str) -> bool:
        with self._cond:
            rec = self._data.get(key)
            if rec is None or rec.status is not RecordStatus.IN_PROGRESS or rec.token != token:
                return False
            del self._data[key]
            self._cond.notify_all()
            return True

    def get(self, key: str) -> ToolCallRecord | None:
        with self._lock:
            rec = self._live(key, self._clock())
            return None if rec is None else _detach_record(rec)

    def wait(self, key: str, timeout: float) -> ToolCallRecord | None:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while True:
                rec = self._live(key, self._clock())
                if rec is None:
                    return None
                if rec.status is not RecordStatus.IN_PROGRESS:
                    return _detach_record(rec)
                if self._stale(rec, self._clock()):
                    return rec
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return rec
                self._cond.wait(min(remaining, 0.25))

    def delete(self, key: str) -> bool:
        with self._cond:
            found = self._data.pop(key, None) is not None
            self._cond.notify_all()
            return found

    def clear(self) -> None:
        with self._cond:
            self._data.clear()
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# SQLiteStore
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_once_records (
    key        TEXT PRIMARY KEY,
    tool_name  TEXT NOT NULL,
    session_id TEXT NOT NULL,
    status     TEXT NOT NULL,
    token      TEXT,
    result     TEXT,
    error      TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL,
    hits       INTEGER NOT NULL DEFAULT 0
)
"""


def _is_locked(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and ("locked" in text or "busy" in text)


_COLUMNS = (
    "key, tool_name, session_id, status, token, result, error, "
    "created_at, updated_at, expires_at, hits"
)


class SQLiteStore:
    """Persistent, cross-process store on the standard library `sqlite3` module.

    WAL journal, `BEGIN IMMEDIATE` write transactions, one connection per thread.
    Results must be JSON serializable (tuples come back as lists).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        in_progress_ttl: float = 60.0,
        *,
        clock: Clock = time.time,
        busy_timeout: float = 30.0,
    ) -> None:
        _check_ttl("in_progress_ttl", in_progress_ttl)
        self.path = os.fspath(path)
        self.in_progress_ttl = in_progress_ttl
        self._clock = clock
        self._busy_timeout = busy_timeout
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._closed = False
        # Safety net: close connections still open when the store is garbage collected,
        # so a forgotten close() does not leak file handles (ResourceWarning on 3.13+).
        self._finalizer = weakref.finalize(
            self, SQLiteStore._close_all, self._conns, self._conns_lock
        )
        try:
            con = self._conn()
            self._retry_locked(lambda: con.execute(_SCHEMA))
        except sqlite3.DatabaseError as exc:
            self.close()
            if _is_locked(exc):
                raise
            raise sqlite3.DatabaseError(
                f"tool-once: {self.path!r} is not a usable SQLite database ({exc})"
            ) from exc

    def _conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("SQLiteStore is closed")
        con: sqlite3.Connection | None = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(
                self.path,
                timeout=self._busy_timeout,
                isolation_level=None,
                check_same_thread=False,
            )
            try:
                # Several processes opening a fresh file at once race on the switch to
                # WAL, and SQLite reports that race as SQLITE_BUSY without calling the
                # busy handler: retry it ourselves within busy_timeout.
                self._retry_locked(lambda: con.execute("PRAGMA journal_mode=WAL"))
                con.execute("PRAGMA synchronous=NORMAL")
            except BaseException:
                con.close()
                raise
            self._local.con = con
            with self._conns_lock:
                self._conns.append(con)
        return con

    def _retry_locked(self, op: Callable[[], Any]) -> Any:
        deadline = time.monotonic() + self._busy_timeout
        delay = 0.005
        while True:
            try:
                return op()
            except sqlite3.OperationalError as exc:
                if not _is_locked(exc) or time.monotonic() >= deadline:
                    raise
            time.sleep(min(delay, max(0.0, deadline - time.monotonic())))
            delay = min(delay * 2, 0.1)

    @staticmethod
    def _close_all(conns: list[sqlite3.Connection], lock: threading.Lock) -> None:
        # Also used as a weakref.finalize callback: it must not reference the store,
        # and must stay silent when the interpreter is shutting down.
        try:
            with lock:
                for con in conns:
                    # pragma: no cover - errors only happen during interpreter shutdown
                    with contextlib.suppress(Exception):
                        con.close()
                conns.clear()
        except Exception:  # pragma: no cover - interpreter shutdown
            pass

    def close(self) -> None:
        """Close every connection opened by this store (idempotent)."""
        self._closed = True
        self._finalizer()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _row(row: tuple[Any, ...]) -> ToolCallRecord:
        result = json.loads(row[5]) if row[5] is not None else None
        error = CachedError.from_json(json.loads(row[6])) if row[6] is not None else None
        return ToolCallRecord(
            key=row[0],
            tool_name=row[1],
            session_id=row[2],
            status=RecordStatus(row[3]),
            token=row[4],
            result=result,
            error=error,
            created_at=row[7],
            updated_at=row[8],
            expires_at=row[9],
            hits=row[10],
        )

    def _select(self, con: sqlite3.Connection, key: str) -> tuple[Any, ...] | None:
        row: tuple[Any, ...] | None = con.execute(
            f"SELECT {_COLUMNS} FROM tool_once_records WHERE key = ?", (key,)
        ).fetchone()
        return row

    def _expired(self, row: tuple[Any, ...], now: float) -> bool:
        return bool(
            row[3] != RecordStatus.IN_PROGRESS.value and row[9] is not None and now >= row[9]
        )

    def _stale(self, row: tuple[Any, ...], now: float) -> bool:
        return bool(
            row[3] == RecordStatus.IN_PROGRESS.value and now - row[8] > self.in_progress_ttl
        )

    def acquire(self, key: str, *, tool_name: str, session_id: str) -> tuple[ToolCallRecord, bool]:
        con = self._conn()
        con.execute("BEGIN IMMEDIATE")
        try:
            now = self._clock()
            row = self._select(con, key)
            if row is None or self._expired(row, now) or self._stale(row, now):
                token = _new_token()
                con.execute(
                    f"INSERT OR REPLACE INTO tool_once_records ({_COLUMNS}) "
                    "VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?, NULL, 0)",
                    (
                        key,
                        _db_text(tool_name),
                        _db_text(session_id),
                        RecordStatus.IN_PROGRESS.value,
                        token,
                        now,
                        now,
                    ),
                )
                con.execute("COMMIT")
                rec = ToolCallRecord(
                    key=key,
                    tool_name=tool_name,
                    session_id=session_id,
                    status=RecordStatus.IN_PROGRESS,
                    token=token,
                    created_at=now,
                    updated_at=now,
                )
                return rec, True
            if row[3] != RecordStatus.IN_PROGRESS.value:
                con.execute("UPDATE tool_once_records SET hits = hits + 1 WHERE key = ?", (key,))
                row = (*row[:10], row[10] + 1)
            con.execute("COMMIT")
            return self._row(row), False
        except BaseException:
            con.execute("ROLLBACK")
            raise

    def _finish(self, key: str, token: str, sets: str, params: tuple[Any, ...]) -> bool:
        con = self._conn()
        cur = con.execute(
            f"UPDATE tool_once_records SET {sets}, token = NULL "
            "WHERE key = ? AND token = ? AND status = ?",
            (*params, key, token, RecordStatus.IN_PROGRESS.value),
        )
        return cur.rowcount == 1

    def complete(self, key: str, token: str, result: Any, *, ttl: float | None = None) -> bool:
        payload = _dumps_result(result)
        now = self._clock()
        return self._finish(
            key,
            token,
            "status = ?, result = ?, updated_at = ?, expires_at = ?",
            (RecordStatus.COMPLETED.value, payload, now, None if ttl is None else now + ttl),
        )

    def fail(self, key: str, token: str, error: CachedError, *, ttl: float | None = None) -> bool:
        payload = json.dumps(error.to_json(), ensure_ascii=True, default=repr)
        now = self._clock()
        return self._finish(
            key,
            token,
            "status = ?, error = ?, updated_at = ?, expires_at = ?",
            (RecordStatus.FAILED.value, payload, now, None if ttl is None else now + ttl),
        )

    def release(self, key: str, token: str) -> bool:
        cur = self._conn().execute(
            "DELETE FROM tool_once_records WHERE key = ? AND token = ? AND status = ?",
            (key, token, RecordStatus.IN_PROGRESS.value),
        )
        return cur.rowcount == 1

    def get(self, key: str) -> ToolCallRecord | None:
        row = self._select(self._conn(), key)
        if row is None or self._expired(row, self._clock()):
            return None
        return self._row(row)

    def wait(self, key: str, timeout: float) -> ToolCallRecord | None:
        deadline = time.monotonic() + max(0.0, timeout)
        delay = 0.001
        while True:
            row = self._select(self._conn(), key)
            now = self._clock()
            if row is None or self._expired(row, now):
                return None
            if row[3] != RecordStatus.IN_PROGRESS.value or self._stale(row, now):
                return self._row(row)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._row(row)
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.05)

    def delete(self, key: str) -> bool:
        cur = self._conn().execute("DELETE FROM tool_once_records WHERE key = ?", (key,))
        return cur.rowcount == 1

    def clear(self) -> None:
        self._conn().execute("DELETE FROM tool_once_records")


# ---------------------------------------------------------------------------
# CassetteStore
# ---------------------------------------------------------------------------

CASSETTE_VERSION = 1


class CassetteStore:
    """Record tool results to a JSON cassette, then replay them in CI.

    `mode="record"` executes tools normally and writes every finished call to `path`
    (atomic rewrite after each call). `mode="replay"` never executes a tool: known
    calls return their recorded result, unknown calls raise :class:`ReplayMissError`.
    The cassette stores keys, tool names, session ids and results, never arguments.
    """

    def __init__(
        self, path: str | os.PathLike[str], mode: Literal["record", "replay"] = "replay"
    ) -> None:
        if mode not in ("record", "replay"):
            raise ValueError("mode must be 'record' or 'replay'")
        self.path = Path(path)
        self.mode = mode
        self._lock = threading.RLock()
        self._memory = MemoryStore(max_entries=10**9)
        self._entries: dict[str, dict[str, Any]] = {}
        self._hits: dict[str, int] = {}
        if mode == "replay":
            self._entries = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        def invalid(reason: str) -> ValueError:
            return ValueError(f"tool-once: invalid cassette {str(self.path)!r}: {reason}")

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise invalid(f"not UTF-8 text ({exc.reason})") from None
        except json.JSONDecodeError as exc:
            raise invalid(f"not JSON ({exc.msg} at line {exc.lineno})") from None
        if not isinstance(data, dict):
            raise invalid("top level must be a JSON object")
        if data.get("version") != CASSETTE_VERSION:
            raise invalid(f"unsupported version {data.get('version')!r}")
        raw = data.get("entries")
        if not isinstance(raw, list):
            raise invalid("'entries' must be a list")
        entries: dict[str, dict[str, Any]] = {}
        statuses = {RecordStatus.COMPLETED.value, RecordStatus.FAILED.value}
        for i, entry in enumerate(raw):
            if not isinstance(entry, dict):
                raise invalid(f"entry #{i} is not an object")
            for field in ("key", "tool_name", "session_id", "status"):
                if not isinstance(entry.get(field), str):
                    raise invalid(f"entry #{i} has no valid {field!r}")
            if entry["status"] not in statuses:
                raise invalid(f"entry #{i} has an unknown status")
            if entry["status"] == RecordStatus.FAILED.value:
                error = entry.get("error")
                if not (
                    isinstance(error, dict)
                    and isinstance(error.get("exc_type"), str)
                    and isinstance(error.get("message"), str)
                    and isinstance(error.get("args", []), list)
                ):
                    raise invalid(f"entry #{i} is a failure without a valid 'error'")
            entries[entry["key"]] = entry
        return entries

    # -- replay helpers -----------------------------------------------------
    def _record_from_entry(self, entry: dict[str, Any], hits: int) -> ToolCallRecord:
        error = entry.get("error")
        return ToolCallRecord(
            key=str(entry["key"]),
            tool_name=str(entry["tool_name"]),
            session_id=str(entry["session_id"]),
            status=RecordStatus(entry["status"]),
            result=_detach(entry.get("result")),
            error=CachedError.from_json(error) if error is not None else None,
            hits=hits,
        )

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(e) for e in self._entries.values()]

    def _save(self) -> None:
        data = {"version": CASSETTE_VERSION, "entries": list(self._entries.values())}
        # No sort_keys: replayed results keep the dict order the tool returned.
        # ensure_ascii: lone surrogates survive the UTF-8 file round trip.
        text = json.dumps(data, ensure_ascii=True, indent=2) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".cassette-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _replay_only(self, op: str) -> None:
        if self.mode == "replay":
            raise RuntimeError(f"CassetteStore.{op}() is not allowed in replay mode")

    # -- protocol -----------------------------------------------------------
    def acquire(self, key: str, *, tool_name: str, session_id: str) -> tuple[ToolCallRecord, bool]:
        if self.mode == "record":
            return self._memory.acquire(key, tool_name=tool_name, session_id=session_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise ReplayMissError(tool_name, session_id, key)
            self._hits[key] = self._hits.get(key, 0) + 1
            # The first replayed call stands for the recorded execution itself.
            return self._record_from_entry(entry, self._hits[key] - 1), False

    def _store_entry(self, key: str, status: RecordStatus, **fields: Any) -> None:
        rec = self._memory.get(key)
        if rec is None:  # pragma: no cover - guarded by caller
            return
        entry = {"key": key, "tool_name": rec.tool_name, "session_id": rec.session_id}
        entry["status"] = status.value
        entry.update(fields)
        with self._lock:
            self._entries[key] = entry
            self._save()

    def complete(self, key: str, token: str, result: Any, *, ttl: float | None = None) -> bool:
        self._replay_only("complete")
        payload = json.loads(_dumps_result(result))
        rec = self._memory.get(key)
        if rec is None or rec.token != token:
            return False
        self._store_entry(key, RecordStatus.COMPLETED, result=payload, error=None)
        return self._memory.complete(key, token, result, ttl=ttl)

    def fail(self, key: str, token: str, error: CachedError, *, ttl: float | None = None) -> bool:
        self._replay_only("fail")
        rec = self._memory.get(key)
        if rec is None or rec.token != token:
            return False
        err = json.loads(json.dumps(error.to_json(), ensure_ascii=True, default=repr))
        self._store_entry(key, RecordStatus.FAILED, result=None, error=err)
        return self._memory.fail(key, token, error, ttl=ttl)

    def release(self, key: str, token: str) -> bool:
        self._replay_only("release")
        return self._memory.release(key, token)

    def get(self, key: str) -> ToolCallRecord | None:
        if self.mode == "record":
            return self._memory.get(key)
        with self._lock:
            entry = self._entries.get(key)
            return None if entry is None else self._record_from_entry(entry, self._hits.get(key, 0))

    def wait(self, key: str, timeout: float) -> ToolCallRecord | None:
        if self.mode == "record":
            return self._memory.wait(key, timeout)
        return self.get(key)

    def delete(self, key: str) -> bool:
        self._replay_only("delete")
        with self._lock:
            self._entries.pop(key, None)
        return self._memory.delete(key)

    def clear(self) -> None:
        self._replay_only("clear")
        with self._lock:
            self._entries.clear()
        self._memory.clear()
