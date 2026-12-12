"""The idempotency guard: decorator, programmatic wrapper and agent sessions."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Generic, Literal, ParamSpec, Protocol, TypeVar, cast, overload

from tool_once.canonical import compute_key
from tool_once.exceptions import (
    CachedToolError,
    DuplicateLoopError,
    DuplicateToolCallError,
    ToolCallInProgressError,
)
from tool_once.stores import (
    CachedError,
    IdempotencyStore,
    MemoryStore,
    RecordStatus,
    ToolCallRecord,
)

__all__ = [
    "DEFAULT_SESSION_ID",
    "DEFAULT_WAIT_TIMEOUT",
    "IdempotencyGuard",
    "IdempotencySession",
    "IdempotentTool",
    "OnDuplicate",
    "ToolStats",
    "current_session",
    "idempotent_tool",
]

P = ParamSpec("P")
R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)

OnDuplicate = Literal["return", "raise"]

DEFAULT_SESSION_ID = "default"
DEFAULT_WAIT_TIMEOUT = 5.0

_STAT_FIELDS = ("executed", "replayed", "in_progress_waits", "loop_breaks", "failed")


@dataclasses.dataclass(frozen=True)
class ToolStats:
    """Exact counters of what a tool or a session did."""

    executed: int = 0
    replayed: int = 0
    in_progress_waits: int = 0
    loop_breaks: int = 0
    failed: int = 0

    def as_dict(self) -> dict[str, int]:
        return dataclasses.asdict(self)


class _Counters:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values = dict.fromkeys(_STAT_FIELDS, 0)

    def inc(self, name: str) -> None:
        with self._lock:
            self._values[name] += 1

    def snapshot(self) -> ToolStats:
        with self._lock:
            return ToolStats(**self._values)


_current: contextvars.ContextVar[IdempotencySession | None] = contextvars.ContextVar(
    "tool_once_session", default=None
)


def current_session() -> IdempotencySession | None:
    """The session active in the current context (thread / asyncio task), if any."""
    return _current.get()


class IdempotencySession:
    """Scope of deduplication for one agent run / conversation.

    Use as `with IdempotencySession("run-42"):` or `async with ...`. Sessions are stored
    in a `contextvars.ContextVar`, so concurrent threads and asyncio tasks never leak
    into each other.
    """

    def __init__(
        self,
        session_id: str,
        store: IdempotencyStore | None = None,
        *,
        default_ttl: float | None = None,
        max_duplicates: int | None = None,
        wait_timeout: float = DEFAULT_WAIT_TIMEOUT,
    ) -> None:
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        _check_options(default_ttl, max_duplicates, wait_timeout)
        self.session_id = str(session_id)
        self.store: IdempotencyStore = store if store is not None else MemoryStore()
        self.default_ttl = default_ttl
        self.max_duplicates = max_duplicates
        self.wait_timeout = wait_timeout
        self._counters = _Counters()
        self._tokens: list[contextvars.Token[IdempotencySession | None]] = []

    def stats(self) -> ToolStats:
        return self._counters.snapshot()

    def __enter__(self) -> IdempotencySession:
        self._tokens.append(_current.set(self))
        return self

    def __exit__(self, *exc: object) -> None:
        _current.reset(self._tokens.pop())

    async def __aenter__(self) -> IdempotencySession:
        return self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        self.__exit__(*exc)

    def __repr__(self) -> str:
        return f"IdempotencySession({self.session_id!r})"


def _check_options(
    ttl: float | None, max_duplicates: int | None, wait_timeout: float | None
) -> None:
    if ttl is not None and not ttl > 0:
        raise ValueError("ttl must be > 0 or None")
    if max_duplicates is not None and max_duplicates < 0:
        raise ValueError("max_duplicates must be >= 0 or None")
    if wait_timeout is not None and wait_timeout < 0:
        raise ValueError("wait_timeout must be >= 0")


@dataclasses.dataclass(frozen=True)
class _Ctx:
    store: IdempotencyStore
    session: IdempotencySession | None
    session_id: str
    ttl: float | None
    max_duplicates: int | None
    wait_timeout: float


def _is_async_callable(func: Callable[..., Any]) -> bool:
    if inspect.iscoroutinefunction(func):
        return True
    call = getattr(func, "__call__", None)  # noqa: B004
    return call is not None and inspect.iscoroutinefunction(call)


def _all_subclasses(classes: Iterable[type[BaseException]]) -> list[type[BaseException]]:
    seen: list[type[BaseException]] = []
    stack = list(classes)
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.append(cls)
        stack.extend(cls.__subclasses__())
    return seen


def _type_path(cls: type[Any]) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


_JSON_SCALARS = (str, int, float, bool, type(None))


def _snapshot_exception(exc: BaseException) -> CachedError:
    args = exc.args if all(isinstance(a, _JSON_SCALARS) for a in exc.args) else ()
    return CachedError(exc_type=_type_path(type(exc)), message=str(exc), args=tuple(args))


class IdempotencyGuard(Generic[P, R]):
    """Programmatic idempotency wrapper around any sync or async callable.

    Useful to wrap tool handlers registered dynamically (MCP servers, OpenAI /
    Anthropic tool dispatch tables, Pydantic AI tools). `@idempotent_tool` is a thin
    decorator on top of this class.
    """

    def __init__(
        self,
        func: Callable[P, R],
        store: IdempotencyStore | None = None,
        *,
        name: str | None = None,
        session: IdempotencySession | None = None,
        ttl: float | None = None,
        on_duplicate: OnDuplicate = "return",
        max_duplicates: int | None = None,
        wait_timeout: float | None = None,
        cache_exceptions: tuple[type[BaseException], ...] = (),
        ignore_args: Iterable[str] = (),
        key_fn: Callable[..., Any] | None = None,
    ) -> None:
        if on_duplicate not in ("return", "raise"):
            raise ValueError("on_duplicate must be 'return' or 'raise'")
        _check_options(ttl, max_duplicates, wait_timeout)
        self.func = func
        self.name = name or (
            f"{getattr(func, '__module__', '?')}.{getattr(func, '__qualname__', repr(func))}"
        )
        self.store = store
        self.session = session
        self.ttl = ttl
        self.on_duplicate: OnDuplicate = on_duplicate
        self.max_duplicates = max_duplicates
        self.wait_timeout = wait_timeout
        self.cache_exceptions = tuple(cache_exceptions)
        self.ignore_args = tuple(ignore_args)
        self.key_fn = key_fn
        self.is_async = _is_async_callable(func)
        try:
            self._signature: inspect.Signature | None = inspect.signature(func)
        except (TypeError, ValueError):
            self._signature = None
        self._own_store: IdempotencyStore | None = None
        self._own_store_lock = threading.Lock()
        self._counters = _Counters()

    # -- configuration resolution ---------------------------------------------
    def _default_store(self) -> IdempotencyStore:
        with self._own_store_lock:
            if self._own_store is None:
                self._own_store = MemoryStore()
            return self._own_store

    def _context(self) -> _Ctx:
        session = self.session if self.session is not None else _current.get()
        if self.store is not None:
            store = self.store
        elif session is not None:
            store = session.store
        else:
            store = self._default_store()
        ttl = self.ttl if self.ttl is not None else (session.default_ttl if session else None)
        max_dup = self.max_duplicates
        if max_dup is None and session is not None:
            max_dup = session.max_duplicates
        if self.wait_timeout is not None:
            wait = self.wait_timeout
        else:
            wait = session.wait_timeout if session is not None else DEFAULT_WAIT_TIMEOUT
        return _Ctx(
            store=store,
            session=session,
            session_id=session.session_id if session is not None else DEFAULT_SESSION_ID,
            ttl=ttl,
            max_duplicates=max_dup,
            wait_timeout=wait,
        )

    def _key(self, session_id: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        if self.key_fn is not None:
            return compute_key(session_id, self.name, args, kwargs, key_fn=self.key_fn)
        if self._signature is not None:
            bound = self._signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return compute_key(
                session_id, self.name, (), dict(bound.arguments), ignore_args=self.ignore_args
            )
        return compute_key(session_id, self.name, args, kwargs, ignore_args=self.ignore_args)

    def key_for(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The idempotency key this call would use in the current context."""
        return self._key(self._context().session_id, args, kwargs)

    def stats(self) -> ToolStats:
        return self._counters.snapshot()

    # -- bookkeeping -------------------------------------------------------------
    def _count(self, ctx: _Ctx, name: str) -> None:
        self._counters.inc(name)
        if ctx.session is not None:
            ctx.session._counters.inc(name)

    def _rebuild(self, error: CachedError | None, ctx: _Ctx, key: str) -> BaseException:
        if error is None:  # pragma: no cover - defensive
            return CachedToolError(self.name, ctx.session_id, key, "unknown", "")
        for cls in _all_subclasses(self.cache_exceptions):
            if _type_path(cls) == error.exc_type:
                try:
                    return cls(*error.args) if error.args else cls(error.message)
                except Exception:
                    break
        return CachedToolError(self.name, ctx.session_id, key, error.exc_type, error.message)

    def _replay(self, rec: ToolCallRecord, ctx: _Ctx, key: str) -> Any:
        duplicate = rec.hits >= 1
        if duplicate and ctx.max_duplicates is not None and rec.hits > ctx.max_duplicates:
            self._count(ctx, "loop_breaks")
            raise DuplicateLoopError(self.name, ctx.session_id, key, rec.hits, ctx.max_duplicates)
        if duplicate and self.on_duplicate == "raise":
            raise DuplicateToolCallError(self.name, ctx.session_id, key)
        self._count(ctx, "replayed")
        if rec.status is RecordStatus.FAILED:
            raise self._rebuild(rec.error, ctx, key)
        return rec.result

    def _on_error(self, exc: BaseException, ctx: _Ctx, key: str, token: str) -> None:
        if self.cache_exceptions and isinstance(exc, self.cache_exceptions):
            ctx.store.fail(key, token, _snapshot_exception(exc), ttl=ctx.ttl)
        else:
            ctx.store.release(key, token)
        self._count(ctx, "failed")

    def _on_success(self, result: Any, ctx: _Ctx, key: str, token: str) -> None:
        try:
            ctx.store.complete(key, token, result, ttl=ctx.ttl)
        except BaseException:
            ctx.store.release(key, token)
            raise
        self._count(ctx, "executed")

    # -- execution ---------------------------------------------------------------
    def call(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Synchronous execution path."""
        if self.is_async:
            raise TypeError(f"{self.name} is async: use 'await guard.acall(...)'")
        ctx = self._context()
        key = self._key(ctx.session_id, args, kwargs)
        deadline = time.monotonic() + ctx.wait_timeout
        waited = False
        while True:
            rec, acquired = ctx.store.acquire(key, tool_name=self.name, session_id=ctx.session_id)
            if acquired:
                assert rec.token is not None
                try:
                    result = self.func(*args, **kwargs)
                except BaseException as exc:
                    self._on_error(exc, ctx, key, rec.token)
                    raise
                self._on_success(result, ctx, key, rec.token)
                return result
            if rec.status is not RecordStatus.IN_PROGRESS:
                return cast(R, self._replay(rec, ctx, key))
            if not waited:
                waited = True
                self._count(ctx, "in_progress_waits")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolCallInProgressError(self.name, ctx.session_id, key, ctx.wait_timeout)
            ctx.store.wait(key, remaining)

    async def acall(self, *args: P.args, **kwargs: P.kwargs) -> Any:
        """Asynchronous execution path (never blocks the event loop while waiting)."""
        ctx = self._context()
        key = self._key(ctx.session_id, args, kwargs)
        deadline = time.monotonic() + ctx.wait_timeout
        waited = False
        delay = 0.0005
        while True:
            rec, acquired = ctx.store.acquire(key, tool_name=self.name, session_id=ctx.session_id)
            if acquired:
                assert rec.token is not None
                try:
                    result = self.func(*args, **kwargs)
                    if inspect.isawaitable(result):
                        result = await cast(Awaitable[Any], result)
                except BaseException as exc:
                    self._on_error(exc, ctx, key, rec.token)
                    raise
                self._on_success(result, ctx, key, rec.token)
                return result
            if rec.status is not RecordStatus.IN_PROGRESS:
                return self._replay(rec, ctx, key)
            if not waited:
                waited = True
                self._count(ctx, "in_progress_waits")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolCallInProgressError(self.name, ctx.session_id, key, ctx.wait_timeout)
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.02)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if self.is_async:
            return cast(R, self.acall(*args, **kwargs))
        return self.call(*args, **kwargs)

    def __repr__(self) -> str:
        return f"IdempotencyGuard({self.name!r})"


class IdempotentTool(Protocol[P, R_co]):
    """A function wrapped by `@idempotent_tool` (same signature, plus helpers)."""

    guard: IdempotencyGuard[Any, Any]
    __name__: str
    __wrapped__: Callable[..., Any]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R_co: ...

    def stats(self) -> ToolStats: ...

    def key_for(self, *args: P.args, **kwargs: P.kwargs) -> str: ...


def _looks_like_function(obj: object) -> bool:
    return inspect.isfunction(obj) or inspect.ismethod(obj) or inspect.isbuiltin(obj)


@overload
def idempotent_tool(store: Callable[P, R], /) -> IdempotentTool[P, R]: ...


@overload
def idempotent_tool(
    store: IdempotencyStore | None = None,
    *,
    name: str | None = None,
    session: IdempotencySession | None = None,
    ttl: float | None = None,
    on_duplicate: OnDuplicate = "return",
    max_duplicates: int | None = None,
    wait_timeout: float | None = None,
    cache_exceptions: tuple[type[BaseException], ...] = (),
    ignore_args: Iterable[str] = (),
    key_fn: Callable[..., Any] | None = None,
) -> Callable[[Callable[P, R]], IdempotentTool[P, R]]: ...


def idempotent_tool(
    store: Any = None,
    *,
    name: str | None = None,
    session: IdempotencySession | None = None,
    ttl: float | None = None,
    on_duplicate: OnDuplicate = "return",
    max_duplicates: int | None = None,
    wait_timeout: float | None = None,
    cache_exceptions: tuple[type[BaseException], ...] = (),
    ignore_args: Iterable[str] = (),
    key_fn: Callable[..., Any] | None = None,
) -> Any:
    """Make a tool function idempotent: identical calls run the side effect once.

    Works on sync functions and `async def` functions. Can be used bare
    (`@idempotent_tool`) or configured (`@idempotent_tool(store, ttl=3600)`).
    `wait_timeout` defaults to the session's value, else 5 seconds.
    """
    ignore = tuple(ignore_args)

    def decorate(func: Callable[P, R]) -> IdempotentTool[P, R]:
        guard: IdempotencyGuard[P, R] = IdempotencyGuard(
            func,
            store,
            name=name,
            session=session,
            ttl=ttl,
            on_duplicate=on_duplicate,
            max_duplicates=max_duplicates,
            wait_timeout=wait_timeout,
            cache_exceptions=cache_exceptions,
            ignore_args=ignore,
            key_fn=key_fn,
        )
        wrapper: Any
        if guard.is_async:

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                return await guard.acall(*args, **kwargs)

            wrapper = async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                return guard.call(*args, **kwargs)

            wrapper = sync_wrapper
        wrapper.guard = guard
        wrapper.stats = guard.stats
        wrapper.key_for = guard.key_for
        return cast(IdempotentTool[P, R], wrapper)

    if store is not None and _looks_like_function(store):
        func, store = store, None
        return decorate(func)
    return decorate
