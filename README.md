# tool-once

**Stop your LLM agent from running the same side effect twice: the duplicate call gets the first result back instead of re-running the tool.**

An agent times out and retries, restarts after a crash and re-plans, loops on the same step, or fires two identical calls in parallel. Each time, the email, payment, ticket or database write can happen again. `tool-once` puts an idempotency guard in front of your tools: identical calls (same session, tool and arguments) run the side effect once, and every duplicate receives the stored result.

```bash
pip install tool-once
```

## Quick start

```python
from tool_once import idempotent_tool

sent = []


@idempotent_tool
def send_email(to: str, subject: str, body: str) -> dict:
    sent.append(to)  # the real side effect
    return {"status": "sent", "message_id": len(sent)}


first = send_email("ana@example.com", "Invoice", "Your invoice is attached.")
again = send_email(to="ana@example.com", subject="Invoice", body="Your invoice is attached.")

assert first == again == {"status": "sent", "message_id": 1}
assert len(sent) == 1  # the email went out once
print(send_email.stats())  # ToolStats(executed=1, replayed=1, ...)
```

- **One decorator** for sync and `async def` tools, any framework; `IdempotencyGuard` wraps dynamic handlers (MCP, OpenAI, Anthropic, Pydantic AI).
- **Concurrent duplicates wait** for the call already running instead of running in parallel.
- **Duplicate-loop breaker**: `max_duplicates=N` raises `DuplicateLoopError` when an agent repeats the same call.
- **Persistent dedup** across restarts and workers with `SQLiteStore`; record a run to a JSON cassette and replay it in CI without real systems.
- **Stores**: in-memory (thread-safe, TTL, LRU), SQLite (WAL, cross-process, crash recovery), JSON cassette.
- **Zero runtime dependencies**, Python 3.10+, fully typed, Apache-2.0.

Limits: dedup depends on the key (session, tool, arguments, unless you set `key_fn`) and on how long results are kept (`ttl`, LRU eviction in `MemoryStore`). A tool that crashed after its side effect but before returning can run again after `in_progress_ttl`. It is an idempotency guard, not a distributed transaction.

## How the key is computed

The key is a SHA-256 of the session id, the tool name and the **canonicalized** arguments:
positional and keyword spellings, dict key order and set order do not matter. Supported argument
types: `None`, `bool`, `int`, `float` (`-0.0` normalized, NaN/Inf tagged), `str`, `bytes`,
`list`/`tuple`, `dict`, `set`/`frozenset`, dataclasses, `Enum`, `UUID`, `datetime`/`date`/`time`,
`Decimal`, `Path`, and any object with `model_dump()` (Pydantic models, without importing Pydantic).
Nesting is capped at 128 levels (`ValueError`, never `RecursionError`). Unsupported types raise
`TypeError` instead of being hashed through `repr()`.

## Scope deduplication to one agent run

```python
from tool_once import IdempotencySession, idempotent_tool


@idempotent_tool
def create_ticket(title: str) -> str:
    return f"T-{abs(hash(title)) % 1000}"


with IdempotencySession("conversation-42", max_duplicates=3) as session:
    create_ticket("Refund order #9")
    create_ticket("Refund order #9")  # retried by the agent: not executed again
    print(session.stats())  # ToolStats(executed=1, replayed=1, ...)
```

Sessions live in a `contextvars.ContextVar`: concurrent threads and asyncio tasks each see their
own session, and two sessions never share results.

## Async tools

```python
import asyncio
from tool_once import idempotent_tool


@idempotent_tool(ttl=3600)  # forget the result after one hour
async def charge_card(customer_id: str, amount_cents: int) -> dict:
    await asyncio.sleep(0.1)  # call the payment API
    return {"charge": "ch_1", "amount": amount_cents}


async def main() -> None:
    # 20 identical calls fired at once: the payment API is called once.
    results = await asyncio.gather(*(charge_card("cus_1", 4200) for _ in range(20)))
    assert all(r == results[0] for r in results)
    print(charge_card.stats())  # executed=1, replayed=19


asyncio.run(main())
```

The wrapper is still an `async def` (`inspect.iscoroutinefunction` is true) and keeps the
original name, docstring and signature, so frameworks that introspect tools keep working.

## Persistent, cross-process: SQLite

```python
from tool_once import SQLiteStore, idempotent_tool

store = SQLiteStore("tool_calls.db", in_progress_ttl=120.0)


@idempotent_tool(store, ttl=24 * 3600)
def refund(order_id: str, amount_cents: int) -> dict:
    return {"refund": f"re_{order_id}", "amount": amount_cents}


refund("o-9", 1500)
refund("o-9", 1500)  # also deduplicated after a restart or from another worker process
store.close()
```

`SQLiteStore` uses the standard library only: WAL journal, `BEGIN IMMEDIATE` transactions, one
connection per thread. If a worker crashes mid-call, its `IN_PROGRESS` lock is taken over after
`in_progress_ttl` seconds. Set `in_progress_ttl` above your slowest tool's run time. Results must be
JSON serializable (tuples come back as lists).

## Stop agent loops

```python
from tool_once import DuplicateLoopError, idempotent_tool


@idempotent_tool(max_duplicates=2)
def search_web(query: str) -> list[str]:
    return ["result"]


try:
    for _ in range(10):  # an agent stuck on the same step
        search_web("weather in Paris")
except DuplicateLoopError as err:
    print(err.tool_name, err.duplicate_count)  # 1 execution + 2 duplicates allowed, 3rd raises
```

`DuplicateLoopError` carries the tool name, session id, duplicate count and a 12-character key
prefix. It never contains argument values, so secrets and personal data do not leak into logs.
Use `on_duplicate="raise"` to reject every duplicate with `DuplicateToolCallError` instead of
returning the cached result.

## Errors and retries

- An exception from the tool **releases** the key, so a legitimate retry runs again
  (a network blip does not poison the cache).
- Exceptions listed in `cache_exceptions` are cached and re-raised on duplicates without
  re-executing (for permanent failures such as a declined card).
- A duplicate that arrives while the first call is still running waits up to `wait_timeout`
  seconds (default 5), then raises `ToolCallInProgressError`.

```python
from tool_once import idempotent_tool


@idempotent_tool(
    cache_exceptions=(PermissionError,),  # permanent: cache it
    ignore_args=("request_id",),  # per-attempt noise: not part of the key
)
def delete_repo(name: str, request_id: str) -> str:
    raise PermissionError("read-only token")
```

Use `key_fn=lambda order_id, **_: order_id` to deduplicate on a business key only.

## Deterministic CI replay with cassettes

Record a real run once, then replay it in CI. In replay mode **no tool is ever executed**: known
calls return their recorded result, an unexpected call raises `ReplayMissError`.

```python
from tool_once import CassetteStore, IdempotencySession, idempotent_tool


def build_agent(store):
    @idempotent_tool(store, name="lookup_order")
    def lookup_order(order_id: str) -> dict:
        return {"order_id": order_id, "status": "shipped"}  # real API in production

    return lookup_order


# 1) record (once, against real systems)
lookup = build_agent(CassetteStore("cassettes/order.json", mode="record"))
with IdempotencySession("order-flow"):
    lookup("o-1")

# 2) replay (in CI, offline, deterministic)
lookup = build_agent(CassetteStore("cassettes/order.json", mode="replay"))
with IdempotencySession("order-flow"):
    assert lookup("o-1") == {"order_id": "o-1", "status": "shipped"}
```

Cassettes store keys, tool names, session ids and results, not raw arguments.

## Wrapping dynamic tool handlers (MCP, OpenAI, Anthropic, Pydantic AI)

```python
from tool_once import IdempotencyGuard


def create_issue(**arguments) -> dict:  # e.g. an MCP tool handler
    return {"issue": 1, **arguments}


guarded = IdempotencyGuard(create_issue, name="github.create_issue")

# arguments decoded from the model's tool call
tool_call = {"title": "Bug", "labels": ["p1"]}
guarded(**tool_call)
guarded(**tool_call)  # duplicate: returns the first result
print(guarded.stats())
```

`IdempotencyGuard` handles async handlers too (`await guarded.acall(...)`).

## Overhead (measured)

Measured with `python benchmarks/bench_overhead.py` (tool-once 0.1.0, CPython 3.12.14, Linux x86_64,
8 vCPUs). Per call, for a tool with three arguments (a string, a string, a small dict):

| Scenario | n | p50 | p99 |
|---|---:|---:|---:|
| Plain function call (no guard) | 20,000 | 0.13 µs | 0.18 µs |
| `MemoryStore`, first call (miss) | 20,000 | 34.02 µs | 50.87 µs |
| `MemoryStore`, duplicate (hit) | 20,000 | 27.95 µs | 41.78 µs |
| `SQLiteStore`, first call (miss) | 5,000 | 53.45 µs | 85.20 µs |
| `SQLiteStore`, duplicate (hit) | 5,000 | 40.01 µs | 57.56 µs |

Race test, 100 threads calling the same slow tool (50 ms side effect) at the same instant:

| Store | Side-effect executions | Deduplicated callers | Identical results |
|---|---:|---:|---|
| `MemoryStore` | 1 | 99 | yes |
| `SQLiteStore` | 1 | 99 | yes |

The guard costs tens of microseconds; an LLM tool-calling round trip costs hundreds of
milliseconds or more. Your numbers will differ: run the script on your machine.

## API summary

| Name | Purpose |
|---|---|
| `idempotent_tool(store=None, *, name, session, ttl, on_duplicate, max_duplicates, wait_timeout, cache_exceptions, ignore_args, key_fn)` | Decorator for sync and async tools |
| `IdempotencyGuard(func, store=None, **same_options)` | Programmatic wrapper (`guard(...)`, `guard.acall(...)`, `guard.stats()`, `guard.key_for(...)`) |
| `IdempotencySession(session_id, store=None, *, default_ttl, max_duplicates, wait_timeout)` | Dedup scope, `with` / `async with`, `session.stats()` |
| `MemoryStore`, `SQLiteStore`, `CassetteStore` | Stores implementing the `IdempotencyStore` protocol |
| `canonicalize`, `compute_key` | The deterministic key function |
| `ToolOnceError`, `DuplicateToolCallError`, `DuplicateLoopError`, `ToolCallInProgressError`, `ReplayMissError`, `CachedToolError` | Exceptions |

Precedence: options passed to the decorator win over the active session's options; the store
falls back to the session's store, then to a private in-memory store per tool.

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
mypy --strict src tests
python benchmarks/bench_overhead.py
```

## License

Apache-2.0. Copyright 2026 Benyamine Mazouni.
