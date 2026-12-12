# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

### Hardened (adversarial test campaign, before first release)
- SQLiteStore: several processes opening a fresh database at once no longer fail with
  "database is locked" (the WAL switch is retried within busy_timeout).
- MemoryStore / CassetteStore: cached results are copied, so callers can no longer
  mutate the cache; LRU eviction is now O(excess) instead of O(n).
- Control-flow exceptions (CancelledError, KeyboardInterrupt, ...) are never cached.
- One IdempotencySession object can be entered concurrently by many tasks / threads.
- ignore_args also applies to names passed through **kwargs.
- Canonical keys: aware datetimes are normalized to UTC, circular references raise a
  clear ValueError, integers of any size are accepted.
- Lone surrogates in names, ids and results round-trip through SQLite and cassettes;
  replayed results keep the original dict order.
- Corrupted SQLite files and cassettes raise explicit errors; sync tools returning a
  coroutine or generator raise TypeError instead of being recorded as completed.

### Added
- `@idempotent_tool` decorator for sync and `async def` tools (signature and metadata preserved).
- `IdempotencyGuard` for wrapping dynamically registered tool handlers.
- `IdempotencySession` (sync and async context manager, `contextvars`-isolated) with exact stats.
- Deterministic argument canonicalization and SHA-256 keys (`canonicalize`, `compute_key`),
  with a 128-level nesting guard.
- Duplicate-loop breaker (`max_duplicates` → `DuplicateLoopError`) and `on_duplicate="raise"`.
- Transient errors release the key; `cache_exceptions` caches permanent failures.
- `MemoryStore` (thread-safe, TTL, LRU, wait/notify), `SQLiteStore` (WAL, `BEGIN IMMEDIATE`,
  cross-process, stale-lock recovery) and `CassetteStore` (JSON record / CI replay).
- Benchmark script `benchmarks/bench_overhead.py`.
