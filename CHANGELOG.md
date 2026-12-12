# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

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
