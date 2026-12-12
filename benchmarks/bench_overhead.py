"""Measure tool-once overhead and concurrency guarantees.

Run:  python benchmarks/bench_overhead.py [--json benchmarks/results.json]

Every number printed is measured on the machine running the script.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from tool_once import MemoryStore, SQLiteStore, __version__, idempotent_tool

WARMUP = 500


def percentile(sorted_ns: list[int], q: float) -> float:
    idx = max(0, math.ceil(q * len(sorted_ns)) - 1)
    return sorted_ns[idx] / 1000.0  # microseconds


def measure(fn: Callable[..., Any], args: Iterator[tuple[Any, ...]], n: int) -> dict[str, float]:
    for _ in range(WARMUP):
        fn(*next(args))
    samples: list[int] = []
    perf = time.perf_counter_ns
    for _ in range(n):
        a = next(args)
        t0 = perf()
        fn(*a)
        samples.append(perf() - t0)
    samples.sort()
    return {
        "n": n,
        "p50_us": round(percentile(samples, 0.50), 2),
        "p99_us": round(percentile(samples, 0.99), 2),
        "mean_us": round(sum(samples) / len(samples) / 1000.0, 2),
    }


def unique_args() -> Iterator[tuple[Any, ...]]:
    i = 0
    while True:
        i += 1
        yield (f"user{i}@example.com", "Your order has shipped", {"order_id": i, "items": [1, 2]})


def same_args() -> Iterator[tuple[Any, ...]]:
    a = ("user@example.com", "Your order has shipped", {"order_id": 1, "items": [1, 2]})
    while True:
        yield a


def send_email(to: str, body: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {"status": "sent", "to": to}


def race(store: Any, threads: int) -> dict[str, Any]:
    executions = 0
    lock = threading.Lock()
    barrier = threading.Barrier(threads)

    @idempotent_tool(store, wait_timeout=30.0)
    def create_order(sku: str, qty: int) -> dict[str, Any]:
        nonlocal executions
        with lock:
            executions += 1
            n = executions
        time.sleep(0.05)  # simulate a slow side effect (payment API, email, ...)
        return {"order_id": n, "sku": sku}

    results: list[Any] = []
    rlock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        r = create_order("sku-42", 1)
        with rlock:
            results.append(r)

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    t0 = time.perf_counter()
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    elapsed = time.perf_counter() - t0
    stats = create_order.stats()
    return {
        "threads": threads,
        "side_effect_executions": executions,
        "deduplicated_callers": stats.replayed,
        "in_progress_waits": stats.in_progress_waits,
        "identical_results": all(r == results[0] for r in results) and len(results) == threads,
        "wall_ms": round(elapsed * 1000, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-memory", type=int, default=20_000)
    parser.add_argument("--n-sqlite", type=int, default=5_000)
    parser.add_argument("--json", type=Path, default=None)
    opts = parser.parse_args()

    out: dict[str, Any] = {
        "tool_once": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "latency": {},
    }
    lat = out["latency"]
    lat["baseline_plain_call"] = measure(send_email, unique_args(), opts.n_memory)

    mem_tool = idempotent_tool(MemoryStore(max_entries=1_000_000))(send_email)
    lat["memory_miss"] = measure(mem_tool, unique_args(), opts.n_memory)
    lat["memory_hit"] = measure(mem_tool, same_args(), opts.n_memory)

    with tempfile.TemporaryDirectory() as tmp:
        store = SQLiteStore(Path(tmp) / "bench.db")
        sql_tool = idempotent_tool(store)(send_email)
        lat["sqlite_miss"] = measure(sql_tool, unique_args(), opts.n_sqlite)
        lat["sqlite_hit"] = measure(sql_tool, same_args(), opts.n_sqlite)
        store.close()

        out["race_memory_100_threads"] = race(MemoryStore(), 100)
        race_store = SQLiteStore(Path(tmp) / "race.db")
        out["race_sqlite_100_threads"] = race(race_store, 100)
        race_store.close()

    print(f"tool-once {__version__} | Python {out['python']} | {out['platform']}")
    print(f"{'scenario':<22}{'n':>8}{'p50 (us)':>12}{'p99 (us)':>12}{'mean (us)':>12}")
    for name, r in lat.items():
        print(f"{name:<22}{r['n']:>8}{r['p50_us']:>12.2f}{r['p99_us']:>12.2f}{r['mean_us']:>12.2f}")
    for key in ("race_memory_100_threads", "race_sqlite_100_threads"):
        r = out[key]
        print(
            f"{key}: executions={r['side_effect_executions']} "
            f"deduplicated={r['deduplicated_callers']} waits={r['in_progress_waits']} "
            f"identical_results={r['identical_results']} wall={r['wall_ms']} ms"
        )
    if opts.json:
        opts.json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    ok = all(
        out[k]["side_effect_executions"] == 1 and out[k]["identical_results"]
        for k in ("race_memory_100_threads", "race_sqlite_100_threads")
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
