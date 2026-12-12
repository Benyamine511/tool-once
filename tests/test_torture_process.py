"""Real OS processes against one SQLite file: dedup across 8 processes, SIGKILL recovery."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tool_once import SQLiteStore, ToolCallInProgressError, idempotent_tool

WORKERS = 8


def _charge_worker(db: str, log: str, barrier: Any, results: Any) -> None:
    try:
        barrier.wait(timeout=60)  # all 8 processes open the fresh file at the same instant
        store = SQLiteStore(db, in_progress_ttl=60.0)

        @idempotent_tool(store, name="charge_card", wait_timeout=30.0)
        def charge_card(order: str, amount: int) -> dict[str, Any]:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"charged {order} {amount} by {os.getpid()}\n")
            time.sleep(0.3)
            return {"order": order, "amount": amount, "pid": os.getpid()}

        out = charge_card("o-1", 4200)
        results.put(("ok", out, charge_card.stats().as_dict()))
        store.close()
    except BaseException as exc:  # pragma: no cover - surfaced by the parent
        results.put(("err", f"{type(exc).__name__}: {exc}", {}))


def _suicide_worker(db: str, log: str) -> None:  # pragma: no cover - killed mid-flight
    store = SQLiteStore(db, in_progress_ttl=1.0)

    @idempotent_tool(store, name="charge_card")
    def charge_card(order: str) -> str:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write("started then killed\n")
        os.kill(os.getpid(), signal.SIGKILL)
        return "unreachable"

    charge_card("o-2")


@pytest.mark.parametrize("round_", range(5))
def test_eight_processes_execute_the_side_effect_exactly_once(tmp_path: Path, round_: int) -> None:
    # Every round opens a brand-new database file from 8 processes at the same instant,
    # which also exercises the concurrent first-open (switch to WAL) race.
    ctx = mp.get_context("spawn")
    db = str(tmp_path / f"shared-{round_}.db")
    log = tmp_path / "side_effects.log"
    log.touch()
    barrier = ctx.Barrier(WORKERS)
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_charge_worker, args=(db, str(log), barrier, results))
        for _ in range(WORKERS)
    ]
    for p in procs:
        p.start()
    outcomes = [results.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    errors = [o for o in outcomes if o[0] != "ok"]
    assert errors == []
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert len({repr(o[1]) for o in outcomes}) == 1
    assert sum(o[2]["executed"] for o in outcomes) == 1
    assert sum(o[2]["replayed"] for o in outcomes) == WORKERS - 1


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX only")
def test_sigkilled_owner_is_recovered_after_in_progress_ttl(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    db = str(tmp_path / "crash.db")
    log = tmp_path / "side_effects.log"
    log.touch()
    p = ctx.Process(target=_suicide_worker, args=(db, str(log)))
    p.start()
    p.join(timeout=60)
    assert p.exitcode == -signal.SIGKILL
    assert log.read_text(encoding="utf-8").splitlines() == ["started then killed"]

    executions: list[int] = []
    with SQLiteStore(db, in_progress_ttl=1.0) as store:

        @idempotent_tool(store, name="charge_card", wait_timeout=0)
        def charge_card(order: str) -> str:
            executions.append(1)
            return "charged"

        with pytest.raises(ToolCallInProgressError):
            charge_card("o-2")  # the dead owner's lock is still fresh
        assert executions == []
        time.sleep(1.2)
        assert charge_card("o-2") == "charged"
        assert charge_card("o-2") == "charged"
        assert charge_card("o-2") == "charged"
    assert executions == [1]


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="POSIX only")
def test_waiter_takes_over_after_owner_is_sigkilled(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    db = str(tmp_path / "crash-wait.db")
    log = tmp_path / "side_effects.log"
    log.touch()
    p = ctx.Process(target=_suicide_worker, args=(db, str(log)))
    p.start()
    p.join(timeout=60)
    executions: list[int] = []
    with SQLiteStore(db, in_progress_ttl=1.0) as store:

        @idempotent_tool(store, name="charge_card", wait_timeout=10.0)
        def charge_card(order: str) -> str:
            executions.append(1)
            return "charged"

        t0 = time.monotonic()
        assert charge_card("o-2") == "charged"  # waits for the stale lock, then recovers
        assert time.monotonic() - t0 < 5.0
        assert charge_card("o-2") == "charged"
    assert executions == [1]


def test_process_helpers_are_importable() -> None:
    assert sys.modules[__name__]._charge_worker is _charge_worker
