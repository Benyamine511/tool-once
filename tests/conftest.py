from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tool_once.stores import IdempotencyStore, MemoryStore, SQLiteStore


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(params=["memory", "sqlite"])
def store(
    request: pytest.FixtureRequest, tmp_path: Path, clock: FakeClock
) -> Iterator[IdempotencyStore]:
    if request.param == "memory":
        yield MemoryStore(in_progress_ttl=5.0, clock=clock)
    else:
        s = SQLiteStore(tmp_path / "once.db", in_progress_ttl=5.0, clock=clock)
        try:
            yield s
        finally:
            s.close()
