from __future__ import annotations

import pytest

from tool_once import (
    DuplicateLoopError,
    DuplicateToolCallError,
    ReplayMissError,
    ToolCallInProgressError,
    ToolOnceError,
)


@pytest.mark.parametrize(
    "exc",
    [
        DuplicateToolCallError("send_email", "s1", "abcdef012345"),
        DuplicateLoopError("send_email", "s1", "abcdef012345", 4, 3),
        ToolCallInProgressError("send_email", "s1", "abcdef012345", 5.0),
        ReplayMissError("send_email", "s1", "abcdef012345"),
    ],
)
def test_hierarchy_and_safe_fields(
    exc: DuplicateToolCallError | DuplicateLoopError | ToolCallInProgressError | ReplayMissError,
) -> None:
    assert isinstance(exc, ToolOnceError)
    assert "send_email" in str(exc)
    assert exc.tool_name == "send_email"
    assert exc.key_prefix == "abcdef012345"


def test_loop_error_fields() -> None:
    exc = DuplicateLoopError(
        "charge_card", "sess", "0123456789ab", duplicate_count=4, max_duplicates=3
    )
    assert exc.duplicate_count == 4
    assert exc.max_duplicates == 3
    assert exc.session_id == "sess"
    assert "4" in str(exc)
