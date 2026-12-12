"""Exceptions raised by tool-once.

Exceptions never carry raw argument values (which may contain secrets or PII):
only the tool name, the session id, and a short prefix of the SHA-256 key.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CachedToolError",
    "DuplicateLoopError",
    "DuplicateToolCallError",
    "ReplayMissError",
    "ToolCallInProgressError",
    "ToolOnceError",
]


class ToolOnceError(Exception):
    """Base class for every tool-once error."""


class _ToolCallError(ToolOnceError):
    def __init__(self, tool_name: str, session_id: str, key_prefix: str, message: str) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.session_id = session_id
        self.key_prefix = key_prefix[:12]

    def _fields(self) -> tuple[Any, ...]:
        return (self.tool_name, self.session_id, self.key_prefix)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), self._fields())


class DuplicateToolCallError(_ToolCallError):
    """A call identical to an already-executed one was made with on_duplicate="raise"."""

    def __init__(self, tool_name: str, session_id: str, key_prefix: str) -> None:
        super().__init__(
            tool_name,
            session_id,
            key_prefix,
            f"duplicate call to tool {tool_name!r} in session {session_id!r} "
            f"(key {key_prefix[:12]}...)",
        )


class DuplicateLoopError(_ToolCallError):
    """The agent repeated the exact same call more than max_duplicates times."""

    def __init__(
        self,
        tool_name: str,
        session_id: str,
        key_prefix: str,
        duplicate_count: int,
        max_duplicates: int,
    ) -> None:
        super().__init__(
            tool_name,
            session_id,
            key_prefix,
            f"agent loop detected: tool {tool_name!r} called with identical arguments "
            f"{duplicate_count} duplicate time(s) in session {session_id!r} "
            f"(max_duplicates={max_duplicates}, key {key_prefix[:12]}...)",
        )
        self.duplicate_count = duplicate_count
        self.max_duplicates = max_duplicates

    def _fields(self) -> tuple[Any, ...]:
        return (*super()._fields(), self.duplicate_count, self.max_duplicates)


class ToolCallInProgressError(_ToolCallError):
    """An identical call is still running and did not finish within wait_timeout."""

    def __init__(self, tool_name: str, session_id: str, key_prefix: str, waited: float) -> None:
        super().__init__(
            tool_name,
            session_id,
            key_prefix,
            f"identical call to tool {tool_name!r} still in progress after {waited:.3f}s "
            f"(key {key_prefix[:12]}...)",
        )
        self.waited = waited

    def _fields(self) -> tuple[Any, ...]:
        return (*super()._fields(), self.waited)


class ReplayMissError(_ToolCallError):
    """Replay mode: the call is not in the cassette (the agent diverged from the recording)."""

    def __init__(self, tool_name: str, session_id: str, key_prefix: str) -> None:
        super().__init__(
            tool_name,
            session_id,
            key_prefix,
            f"replay miss: call to tool {tool_name!r} in session {session_id!r} "
            f"(key {key_prefix[:12]}...) is not in the cassette",
        )


class CachedToolError(_ToolCallError):
    """A cached failure whose original exception class could not be rebuilt safely."""

    def __init__(
        self, tool_name: str, session_id: str, key_prefix: str, exc_type: str, message: str
    ) -> None:
        super().__init__(
            tool_name,
            session_id,
            key_prefix,
            f"cached failure of {tool_name!r}: {exc_type}: {message}",
        )
        self.exc_type = exc_type
        self.message = message

    def _fields(self) -> tuple[Any, ...]:
        return (*super()._fields(), self.exc_type, self.message)
