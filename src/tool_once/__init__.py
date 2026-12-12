"""tool-once: idempotency guard, duplicate-loop breaker and deterministic replay
for LLM agent tool calls. Zero runtime dependencies."""

from tool_once.canonical import MAX_CANONICAL_DEPTH, canonicalize, compute_key
from tool_once.exceptions import (
    CachedToolError,
    DuplicateLoopError,
    DuplicateToolCallError,
    ReplayMissError,
    ToolCallInProgressError,
    ToolOnceError,
)
from tool_once.guard import (
    IdempotencyGuard,
    IdempotencySession,
    IdempotentTool,
    ToolStats,
    current_session,
    idempotent_tool,
)
from tool_once.stores import (
    CachedError,
    CassetteStore,
    IdempotencyStore,
    MemoryStore,
    RecordStatus,
    SQLiteStore,
    ToolCallRecord,
)

__version__ = "0.1.0"

__all__ = [
    "MAX_CANONICAL_DEPTH",
    "CachedError",
    "CachedToolError",
    "CassetteStore",
    "DuplicateLoopError",
    "DuplicateToolCallError",
    "IdempotencyGuard",
    "IdempotencySession",
    "IdempotencyStore",
    "IdempotentTool",
    "MemoryStore",
    "RecordStatus",
    "ReplayMissError",
    "SQLiteStore",
    "ToolCallInProgressError",
    "ToolCallRecord",
    "ToolOnceError",
    "ToolStats",
    "__version__",
    "canonicalize",
    "compute_key",
    "current_session",
    "idempotent_tool",
]
