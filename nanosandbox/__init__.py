"""Nanosandbox — lightweight AI agent sandbox using bubblewrap.

    async with nanosandbox.Sandbox() as sbx:
        result = await sbx.run("echo hello")
"""

from ._core import (
    Event,
    EventBus,
    ExecResult,
    NetworkPolicy,
    Sandbox,
    SandboxConfig,
    SandboxPool,
    SandboxStatus,
    ToolResult,
    anthropic_tools_schema,
    openai_tools_schema,
    tool,
)

__version__ = "0.1.0"
__all__ = [
    "Sandbox", "SandboxConfig", "SandboxPool", "SandboxStatus",
    "ExecResult", "ToolResult", "Event", "EventBus",
    "NetworkPolicy", "tool", "openai_tools_schema", "anthropic_tools_schema",
    "run_python", "run_shell",
]


async def run_python(code: str, timeout: int = 30, **kw) -> ToolResult:
    """One-shot: run Python code in an ephemeral sandbox."""
    async with Sandbox(SandboxConfig(**kw) if kw else None) as sbx:
        return await sbx.exec_tool("run_python", code=code, timeout=timeout)


async def run_shell(command: str, timeout: int = 30, **kw) -> ToolResult:
    """One-shot: run a shell command in an ephemeral sandbox."""
    async with Sandbox(SandboxConfig(**kw) if kw else None) as sbx:
        return await sbx.exec_tool("run_shell", command=command, timeout=timeout)
