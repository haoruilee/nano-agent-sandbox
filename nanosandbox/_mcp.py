"""Optional: MCP server adapter."""

from __future__ import annotations

from ._core import Sandbox, SandboxConfig, _TOOL_SCHEMAS


def create_mcp_server(config: SandboxConfig | None = None):
    from mcp.server import Server
    from mcp.types import TextContent, Tool as MCPTool

    server = Server("nanosandbox")
    sbx: Sandbox | None = None

    @server.list_tools()
    async def list_tools():
        return [MCPTool(name=s["name"], description=s["description"],
                        inputSchema=s["parameters"]) for s in _TOOL_SCHEMAS.values()]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        nonlocal sbx
        if sbx is None:
            sbx = Sandbox(config)
            await sbx.start()
        r = await sbx.exec_tool(name, **arguments)
        return [TextContent(type="text", text=r.output if r.success else f"ERROR: {r.error}")]

    return server
