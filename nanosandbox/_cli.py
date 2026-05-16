"""Optional: CLI entry point."""

from __future__ import annotations

import asyncio
import json
import sys


def main():
    try:
        import click
    except ImportError:
        print("pip install nanosandbox[cli]")
        sys.exit(1)

    @click.group()
    def cli(): pass

    @cli.command()
    @click.argument("command")
    @click.option("-t", "--timeout", default=30)
    @click.option("-j", "--json-output", is_flag=True)
    def run(command, timeout, json_output):
        """Run a command in a sandbox."""
        from ._core import Sandbox

        async def _run():
            async with Sandbox() as sbx:
                r = await sbx.run(command, timeout=timeout)
                if json_output:
                    click.echo(json.dumps({"exit_code": r.exit_code, "stdout": r.stdout,
                                           "stderr": r.stderr, "ms": r.duration_ms}))
                else:
                    click.echo(r.stdout, nl=False)
                    if r.stderr:
                        click.echo(r.stderr, nl=False, err=True)
                    sys.exit(r.exit_code)

        asyncio.run(_run())

    @cli.command()
    @click.option("--port", "-p", default=8000)
    @click.option("--api-key", default=None)
    def server(port, api_key):
        """Start HTTP server."""
        from ._server import SandboxServer
        SandboxServer(api_key=api_key).run(port=port)

    cli()
