# nanosandbox

Lightweight AI agent sandbox using bubblewrap/Linux namespaces. Sub-100ms startup, fine-grained security policies, streaming output, and native LLM tool integration.

## Quick Start

```python
import asyncio
import nanosandbox

async def main():
    async with nanosandbox.Sandbox() as sbx:
        result = await sbx.run("echo hello")
        print(result.stdout)

asyncio.run(main())
```

## Requirements

- Linux with `bubblewrap` installed (`apt install bubblewrap`)
- Python 3.10+
