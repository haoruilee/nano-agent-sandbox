"""Nanosandbox — lightweight AI agent sandbox using bubblewrap.

This is the entire core: config, sandbox, tools, pool, events — in one file.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import struct
import tempfile
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class NetworkPolicy(str, Enum):
    NONE = "none"
    LOOPBACK = "loopback"
    HOST = "host"


class SandboxConfig(BaseModel):
    timeout: int = 30
    working_dir: str = "/sandbox"
    env: dict[str, str] = {}
    network: NetworkPolicy = NetworkPolicy.NONE
    readonly_bind: list[str] = [
        "/usr", "/bin", "/lib", "/lib32", "/lib64", "/libx32", "/sbin",
        "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf",
        "/etc/ld.so.conf.d", "/etc/ssl", "/etc/python3",
    ]
    writable_dirs: list[str] = ["/tmp", "/sandbox"]
    memory_bytes: int | None = 512 * 1024 * 1024
    max_pids: int | None = 64
    max_output_bytes: int = 1_048_576
    seccomp_deny: list[str] = [
        "mount", "umount2", "pivot_root", "swapon", "swapoff", "reboot",
        "sethostname", "setdomainname", "init_module", "finit_module",
        "delete_module", "acct", "kexec_load", "kexec_file_load",
        "perf_event_open", "bpf", "userfaultfd", "ptrace",
        "process_vm_readv", "process_vm_writev", "keyctl", "request_key",
        "add_key",
    ]
    bwrap_path: str = "bwrap"


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False


@dataclass(frozen=True)
class ToolResult:
    name: str
    success: bool
    output: str
    error: str | None = None
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    type: str
    sandbox_id: str
    timestamp: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)

    def json(self) -> str:
        return json.dumps({"type": self.type, "sandbox_id": self.sandbox_id,
                           "timestamp": self.timestamp, "data": self.data}, default=str)


class EventBus:
    def __init__(self) -> None:
        self._sinks: list[Callable] = []
        self._history: list[Event] = []

    def add_sink(self, fn: Callable) -> None:
        self._sinks.append(fn)

    def emit(self, event: Event) -> None:
        self._history.append(event)
        for sink in self._sinks:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(sink(event))
            except RuntimeError:
                pass

    def replay(self) -> list[Event]:
        return list(self._history)


# ---------------------------------------------------------------------------
# Seccomp BPF (minimal — only generates for deny list)
# ---------------------------------------------------------------------------

_SYSCALL_NR: dict[str, int] = {
    "mount": 165, "umount2": 166, "pivot_root": 155, "swapon": 167,
    "swapoff": 168, "reboot": 169, "sethostname": 170, "setdomainname": 171,
    "init_module": 175, "finit_module": 313, "delete_module": 176,
    "acct": 163, "kexec_load": 246, "kexec_file_load": 320,
    "perf_event_open": 298, "bpf": 321, "userfaultfd": 323, "ptrace": 101,
    "process_vm_readv": 310, "process_vm_writev": 311,
    "keyctl": 250, "request_key": 249, "add_key": 248,
}

_AUDIT_ARCH_X86_64 = 0xC000003E
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000


def _make_seccomp_bpf(deny: list[str]) -> bytes:
    """Generate BPF bytecode that blocks listed syscalls with EPERM."""
    nums = [_SYSCALL_NR[s] for s in deny if s in _SYSCALL_NR]
    if not nums:
        return b""
    pack = struct.Struct("<HBBI").pack
    ins: list[bytes] = []
    # Load arch, verify x86_64
    ins.append(pack(0x20, 0, 0, 4))  # LD arch
    ins.append(pack(0x15, 1, 0, _AUDIT_ARCH_X86_64))  # JEQ -> next, else deny
    ins.append(pack(0x06, 0, 0, _SECCOMP_RET_ERRNO | 1))
    # Load syscall nr
    ins.append(pack(0x20, 0, 0, 0))
    # Check each denied syscall
    for i, nr in enumerate(nums):
        ins.append(pack(0x15, len(nums) - i, 0, nr))  # JEQ -> ERRNO
    ins.append(pack(0x06, 0, 0, _SECCOMP_RET_ALLOW))
    ins.append(pack(0x06, 0, 0, _SECCOMP_RET_ERRNO | 1))
    return b"".join(ins)


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------

class SandboxStatus(str, Enum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    STOPPED = "stopped"


class Sandbox:
    """Bubblewrap-isolated execution environment."""

    def __init__(self, config: SandboxConfig | None = None, id: str | None = None):
        self.config = config or SandboxConfig()
        self.id = id or uuid.uuid4().hex[:12]
        self.status = SandboxStatus.CREATED
        self.events = EventBus()
        self._scratch: str | None = None
        self._seccomp_fd: int | None = None

    async def start(self) -> None:
        if self.status == SandboxStatus.READY:
            return
        self._scratch = tempfile.mkdtemp(prefix=f"nsbox-{self.id}-")
        for d in self.config.writable_dirs:
            os.makedirs(os.path.join(self._scratch, d.lstrip("/")), exist_ok=True)
        bpf = _make_seccomp_bpf(self.config.seccomp_deny)
        if bpf:
            self._seccomp_fd = os.memfd_create("seccomp")
            os.write(self._seccomp_fd, bpf)
        self.status = SandboxStatus.READY
        self.events.emit(Event("started", self.id))

    async def stop(self) -> None:
        if self._seccomp_fd is not None:
            os.close(self._seccomp_fd)
            self._seccomp_fd = None
        if self._scratch:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
        self.status = SandboxStatus.STOPPED
        self.events.emit(Event("stopped", self.id))

    async def run(self, cmd: str | list[str], timeout: int | None = None) -> ExecResult:
        if self.status != SandboxStatus.READY:
            await self.start()
        timeout = timeout or self.config.timeout
        args = self._bwrap_args(cmd)
        self.status = SandboxStatus.RUNNING
        self.events.emit(Event("exec", self.id, data={"cmd": cmd}))
        t0 = time.monotonic()
        if self._seccomp_fd is not None:
            os.lseek(self._seccomp_fd, 0, os.SEEK_SET)
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            pass_fds=(self._seccomp_fd,) if self._seccomp_fd else (),
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout)
            timed_out = False
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
            timed_out = True
        ms = (time.monotonic() - t0) * 1000
        mx = self.config.max_output_bytes
        self.status = SandboxStatus.READY
        rc = proc.returncode if proc.returncode is not None else -1
        result = ExecResult(rc, out.decode(errors="replace")[:mx],
                            err.decode(errors="replace")[:mx], ms, timed_out)
        self.events.emit(Event("done", self.id, data={"exit": result.exit_code, "ms": ms}))
        return result

    async def run_stream(self, cmd: str | list[str], timeout: int | None = None) -> AsyncIterator[tuple[str, str]]:
        """Yield (stream, line) tuples as output arrives."""
        if self.status != SandboxStatus.READY:
            await self.start()
        timeout = timeout or self.config.timeout
        if self._seccomp_fd is not None:
            os.lseek(self._seccomp_fd, 0, os.SEEK_SET)
        proc = await asyncio.create_subprocess_exec(
            *self._bwrap_args(cmd), stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            pass_fds=(self._seccomp_fd,) if self._seccomp_fd else (),
        )

        async def _read(r, name, q):
            async for line in r:
                await q.put((name, line.decode(errors="replace")))
            await q.put(None)

        q: asyncio.Queue = asyncio.Queue()
        t1 = asyncio.create_task(_read(proc.stdout, "stdout", q))
        t2 = asyncio.create_task(_read(proc.stderr, "stderr", q))
        done = 0
        try:
            async with asyncio.timeout(timeout):
                while done < 2:
                    item = await q.get()
                    if item is None:
                        done += 1
                    else:
                        yield item
        except asyncio.TimeoutError:
            proc.kill()
            yield ("stderr", "[timed out]\n")
        await t1
        await t2

    def _bwrap_args(self, cmd: str | list[str]) -> list[str]:
        cfg = self.config
        a = [cfg.bwrap_path, "--unshare-pid", "--unshare-uts", "--unshare-ipc"]
        if cfg.network in (NetworkPolicy.NONE, NetworkPolicy.LOOPBACK):
            a += ["--unshare-net"]
        a += ["--tmpfs", "/"]
        for p in cfg.readonly_bind:
            if os.path.islink(p):
                a += ["--symlink", os.readlink(p), p]
            elif os.path.exists(p):
                a += ["--ro-bind", p, p]
        for d in cfg.writable_dirs:
            host = os.path.join(self._scratch, d.lstrip("/"))  # type: ignore
            os.makedirs(host, exist_ok=True)
            a += ["--bind", host, d]
        for dev in ("/dev/null", "/dev/zero", "/dev/urandom"):
            if os.path.exists(dev):
                a += ["--dev-bind", dev, dev]
        a += ["--proc", "/proc"]
        if self._seccomp_fd is not None:
            a += ["--seccomp", str(self._seccomp_fd)]
        a += ["--chdir", cfg.working_dir, "--clearenv"]
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin:/sbin", "HOME": "/sandbox",
               "LANG": "C.UTF-8", "TERM": "xterm", **cfg.env}
        for k, v in env.items():
            a += ["--setenv", k, v]
        a += ["--die-with-parent", "--"]
        if cfg.network == NetworkPolicy.LOOPBACK:
            shell_cmd = f"ip link set lo up 2>/dev/null; {cmd if isinstance(cmd, str) else ' '.join(cmd)}"
            a += ["/bin/sh", "-c", shell_cmd]
        elif isinstance(cmd, str):
            a += ["/bin/sh", "-c", cmd]
        else:
            a += cmd
        return a

    async def exec_tool(self, name: str, **kw) -> ToolResult:
        fn = _TOOLS.get(name)
        if not fn:
            return ToolResult(name, False, "", f"Unknown tool: {name}")
        return await fn(self, **kw)

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *_):
        await self.stop()


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------

class SandboxPool:
    """Pre-warmed pool with FIFO checkout."""

    def __init__(self, size: int = 4, config: SandboxConfig | None = None):
        self.size = size
        self._cfg = config or SandboxConfig()
        self._idle: deque[Sandbox] = deque()
        self._all: list[Sandbox] = []
        self._cond = asyncio.Condition()

    async def start(self):
        for _ in range(self.size):
            s = Sandbox(self._cfg)
            await s.start()
            self._all.append(s)
            self._idle.append(s)

    async def stop(self):
        await asyncio.gather(*(s.stop() for s in self._all))
        self._all.clear()
        self._idle.clear()

    @asynccontextmanager
    async def acquire(self, timeout: float = 30.0) -> AsyncIterator[Sandbox]:
        async with self._cond:
            while not self._idle:
                await asyncio.wait_for(self._cond.wait(), timeout)
            sbx = self._idle.popleft()
        try:
            yield sbx
        finally:
            async with self._cond:
                self._idle.append(sbx)
                self._cond.notify()

    async def exec_tool(self, name: str, **kw) -> ToolResult:
        async with self.acquire() as sbx:
            return await sbx.exec_tool(name, **kw)

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *_):
        await self.stop()


# ---------------------------------------------------------------------------
# Tools (decorator + built-ins)
# ---------------------------------------------------------------------------

_TOOLS: dict[str, Callable] = {}
_TOOL_SCHEMAS: dict[str, dict] = {}


def tool(name: str, description: str, params: dict[str, Any]):
    """Register a tool function. params is a JSON Schema 'properties' dict."""
    def decorator(fn):
        _TOOLS[name] = fn
        _TOOL_SCHEMAS[name] = {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": params,
                           "required": [k for k, v in params.items() if "default" not in v]},
        }
        return fn
    return decorator


def openai_tools_schema() -> list[dict]:
    return [{"type": "function", "function": s} for s in _TOOL_SCHEMAS.values()]


def anthropic_tools_schema() -> list[dict]:
    return [{"name": s["name"], "description": s["description"],
             "input_schema": s["parameters"]} for s in _TOOL_SCHEMAS.values()]


@tool("run_python", "Execute Python code in an isolated sandbox",
      {"code": {"type": "string", "description": "Python code"},
       "timeout": {"type": "integer", "default": 30}})
async def _tool_python(sbx: Sandbox, code: str, timeout: int = 30) -> ToolResult:
    r = await sbx.run(f"python3 -c {shlex.quote(code)}", timeout=timeout)
    return ToolResult("run_python", r.exit_code == 0, r.stdout, r.stderr or None, r.duration_ms)


@tool("run_shell", "Execute a shell command in an isolated sandbox",
      {"command": {"type": "string", "description": "Shell command"},
       "timeout": {"type": "integer", "default": 30}})
async def _tool_shell(sbx: Sandbox, command: str, timeout: int = 30) -> ToolResult:
    r = await sbx.run(command, timeout=timeout)
    return ToolResult("run_shell", r.exit_code == 0, r.stdout, r.stderr or None, r.duration_ms)


@tool("write_file", "Write content to a file in the sandbox",
      {"path": {"type": "string"}, "content": {"type": "string"}})
async def _tool_write(sbx: Sandbox, path: str, content: str) -> ToolResult:
    r = await sbx.run(f"mkdir -p $(dirname {shlex.quote(path)}) && cat > {shlex.quote(path)} << 'EOF'\n{content}\nEOF")
    return ToolResult("write_file", r.exit_code == 0,
                      f"Written {len(content)} bytes" if r.exit_code == 0 else "", r.stderr or None)


@tool("read_file", "Read a file from the sandbox",
      {"path": {"type": "string"}})
async def _tool_read(sbx: Sandbox, path: str) -> ToolResult:
    r = await sbx.run(f"cat {shlex.quote(path)}")
    return ToolResult("read_file", r.exit_code == 0, r.stdout, r.stderr or None)
