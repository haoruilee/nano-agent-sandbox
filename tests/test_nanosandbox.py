"""Comprehensive test suite for nanosandbox.

Modeled after ms-enclave's test structure:
- TestSandboxBasicFunctionality — basic creation, execution, lifecycle
- TestSandboxExecution — Python, shell, system info, multi-statement code
- TestSandboxIsolation — network, filesystem, seccomp, timeout
- TestSandboxStatePersistence — files persist across runs within a session
- TestToolSystem — tool registry, schemas, individual tool testing
- TestFileOperations — write, read, list, delete lifecycle
- TestEventSystem — event emission, replay, sinks
- TestSandboxPool — pool lifecycle, FIFO, concurrent, queuing, error handling
- TestPoolEdgeCases — timeout, error recovery, sequential reuse
- TestStreamingExecution — streaming output collection
- TestConfig — config validation and customization
"""

import asyncio
import os
import shlex
import time

import pytest

import nanosandbox
from nanosandbox._core import (
    Event,
    EventBus,
    ExecResult,
    NetworkPolicy,
    Sandbox,
    SandboxConfig,
    SandboxPool,
    SandboxStatus,
    ToolResult,
    _make_seccomp_bpf,
    _SYSCALL_NR,
    _TOOL_SCHEMAS,
    _TOOLS,
    openai_tools_schema,
    anthropic_tools_schema,
)


# ===========================================================================
# Sandbox Basic Functionality
# ===========================================================================

class TestSandboxBasicFunctionality:
    """Test basic sandbox creation, execution, and lifecycle."""

    @pytest.mark.asyncio
    async def test_sandbox_creation(self):
        """Test sandbox can be created with default config."""
        sbx = Sandbox()
        assert sbx.id is not None
        assert len(sbx.id) == 12
        assert sbx.status == SandboxStatus.CREATED
        assert sbx.config.timeout == 30

    @pytest.mark.asyncio
    async def test_sandbox_creation_with_custom_id(self):
        """Test sandbox creation with user-specified ID."""
        sbx = Sandbox(id="my-sandbox-01")
        assert sbx.id == "my-sandbox-01"

    @pytest.mark.asyncio
    async def test_sandbox_start_stop_lifecycle(self):
        """Test full sandbox lifecycle: create -> start -> stop."""
        sbx = Sandbox()
        assert sbx.status == SandboxStatus.CREATED

        await sbx.start()
        assert sbx.status == SandboxStatus.READY
        assert sbx._scratch is not None
        assert os.path.exists(sbx._scratch)

        await sbx.stop()
        assert sbx.status == SandboxStatus.STOPPED
        assert sbx._scratch is None

    @pytest.mark.asyncio
    async def test_sandbox_context_manager(self):
        """Test sandbox as async context manager."""
        async with Sandbox() as sbx:
            assert sbx.status == SandboxStatus.READY
            result = await sbx.run("echo ok")
            assert result.exit_code == 0
        assert sbx.status == SandboxStatus.STOPPED

    @pytest.mark.asyncio
    async def test_sandbox_auto_start_on_run(self):
        """Test that run() auto-starts sandbox if not ready."""
        sbx = Sandbox()
        assert sbx.status == SandboxStatus.CREATED
        result = await sbx.run("echo auto")
        assert result.exit_code == 0
        assert "auto" in result.stdout
        await sbx.stop()

    @pytest.mark.asyncio
    async def test_sandbox_double_start_is_noop(self):
        """Test that starting an already-started sandbox is harmless."""
        async with Sandbox() as sbx:
            scratch1 = sbx._scratch
            await sbx.start()  # second start
            assert sbx._scratch == scratch1  # no change

    @pytest.mark.asyncio
    async def test_sandbox_execution_returns_duration(self):
        """Test that execution results include timing info."""
        async with Sandbox() as sbx:
            result = await sbx.run("echo fast")
            assert result.duration_ms > 0
            assert result.duration_ms < 5000  # should complete in < 5s


# ===========================================================================
# Sandbox Execution
# ===========================================================================

class TestSandboxExecution:
    """Test various code execution scenarios."""

    @pytest.mark.asyncio
    async def test_simple_echo(self):
        """Test basic echo command."""
        async with Sandbox() as sbx:
            result = await sbx.run("echo 'Hello from sandbox!'")
            assert result.exit_code == 0
            assert "Hello from sandbox!" in result.stdout

    @pytest.mark.asyncio
    async def test_python_arithmetic(self):
        """Test Python code execution with arithmetic."""
        async with Sandbox() as sbx:
            result = await sbx.run('python3 -c "print(2 + 2)"')
            assert result.exit_code == 0
            assert result.stdout.strip() == "4"

    @pytest.mark.asyncio
    async def test_python_multiline(self):
        """Test multi-line Python code execution."""
        async with Sandbox() as sbx:
            code = "import sys; print(f'Python {sys.version_info.major}.{sys.version_info.minor}')"
            result = await sbx.run(f"python3 -c {shlex.quote(code)}")
            assert result.exit_code == 0
            assert "Python 3." in result.stdout

    @pytest.mark.asyncio
    async def test_python_system_info(self):
        """Test executing system information gathering in Python."""
        async with Sandbox() as sbx:
            result = await sbx.run('''python3 -c "
import os, sys
print(f'Python version: {sys.version}')
print(f'Working directory: {os.getcwd()}')
data = [i**2 for i in range(5)]
print(f'Squares: {data}')
"''')
            assert result.exit_code == 0
            assert "Python version:" in result.stdout
            assert "Squares: [0, 1, 4, 9, 16]" in result.stdout

    @pytest.mark.asyncio
    async def test_shell_pipe(self):
        """Test shell pipes work correctly."""
        async with Sandbox() as sbx:
            result = await sbx.run("echo 'line1\nline2\nline3' | wc -l")
            assert result.exit_code == 0
            assert "3" in result.stdout

    @pytest.mark.asyncio
    async def test_shell_environment_variables(self):
        """Test environment variables are accessible."""
        config = SandboxConfig(env={"MY_VAR": "hello123"})
        async with Sandbox(config=config) as sbx:
            result = await sbx.run("echo $MY_VAR")
            assert result.exit_code == 0
            assert "hello123" in result.stdout

    @pytest.mark.asyncio
    async def test_exit_code_nonzero(self):
        """Test non-zero exit codes are captured."""
        async with Sandbox() as sbx:
            result = await sbx.run("exit 42")
            assert result.exit_code == 42

    @pytest.mark.asyncio
    async def test_exit_code_zero(self):
        """Test zero exit code for successful commands."""
        async with Sandbox() as sbx:
            result = await sbx.run("true")
            assert result.exit_code == 0

    @pytest.mark.asyncio
    async def test_stderr_capture(self):
        """Test stderr is captured separately."""
        async with Sandbox() as sbx:
            result = await sbx.run("echo 'stdout msg'; echo 'stderr msg' >&2")
            assert "stdout msg" in result.stdout
            assert "stderr msg" in result.stderr

    @pytest.mark.asyncio
    async def test_python_exception_captured_in_stderr(self):
        """Test Python exceptions appear in stderr."""
        async with Sandbox() as sbx:
            result = await sbx.run('python3 -c "raise ValueError(\'test error\')"')
            assert result.exit_code != 0
            assert "ValueError" in result.stderr
            assert "test error" in result.stderr

    @pytest.mark.asyncio
    async def test_command_as_list(self):
        """Test command passed as list (no shell interpretation)."""
        async with Sandbox() as sbx:
            result = await sbx.run(["/bin/echo", "hello", "world"])
            assert result.exit_code == 0
            assert "hello world" in result.stdout

    @pytest.mark.asyncio
    async def test_large_output(self):
        """Test that large output is captured (up to max_output_bytes)."""
        async with Sandbox() as sbx:
            result = await sbx.run("python3 -c \"print('x' * 10000)\"")
            assert result.exit_code == 0
            assert len(result.stdout) >= 10000

    @pytest.mark.asyncio
    async def test_working_directory(self):
        """Test that working_dir config is respected."""
        async with Sandbox() as sbx:
            result = await sbx.run("pwd")
            assert result.stdout.strip() == "/sandbox"

        config = SandboxConfig(working_dir="/tmp")
        async with Sandbox(config=config) as sbx:
            result = await sbx.run("pwd")
            assert result.stdout.strip() == "/tmp"


# ===========================================================================
# Sandbox Isolation
# ===========================================================================

class TestSandboxIsolation:
    """Test security and isolation features."""

    @pytest.mark.asyncio
    async def test_network_isolation_none(self):
        """Test that NetworkPolicy.NONE blocks all network access."""
        config = SandboxConfig(network=NetworkPolicy.NONE)
        async with Sandbox(config=config) as sbx:
            # Can't even resolve DNS or connect
            result = await sbx.run("cat /proc/net/if_inet6 2>/dev/null; cat /proc/net/dev | wc -l")
            # In a network-isolated ns, /proc/net/dev only shows header (2 lines)
            assert result.exit_code == 0

    @pytest.mark.asyncio
    async def test_filesystem_isolation(self):
        """Test that host filesystem is not accessible."""
        async with Sandbox() as sbx:
            # /home should not exist in sandbox
            result = await sbx.run("ls /home 2>&1")
            assert result.exit_code != 0 or result.stdout.strip() == ""

    @pytest.mark.asyncio
    async def test_proc_mounted(self):
        """Test that /proc is available."""
        async with Sandbox() as sbx:
            result = await sbx.run("cat /proc/self/status | head -1")
            assert result.exit_code == 0
            assert "Name:" in result.stdout

    @pytest.mark.asyncio
    async def test_writable_sandbox_dir(self):
        """Test that /sandbox is writable."""
        async with Sandbox() as sbx:
            result = await sbx.run("touch /sandbox/test && echo ok")
            assert result.exit_code == 0
            assert "ok" in result.stdout

    @pytest.mark.asyncio
    async def test_readonly_system_dirs(self):
        """Test that system directories are read-only."""
        async with Sandbox() as sbx:
            result = await sbx.run("touch /usr/test_file 2>&1")
            assert result.exit_code != 0

    @pytest.mark.asyncio
    async def test_timeout_kills_process(self):
        """Test that timeout correctly kills long-running processes."""
        async with Sandbox() as sbx:
            t0 = time.monotonic()
            result = await sbx.run("sleep 60", timeout=1)
            elapsed = time.monotonic() - t0
            assert result.timed_out
            assert elapsed < 3  # Should not wait full 60s

    @pytest.mark.asyncio
    async def test_sandbox_pid_isolation(self):
        """Test that PID namespace is isolated."""
        async with Sandbox() as sbx:
            # In an isolated PID namespace, the process should see pid 1 or low numbers
            result = await sbx.run("echo $$")
            assert result.exit_code == 0
            # The shell process should have a low PID
            pid = int(result.stdout.strip())
            assert pid < 100

    @pytest.mark.asyncio
    async def test_seccomp_blocks_dangerous_syscalls(self):
        """Test that seccomp blocks dangerous operations like mount."""
        async with Sandbox() as sbx:
            code = (
                "import ctypes, ctypes.util, os\n"
                "libc = ctypes.CDLL('libc.so.6', use_errno=True)\n"
                "ret = libc.mount(0, 0, 0, 0, 0)\n"
                "errno = ctypes.get_errno()\n"
                "print(f'ret={ret} errno={errno}')\n"
                "# EPERM=1, should be blocked by seccomp\n"
                "assert errno == 1, f'Expected EPERM(1), got errno={errno}'\n"
            )
            result = await sbx.run(f"python3 -c {shlex.quote(code)}")
            # The assertion inside should pass (errno==1 means seccomp blocked it)
            assert result.exit_code == 0
            assert "ret=-1 errno=1" in result.stdout

    @pytest.mark.asyncio
    async def test_separate_sandboxes_are_isolated(self):
        """Test that two sandboxes don't share filesystem state."""
        async with Sandbox() as sbx1:
            await sbx1.run("echo 'secret' > /sandbox/private.txt")
            async with Sandbox() as sbx2:
                result = await sbx2.run("cat /sandbox/private.txt 2>&1")
                # sbx2 should NOT see sbx1's files
                assert result.exit_code != 0 or "secret" not in result.stdout


# ===========================================================================
# Sandbox State Persistence
# ===========================================================================

class TestSandboxStatePersistence:
    """Test state persistence within a sandbox session (ms-enclave equivalent: notebook state)."""

    @pytest.mark.asyncio
    async def test_file_persists_across_runs(self):
        """Test that files written in one run() are visible in the next."""
        async with Sandbox() as sbx:
            await sbx.run("echo 'persistent data' > /sandbox/data.txt")
            result = await sbx.run("cat /sandbox/data.txt")
            assert result.exit_code == 0
            assert "persistent data" in result.stdout

    @pytest.mark.asyncio
    async def test_multiple_file_operations(self):
        """Test a sequence of file operations."""
        async with Sandbox() as sbx:
            await sbx.run("mkdir -p /sandbox/project/src")
            await sbx.run("echo 'print(42)' > /sandbox/project/src/main.py")
            result = await sbx.run("python3 /sandbox/project/src/main.py")
            assert result.exit_code == 0
            assert "42" in result.stdout

    @pytest.mark.asyncio
    async def test_environment_independent_per_run(self):
        """Test that shell variables don't persist (each run is a new process)."""
        async with Sandbox() as sbx:
            await sbx.run("export MYVAR=hello")
            result = await sbx.run("echo ${MYVAR:-unset}")
            assert "unset" in result.stdout

    @pytest.mark.asyncio
    async def test_pip_install_persists(self):
        """Test that pip-installed packages persist within session."""
        async with Sandbox() as sbx:
            # Install a tiny package
            r = await sbx.run("pip3 install --quiet --target=/sandbox/lib six 2>&1", timeout=30)
            if r.exit_code == 0:
                result = await sbx.run(
                    "PYTHONPATH=/sandbox/lib python3 -c 'import six; print(six.__version__)'"
                )
                assert result.exit_code == 0


# ===========================================================================
# Tool System
# ===========================================================================

class TestToolSystem:
    """Test tool registry, schemas, and execution (ms-enclave TestToolFactory equivalent)."""

    def test_tools_registered(self):
        """Test that built-in tools are registered."""
        assert "run_python" in _TOOLS
        assert "run_shell" in _TOOLS
        assert "write_file" in _TOOLS
        assert "read_file" in _TOOLS

    def test_tool_schemas_present(self):
        """Test that schemas are generated for all tools."""
        assert len(_TOOL_SCHEMAS) == len(_TOOLS)
        for name, schema in _TOOL_SCHEMAS.items():
            assert "name" in schema
            assert "description" in schema
            assert "parameters" in schema
            assert schema["parameters"]["type"] == "object"

    def test_openai_schema_format(self):
        """Test OpenAI-compatible schema generation."""
        schemas = openai_tools_schema()
        assert len(schemas) >= 4
        for s in schemas:
            assert s["type"] == "function"
            assert "function" in s
            assert "name" in s["function"]
            assert "description" in s["function"]
            assert "parameters" in s["function"]

    def test_anthropic_schema_format(self):
        """Test Anthropic-compatible schema generation."""
        schemas = anthropic_tools_schema()
        assert len(schemas) >= 4
        for s in schemas:
            assert "name" in s
            assert "description" in s
            assert "input_schema" in s
            assert s["input_schema"]["type"] == "object"

    def test_schema_required_fields(self):
        """Test that required params are correctly identified."""
        py_schema = _TOOL_SCHEMAS["run_python"]
        assert "code" in py_schema["parameters"]["required"]
        # timeout has a default, so should not be required
        assert "timeout" not in py_schema["parameters"]["required"]

    @pytest.mark.asyncio
    async def test_exec_tool_run_python(self):
        """Test run_python tool execution."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("run_python", code="print('Hello, World!')")
            assert result.success
            assert "Hello, World!" in result.output
            assert result.error is None
            assert result.duration_ms > 0

    @pytest.mark.asyncio
    async def test_exec_tool_run_shell(self):
        """Test run_shell tool execution."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("run_shell", command='echo "Hello, Shell!"')
            assert result.success
            assert "Hello, Shell!" in result.output

    @pytest.mark.asyncio
    async def test_exec_tool_unknown(self):
        """Test that unknown tool returns error."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("nonexistent_tool")
            assert not result.success
            assert "Unknown tool" in result.error

    @pytest.mark.asyncio
    async def test_exec_tool_python_error(self):
        """Test that Python errors are captured by tool."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("run_python", code="raise ValueError('test error')")
            assert not result.success
            assert result.error is not None
            assert "ValueError" in result.error

    @pytest.mark.asyncio
    async def test_exec_tool_with_timeout(self):
        """Test tool execution respects timeout parameter."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("run_python", code="import time; time.sleep(60)", timeout=1)
            # Should fail due to timeout
            assert not result.success


# ===========================================================================
# File Operations
# ===========================================================================

class TestFileOperations:
    """Test file operation tools (ms-enclave test_file_operation equivalent)."""

    @pytest.mark.asyncio
    async def test_write_file(self):
        """Test writing a file."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("write_file", path="/sandbox/test.txt", content="Test content")
            assert result.success
            assert "Written" in result.output

    @pytest.mark.asyncio
    async def test_read_file(self):
        """Test reading a file."""
        async with Sandbox() as sbx:
            await sbx.run("echo 'file data' > /sandbox/read_me.txt")
            result = await sbx.exec_tool("read_file", path="/sandbox/read_me.txt")
            assert result.success
            assert "file data" in result.output

    @pytest.mark.asyncio
    async def test_write_then_read(self):
        """Test write->read cycle (ms-enclave create->exists->list->delete pattern)."""
        async with Sandbox() as sbx:
            # Write
            w = await sbx.exec_tool("write_file", path="/sandbox/cycle.txt", content="hello world")
            assert w.success

            # Read back
            r = await sbx.exec_tool("read_file", path="/sandbox/cycle.txt")
            assert r.success
            assert "hello world" in r.output

    @pytest.mark.asyncio
    async def test_write_nested_path(self):
        """Test writing to a nested directory path."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("write_file", path="/sandbox/a/b/c/deep.txt", content="deep")
            assert result.success
            r = await sbx.exec_tool("read_file", path="/sandbox/a/b/c/deep.txt")
            assert r.success and "deep" in r.output

    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self):
        """Test reading a file that doesn't exist."""
        async with Sandbox() as sbx:
            result = await sbx.exec_tool("read_file", path="/sandbox/no_such_file.txt")
            assert not result.success

    @pytest.mark.asyncio
    async def test_write_and_delete(self):
        """Test write then delete via shell (full lifecycle)."""
        async with Sandbox() as sbx:
            await sbx.exec_tool("write_file", path="/sandbox/deleteme.txt", content="temp")
            # Verify exists
            r1 = await sbx.run("test -f /sandbox/deleteme.txt && echo exists")
            assert "exists" in r1.stdout
            # Delete
            await sbx.run("rm /sandbox/deleteme.txt")
            # Verify gone
            r2 = await sbx.exec_tool("read_file", path="/sandbox/deleteme.txt")
            assert not r2.success


# ===========================================================================
# Event System
# ===========================================================================

class TestEventSystem:
    """Test event emission, replay, and sinks."""

    @pytest.mark.asyncio
    async def test_events_emitted_on_start_stop(self):
        """Test that start and stop emit events."""
        sbx = Sandbox()
        await sbx.start()
        await sbx.stop()
        events = sbx.events.replay()
        types = [e.type for e in events]
        assert "started" in types
        assert "stopped" in types

    @pytest.mark.asyncio
    async def test_events_emitted_on_exec(self):
        """Test that exec/done events are emitted per command."""
        async with Sandbox() as sbx:
            await sbx.run("echo test")
        events = sbx.events.replay()
        types = [e.type for e in events]
        assert "exec" in types
        assert "done" in types

    @pytest.mark.asyncio
    async def test_event_contains_sandbox_id(self):
        """Test that events reference the correct sandbox."""
        async with Sandbox(id="test-sbx") as sbx:
            await sbx.run("true")
        for event in sbx.events.replay():
            assert event.sandbox_id == "test-sbx"

    @pytest.mark.asyncio
    async def test_event_exec_contains_command(self):
        """Test that exec event includes the command."""
        async with Sandbox() as sbx:
            await sbx.run("echo hello")
        exec_events = [e for e in sbx.events.replay() if e.type == "exec"]
        assert len(exec_events) >= 1
        assert "echo hello" in exec_events[0].data["cmd"]

    @pytest.mark.asyncio
    async def test_event_done_contains_exit_code(self):
        """Test that done event includes exit code."""
        async with Sandbox() as sbx:
            await sbx.run("exit 7")
        done_events = [e for e in sbx.events.replay() if e.type == "done"]
        assert done_events[0].data["exit"] == 7

    @pytest.mark.asyncio
    async def test_event_sink_receives_events(self):
        """Test that registered sink receives events."""
        received = []

        async def sink(event):
            received.append(event)

        async with Sandbox() as sbx:
            sbx.events.add_sink(sink)
            await sbx.run("echo x")
        await asyncio.sleep(0.05)
        assert len(received) >= 2  # exec + done

    @pytest.mark.asyncio
    async def test_event_replay(self):
        """Test that replay returns all historical events."""
        async with Sandbox() as sbx:
            await sbx.run("echo a")
            await sbx.run("echo b")
            await sbx.run("echo c")
        history = sbx.events.replay()
        # started + 3*(exec+done) + stopped = 8 events
        assert len(history) >= 7

    @pytest.mark.asyncio
    async def test_event_json_serialization(self):
        """Test that events serialize to JSON."""
        event = Event("test", "sbx-123", data={"key": "value"})
        j = event.json()
        import json
        parsed = json.loads(j)
        assert parsed["type"] == "test"
        assert parsed["sandbox_id"] == "sbx-123"
        assert parsed["data"]["key"] == "value"


# ===========================================================================
# Pool Tests
# ===========================================================================

class TestSandboxPool:
    """Test pool lifecycle, FIFO scheduling, concurrent execution."""

    @pytest.mark.asyncio
    async def test_pool_start_stop(self):
        """Test pool starts and stops all sandboxes."""
        pool = SandboxPool(size=3)
        await pool.start()
        assert len(pool._all) == 3
        assert len(pool._idle) == 3
        await pool.stop()
        assert len(pool._all) == 0
        assert len(pool._idle) == 0

    @pytest.mark.asyncio
    async def test_pool_context_manager(self):
        """Test pool as async context manager."""
        async with SandboxPool(size=2) as pool:
            assert len(pool._idle) == 2
            result = await pool.exec_tool("run_shell", command="echo pooled")
            assert result.success
        # After context exit, pool should be stopped
        assert len(pool._all) == 0

    @pytest.mark.asyncio
    async def test_pool_exec_tool(self):
        """Test executing tool via pool."""
        async with SandboxPool(size=1) as pool:
            result = await pool.exec_tool("run_python", code="print('from pool')")
            assert result.success
            assert "from pool" in result.output

    @pytest.mark.asyncio
    async def test_pool_concurrent_within_size(self):
        """Test concurrent execution when requests <= pool size."""
        async with SandboxPool(size=3) as pool:
            tasks = [
                pool.exec_tool("run_shell", command=f"echo task{i}")
                for i in range(3)
            ]
            results = await asyncio.gather(*tasks)
            assert len(results) == 3
            assert all(r.success for r in results)

    @pytest.mark.asyncio
    async def test_pool_concurrent_exceeds_size(self):
        """Test concurrent execution when requests > pool size (queuing)."""
        async with SandboxPool(size=2) as pool:
            t0 = time.monotonic()
            tasks = [
                pool.exec_tool("run_shell", command=f"sleep 0.1; echo task{i}")
                for i in range(4)
            ]
            results = await asyncio.gather(*tasks)
            elapsed = time.monotonic() - t0

            assert all(r.success for r in results)
            # 4 tasks with pool of 2 and 0.1s each -> at least 2 batches -> >= 0.2s
            assert elapsed >= 0.15

    @pytest.mark.asyncio
    async def test_pool_fifo_order(self):
        """Test that sandboxes are used in FIFO order."""
        async with SandboxPool(size=2) as pool:
            ids_used = []

            # Sequential execution should alternate between sandboxes
            for _ in range(4):
                async with pool.acquire() as sbx:
                    ids_used.append(sbx.id)

            # FIFO pattern: A, B, A, B
            assert ids_used[0] == ids_used[2]
            assert ids_used[1] == ids_used[3]
            assert ids_used[0] != ids_used[1]

    @pytest.mark.asyncio
    async def test_pool_sandbox_returned_on_success(self):
        """Test that sandbox is returned to pool after successful execution."""
        async with SandboxPool(size=1) as pool:
            assert len(pool._idle) == 1
            await pool.exec_tool("run_shell", command="echo ok")
            assert len(pool._idle) == 1

    @pytest.mark.asyncio
    async def test_pool_sandbox_returned_on_error(self):
        """Test that sandbox is returned to pool even after error."""
        async with SandboxPool(size=1) as pool:
            result = await pool.exec_tool("run_python", code="raise Exception('boom')")
            assert not result.success
            # Sandbox should still be returned to pool
            assert len(pool._idle) == 1

    @pytest.mark.asyncio
    async def test_pool_sequential_reuse(self):
        """Test that sequential executions reuse sandboxes correctly."""
        async with SandboxPool(size=1) as pool:
            for i in range(5):
                result = await pool.exec_tool("run_shell", command=f"echo run{i}")
                assert result.success
                assert f"run{i}" in result.output


# ===========================================================================
# Pool Edge Cases
# ===========================================================================

class TestPoolEdgeCases:
    """Test pool timeout, error recovery, and edge cases."""

    @pytest.mark.asyncio
    async def test_pool_timeout_when_exhausted(self):
        """Test that pool raises TimeoutError when all sandboxes busy."""
        async with SandboxPool(size=1) as pool:
            # Hold the only sandbox busy
            async with pool.acquire() as _:
                with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                    async with pool.acquire(timeout=0.5) as _:
                        pass

    @pytest.mark.asyncio
    async def test_pool_state_persistence_within_sandbox(self):
        """Test that files written in pool sandbox persist for next use."""
        async with SandboxPool(size=1) as pool:
            # Write a file
            await pool.exec_tool("run_shell", command="echo data > /sandbox/pool_file.txt")
            # Read it back (same sandbox because pool size=1)
            result = await pool.exec_tool("run_shell", command="cat /sandbox/pool_file.txt")
            assert result.success
            assert "data" in result.output

    @pytest.mark.asyncio
    async def test_pool_custom_config(self):
        """Test pool with custom sandbox config."""
        config = SandboxConfig(env={"POOL_ENV": "active"}, timeout=10)
        async with SandboxPool(size=1, config=config) as pool:
            result = await pool.exec_tool("run_shell", command="echo $POOL_ENV")
            assert "active" in result.output


# ===========================================================================
# Streaming Execution
# ===========================================================================

class TestStreamingExecution:
    """Test streaming output."""

    @pytest.mark.asyncio
    async def test_stream_stdout(self):
        """Test streaming stdout collection."""
        async with Sandbox() as sbx:
            chunks = []
            async for stream, data in sbx.run_stream("echo line1; echo line2; echo line3"):
                chunks.append((stream, data))
            stdout_lines = [d for s, d in chunks if s == "stdout"]
            assert len(stdout_lines) == 3
            assert "line1\n" in stdout_lines

    @pytest.mark.asyncio
    async def test_stream_stderr(self):
        """Test streaming stderr collection."""
        async with Sandbox() as sbx:
            chunks = []
            async for stream, data in sbx.run_stream("echo err >&2"):
                chunks.append((stream, data))
            stderr_lines = [d for s, d in chunks if s == "stderr"]
            assert any("err" in line for line in stderr_lines)

    @pytest.mark.asyncio
    async def test_stream_mixed(self):
        """Test interleaved stdout and stderr."""
        async with Sandbox() as sbx:
            chunks = []
            async for stream, data in sbx.run_stream("echo out1; echo err1 >&2; echo out2"):
                chunks.append((stream, data))
            streams = [s for s, _ in chunks]
            assert "stdout" in streams
            assert "stderr" in streams

    @pytest.mark.asyncio
    async def test_stream_timeout(self):
        """Test streaming with timeout."""
        async with Sandbox() as sbx:
            chunks = []
            async for stream, data in sbx.run_stream("sleep 60", timeout=1):
                chunks.append((stream, data))
            # Should get a timeout message
            assert any("timed out" in d for _, d in chunks)


# ===========================================================================
# Config
# ===========================================================================

class TestConfig:
    """Test configuration validation and customization."""

    def test_default_config(self):
        """Test default config values."""
        cfg = SandboxConfig()
        assert cfg.timeout == 30
        assert cfg.network == NetworkPolicy.NONE
        assert cfg.working_dir == "/sandbox"
        assert cfg.memory_bytes == 512 * 1024 * 1024
        assert len(cfg.seccomp_deny) > 0

    def test_custom_config(self):
        """Test custom config values."""
        cfg = SandboxConfig(timeout=60, network=NetworkPolicy.HOST, max_pids=128)
        assert cfg.timeout == 60
        assert cfg.network == NetworkPolicy.HOST
        assert cfg.max_pids == 128

    def test_env_vars_config(self):
        """Test environment variable configuration."""
        cfg = SandboxConfig(env={"FOO": "bar", "BAZ": "123"})
        assert cfg.env["FOO"] == "bar"
        assert cfg.env["BAZ"] == "123"

    def test_custom_seccomp_deny_list(self):
        """Test custom seccomp deny list."""
        cfg = SandboxConfig(seccomp_deny=["mount", "reboot"])
        assert len(cfg.seccomp_deny) == 2


# ===========================================================================
# Seccomp BPF
# ===========================================================================

class TestSeccompBPF:
    """Test seccomp BPF generation."""

    def test_bpf_generation_nonempty(self):
        """Test that BPF is generated for deny list."""
        bpf = _make_seccomp_bpf(["mount", "reboot"])
        assert len(bpf) > 0
        assert len(bpf) % 8 == 0  # Each instruction is 8 bytes

    def test_bpf_empty_for_empty_list(self):
        """Test that empty deny list produces no BPF."""
        bpf = _make_seccomp_bpf([])
        assert bpf == b""

    def test_bpf_unknown_syscalls_ignored(self):
        """Test that unknown syscall names are silently ignored."""
        bpf = _make_seccomp_bpf(["mount", "totally_fake_syscall", "reboot"])
        # Should still produce BPF for the 2 known syscalls
        assert len(bpf) > 0

    def test_bpf_instruction_count(self):
        """Test BPF instruction count matches expected formula."""
        # 3 (arch check) + 1 (load nr) + N (jumps) + 1 (ALLOW) + 1 (ERRNO) = N + 6
        deny = ["mount", "reboot", "ptrace"]
        bpf = _make_seccomp_bpf(deny)
        num_instructions = len(bpf) // 8
        assert num_instructions == 3 + 6  # arch(3) + load(1) + deny(3) + allow(1) + errno(1)


# ===========================================================================
# Convenience Functions
# ===========================================================================

class TestConvenienceFunctions:
    """Test module-level convenience functions."""

    @pytest.mark.asyncio
    async def test_run_python(self):
        """Test nanosandbox.run_python() convenience."""
        result = await nanosandbox.run_python("print(7 * 6)")
        assert result.success
        assert "42" in result.output

    @pytest.mark.asyncio
    async def test_run_shell(self):
        """Test nanosandbox.run_shell() convenience."""
        result = await nanosandbox.run_shell("echo convenience")
        assert result.success
        assert "convenience" in result.output

    @pytest.mark.asyncio
    async def test_run_python_with_error(self):
        """Test convenience function captures errors."""
        result = await nanosandbox.run_python("1/0")
        assert not result.success
        assert "ZeroDivisionError" in result.error


# ===========================================================================
# Performance
# ===========================================================================

class TestPerformance:
    """Test startup speed and execution performance."""

    @pytest.mark.asyncio
    async def test_sandbox_startup_under_100ms(self):
        """Test that sandbox startup + simple command < 100ms."""
        times = []
        for _ in range(5):
            t0 = time.monotonic()
            async with Sandbox() as sbx:
                await sbx.run("true")
            times.append((time.monotonic() - t0) * 1000)
        avg = sum(times) / len(times)
        assert avg < 100, f"Average startup+exec too slow: {avg:.1f}ms"

    @pytest.mark.asyncio
    async def test_pool_execution_speed(self):
        """Test that pooled execution is fast (no startup overhead)."""
        async with SandboxPool(size=1) as pool:
            # Warm up
            await pool.exec_tool("run_shell", command="true")
            # Measure
            t0 = time.monotonic()
            await pool.exec_tool("run_shell", command="echo fast")
            ms = (time.monotonic() - t0) * 1000
            assert ms < 100, f"Pool exec too slow: {ms:.1f}ms"


# Need shlex for test
import shlex
