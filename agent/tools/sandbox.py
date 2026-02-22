"""
Docker-based Python code execution sandbox.

Runs candidate code in an isolated container with:
  - No network access (network_mode="none")
  - Read-only code mount
  - Memory cap (128 MB) and CPU quota (50%)
  - 5-second wall-clock timeout
  - Injected security wrapper disabling os/subprocess/socket

The sandbox is used to execute model-generated assertions against candidate
code, replacing the model's subjective "vibes-based" scoring with actual
pass/fail results.

Usage:
    executor = SecureCodeExecutor()
    result = executor.execute(
        code="def solution(nums): return sum(nums)",
        test_cases=["assert solution([1,2,3]) == 6", "assert solution([]) == 0"],
    )
    # result = {"exit_code": 0, "output": "", "passed": True}
"""

from __future__ import annotations

import os
import re
import tempfile
import textwrap
from typing import List, Dict

import docker
from docker.errors import DockerException

_DOCKER_IMAGE = "python:3.10-slim"

# Security preamble injected before every candidate solution.
_SECURITY_PREAMBLE = textwrap.dedent("""\
    import sys as _sys

    # Disable dangerous stdlib modules before candidate code runs.
    _BLOCKED = ["os", "subprocess", "socket", "shutil", "pathlib",
                "importlib", "ctypes", "multiprocessing", "threading",
                "urllib", "http", "ftplib", "smtplib", "telnetlib"]
    for _m in _BLOCKED:
        _sys.modules[_m] = None  # type: ignore

    import builtins as _builtins
    _real_open = _builtins.open

    def _safe_open(file, mode="r", *args, **kwargs):
        raise PermissionError("File I/O is disabled in the sandbox.")

    _builtins.open = _safe_open
    __builtins__["open"] = _safe_open  # type: ignore

""")


def extract_assertions(model_response: str) -> List[str]:
    """
    Parse Python assertion lines from a model response.

    Looks for:
    1. Fenced code blocks (```python ... ```)
    2. Bare lines starting with "assert"

    Returns a deduplicated list of assertion strings.
    """
    assertions: List[str] = []

    # Extract from fenced blocks first.
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", model_response, re.DOTALL)
    for block in fenced:
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("assert"):
                assertions.append(stripped)

    # Also pick up bare assert lines outside fences.
    if not assertions:
        for line in model_response.splitlines():
            stripped = line.strip()
            if stripped.startswith("assert"):
                assertions.append(stripped)

    # Deduplicate while preserving order.
    seen: set[str] = set()
    result: List[str] = []
    for a in assertions:
        if a not in seen:
            seen.add(a)
            result.append(a)
    return result


class SecureCodeExecutor:
    """
    Executes candidate Python code inside a Docker container.

    Docker Desktop must be running. Pull the image once with:
        docker pull python:3.10-slim
    """

    def __init__(self, image: str = _DOCKER_IMAGE, timeout_sec: int = 5):
        self.image = image
        self.timeout_sec = timeout_sec
        try:
            self._client = docker.from_env()
            self._client.ping()
        except DockerException as e:
            raise RuntimeError(
                "Docker is not reachable. Make sure Docker Desktop is running.\n"
                f"Original error: {e}"
            ) from e

    def execute(
        self,
        code: str,
        test_cases: List[str],
        timeout_sec: int | None = None,
    ) -> Dict:
        """
        Run candidate code + assertions in an isolated container.

        Args:
            code:        Candidate's solution code (Python).
            test_cases:  List of assertion strings to execute after the solution.
            timeout_sec: Override the default timeout.

        Returns:
            {
                "exit_code": int,   # 0 = success
                "output":    str,   # stdout + stderr combined
                "passed":    bool,  # True iff exit_code == 0 and no AssertionError
                "error":     str,   # set on infrastructure failure, empty otherwise
            }
        """
        timeout = timeout_sec if timeout_sec is not None else self.timeout_sec

        script = (
            _SECURITY_PREAMBLE
            + "\n# --- Candidate solution ---\n"
            + code
            + "\n\n# --- Generated assertions ---\n"
            + "\n".join(test_cases)
            + "\n"
        )

        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
        )
        try:
            tmp.write(script)
            tmp.flush()
            tmp.close()

            container = self._client.containers.run(
                self.image,
                command=["python", "/sandbox/solution.py"],
                volumes={tmp.name: {"bind": "/sandbox/solution.py", "mode": "ro"}},
                mem_limit="128m",
                cpu_quota=50_000,   # 50% of one CPU core
                network_mode="none",
                detach=True,
                stdout=True,
                stderr=True,
            )

            try:
                result = container.wait(timeout=timeout)
                logs = container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
                exit_code: int = result["StatusCode"]
            except Exception:
                container.kill()
                logs = "Execution timed out."
                exit_code = -1
            finally:
                container.remove(force=True)

            passed = exit_code == 0 and "AssertionError" not in logs and "Error" not in logs
            return {
                "exit_code": exit_code,
                "output": logs.strip(),
                "passed": passed,
                "error": "",
            }

        except DockerException as e:
            return {
                "exit_code": -1,
                "output": "",
                "passed": False,
                "error": f"Docker error: {e}",
            }
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
