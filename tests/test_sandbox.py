"""The Docker sandbox generated code runs in (#6). These tests run real containers.

They are skipped where Docker or the sandbox image is missing; build the image with
``docker build -t localai-vs-ollama/humaneval-sandbox:1 docker/humaneval-sandbox``.
"""

import subprocess
import time

import pytest

from harness.sandbox import IMAGE, DockerSandbox, SandboxUnavailable


def _image_present() -> bool:
    try:
        done = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


pytestmark = pytest.mark.skipif(not _image_present(), reason=f"Docker or the {IMAGE} image is missing")


@pytest.fixture(scope="module")
def sandbox() -> DockerSandbox:
    return DockerSandbox(time_limit_seconds=10)


def test_a_program_that_exits_cleanly_passes(sandbox: DockerSandbox) -> None:
    verdict = sandbox.run("import numpy as np\nassert np.allclose([1.0], [1.0 + 1e-9])\n")
    assert verdict.status == "passed"


def test_a_failing_assertion_fails_with_the_error_as_detail(sandbox: DockerSandbox) -> None:
    verdict = sandbox.run("def check():\n    assert 1 == 2\ncheck()\n")
    assert verdict.status == "failed"
    assert "AssertionError" in verdict.detail


def test_code_that_does_not_compile_fails(sandbox: DockerSandbox) -> None:
    verdict = sandbox.run("def broken(:\n")
    assert verdict.status == "failed"
    assert "SyntaxError" in verdict.detail


def test_a_hanging_solution_is_stopped_at_the_time_limit() -> None:
    started = time.monotonic()
    verdict = DockerSandbox(time_limit_seconds=3).run("while True:\n    pass\n")
    assert verdict.status == "timeout"
    assert time.monotonic() - started < 30


def test_the_sandbox_has_no_network(sandbox: DockerSandbox) -> None:
    program = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "except OSError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit('reached the network')\n"
    )
    assert sandbox.run(program).status == "passed"


def test_the_file_system_is_read_only_outside_tmp(sandbox: DockerSandbox) -> None:
    program = (
        "open('/tmp/scratch', 'w').write('ok')\n"
        "try:\n"
        "    open('/usr/evil', 'w')\n"
        "except OSError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit('wrote outside /tmp')\n"
    )
    assert sandbox.run(program).status == "passed"


def test_endless_output_does_not_fill_memory(sandbox: DockerSandbox) -> None:
    verdict = DockerSandbox(time_limit_seconds=3).run("while True:\n    print('x' * 10000)\n")
    assert verdict.status == "timeout"


def test_a_missing_image_means_the_sandbox_is_unavailable() -> None:
    with pytest.raises(SandboxUnavailable):
        DockerSandbox(image="localai-vs-ollama/no-such-image:0").run("pass\n")
