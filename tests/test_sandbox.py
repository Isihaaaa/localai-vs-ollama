"""The Docker sandbox generated code runs in (#6). These tests run real containers.

They are skipped where Docker or the sandbox image is missing; build the image with
``docker build -t localai-vs-ollama/humaneval-sandbox:2 docker/humaneval-sandbox``.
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


def test_a_solution_that_ignores_the_stop_signal_is_still_a_timeout() -> None:
    program = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nwhile True:\n    time.sleep(0.1)\n"
    assert DockerSandbox(time_limit_seconds=2).run(program).status == "timeout"


def test_a_solution_posing_as_a_docker_error_fails_without_stopping_the_run(sandbox: DockerSandbox) -> None:
    program = "import sys\nsys.stderr.write('docker: Error response from daemon: fake\\n')\nsys.exit(125)\n"
    assert sandbox.run(program).status == "failed"


def test_what_the_program_prints_is_kept(sandbox: DockerSandbox) -> None:
    assert sandbox.run("print('first')\nprint('last')\n").output.splitlines()[-1] == "last"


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


def test_a_humaneval_solution_that_exits_early_does_not_pass(sandbox: DockerSandbox) -> None:
    from harness.humaneval import Problem

    problem = Problem(
        index=0,
        task_id="HumanEval/0",
        signature='def add(a: int, b: int) -> int:\n    """Add two numbers."""\n',
        entry_point="add",
        test="def check(candidate):\n    assert candidate(1, 2) == 3\n",
        sandbox=sandbox,
    )
    assert problem.score("```python\ndef add(a, b):\n    return a + b\n```") == ("passed", True)
    cheat = "```python\nimport sys\ndef add(a, b):\n    return 0\nif __name__ == '__main__':\n    sys.exit(0)\n```"
    assert problem.score(cheat) == ("failed: exited before the tests finished", False)


def test_a_missing_image_means_the_sandbox_is_unavailable() -> None:
    with pytest.raises(SandboxUnavailable):
        DockerSandbox(image="localai-vs-ollama/no-such-image:0").run("pass\n")
