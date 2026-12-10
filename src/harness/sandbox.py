"""Running generated code in isolation: a fresh Docker container per program (#6, #7).

The container has no network, no capabilities, a read-only file system (a small
``/tmp`` aside), limited memory, CPU and processes, and a time limit. A broken
or hanging solution therefore ends as a ``failed`` or ``timeout`` verdict; it
cannot crash or stall the run, nor touch the machine. The program is passed on
stdin, so nothing is mounted from the host.

The default image is ``docker/humaneval-sandbox``: Python with numpy. Every
other HumanEval language brings its own image and command (``humaneval.Language``).
An image is built once (``ensure_image``) and then used offline.
"""

import re
import subprocess
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal, Protocol

from harness.runtimes import RuntimeUnavailable

IMAGE = "localai-vs-ollama/humaneval-sandbox:2"
"""Bump the tag when the Dockerfile changes, so every machine rebuilds it."""
DEFAULT_TIME_LIMIT_SECONDS = 30.0
"""Per program, all its tests together; the slowest canonical HumanEval+ solution needs about 10 s."""
# Exit code of coreutils `timeout` when it stopped the program.
_TIMED_OUT = 124
_KILLED = 137
# Docker's own exit code when it could not run the container at all.
_DOCKER_FAILED = 125
# Extra time for starting and removing the container before the harness gives up on it.
_CONTAINER_GRACE_SECONDS = 60.0
_DETAIL_BYTES = 2000

Status = Literal["passed", "failed", "timeout"]
_ERROR_LINE = re.compile(r"error|exception|assertion failed", re.IGNORECASE)


class SandboxUnavailable(RuntimeUnavailable):
    """The sandbox could not run a program at all (Docker down, image missing).

    Not a verdict on the program: the run stops and resumes later, like with a lost Runtime.
    """


@dataclass(frozen=True)
class Verdict:
    """How a program ended in the sandbox."""

    status: Status
    detail: str = ""
    """The end of what it wrote to stderr, e.g. the assertion that failed."""
    output: str = ""
    """The end of what it wrote to stdout."""

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def label(self) -> str:
        """One short line for the journal: ``passed``, ``timeout`` or ``failed: <error line>``.

        The error line is the last unindented line that names an error, exception
        or failed assertion (a compiler's message, Python's ``AssertionError``, the
        JVM's ``Exception in thread``), not a stack frame or a source excerpt after
        it; failing that, the last line.
        """
        if self.status != "failed":
            return self.status
        lines = [line.rstrip() for line in self.detail.splitlines() if line.strip()]
        errors = [line for line in lines if not line[0].isspace() and _ERROR_LINE.search(line)]
        chosen = (errors or lines or [""])[-1].strip()
        return f"failed: {chosen[:200]}" if chosen else "failed"


class Sandbox(Protocol):
    def run(self, program: str) -> Verdict:
        """Run a program; it passes if it exits with status 0 within the time limit.

        Exit status 0 alone does not prove the tests ran: the caller checks ``output``
        for a marker its program prints last (``humaneval.Problem``).
        """
        ...


PYTHON = ("python", "-I", "-")


class DockerSandbox:
    """One fresh container per program.

    ``command`` reads the program from stdin inside ``image``: Python for
    HumanEval+; another language brings its own image and command (a compile
    and run script), and keeps the isolation, limits and verdicts here.
    """

    def __init__(
        self,
        image: str = IMAGE,
        time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
        docker: str = "docker",
        command: Sequence[str] = PYTHON,
    ) -> None:
        self.image = image
        self.time_limit_seconds = time_limit_seconds
        self._docker = docker
        self._command = list(command)

    def describe(self) -> str:
        return f"Docker {self.image}, no network, {self.time_limit_seconds:g} s per problem"

    def run(self, program: str) -> Verdict:
        verdict = self._run(program)
        assert verdict is not None, "only a probe returns None"
        return verdict

    def _run(self, program: str, probing: bool = False) -> Verdict | None:
        """The program's verdict; a ``probing`` run returns None if the sandbox itself failed."""
        name = f"harness-sandbox-{uuid.uuid4().hex[:12]}"
        command = [
            self._docker, "run", "--rm", "-i", "--name", name,
            "--pull", "never",
            "--network", "none",
            "--log-driver", "none",
            "--read-only", "--tmpfs", "/tmp:rw,size=64m",
            "--memory", "1g", "--memory-swap", "1g",
            "--cpus", "1", "--pids-limit", "128",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            self.image,
            # TERM at the limit (exit 124), KILL two seconds later for a program that ignores TERM (exit 137).
            "timeout", "-k", "2", f"{self.time_limit_seconds:g}", *self._command,
        ]  # fmt: skip
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError as error:
            raise SandboxUnavailable(f"Docker could not be started for the code sandbox: {error}.") from error
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        out, err = _Tail(process.stdout), _Tail(process.stderr)
        started = time.monotonic()
        finished = False
        try:
            try:
                process.stdin.write(program.encode("utf-8"))
                process.stdin.close()
            except OSError:
                pass  # The container ended before reading all of it; its exit code says why.
            try:
                code = process.wait(timeout=self.time_limit_seconds + _CONTAINER_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                return Verdict("timeout", err.text(), out.text())
            finished = True
        finally:
            if not finished:  # timed out, or Ctrl+C: never leave the container running
                self._kill(name, process)
            out.join()
            err.join()
        elapsed = time.monotonic() - started
        detail, output = err.text(), out.text()
        if code == 0:
            return Verdict("passed", detail, output)
        if code == _DOCKER_FAILED and _from_docker(detail):
            # A program can print the same and exit 125: only a sandbox that cannot run
            # even an empty program is lost.
            if probing:
                return None
            if self._run("pass\n", probing=True) is None:
                raise SandboxUnavailable(f"The code sandbox ({self.image}) could not run: {detail.strip()}")
        if code == _TIMED_OUT or (code == _KILLED and elapsed >= self.time_limit_seconds):
            return Verdict("timeout", f"stopped after {self.time_limit_seconds:g} s", output)
        if code == _KILLED and not detail.strip():
            return Verdict("failed", "killed, most likely for using more than the memory limit", output)
        return Verdict("failed", detail or f"exit code {code}", output)

    def _kill(self, name: str, process: "subprocess.Popen[bytes]") -> None:
        subprocess.run([self._docker, "kill", name], capture_output=True, timeout=60, check=False)
        process.kill()
        process.wait()

    def ensure_image(self, build_context: Path) -> None:
        """Build the image from ``build_context`` unless this machine already has it."""
        if self._image_present():
            return
        try:
            subprocess.run(
                [self._docker, "build", "-t", self.image, str(build_context)],
                check=True,
                timeout=1800,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise SandboxUnavailable(
                f"The code sandbox image {self.image} could not be built from {build_context}: {error}."
            ) from error

    def _image_present(self) -> bool:
        try:
            done = subprocess.run(
                [self._docker, "image", "inspect", self.image], capture_output=True, timeout=60, check=False
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise SandboxUnavailable(f"Docker is not available for the code sandbox: {error}.") from error
        return done.returncode == 0


def _from_docker(detail: str) -> bool:
    """Whether stderr is Docker's own complaint rather than the program's."""
    text = detail.strip()
    return text.startswith(("docker:", "Unable to find image", "Error response from daemon"))


class _Tail:
    """Reads a stream to its end in the background, keeping only its last bytes.

    A program that prints without end fills neither memory nor disk.
    """

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self._kept = bytearray()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while chunk := self._stream.read(65536):
            self._kept += chunk
            del self._kept[:-_DETAIL_BYTES]

    def join(self) -> None:
        self._thread.join(timeout=10)

    def text(self) -> str:
        return bytes(self._kept).decode("utf-8", errors="replace")
