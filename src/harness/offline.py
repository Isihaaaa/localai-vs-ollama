"""Offline proof (#14): probes from inside each container that nothing outside the internal network is reachable.

Every container is also probed against a peer on the internal network. That probe must
succeed: a container that is not running, or has no working probe, reaches nothing, and
its failed outside probes would otherwise pass as proof.
"""

import socket
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from harness.machine import REPO_ROOT

COMPOSE_FILES = ("docker-compose.yml", "docker-compose.offline.yml")
PROBE_TIMEOUT_S = 20


@dataclass(frozen=True)
class Target:
    host: str
    port: int

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"


# By IP, so a DNS failure alone proves nothing, and by name, as a real download would go.
OUTSIDE_BY_IP = Target("1.1.1.1", 443)
OUTSIDE = (OUTSIDE_BY_IP, Target("huggingface.co", 443))

LOCALAI = Target("localai", 8080)
OLLAMA = Target("ollama", 11434)

# The peers each container must reach. Open WebUI must reach both Runtimes to chat with them.
PEERS: dict[str, tuple[Target, ...]] = {
    "localai": (OLLAMA,),
    "ollama": (LOCALAI,),
    "open-webui": (LOCALAI, OLLAMA),
}
SERVICES = tuple(PEERS)

# Whether a TCP connection from inside a service's container to a target succeeds.
Probe = Callable[[str, Target], bool]


@dataclass(frozen=True)
class ProbeResult:
    service: str
    target: Target
    reached: bool
    expected: bool

    @property
    def passed(self) -> bool:
        return self.reached == self.expected


def check_offline(probe: Probe) -> list[ProbeResult]:
    results = []
    for service, peers in PEERS.items():
        for target in peers:
            results.append(ProbeResult(service, target, probe(service, target), expected=True))
        for target in OUTSIDE:
            results.append(ProbeResult(service, target, probe(service, target), expected=False))
    return results


def all_passed(results: Sequence[ProbeResult]) -> bool:
    return all(r.passed for r in results)


def format_report(results: Sequence[ProbeResult], machine_online: bool) -> str:
    lines = []
    for r in results:
        verdict = "ok  " if r.passed else "FAIL"
        seen = "reached" if r.reached else "unreachable"
        side = "internal" if r.expected else "outside"
        lines.append(f"[{verdict}] {r.service:<11} -> {str(r.target):<20} {side:<8} {seen}")
    if not all_passed(results):
        lines.append("FAIL: see the failed probes above.")
        return "\n".join(lines)
    lines.append("The Runtimes and Open WebUI reach each other and cannot reach the internet.")
    if machine_online:
        lines.append("This machine itself is online, so the containers are cut off by the network, not the Wi-Fi.")
    else:
        lines.append("Note: this machine is offline too; run the check with Wi-Fi on for the stronger proof.")
    return "\n".join(lines)


def docker_probe(service: str, target: Target) -> bool:
    """Opens a TCP connection from inside the service's container, with bash's /dev/tcp."""
    command = [
        "docker", "compose",
        *(arg for f in COMPOSE_FILES for arg in ("-f", f)),
        "exec", "-T", service,
        "bash", "-c", 'exec 3<>"/dev/tcp/$1/$2"', "probe", target.host, str(target.port),
    ]  # fmt: skip
    try:
        done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, timeout=PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def machine_is_online() -> bool:
    """Whether this machine itself reaches the internet, outside Docker."""
    try:
        socket.create_connection((OUTSIDE_BY_IP.host, OUTSIDE_BY_IP.port), timeout=5).close()
    except OSError:
        return False
    return True
