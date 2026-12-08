"""Offline proof (#14): the Runtimes and Open WebUI run on an internal network and cannot reach the internet."""

from typing import Any

import pytest
import yaml

from harness.machine import REPO_ROOT
from harness.offline import OUTSIDE, OUTSIDE_BY_IP, PEERS, SERVICES, Target, all_passed, check_offline, format_report

INTERNAL = set(SERVICES) | {t.host for peers in PEERS.values() for t in peers}


def offline_containers(service: str, target: Target) -> bool:
    """A probe of a working offline stack: every container reaches its peers and nothing outside."""
    return target.host in INTERNAL


def test_containers_that_reach_only_each_other_pass() -> None:
    results = check_offline(offline_containers)
    assert results and all_passed(results)
    probed = {r.service for r in results}
    assert probed == set(SERVICES) == {"localai", "ollama", "open-webui"}


@pytest.mark.parametrize("leaking", SERVICES)
def test_a_container_that_reaches_the_internet_fails(leaking: str) -> None:
    def probe(service: str, target: Target) -> bool:
        return offline_containers(service, target) or service == leaking

    failed = [r for r in check_offline(probe) if not r.passed]
    assert failed and {r.service for r in failed} == {leaking}
    assert {r.target for r in failed} == set(OUTSIDE)


def test_the_outside_is_probed_by_ip_and_by_name() -> None:
    """By IP, so a DNS failure alone proves nothing."""
    assert OUTSIDE_BY_IP in OUTSIDE and OUTSIDE_BY_IP.host.replace(".", "").isdigit()
    assert any(not t.host.replace(".", "").isdigit() for t in OUTSIDE)


@pytest.mark.parametrize("down", SERVICES)
def test_a_container_that_reaches_nothing_proves_nothing(down: str) -> None:
    """Not running, or no working probe: its failed outside probes must not count as a pass."""

    def probe(service: str, target: Target) -> bool:
        return service != down and offline_containers(service, target)

    failed = [r for r in check_offline(probe) if not r.passed]
    assert any(r.service == down and r.target.host in INTERNAL for r in failed)


def test_open_webui_must_reach_both_runtimes() -> None:
    def probe(service: str, target: Target) -> bool:
        return offline_containers(service, target) and not (service == "open-webui" and target.host == "ollama")

    [failed] = [r for r in check_offline(probe) if not r.passed]
    assert (failed.service, failed.target) == ("open-webui", Target("ollama", 11434))


def test_the_report_names_every_probe_and_the_verdict() -> None:
    report = format_report(check_offline(offline_containers), machine_online=True)
    for service in SERVICES:
        assert service in report
    for target in OUTSIDE:
        assert f"{target.host}:{target.port}" in report
    assert "cannot reach the internet" in report

    leaking = format_report(check_offline(lambda s, t: True), machine_online=True)
    assert "FAIL" in leaking and "cannot reach the internet" not in leaking
    assert "cut off" not in leaking


def test_the_report_says_when_the_proof_is_weak_because_this_machine_is_offline() -> None:
    assert "this machine is offline too" in format_report(check_offline(offline_containers), machine_online=False)


# --- the compose overlay -------------------------------------------------------------------


def offline_compose() -> dict[str, Any]:
    text = (REPO_ROOT / "docker-compose.offline.yml").read_text(encoding="utf-8")
    loaded: dict[str, Any] = yaml.safe_load(text.replace("!reset", ""))
    return loaded


def test_the_overlay_network_is_internal() -> None:
    compose = offline_compose()
    assert compose["networks"]["offline"]["internal"] is True


@pytest.mark.parametrize("service", SERVICES)
def test_the_runtimes_and_open_webui_are_only_on_the_internal_network(service: str) -> None:
    assert offline_compose()["services"][service]["networks"] == ["offline"]


@pytest.mark.parametrize("service", SERVICES)
def test_the_runtimes_and_open_webui_publish_no_ports_themselves(service: str) -> None:
    """A port on an internal-only container is not reachable from the host; the gateway publishes it."""
    text = (REPO_ROOT / "docker-compose.offline.yml").read_text(encoding="utf-8")
    ports = offline_compose()["services"][service].get("ports")
    assert not ports
    if service != "open-webui":
        assert f"  {service}:\n    ports: !reset []" in text


def test_the_gateway_publishes_the_runtimes_and_open_webui_to_the_host() -> None:
    gateway = offline_compose()["services"]["gateway"]
    assert set(gateway["networks"]) == {"offline", "outside"}
    assert set(gateway["ports"]) == {"127.0.0.1:3000:3000", "127.0.0.1:8080:8080", "127.0.0.1:11434:11434"}
    conf = (REPO_ROOT / "docker" / "gateway" / "nginx.conf").read_text(encoding="utf-8")
    for listen, upstream in [(3000, "open-webui:8080"), (8080, "localai:8080"), (11434, "ollama:11434")]:
        assert f"listen {listen};" in conf and f"proxy_pass {upstream};" in conf


def test_every_other_service_stays_off_the_outside_network() -> None:
    services = offline_compose()["services"]
    for name, service in services.items():
        if name != "gateway":
            assert "outside" not in service.get("networks", []), name


def test_open_webui_is_connected_to_both_runtimes_and_not_to_claude() -> None:
    environment = offline_compose()["services"]["open-webui"]["environment"]
    assert environment["OLLAMA_BASE_URL"] == "http://ollama:11434"
    assert environment["OPENAI_API_BASE_URL"] == "http://localai:8080/v1"
    assert environment["OFFLINE_MODE"] == "true"
    text = str(environment).lower()
    assert "anthropic" not in text and "claude" not in text
