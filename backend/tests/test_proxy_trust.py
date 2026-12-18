"""The Space gateway accepts identity from the hosting ingress only.
Uvicorn receives one address from nginx on loopback. Both trust boundaries
must remain narrow to preserve audit and rate-limit identity.
"""

import ipaddress
import re
from pathlib import Path

import pytest

DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"


@pytest.fixture(scope="module")
def forwarded_allow_ips() -> str:
    text = DOCKERFILE.read_text()
    match = re.search(r"FORWARDED_ALLOW_IPS=(\S+)", text)
    assert match, "the Space image must set FORWARDED_ALLOW_IPS"
    return match.group(1).rstrip("\\").strip()


def test_forwarded_allow_ips_is_set(forwarded_allow_ips: str) -> None:
    assert forwarded_allow_ips


def test_forwarded_allow_ips_is_not_wildcard(forwarded_allow_ips: str) -> None:
    """`*` makes uvicorn take the client-controlled end of the chain."""
    assert forwarded_allow_ips != "*", (
        "FORWARDED_ALLOW_IPS='*' sets always_trust, which returns "
        "x_forwarded_for_hosts[0] -- the entry a caller can inject. Use a CIDR "
        "so uvicorn walks the chain in reverse to the first untrusted hop."
    )


def test_forwarded_allow_ips_is_a_private_network(forwarded_allow_ips: str) -> None:
    assert ipaddress.ip_network(forwarded_allow_ips) == ipaddress.ip_network("127.0.0.1/32")
    gateway = (DOCKERFILE.parent / "hosting/nginx.conf").read_text()
    assert re.findall(r"set_real_ip_from\s+([^;]+);", gateway) == ["10.0.0.0/8"]
    assert "real_ip_recursive on;" in gateway
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in gateway
