"""Check merged Compose models with synthetic files, without starting any service."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEV_PORTS = {
    ("api", "8010", 8000),
    ("frontend", "8511", 8501),
    ("postgres", "5433", 5432),
    ("redis", "6380", 6379),
    ("neo4j", "7475", 7474),
    ("neo4j", "7688", 7687),
    ("qdrant", "6334", 6333),
    ("ollama", "11435", 11434),
}


@pytest.mark.parametrize("variant", ["dev", "prod", "cpu", "gpu"])
def test_compose_boundary(tmp_path, variant):
    if not shutil.which("docker"):
        pytest.skip("Docker Compose is required to validate merged service configuration")
    base = "docker-compose.yml" if variant == "dev" else "docker-compose.prod.yml"
    env_file = ".env" if variant == "dev" else ".env.production"
    (tmp_path / env_file).write_text(
        "DOMAIN=synthetic.invalid\nPOSTGRES_USER=fixture\nPOSTGRES_PASSWORD=fixture\n"
        "POSTGRES_DB=fixture\nREDIS_PASSWORD=fixture\nNEO4J_USER=fixture\nNEO4J_PASSWORD=fixture\n"
    )
    command = ["docker", "compose", "--env-file", env_file, "--profile", "local-llm"]
    if variant == "dev":
        command.extend(["--profile", "labeling"])
    files = [base]
    if variant in ("cpu", "gpu"):
        files.append(f"docker-compose.{variant}.yml")
    for name in files:
        shutil.copyfile(ROOT / name, tmp_path / name)
        command.extend(["-f", name])
    output = subprocess.check_output(
        [*command, "config", "--format", "json"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HOME": str(Path.home())},
    )
    services = json.loads(output)["services"]
    ports = set()
    for name, config in services.items():
        assert config.get("network_mode") != "host"
        for volume in config.get("volumes", []):
            if volume["type"] == "bind":
                source = Path(volume["source"]).resolve()
                assert source.is_relative_to(tmp_path.resolve())
                assert ".aws" not in source.parts
                assert ".aws" not in Path(volume["target"]).parts
        for port in config.get("ports", []):
            if name == "caddy" and variant != "dev":
                assert port["published"] in ("80", "443")
                continue
            assert port.get("host_ip") == "127.0.0.1", (name, port)
            ports.add((name, port["published"], port["target"]))

    if variant == "dev":
        assert ports == DEV_PORTS
        assert services["labeling"]["profiles"] == ["labeling"]
        assert services["labeling"]["build"]["target"] == "labeling"
        assert not services["labeling"].get("ports")
    else:
        assert services["frontend"]["environment"]["API_URL"] == "https://synthetic.invalid:8443"
        assert ports == (set() if variant == "prod" else {("api", "8000", 8000)})
