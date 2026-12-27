"""Detect drift between the installers used by CI, containers and local hooks."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def test_external_actions_are_pinned_consistently():
    pins = {}
    for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]):
        workflow = yaml.safe_load(path.read_text())
        assert workflow["permissions"] == {"contents": "read"}
        for job in workflow["jobs"].values():
            for step in (job, *job.get("steps", [])):
                action = step.get("uses", "")
                if not action or action.startswith("./"):
                    continue
                repo, _, ref = action.partition("@")
                assert re.fullmatch("[0-9a-f]{40}", ref), action
                assert pins.setdefault(repo, ref) == ref, action
                if repo == "actions/checkout" and path.name == "ci.yml":
                    assert step["with"]["persist-credentials"] is False
    assert "actions/checkout" in pins


def test_ci_and_images_use_the_same_installers():
    ci = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    uv_versions = {
        step["with"]["version"]
        for job in ci["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    }
    python_images, uv_images = set(), set()
    for name in ("Dockerfile", "backend/Dockerfile", "frontend/Dockerfile"):
        dockerfile = (ROOT / name).read_text()
        python_image = next(
            line.split()[1] for line in dockerfile.splitlines() if line.startswith("FROM ")
        )
        assert re.fullmatch(r"python:3\.11-slim@sha256:[0-9a-f]{64}", python_image)
        python_images.add(python_image)
        match = re.search(r"^COPY --from=ghcr.io/astral-sh/uv:(\S+) ", dockerfile, re.M)
        assert match, name
        uv_images.add(match[1])
    assert len(python_images) == len(uv_images) == 1
    version, _, digest = uv_images.pop().partition("@")
    assert re.fullmatch("sha256:[0-9a-f]{64}", digest)
    assert uv_versions == {version}


def test_ruff_hook_tracks_the_locked_version():
    lock = tomllib.loads((ROOT / "backend/uv.lock").read_text())
    version = next(pkg["version"] for pkg in lock["package"] if pkg["name"] == "ruff")
    hooks = (ROOT / ".pre-commit-config.yaml").read_text()
    repo = next(
        entry
        for entry in yaml.safe_load(hooks)["repos"]
        if entry["repo"] == "https://github.com/astral-sh/ruff-pre-commit"
    )
    assert re.fullmatch("[0-9a-f]{40}", repo["rev"])
    assert f"rev: {repo['rev']} # v{version}" in {line.strip() for line in hooks.splitlines()}
    assert [hook["id"] for hook in repo["hooks"]] == ["ruff-check", "ruff-format"]
