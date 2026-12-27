"""Run on stdin inside a newly built, unmounted container with networking disabled."""

import argparse
import os
from importlib.metadata import distributions
from pathlib import Path


def check_dashboard_lock(root: Path, installed: dict[str, str]) -> None:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    expected = {}
    for line in (root / "requirements.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith(("#", "--hash=")):
            continue
        dep = Requirement(line.rstrip(" \\"))
        if dep.marker is None or dep.marker.evaluate():
            (pin,) = dep.specifier
            assert pin.operator == "=="
            expected[canonicalize_name(dep.name)] = pin.version
    changed = sorted(
        name
        for name in installed.keys() | expected.keys()
        if installed.get(name) != expected.get(name)
    )
    if changed:
        raise SystemExit(f"Dashboard packages differ from requirements.txt: {changed}")


def check_image(role: str) -> None:
    if os.geteuid() == 0:
        raise SystemExit("Expected a non-root runtime user")
    installed = {pkg.name.lower().replace("_", "-"): pkg.version for pkg in distributions()}
    forbidden = {
        "aiosqlite",
        "fakeredis",
        "pre-commit",
        "pytest",
        "pytest-asyncio",
        "ruff",
        "virtualenv",
        "bitsandbytes",
        "datasets",
        "peft",
        "trl",
    }
    if role != "labeling":
        forbidden.update({"boto3", "botocore", "s3transfer"})
    if role != "space":
        forbidden.add("supervisor")
    unexpected = sorted(installed.keys() & forbidden)
    if unexpected:
        raise SystemExit(f"Unexpected packages in {role}: {unexpected}")

    root = Path("/dashboard" if role == "space-dashboard" else "/app")
    excluded = {".git", ".venv", "venv", "__pycache__", "tests", "backups", "secrets.toml"}
    for path in root.rglob("*"):
        if path.name in excluded or path.name.startswith(".env") or path.suffix in {".pem", ".key"}:
            raise SystemExit(f"Unexpected build input in {role}: {path.relative_to(root)}")

    # Load the actual SDKs without fetching weights, contacting a provider or
    # importing app settings. A valid package graph alone can't prove this works.
    if role in {"frontend", "space-dashboard"}:
        import streamlit
        from websockets.asyncio.client import connect

        check_dashboard_lock(root, installed)
        assert callable(streamlit.iframe) and callable(connect)
    else:
        from instructor.core import InstructorRetryException
        from sentence_transformers import SentenceTransformer

        assert issubclass(InstructorRetryException, Exception)
        assert callable(SentenceTransformer.get_embedding_dimension)
        if role == "labeling":
            import boto3

            assert callable(boto3.client)
        if role == "space" and "supervisor" not in installed:
            raise SystemExit("Missing Space process supervisor")
    print(f"Checked {role} image contents and imports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["api", "labeling", "frontend", "space", "space-dashboard"])
    check_image(parser.parse_args().role)
