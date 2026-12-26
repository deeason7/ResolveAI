"""Release preparation works with divergent history in a disposable Git repository."""

import subprocess
import sys
from pathlib import Path

import pytest

PREPARE = Path(__file__).resolve().parents[2] / "scripts" / "prepare_space_release.py"
HEADER = b"---\r\ntitle: Synthetic fixture\r\nsdk: docker\r\napp_port: 7860\r\n---\r\n"
APP_README = b"# Reviewed application\n\nInstallation and verification.\n"


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def commit(repo: Path, files: dict[str, bytes], message: str) -> str:
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        git(repo, "add", "--", name)
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD").decode().strip()


def prepare(repo: Path, source: str, deployed: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PREPARE), source, deployed, "main"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def release_history(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.name", "Release Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    base = commit(tmp_path, {"README.md": b"# Base\n", "frontend.py": b"base\n"}, "base")
    git(tmp_path, "branch", "deploy", base)
    source = commit(
        tmp_path, {"README.md": APP_README, "frontend.py": b"reviewed\n"}, "checked release"
    )
    git(tmp_path, "switch", "-q", "deploy")
    deployed = commit(
        tmp_path,
        {
            "README.md": HEADER + b"\n# Incumbent Space body\n",
            "frontend.py": b"old deployment-specific copy\n",
            "old-release-note.txt": b"deploy-only file\n",
        },
        "incumbent deploy",
    )
    return tmp_path, base, source, deployed


def test_prepared_tree_preserves_only_space_metadata_and_keeps_both_parents(release_history):
    repo, _, source, deployed = release_history
    previous_refs = git(repo, "show-ref")
    result = prepare(repo, source, deployed)
    assert result.returncode == 0, result.stderr
    ready = result.stdout.strip()
    assert git(repo, "show", "-s", "--format=%P", ready).decode().split() == [deployed, source]
    assert git(repo, "diff", "--name-only", source, ready).splitlines() == [
        b"README.md",
        b"backend/BUILD_REVISION",
    ]
    assert git(repo, "show", f"{ready}:README.md") == HEADER + b"\n" + APP_README
    assert git(repo, "show", f"{ready}:backend/BUILD_REVISION") == source.encode() + b"\n"
    assert git(repo, "show-ref") == previous_refs
    assert git(repo, "status", "--porcelain") == b""

    repeated = prepare(repo, source, ready)
    assert repeated.returncode == 0, repeated.stderr
    assert repeated.stdout.strip() == ready


def test_refuses_older_source_after_a_stamped_release(release_history):
    repo, base, source, deployed = release_history
    ready = prepare(repo, source, deployed)
    assert ready.returncode == 0, ready.stderr
    rejected = prepare(repo, base, ready.stdout.strip())
    assert rejected.returncode != 0
    assert "predates the deployed source" in rejected.stderr


def test_same_source_retry_rejects_runtime_drift(release_history):
    repo, _, source, deployed = release_history
    ready = prepare(repo, source, deployed)
    assert ready.returncode == 0, ready.stderr
    git(repo, "switch", "--detach", ready.stdout.strip())
    tampered = commit(repo, {"frontend.py": b"unreviewed release edit\n"}, "deploy drift")

    rejected = prepare(repo, source, tampered)
    assert rejected.returncode != 0
    assert "differs from its stamped source" in rejected.stderr


@pytest.mark.parametrize(
    ("readme", "message"),
    [
        (b"# Missing metadata\n", "must begin with a Space front matter block"),
        (HEADER.replace(b"sdk: docker", b"sdk: static"), "must set sdk to docker"),
        (HEADER.replace(b"app_port: 7860", b"app_port: 8000"), "must set app_port to 7860"),
    ],
)
def test_refuses_invalid_space_metadata(release_history, readme, message):
    repo, _, source, _ = release_history
    deployed = commit(repo, {"README.md": readme}, "invalid Space metadata")
    rejected = prepare(repo, source, deployed)
    assert rejected.returncode != 0
    assert message in rejected.stderr
    assert git(repo, "rev-parse", "deploy").decode().strip() == deployed


def test_refuses_source_outside_main(release_history):
    repo, _, _, deployed = release_history
    rejected = prepare(repo, deployed, deployed)
    assert rejected.returncode != 0
    assert "selected release must be on main" in rejected.stderr


def test_new_release_rejects_existing_drift(release_history):
    repo, _, source, deployed = release_history
    ready = prepare(repo, source, deployed)
    assert ready.returncode == 0, ready.stderr
    git(repo, "switch", "--detach", ready.stdout.strip())
    drift = commit(repo, {"frontend.py": b"unexpected change\n"}, "drift")
    git(repo, "switch", "main")
    newer = commit(repo, {"frontend.py": b"new release\n"}, "next")
    result = prepare(repo, newer, drift)
    assert result.returncode != 0
    assert "differs from its stamped source" in result.stderr


def test_resume_after_partial_publication_and_refuse_concurrent_change(release_history):
    repo, _, source, deployed = release_history
    git(repo, "branch", "space", deployed)
    ready = prepare(repo, source, deployed).stdout.strip()
    git(repo, "switch", "main")
    git(repo, "update-ref", "refs/heads/deploy", ready, deployed)
    # Simulate a failure between GitHub and Space publication.
    retry = prepare(repo, source, "deploy")
    assert retry.returncode == 0 and retry.stdout.strip() == ready
    git(repo, "update-ref", "refs/heads/space", ready, deployed)
    assert git(repo, "rev-parse", "deploy") == git(repo, "rev-parse", "space")

    newer = commit(repo, {"frontend.py": b"updated\n"}, "next")
    candidate = prepare(repo, newer, ready)
    assert candidate.returncode == 0, candidate.stderr
    git(repo, "switch", "space")
    moved = commit(repo, {"new.txt": b"independent\n"}, "concurrent change")
    git(repo, "switch", "main")
    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "push", ".", f"{candidate.stdout.strip()}:refs/heads/space")
    assert git(repo, "rev-parse", "space").decode().strip() == moved


@pytest.mark.parametrize(
    ("revision", "redis", "flag", "expected"),
    [
        ("old", "ok", False, False),
        ("new", "unavailable", False, False),
        ("new", "ok", "false", False),
        ("new", "ok", True, False),
        ("new", "ok", None, False),
        ("new", "ok", 0, False),
        ("new", "ok", False, True),
    ],
)
def test_serving_checks_revision_dependencies_and_contract(
    monkeypatch, revision, redis, flag, expected
):
    import runpy

    serving = runpy.run_path(str(PREPARE.with_name("verify_space_release.py")))["serving"]
    calls = []

    def read(path, token=None):
        calls.append((path, token))
        if path == "ready":
            return {
                "revision": revision,
                "status": "ready",
                "checks": {"database": "ok", "schema": "ok", "redis": redis},
            }
        return {"public_registration_enabled": flag}

    monkeypatch.setitem(serving.__globals__, "read", read)
    assert serving("new", "fixture") is expected
    assert calls[0] == ("ready", "fixture")
    if len(calls) > 1:
        assert calls[1] == ("auth/capabilities", None)
