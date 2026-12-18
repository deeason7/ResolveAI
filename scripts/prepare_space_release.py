"""Prepare a Space commit from a verified source without changing any refs."""

import argparse
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

README = "README.md"
REVISION_MARKER = "backend/BUILD_REVISION"


def git(*args: str, data: bytes | None = None, env: dict[str, str] | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(Path.cwd()), *args],
        input=data,
        env=env,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def resolve_commit(ref: str) -> str:
    return git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()


def require_ancestor(ancestor: str, descendant: str, message: str) -> None:
    try:
        git("merge-base", "--is-ancestor", ancestor, descendant)
    except subprocess.CalledProcessError as error:
        if error.returncode == 1:
            raise ValueError(message) from error
        raise


def space_front_matter(readme: bytes) -> bytes:
    header = re.match(rb"\A---\r?\n(.*?)^---\r?\n", readme, re.MULTILINE | re.DOTALL)
    if header is None:
        raise ValueError("The deploy README must begin with a Space front matter block.")
    for key, value in [(b"sdk", b"docker"), (b"app_port", b"7860")]:
        entries = re.findall(rb"^" + key + rb":[ \t]*([^\r\n]*)\r?$", header[1], re.MULTILINE)
        if [entry.strip() for entry in entries] != [value]:
            raise ValueError(f"The Space front matter must set {key.decode()} to {value.decode()}.")
    return header[0]


def prepare_release(source_ref: str, deployed_ref: str, main_ref: str) -> str:
    source = resolve_commit(source_ref)
    deployed = resolve_commit(deployed_ref)
    main = resolve_commit(main_ref)
    require_ancestor(source, main, "The selected release must be on main.")

    previous_source = None
    if git("ls-tree", "--name-only", deployed, "--", REVISION_MARKER):
        marker = git("show", f"{deployed}:{REVISION_MARKER}").strip()
        if not re.fullmatch(rb"(?:[0-9a-f]{40}|[0-9a-f]{64})", marker):
            raise ValueError("The deployed source marker is invalid.")
        previous_source = resolve_commit(marker.decode())
        require_ancestor(previous_source, deployed, "The deployed source is not in deploy history.")
        require_ancestor(
            previous_source, source, "The selected release predates the deployed source."
        )
    else:
        # Legacy deploy commits lack a marker. The shared history with main establishes
        # which checked-in changes the first stamped release must include.
        bases = git("merge-base", "--all", deployed, main).decode().splitlines()
        for base in bases:
            require_ancestor(base, source, "The selected release predates the legacy deploy base.")

    header = space_front_matter(git("show", f"{deployed}:{README}"))
    if previous_source is not None:
        previous_tree = release_tree(previous_source, header)
        if git("rev-parse", f"{deployed}^{{tree}}").decode().strip() != previous_tree:
            raise ValueError("The existing deployment tree differs from its stamped source.")
        parents = git("show", "-s", "--format=%P", deployed).decode().split()
        if len(parents) != 2 or parents[1] != previous_source:
            raise ValueError("Unexpected deployment ancestry.")
        if header != space_front_matter(git("show", f"{parents[0]}:{README}")):
            raise ValueError("Unexpected change to Space metadata.")
        if previous_source == source:
            return deployed

    tree = release_tree(source, header)
    return (
        git(
            "commit-tree",
            tree,
            "-p",
            deployed,
            "-p",
            source,
            "-m",
            f"deploy: prepare source {source}",
        )
        .decode()
        .strip()
    )


def release_tree(source: str, header: bytes) -> str:
    if git("ls-tree", "--name-only", source, "--", REVISION_MARKER):
        raise ValueError("The release source already contains a generated deployment marker.")
    app_readme = git("show", f"{source}:{README}")
    if app_readme.split(b"\n", 1)[0].rstrip(b"\r") == b"---":
        raise ValueError("The release source README already contains front matter.")
    with TemporaryDirectory(prefix="space-release-") as temporary:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(temporary) / "index")}
        git("read-tree", source, env=env)
        for path, content in [
            (README, header + b"\n" + app_readme),
            (REVISION_MARKER, source.encode() + b"\n"),
        ]:
            blob = git("hash-object", "-w", "--stdin", data=content).decode().strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=env)
        tree = git("write-tree", env=env).decode().strip()

    git(
        "diff",
        "--exit-code",
        source,
        tree,
        "--",
        ".",
        f":(exclude){README}",
        f":(exclude){REVISION_MARKER}",
    )
    return tree


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("deployed")
    parser.add_argument("main")
    args = parser.parse_args()
    try:
        print(prepare_release(args.source, args.deployed, args.main))
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Space release preparation failed: {error}\n")


if __name__ == "__main__":
    main()
