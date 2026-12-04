"""Write the docs footer's build information: the commit the site is built from, linked, and the build time.

Run before ``zensical build``/``serve``::

    python -m decor_plate.buildinfo overrides/partials/build-info.html

``overrides/partials/copyright.html`` includes the generated file. The commit is taken from ``DOCS_COMMIT``
(set by the docs workflow; on pull requests the head commit), else ``GITHUB_SHA``, else ``git rev-parse HEAD``,
marked when the working tree has uncommitted changes.
"""

from __future__ import annotations

import argparse
import html
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from decor_plate import REPO_URL


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def commit() -> tuple[str | None, bool]:
    """The commit the docs are built from, and whether the working tree differs from it."""
    sha = os.environ.get("DOCS_COMMIT") or os.environ.get("GITHUB_SHA")
    if sha:
        return sha, False
    sha = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return sha, dirty and sha is not None


def footer(sha: str | None, dirty: bool, when: datetime) -> str:
    """HTML snippet for the footer."""
    stamp = when.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if sha is None:
        source = "an unknown commit"
    else:
        url = f"{REPO_URL}/commit/{sha}"
        source = f'commit <a href="{html.escape(url)}"><code>{html.escape(sha[:12])}</code></a>'
        if dirty:
            source += " with uncommitted changes"
    return f'<div class="md-copyright__build">Generated from {source} on {stamp}</div>\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m decor_plate.buildinfo", description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="HTML partial to write")
    args = parser.parse_args(argv)
    sha, dirty = commit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(footer(sha, dirty, datetime.now(UTC)), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
