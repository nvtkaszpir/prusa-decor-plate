from datetime import UTC, datetime
from pathlib import Path

import pytest

from decor_plate import REPO_URL
from decor_plate.buildinfo import commit, footer, main

WHEN = datetime(2026, 12, 4, 13, 5, tzinfo=UTC)


def test_footer_links_the_commit() -> None:
    sha = "0123456789abcdef0123456789abcdef01234567"
    html = footer(sha, False, WHEN)
    assert f'href="{REPO_URL}/commit/{sha}"' in html
    assert "<code>0123456789ab</code>" in html
    assert "on 2026-12-04 13:05 UTC" in html
    assert "uncommitted" not in html


def test_footer_marks_uncommitted_changes_and_unknown_commit() -> None:
    assert "with uncommitted changes" in footer("abc", True, WHEN)
    assert "unknown commit" in footer(None, False, WHEN) and "href" not in footer(None, False, WHEN)


def test_commit_prefers_docs_commit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_SHA", "merge")
    monkeypatch.setenv("DOCS_COMMIT", "head")
    assert commit() == ("head", False)
    monkeypatch.delenv("DOCS_COMMIT")
    assert commit() == ("merge", False)


def test_main_writes_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCS_COMMIT", "feedface")
    out = tmp_path / "partials/build-info.html"
    assert main([str(out)]) == 0
    assert f"{REPO_URL}/commit/feedface" in out.read_text()
