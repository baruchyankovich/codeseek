"""Offline tests for the incremental index -- the headline feature.

Uses the deterministic HashingEmbeddingFunction so nothing is downloaded and no key is
needed. The assertions prove the index only re-embeds files that actually changed.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from codeseek.indexer import CodeIndex, HashingEmbeddingFunction


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "a.py").write_text("def calculate_total(items):\n    return sum(i.price for i in items)\n")
    (tmp_path / "b.py").write_text("def greet(name):\n    return f'hi {name}'\n")
    (tmp_path / "notes.md").write_text("# Notes\nThis project computes prices and totals.\n")
    return tmp_path


def _index(repo: Path, index_dir: Path) -> CodeIndex:
    return CodeIndex(repo, index_dir, embedding_function=HashingEmbeddingFunction())


def test_first_sync_indexes_everything(repo, tmp_path):
    idx = _index(repo, tmp_path / "index")
    stats = idx.sync()
    assert set(stats.added) == {"a.py", "b.py", "notes.md"}
    assert idx.count() > 0


def test_resync_without_changes_does_no_work(repo, tmp_path):
    idx = _index(repo, tmp_path / "index")
    idx.sync()
    stats = idx.sync()
    assert stats.reindexed == []
    assert set(stats.unchanged) == {"a.py", "b.py", "notes.md"}


def test_only_the_changed_file_is_reembedded(repo, tmp_path):
    idx = _index(repo, tmp_path / "index")
    idx.sync()
    time.sleep(0.01)
    (repo / "a.py").write_text("def calculate_total(items):\n    # changed\n    return 0\n")

    stats = idx.sync()
    assert stats.reindexed == ["a.py"]  # exactly the edited file
    assert set(stats.unchanged) == {"b.py", "notes.md"}


def test_deleted_file_is_removed(repo, tmp_path):
    idx = _index(repo, tmp_path / "index")
    idx.sync()
    (repo / "b.py").unlink()
    stats = idx.sync()
    assert stats.deleted == ["b.py"]


def test_index_persists_across_reopen(repo, tmp_path):
    index_dir = tmp_path / "index"
    _index(repo, index_dir).sync()
    reopened = _index(repo, index_dir)
    stats = reopened.sync()  # nothing changed on disk -> nothing re-embedded
    assert stats.reindexed == []
    assert reopened.count() > 0


def test_search_returns_pointers(repo, tmp_path):
    idx = _index(repo, tmp_path / "index")
    idx.sync()
    hits = idx.search("where are totals calculated", k=3)
    assert hits
    assert all(h.start_line >= 1 and h.end_line >= h.start_line for h in hits)
