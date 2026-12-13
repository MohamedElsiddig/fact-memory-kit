"""Read-only store fallback used when the plugin host refuses a write-open."""
import sqlite3

import pytest

from factkit import holo
from factkit.store import Store


def _db(tmp_path):
    path = tmp_path / "ro.db"
    store = Store(path)
    store.add_fact_status("Atlas Server has 16 GB RAM", category="entity", tags="", trust=0.9, entities=[])
    store.close()
    return str(path)


def test_reads_facts(tmp_path):
    db = _db(tmp_path)
    ro = holo.ReadOnlyStore(db)
    rows = ro.read("SELECT fact_id, content FROM facts")
    assert rows and rows[0]["content"].startswith("Atlas Server")
    assert ro.count_facts() == 1


def test_one_returns_a_row_dict_or_none(tmp_path):
    ro = holo.ReadOnlyStore(_db(tmp_path))
    row = ro._one("SELECT fact_id, content FROM facts")
    assert isinstance(row, dict) and row["content"].startswith("Atlas Server")
    assert ro._one("SELECT fact_id FROM facts WHERE fact_id = -1") is None


def test_apply_conflict_dry_run_works_on_readonly_store(tmp_path):
    path = tmp_path / "conflict.db"
    store = Store(path)
    keep, _ = store.add_fact_status("Atlas transcriber listens on 8010",
                                    category="entity", trust=0.9, entities=[])
    retire, _ = store.add_fact_status("Atlas transcriber listens on 8011",
                                      category="entity", trust=0.9, entities=[])
    store.close()

    ro = holo.ReadOnlyStore(path)
    before = ro.count_facts()
    pair = {"keep": keep, "retire": retire, "diffs": [{"slot": "port"}]}

    out = holo.apply_conflict(ro, pair, dry_run=True)

    assert out["ok"] is True and out["dry_run"] is True
    assert ro.count_facts() == before


def test_maintain_dry_run_works_on_readonly_store(tmp_path):
    path = tmp_path / "maintain.db"
    store = Store(path)
    store.add_fact_status("Test Node alpha runs on port 7000", category="tool",
                          trust=0.7, entities=["Test Node alpha"])
    store.add_fact_status("Test Node alpha runs on port 7001", category="tool",
                          trust=0.8, entities=["Test Node alpha"])
    for i in range(3):
        store.add_fact_status(f"Filler fact number {i}", category="tool", trust=0.5, entities=[])
    store.close()

    ro = holo.ReadOnlyStore(path)
    before = ro.count_facts()
    out = holo.maintain(ro, dry_run=True)

    assert out["candidates"] == 1 and out["proposed"] == 1 and out["applied"] == 0
    assert ro.count_facts() == before


def test_reports_its_path(tmp_path):
    db = _db(tmp_path)
    assert holo.ReadOnlyStore(db).db_path == str(db)


def test_writes_are_refused(tmp_path):
    db = _db(tmp_path)
    ro = holo.ReadOnlyStore(db)
    with pytest.raises(sqlite3.OperationalError):
        ro._conn.execute("DELETE FROM facts")


def test_missing_file_is_not_created(tmp_path):
    target = tmp_path / "absent.db"
    with pytest.raises((sqlite3.OperationalError, FileNotFoundError)):
        holo.ReadOnlyStore(target)
    assert not target.exists()


def test_load_plugin_store_missing_returns_none_and_creates_nothing(tmp_path):
    target = tmp_path / "absent" / "memory_store.db"
    assert holo.load_plugin_store(target) is None
    assert not target.exists()
    assert not target.parent.exists()
