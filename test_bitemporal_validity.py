#!/usr/bin/env python3
"""
M10-P3b (W3B) hermetic tests: bitemporal validity Arrival Path + Sweep Path.

No database or live model required — these lock the pure/deterministic contracts:

  * ``parse_arrival_verdict`` — decider-4b output -> NEW|CONFIRM|SUPERSEDE|CONTRADICT.
  * ``sweep_targets`` — the canonical SQL predicates for each sweep class.
  * ``_extract_disk_paths`` / ``_path_missing`` — the missing-disk-path sweep logic.
  * ``004_bitemporal_validity.sql`` / ``setup_schema.sql`` — the bitemporal schema surface.

Run:  pytest test_bitemporal_validity.py -q
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

# server.py imports asyncpg at module scope, which may be unavailable outside the venv;
# import the pure helpers without importing the whole server module.
import importlib.util
import sys


def _load_symbol(module_file: Path, symbol: str):
    spec = importlib.util.spec_from_file_location(f"_bitemp_{module_file.stem}", module_file)
    mod = importlib.util.module_from_spec(spec)
    # Neutralize the asyncpg/httpx dependency: server.py imports them at module scope.
    sys.modules.setdefault("asyncpg", _FakeAsyncpg)
    sys.modules.setdefault("httpx", _FakeHttpx)
    spec.loader.exec_module(mod)
    return getattr(mod, symbol)


class _FakeAsyncpg:
    """Stub so server.py can be imported without a real asyncpg in the hermetic test."""


class _FakeHttpx:
    """Stub so server.py can be imported without a real httpx in the hermetic test."""


def test_parse_arrival_verdict_exact():
    parse = _load_symbol(HERE / "server.py", "parse_arrival_verdict")
    assert parse("NEW") == "NEW"
    assert parse("CONFIRM") == "CONFIRM"
    assert parse("SUPERSEDE") == "SUPERSEDE"
    assert parse("CONTRADICT") == "CONTRADICT"
    assert parse("") == "NEW"
    assert parse(None) == "NEW"


def test_parse_arrival_verdict_synonyms_and_case():
    parse = _load_symbol(HERE / "server.py", "parse_arrival_verdict")
    # synonyms
    assert parse("This fact reinforces the existing one, agree.") == "CONFIRM"
    assert parse("The incoming is a newer, corrected version; override it.") == "SUPERSEDE"
    assert parse("These two facts conflict.") == "CONTRADICT"
    # case-insensitive
    assert parse("confirm") == "CONFIRM"
    assert parse("SUPERSEDE") == "SUPERSEDE"
    # real decider-4b output includes a reasoning `</think>` artifact around the verdict
    assert parse("CONFIRM\n</think>\n\nCONFIRM") == "CONFIRM"
    assert parse("SUPERSEDE\n</think>\n\nSUPERSE") == "SUPERSEDE"
    assert parse("CONTRADICT\n</think>\n\nCON") == "CONTRADICT"
    # "newer" must NOT be swallowed by the exact "NEW" verdict word
    assert parse("a newer corrected version") == "SUPERSEDE"
    # unrecognized -> fail-open NEW
    assert parse("the sky is blue and bananas are yellow") == "NEW"


def test_sweep_targets_active_bitemporal_contract():
    from consolidation.stale_sweep import sweep_targets

    targets = sweep_targets()
    # The shared active-bitemporal slice is the canonical "live fact" predicate.
    assert targets["active_bitemporal"] == "archived = FALSE AND tx_until IS NULL"
    # Every sweep class is scoped to the active slice.
    for label in ("expired_validity", "stale_unretrieved"):
        assert "archived = FALSE AND tx_until IS NULL" in targets[label]
    # The unretrieved sweep enforces both the 45-day recency floor and low-importance gate.
    assert "45 days" in targets["stale_unretrieved"]
    assert "importance_score < 0.4" in targets["stale_unretrieved"]


def test_sweep_targets_parameterized():
    from consolidation.stale_sweep import sweep_targets

    targets = sweep_targets(unretrieved_days=90, low_importance=0.2)
    assert "90 days" in targets["stale_unretrieved"]
    assert "importance_score < 0.2" in targets["stale_unretrieved"]


def test_extract_disk_paths_flat_and_nested():
    from consolidation.stale_sweep import _extract_disk_paths

    assert _extract_disk_paths(None) == []
    assert _extract_disk_paths({"path": "/tmp/x.md"}) == ["/tmp/x.md"]
    assert _extract_disk_paths('{"source_path": "/a/b.md"}') == ["/a/b.md"]
    assert _extract_disk_paths({"source": {"path": "/nested/c.md"}}) == ["/nested/c.md"]
    # non-path metadata is ignored
    assert _extract_disk_paths({"title": "hello", "count": 3}) == []


def test_path_missing_absolute_and_relative(tmp_path):
    from consolidation.stale_sweep import _path_missing

    # absolute path that exists
    existing = tmp_path / "keep.md"
    existing.write_text("x")
    assert _path_missing(str(existing)) is False
    # absolute path that does not exist
    assert _path_missing(str(tmp_path / "gone.md")) is True
    # relative path resolved against a root
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "there.md").write_text("x")
    assert _path_missing("sub/there.md", roots=[str(tmp_path)]) is False
    assert _path_missing("sub/nope.md", roots=[str(tmp_path)]) is True
    # empty path is never missing
    assert _path_missing("") is False


def test_004_migration_declares_bitemporal_columns_and_index():
    mig = (HERE / "migrations" / "004_bitemporal_validity.sql").read_text()
    for col in ("valid_from", "valid_until", "tx_from", "tx_until", "superseded_by"):
        assert col in mig
    assert "idx_semantic_active_bitemporal" in mig
    # idempotent: guarded by information_schema existence checks
    assert "information_schema.columns" in mig
    # invariant guard exists
    assert "valid_until >= valid_from" in mig


def test_setup_schema_declares_bitemporal_columns_and_index():
    schema = (HERE / "setup_schema.sql").read_text()
    for col in ("valid_from", "valid_until", "tx_from", "tx_until", "superseded_by"):
        assert col in schema
    assert "idx_semantic_active_bitemporal" in schema


def test_stale_sweep_module_imports_cleanly():
    import consolidation.stale_sweep as ss

    assert hasattr(ss, "run_stale_sweep")
    assert hasattr(ss, "StaleSweep")
    assert hasattr(ss, "sweep_targets")
