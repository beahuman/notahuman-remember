"""Unit tests for nah_agent_memory_pruner.py."""

from pathlib import Path

from nah_agent_memory_pruner import (
    FILE_CEILINGS,
    classify_and_compact,
    prune_agent_memories,
)


def test_classify_and_compact_respects_target_budget():
    entries = [f"Durable fact #{i}: " + ("x" * 180) for i in range(12)]
    entries.append("TODO: temporary resolved cleanup from yesterday's run")
    text = "\n§\n".join(entries)
    compacted, promoted, condensed, disposable = classify_and_compact(
        text, ceiling=2200, target_pct=60, agent_id="vero"
    )
    assert len(compacted) <= int(2200 * 0.60)
    assert len(promoted) > 0
    assert len(condensed) > 0
    assert len(disposable) == 1


def test_prune_agent_memories_initializes_missing_and_compacts_over_cap(
    tmp_path: Path, monkeypatch
):
    profiles = tmp_path / "profiles"
    backup_root = tmp_path / "backups"
    (profiles / "vero" / "memories").mkdir(parents=True)
    # Over 2200 ceiling
    (profiles / "vero" / "memories" / "MEMORY.md").write_text(
        "\n§\n".join([f"Entry {i}: " + ("a" * 300) for i in range(9)]),
        encoding="utf-8",
    )
    (profiles / "omo" / "memories").mkdir(parents=True)

    promoted_calls: list[tuple[str, str, int]] = []

    async def fake_promote(db_dsn: str, agent_id: str, filename: str, entries):
        promoted_calls.append((agent_id, filename, len(entries)))
        return len(entries)

    monkeypatch.setattr("nah_agent_memory_pruner._promote_entries_to_db", fake_promote)

    actions = prune_agent_memories(
        profiles_root=profiles,
        agents=("vero", "omo"),
        threshold_pct=80,
        target_pct=60,
        apply=True,
        backup_root=backup_root,
    )
    vero_mem = [a for a in actions if a.agent_id == "vero" and a.filename == "MEMORY.md"][0]
    assert vero_mem.before_chars > FILE_CEILINGS["MEMORY.md"]
    assert vero_mem.after_chars <= int(FILE_CEILINGS["MEMORY.md"] * 0.65)
    assert vero_mem.backed_up_to is not None
    assert Path(vero_mem.backed_up_to).is_file()
    assert ("vero", "MEMORY.md", len(vero_mem.promoted_entries)) in promoted_calls

    omo_mem = [a for a in actions if a.agent_id == "omo" and a.filename == "MEMORY.md"][0]
    assert omo_mem.initialized is True
    assert omo_mem.path.is_file()
