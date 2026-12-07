#!/usr/bin/env python3
"""nah_agent_memory_pruner.py — Runtime-agnostic nahOS agent memory pruner & promoter.

Enforces `memory-governance.md` ceilings on per-agent local memory files
(default adapter: `~/.hermes/profiles/<agent>/memories/{MEMORY.md,USER.md}`):
  - MEMORY.md ceiling: 2200 chars (warn at 80% = 1760, target <= 60% = 1320)
  - USER.md   ceiling: 1375 chars (warn at 80% = 1100, target <= 60% = 825)

Pipeline:
  1. Scan agent memory files (or initialize missing files cleanly).
  2. If a file exceeds `threshold_pct` (default 80%), back up to
     `quadrapedalism/backups/agent-memories-YYYY-MM-DD/`.
  3. Classify entries per `memory-governance.md`:
       - DISPOSABLE: stale TODOs, resolved/completed items, temporary blockers -> drop
       - PROMOTE: durable facts, preferences, architecture/SOP decisions -> insert into
         `nah_remember.semantic_memories` (importance_score=7.0, deduped by content hash)
         so `promote_to_brain.py` -> `nah-brain` -> `nah-knows` indexes them automatically
       - CONDENSE: active pointers/identity kept inline under target budget
  4. Rewrite the local memory file cleanly under `target_pct` of its ceiling.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

CANONICAL_AGENTS: tuple[str, ...] = (
    "dextro",
    "humano",
    "uno",
    "omo",
    "servo",
    "opto",
    "etho",
    "ordo",
    "astro",
    "doso",
    "kodo",
    "vero",
)

FILE_CEILINGS: dict[str, int] = {
    "MEMORY.md": 2200,
    "USER.md": 1375,
}

DEFAULT_DB = os.getenv("NAH_DB", "postgresql://human:@127.0.0.1/notahuman")
DEFAULT_PROFILES_ROOT = Path(os.getenv("HERMES_PROFILES_DIR", Path.home() / ".hermes" / "profiles"))
DEFAULT_BACKUP_ROOT = Path("/Users/human/notahuman/quadrapedalism/backups")

_DISPOSABLE_RE = re.compile(
    r"\b(todo|fixme|wip|temp|temporary|resolved|completed|done|fixed yesterday|yesterday's)\b",
    re.IGNORECASE,
)


@dataclass
class PruneAction:
    agent_id: str
    filename: str
    path: Path
    before_chars: int
    after_chars: int
    ceiling: int
    promoted_entries: list[str] = field(default_factory=list)
    condensed_entries: list[str] = field(default_factory=list)
    disposable_entries: list[str] = field(default_factory=list)
    initialized: bool = False
    backed_up_to: str | None = None


def _split_entries(text: str) -> list[str]:
    """Split markdown memory text into logical entries/paragraphs."""
    raw = text.strip()
    if not raw:
        return []
    # Hermes memory files often use '§' or bullet/section blocks
    if "§" in raw:
        parts = [p.strip() for p in raw.split("§") if p.strip()]
        return parts
    lines = raw.splitlines()
    entries: list[str] = []
    buf: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("#", "- ", "* ")) and buf:
            entries.append("\n".join(buf).strip())
            buf = [line]
        elif not stripped and buf:
            entries.append("\n".join(buf).strip())
            buf = []
        else:
            if stripped or buf:
                buf.append(line)
    if buf:
        entries.append("\n".join(buf).strip())
    return [e for e in entries if e]


def classify_and_compact(
    text: str,
    ceiling: int,
    target_pct: int = 60,
    agent_id: str = "",
) -> tuple[str, list[str], list[str], list[str]]:
    """Classify entries into PROMOTE / CONDENSE / DISPOSABLE and return compacted text <= target_budget."""
    target_budget = max(200, int(ceiling * (target_pct / 100.0)))
    entries = _split_entries(text)
    promoted: list[str] = []
    condensed: list[str] = []
    disposable: list[str] = []

    kept_candidates: list[str] = []
    for entry in entries:
        if _DISPOSABLE_RE.search(entry) and len(entries) > 1:
            disposable.append(entry)
            continue
        kept_candidates.append(entry)

    # Keep newest/most concise entries inline up to target_budget; promote overflow (and long durable items)
    inline: list[str] = []
    current_len = 0
    sep = "\n§\n" if "§" in text else "\n\n"
    footer = f"\n\n[nah-remember pointer: query nah_remember_search(agent_id='{agent_id or 'all'}') for archived facts]"
    budget_for_entries = max(120, target_budget - len(footer))

    # Walk from most recent (end) backwards so newest context stays inline, or keep short headers
    for entry in reversed(kept_candidates):
        compact_entry = entry if len(entry) <= 280 else entry[:277].rstrip() + "..."
        if len(entry) > 280:
            promoted.append(entry)
        added_len = len(compact_entry) + (len(sep) if inline else 0)
        if current_len + added_len <= budget_for_entries:
            inline.append(compact_entry)
            condensed.append(compact_entry)
            current_len += added_len
        else:
            if entry not in promoted:
                promoted.append(entry)

    inline.reverse()
    compacted = sep.join(inline)
    if promoted and len(compacted) + len(footer) <= ceiling:
        compacted = (compacted + footer).strip()
    if len(compacted) > target_budget:
        compacted = compacted[: target_budget - 3].rstrip() + "..."
    return compacted, promoted, condensed, disposable


async def _promote_entries_to_db(
    db_dsn: str,
    agent_id: str,
    filename: str,
    entries: Sequence[str],
) -> int:
    """Idempotently insert PROMOTE entries into nah_remember.semantic_memories."""
    if not entries:
        return 0
    import asyncpg  # lazy import so pure unit tests don't require DB

    conn = await asyncpg.connect(db_dsn)
    inserted = 0
    try:
        now = dt.datetime.now(dt.timezone.utc)
        for entry in entries:
            digest = hashlib.sha256(f"{agent_id}:{filename}:{entry}".encode("utf-8")).hexdigest()[
                :16
            ]
            existing = await conn.fetchval(
                """
                SELECT id FROM nah_remember.semantic_memories
                WHERE agent_id = $1 AND metadata->>'pruner_hash' = $2
                LIMIT 1
                """,
                agent_id,
                digest,
            )
            if existing:
                continue
            await conn.execute(
                """
                INSERT INTO nah_remember.semantic_memories
                    (id, user_id, agent_id, content, memory_type, category, metadata, tags,
                     created_at, updated_at, importance_score, reinforcement_score, archived)
                VALUES
                    ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $9, $10, $11, false)
                """,
                uuid.uuid4(),
                "human",
                agent_id,
                entry,
                "semantic",
                "agent_memory_pruned",
                json.dumps(
                    {
                        "source_file": filename,
                        "pruner_hash": digest,
                        "promoted_by": "nah_agent_memory_pruner",
                    }
                ),
                ["nah_agent_memory_pruner", agent_id, filename],
                now,
                7.0,
                1.0,
            )
            inserted += 1
    finally:
        await conn.close()
    return inserted


def prune_agent_memories(
    profiles_root: Path = DEFAULT_PROFILES_ROOT,
    agents: Iterable[str] = CANONICAL_AGENTS,
    threshold_pct: int = 80,
    target_pct: int = 60,
    apply: bool = False,
    backup_root: Path = DEFAULT_BACKUP_ROOT,
    db_dsn: str = DEFAULT_DB,
) -> list[PruneAction]:
    """Scan and prune/initialize agent memory files across the given agents."""
    actions: list[PruneAction] = []
    today = dt.date.today().isoformat()
    backup_dir = backup_root / f"agent-memories-{today}"

    for agent_id in agents:
        mem_dir = profiles_root / agent_id / "memories"
        for filename, ceiling in FILE_CEILINGS.items():
            fpath = mem_dir / filename
            if not fpath.is_file():
                skeleton = (
                    f"# {agent_id} — {filename}\n"
                    f"Query `nah_remember_search(agent_id='{agent_id}')` for long-term context.\n"
                )
                if apply:
                    mem_dir.mkdir(parents=True, exist_ok=True)
                    fpath.write_text(skeleton, encoding="utf-8")
                actions.append(
                    PruneAction(
                        agent_id=agent_id,
                        filename=filename,
                        path=fpath,
                        before_chars=0,
                        after_chars=len(skeleton),
                        ceiling=ceiling,
                        initialized=True,
                    )
                )
                continue

            raw = fpath.read_text(encoding="utf-8", errors="replace")
            before = len(raw)
            threshold_chars = int(ceiling * (threshold_pct / 100.0))
            if before < threshold_chars:
                actions.append(
                    PruneAction(
                        agent_id=agent_id,
                        filename=filename,
                        path=fpath,
                        before_chars=before,
                        after_chars=before,
                        ceiling=ceiling,
                    )
                )
                continue

            compacted, promoted, condensed, disposable = classify_and_compact(
                raw, ceiling=ceiling, target_pct=target_pct, agent_id=agent_id
            )
            backed_up_to: str | None = None
            if apply:
                backup_dir.mkdir(parents=True, exist_ok=True)
                bkp_path = backup_dir / f"{agent_id}_{filename}.bak"
                shutil.copy2(fpath, bkp_path)
                backed_up_to = str(bkp_path)
                if promoted:
                    asyncio.run(_promote_entries_to_db(db_dsn, agent_id, filename, promoted))
                fpath.write_text(compacted + "\n", encoding="utf-8")

            actions.append(
                PruneAction(
                    agent_id=agent_id,
                    filename=filename,
                    path=fpath,
                    before_chars=before,
                    after_chars=len(compacted) + 1 if apply else len(compacted),
                    ceiling=ceiling,
                    promoted_entries=promoted,
                    condensed_entries=condensed,
                    disposable_entries=disposable,
                    backed_up_to=backed_up_to,
                )
            )
    return actions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="nahOS agent memory pruner & promoter")
    parser.add_argument(
        "--apply", action="store_true", help="Write compacted files and promote to nah-remember"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview changes without modifying disk or DB"
    )
    parser.add_argument(
        "--agent", action="append", help="Restrict to specific agent id (repeatable)"
    )
    parser.add_argument(
        "--threshold-pct", type=int, default=80, help="Trigger compaction at >= this % of ceiling"
    )
    parser.add_argument(
        "--target-pct", type=int, default=60, help="Compact files down to <= this % of ceiling"
    )
    args = parser.parse_args(argv)

    apply_mode = bool(args.apply and not args.dry_run)
    agents = tuple(args.agent) if args.agent else CANONICAL_AGENTS
    results = prune_agent_memories(
        agents=agents,
        threshold_pct=args.threshold_pct,
        target_pct=args.target_pct,
        apply=apply_mode,
    )
    summary = [
        {
            "agent": a.agent_id,
            "file": a.filename,
            "before": a.before_chars,
            "after": a.after_chars,
            "ceiling": a.ceiling,
            "pct_after": round((a.after_chars / a.ceiling) * 100, 1),
            "promoted": len(a.promoted_entries),
            "disposable": len(a.disposable_entries),
            "initialized": a.initialized,
        }
        for a in results
    ]
    print(json.dumps({"apply": apply_mode, "results": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
