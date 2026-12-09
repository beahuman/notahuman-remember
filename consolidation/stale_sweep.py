#!/usr/bin/env python3
"""
nah-remember Bitemporal Stale-Memory Sweep (Phase 4B / M10-P3b / W3B.3)
Ecosystem: nah-neural / Subsystem: nah-remember / Module: consolidation

The Sweep Path of the bitemporal validity model: it retires memories that are no longer
worth surfacing, *without* destroying them (transaction time is preserved, so the row stays
queryable as history). Invoked by ``dreamer_daemon.py`` during the 03:00 consolidation cycle.

Three sweeps, all idempotent and dry-run-able:

  1. ``valid_until`` expiry  — rows whose real-world validity has lapsed.
  2. 45d unretrieved        — low-importance rows that were never (or not recently)
                              retrieved, i.e. dead weight in the semantic index.
  3. missing disk paths     — rows whose metadata references an on-disk artifact
                              (nah-saves / nah-brain / worktree) that no longer exists.

Every retirement sets ``archived = TRUE`` and closes the transaction-time interval
(``tx_until = NOW()``) so the row drops out of the active-bitemporal index but remains a
historical, queryable fact. Each retirement is also recorded in ``memory_history`` as
``change_type='delete'`` with ``changed_by='stale_sweep:<class>'`` for auditability.

Usage:
    python3 -m consolidation.stale_sweep --dry-run         # report only
    python3 -m consolidation.stale_sweep --apply           # retire + record history
    python3 -m consolidation.stale_sweep --limit 200       # cap rows per sweep class
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nah-stale-sweep")

DEFAULT_DB_URL = os.getenv("DATABASE_URL", "postgresql://human:@localhost/notahuman")
DEFAULT_UNRETRIEVED_DAYS = int(os.getenv("NAH_SWEEP_UNRETRIEVED_DAYS", "45"))
DEFAULT_LOW_IMPORTANCE = float(os.getenv("NAH_SWEEP_LOW_IMPORTANCE", "0.4"))
# metadata keys that may carry a disk path to an on-disk artifact
PATH_METADATA_KEYS = ("path", "source_path", "file_path", "disk_path", "artifact_path", "src")

# The shared active-bitemporal contract (M10-P3b): a "live" fact is one that is not
# archived, not superseded (tx_until IS NULL), and not yet expired in valid-time.
ACTIVE_BITEMPORAL = "archived = FALSE AND tx_until IS NULL"


def sweep_targets(
    *,
    unretrieved_days: int = DEFAULT_UNRETRIEVED_DAYS,
    low_importance: float = DEFAULT_LOW_IMPORTANCE,
) -> Dict[str, str]:
    """Return the canonical SQL predicates for each sweep class.

    Kept as data (not inline SQL) so the hermetic test can assert the exact contract
    without a live database.
    """
    return {
        "active_bitemporal": ACTIVE_BITEMPORAL,
        "expired_validity": (
            f"valid_until IS NOT NULL AND valid_until < NOW() AND {ACTIVE_BITEMPORAL}"
        ),
        "stale_unretrieved": (
            "(last_retrieved_at IS NULL OR last_retrieved_at < NOW() - "
            f"interval '{int(unretrieved_days)} days') "
            f"AND importance_score < {low_importance} "
            f"AND {ACTIVE_BITEMPORAL}"
        ),
    }


def _extract_disk_paths(metadata: Any) -> List[str]:
    """Pull candidate on-disk artifact paths out of a metadata JSONB payload."""
    if not metadata:
        return []
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return []
    if not isinstance(metadata, dict):
        return []
    found: List[str] = []
    for key in PATH_METADATA_KEYS:
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            found.append(val.strip())
    # nested payloads are common (e.g. {"source": {"path": "..."}})
    for nested in metadata.values():
        if isinstance(nested, dict):
            found.extend(_extract_disk_paths(nested))
    return found


def _path_missing(path: str, roots: Optional[List[str]] = None) -> bool:
    """Return True when ``path`` does not resolve to an existing on-disk artifact.

    Relative paths are resolved against the supplied roots (defaults to the current
    working directory) so sweep behavior is deterministic and testable.
    """
    if not path:
        return False
    p = Path(path)
    if p.is_absolute():
        return not p.exists()
    for root in roots or [os.getcwd()]:
        if (Path(root) / p).exists():
            return False
    return True


def _retire_sql(where_predicate: str, limit: int) -> str:
    """Build the idempotent RETIRE statement for a SQL-only sweep class.

    Uses a CTE so ``LIMIT`` caps the retired row set deterministically (Postgres UPDATE has
    no direct LIMIT) and only currently-active rows are retired.
    """
    return (
        "WITH doomed AS ("
        "  SELECT id FROM nah_remember.semantic_memories "
        f" WHERE {where_predicate} ORDER BY created_at ASC LIMIT {int(limit)}"
        ") "
        "UPDATE nah_remember.semantic_memories sm SET "
        "  archived = TRUE, tx_until = NOW(), updated_at = NOW() "
        "FROM doomed WHERE sm.id = doomed.id AND sm.archived = FALSE AND sm.tx_until IS NULL "
        "RETURNING sm.id, sm.user_id, sm.category, sm.importance_score"
    )


def _history_insert_sql() -> str:
    """Insert a sweep audit row into memory_history (change_type 'delete' = soft-delete)."""
    return (
        "INSERT INTO nah_remember.memory_history "
        "(memory_id, version, new_content, change_type, changed_by) "
        "SELECT $1, COALESCE(MAX(version), 0) + 1, NULL, 'delete', $2 "
        "FROM nah_remember.memory_history WHERE memory_id = $1"
    )


class StaleSweep:
    """Runs the bitemporal stale-memory sweep against nah_remember."""

    def __init__(self, db_url: str = DEFAULT_DB_URL):
        self.db_url = db_url
        self.pool = None

    async def setup(self) -> None:
        import asyncpg

        self.pool = await asyncpg.create_pool(self.db_url, min_size=1, max_size=2)

    async def cleanup(self) -> None:
        if self.pool:
            await self.pool.close()

    async def _run_sql_sweep(self, conn: Any, label: str, predicate: str, limit: int) -> int:
        """Retire rows for a SQL-only sweep class; returns count retired."""
        result = await conn.fetch(_retire_sql(predicate, limit))
        if result:
            await conn.executemany(
                _history_insert_sql(),
                [(r["id"], f"stale_sweep:{label}") for r in result],
            )
        return len(result)

    async def _run_missing_path_sweep(
        self, conn: Any, limit: int, roots: Optional[List[str]] = None
    ) -> int:
        """Retire active rows whose metadata references a now-missing on-disk artifact."""
        key_list = list(PATH_METADATA_KEYS)
        rows = await conn.fetch(
            "SELECT id, metadata FROM nah_remember.semantic_memories "
            f"WHERE {ACTIVE_BITEMPORAL} AND metadata ?| $1::text[] "
            "ORDER BY created_at ASC LIMIT $2",
            key_list,
            limit,
        )
        doomed = [
            r["id"]
            for r in rows
            if any(_path_missing(p, roots=roots) for p in _extract_disk_paths(r["metadata"]))
        ]
        if not doomed:
            return 0
        await conn.execute(
            "UPDATE nah_remember.semantic_memories SET "
            "archived = TRUE, tx_until = NOW(), updated_at = NOW() "
            "WHERE id = ANY($1::uuid[]) AND archived = FALSE AND tx_until IS NULL",
            doomed,
        )
        await conn.executemany(
            _history_insert_sql(),
            [(mid, "stale_sweep:missing_disk_paths") for mid in doomed],
        )
        return len(doomed)

    async def run(
        self,
        apply: bool = False,
        limit: int = 200,
        unretrieved_days: int = DEFAULT_UNRETRIEVED_DAYS,
        low_importance: float = DEFAULT_LOW_IMPORTANCE,
        roots: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute all three sweep classes; returns a structured summary."""
        targets = sweep_targets(unretrieved_days=unretrieved_days, low_importance=low_importance)
        summary: Dict[str, Any] = {
            "apply": apply,
            "unretrieved_days": unretrieved_days,
            "low_importance": low_importance,
            "classes": {"expired_validity": 0, "stale_unretrieved": 0, "missing_disk_paths": 0},
        }

        async with self.pool.acquire() as conn:
            if apply:
                summary["classes"]["expired_validity"] = await self._run_sql_sweep(
                    conn, "expired_validity", targets["expired_validity"], limit
                )
                summary["classes"]["stale_unretrieved"] = await self._run_sql_sweep(
                    conn, "stale_unretrieved", targets["stale_unretrieved"], limit
                )
                summary["classes"]["missing_disk_paths"] = await self._run_missing_path_sweep(
                    conn, limit, roots=roots
                )
            else:
                # Dry-run: count candidates without retiring anything.
                for label in ("expired_validity", "stale_unretrieved"):
                    summary["classes"][label] = await conn.fetchval(
                        "SELECT count(*) FROM nah_remember.semantic_memories "
                        f"WHERE {targets[label]}"
                    )
                key_list = list(PATH_METADATA_KEYS)
                missing_rows = await conn.fetch(
                    "SELECT id, metadata FROM nah_remember.semantic_memories "
                    f"WHERE {ACTIVE_BITEMPORAL} AND metadata ?| $1::text[] "
                    "ORDER BY created_at ASC LIMIT $2",
                    key_list,
                    limit,
                )
                summary["classes"]["missing_disk_paths"] = sum(
                    1
                    for r in missing_rows
                    if any(
                        _path_missing(p, roots=roots) for p in _extract_disk_paths(r["metadata"])
                    )
                )

        summary["total_retired"] = sum(summary["classes"].values())
        return summary


async def run_stale_sweep(
    db_url: str = DEFAULT_DB_URL,
    apply: bool = False,
    limit: int = 200,
    unretrieved_days: int = DEFAULT_UNRETRIEVED_DAYS,
    low_importance: float = DEFAULT_LOW_IMPORTANCE,
) -> Dict[str, Any]:
    """Module-level entry point used by dreamer_daemon.py."""
    sweep = StaleSweep(db_url=db_url)
    try:
        await sweep.setup()
        return await sweep.run(
            apply=apply,
            limit=limit,
            unretrieved_days=unretrieved_days,
            low_importance=low_importance,
        )
    finally:
        await sweep.cleanup()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="nah-remember bitemporal stale-memory sweep")
    parser.add_argument("--apply", action="store_true", help="retire rows (default: dry-run)")
    parser.add_argument("--limit", type=int, default=200, help="max rows per sweep class")
    parser.add_argument("--unretrieved-days", type=int, default=DEFAULT_UNRETRIEVED_DAYS)
    parser.add_argument("--low-importance", type=float, default=DEFAULT_LOW_IMPORTANCE)
    parser.add_argument("--db-url", default=DEFAULT_DB_URL)
    return parser


async def _main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    args = _build_arg_parser().parse_args()
    result = await run_stale_sweep(
        db_url=args.db_url,
        apply=args.apply,
        limit=args.limit,
        unretrieved_days=args.unretrieved_days,
        low_importance=args.low_importance,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(_main())
