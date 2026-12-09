-- Migration 004: Bitemporal Validity (M10-P3b / W3B.1)
-- Adds a two-axis validity model to nah_remember.semantic_memories so the dreamer
-- consolidation loop can retire superseded or contradicted facts without destroying
-- them (transaction-time) and can distinguish "true now" from "true then" (valid-time).
--
--   * Valid time        (valid_from, valid_until): when a fact is true in the real world.
--   * Transaction time  (tx_from, tx_until):       when the row was recorded / superseded
--                                                  in the database. Never rewritten backwards.
--   * Supersession      (superseded_by):           lineage pointer to the replacing row.
--
-- Consumed by:
--   * Arrival Path  -> engine.py / server.py memory_add  (NEW | CONFIRM | SUPERSEDE | CONTRADICT)
--   * Sweep Path    -> consolidation/stale_sweep.py      (expire past valid_until, 45d
--                                                          unretrieved low-importance, missing
--                                                          disk paths), invoked by dreamer_daemon.py
--
-- Idempotent: safe to re-run. Columns are added WITHOUT a default, existing rows are backfilled
-- with tx_from = valid_from = created_at (their true arrival time), and the NOW() default is set
-- only AFTER the backfill so new rows — not pre-existing rows — inherit the migration-time clock.
-- (A metadata-only ADD COLUMN with a volatile DEFAULT would otherwise stamp every historical row
-- with the migration's own timestamp, erasing true arrival time.)

DO $$
BEGIN
    -- 1. Valid-time axis (real-world truth interval) — no default yet.
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_schema = 'nah_remember'
                     AND table_name = 'semantic_memories'
                     AND column_name = 'valid_from') THEN
        ALTER TABLE nah_remember.semantic_memories ADD COLUMN valid_from TIMESTAMPTZ;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_schema = 'nah_remember'
                     AND table_name = 'semantic_memories'
                     AND column_name = 'valid_until') THEN
        ALTER TABLE nah_remember.semantic_memories ADD COLUMN valid_until TIMESTAMPTZ;
    END IF;

    -- 2. Transaction-time axis (when the DB recorded / retired the row) — no default yet.
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_schema = 'nah_remember'
                     AND table_name = 'semantic_memories'
                     AND column_name = 'tx_from') THEN
        ALTER TABLE nah_remember.semantic_memories ADD COLUMN tx_from TIMESTAMPTZ;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_schema = 'nah_remember'
                     AND table_name = 'semantic_memories'
                     AND column_name = 'tx_until') THEN
        ALTER TABLE nah_remember.semantic_memories ADD COLUMN tx_until TIMESTAMPTZ;
    END IF;

    -- 3. Supersession lineage (which row replaced this one)
    IF NOT EXISTS (SELECT 1 FROM information_schema.columns
                   WHERE table_schema = 'nah_remember'
                     AND table_name = 'semantic_memories'
                     AND column_name = 'superseded_by') THEN
        ALTER TABLE nah_remember.semantic_memories ADD COLUMN superseded_by UUID;
    END IF;
END $$;

-- Backfill the transaction-time axis so pre-existing rows carry their TRUE arrival time
-- (created_at) instead of a migration-time clock. Also repairs a prior application that
-- stamped historical rows with the migration timestamp (tx_from later than created_at).
UPDATE nah_remember.semantic_memories
SET tx_from    = created_at,
    valid_from = created_at
WHERE tx_from IS NULL
   OR valid_from IS NULL
   OR tx_from > created_at;

-- Now that existing rows are anchored, set the DEFAULT so only FUTURE rows get NOW().
ALTER TABLE nah_remember.semantic_memories ALTER COLUMN valid_from SET DEFAULT NOW();
ALTER TABLE nah_remember.semantic_memories ALTER COLUMN tx_from SET DEFAULT NOW();

-- Self-referential lineage FK (nullable; retiring a row must not cascade-delete its successor).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_semantic_superseded_by'
    ) THEN
        ALTER TABLE nah_remember.semantic_memories
            ADD CONSTRAINT fk_semantic_superseded_by
            FOREIGN KEY (superseded_by)
            REFERENCES nah_remember.semantic_memories (id)
            ON DELETE SET NULL;
    END IF;
END $$;

-- Active-bitemporal partial index: the "currently recorded, not archived / superseded" slice.
-- NOTE: ``valid_until > NOW()`` is intentionally NOT part of the predicate — NOW() is STABLE and
-- Postgres requires IMMUTABLE functions in partial-index predicates. Valid-time expiry is the
-- Sweep Path's job: it archives lapsed rows (archived=TRUE, tx_until=NOW()), which drops them
-- from this index on the next sweep.
CREATE INDEX IF NOT EXISTS idx_semantic_active_bitemporal
    ON nah_remember.semantic_memories (user_id, valid_from)
    WHERE archived = FALSE AND tx_until IS NULL;

-- Bitemporal invariant guard: a row's intervals must never run backwards.
-- Raises a WARNING (not an error) so the migration never bricks an existing corpus; the
-- nightly sweep and the pytest idempotency suite both re-assert this invariant.
DO $$
DECLARE
    bad_count INTEGER;
BEGIN
    SELECT count(*) INTO bad_count
    FROM nah_remember.semantic_memories
    WHERE (valid_until IS NOT NULL AND valid_until < valid_from)
       OR (tx_until    IS NOT NULL AND tx_until    < tx_from);

    IF bad_count > 0 THEN
        RAISE WARNING '004_bitemporal_validity: % row(s) violate the bitemporal invariant (valid_until >= valid_from, tx_until >= tx_from)',
            bad_count;
    END IF;
END $$;
