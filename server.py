#!/usr/bin/env python3
"""
NAH Memory Unified MCP Server
Consolidates mem0, rag-memory, and episodic-memory into a single PostgreSQL-backed system.

Storage: PostgreSQL nah_remember schema with pgvector embeddings
Embedding: bge-m3 1024-dim — loopback embed-server (EMBEDDING_URL, default
http://127.0.0.1:52343/v1/embeddings, model local/bge-m3), fallback
cloudflare-ai/@cf/baai/bge-m3. Old aliases embedding-primary/embedding-large were
rejected by OmniRoute with 400 and silently leaked NULL embeddings (ASTRO-03).

Tables:
- sessions: Session tracking across applications
- messages: Conversation messages with embeddings
- context_snapshots: Working state checkpoints
- entities: Knowledge graph entities
- relationships: Entity relationships
- semantic_memories: Long-term semantic memories
- memory_history: Version tracking for semantic memories
- procedures: Learned workflows
- procedure_executions: Execution history
"""

import asyncio
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import logging
from datetime import datetime
import uuid

import asyncpg
import httpx

# Import Cognitive Engine
from engine import (
    NahRememberEngine,
    add_engine_tools_to_mcp,
    NahRememberPhase3,
    add_phase3_tools_to_mcp,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Embedding configuration
# OmniRoute is the embedding path so the server stays decoupled from local model runners.
NAH_MODEL_GATEWAY_URL = os.getenv("NAH_MODEL_GATEWAY_URL", "http://localhost:20128")
# 2026-10-24 (ASTRO-03): the old defaults were "embedding-primary" / "embedding-large",
# neither of which exists in OmniRoute — every write that fell through to the fallback
# returned 400 "Invalid embedding model: use provider/model" and stored a NULL embedding
# (365 of 1,414 rows). Both slots now point at real, 1024-dim, bge-m3 endpoints:
# local/bge-m3 (embed-server on :52343, cosine 1.0 with the Cloudflare model) and the
# Cloudflare AI fallback. Keep dimensions at 1024 or writes violate the vector(1024) column.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "local/bge-m3")
EMBEDDING_MODEL_FALLBACK = os.getenv("EMBEDDING_MODEL_FALLBACK", "cloudflare-ai/@cf/baai/bge-m3")
# 2026-10-24: OmniRoute v1/embeddings answers 400 "Unknown embedding provider: local.
# No matching hardcoded or local provider found" — the gateway has no `local` provider
# registered, so `local/bge-m3` only resolves on the embed-server itself (:52343, 1024-dim).
# Point straight at it until the provider is registered in OmniRoute (card t_c463ecd7
# follow-up); then flip this default back to the gateway and re-verify.
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://127.0.0.1:52343/v1/embeddings")
NAH_MODEL_GATEWAY_KEY = os.getenv("NAH_MODEL_GATEWAY_KEY", "")
# R2 (#564): pin the embedding auth key to the DEDICATED nah-remember virtual key. A
# gateway-spawned child can inherit a stale/empty NAH_MODEL_GATEWAY_KEY (verified 401 in one path);
# using it for embeddings turns every memory write into a silent failure. Prefer VK_NAH_REMEMBER_FREE
# (resolved from launch env) so that leak path is closed. Value comes from env/vault — no secret in code.
EMBEDDING_API_KEY = os.getenv("VK_NAH_REMEMBER_FREE", "") or NAH_MODEL_GATEWAY_KEY
EMBEDDING_DIM = int(
    os.getenv("EMBEDDING_DIM", "1024")
)  # DB column is vector(1024); Mistral natively returns 1024-dim
# R5 (#564): bound DB waits so a saturated pool fails FAST (typed timeout) instead of hanging
# forever under concurrent agent load — the indefinite-hang -> agents-waiting-on-each-other
# deadlock pattern. command_timeout bounds any single query; the acquire timeout bounds the wait
# for a free connection (the 21st concurrent acquire raises instead of blocking).
POOL_ACQUIRE_TIMEOUT = float(os.getenv("NAH_REMEMBER_POOL_ACQUIRE_TIMEOUT", "10"))
COMMAND_TIMEOUT = float(os.getenv("NAH_REMEMBER_COMMAND_TIMEOUT", "30"))
# Connection pool bounds per MCP process — defaults to small bounds (1-3) to ensure
# high concurrency and subagent swarms (nah-guild) never exhaust PostgreSQL's max_connections.
POOL_MIN_SIZE = int(os.getenv("NAH_REMEMBER_POOL_MIN", "1"))
POOL_MAX_SIZE = int(os.getenv("NAH_REMEMBER_POOL_MAX", "3"))

# ==================== BITEMPORAL ARRIVAL PATH (M10-P3b / W3B.2) ====================
# When a new semantic memory arrives, it may CONFIRM, SUPERSEDE, or CONTRADICT an
# existing active fact. The Arrival Path classifies the arrival against the nearest
# live near-duplicate (vector cosine similarity on the active-bitemporal slice) and,
# when close enough, defers the verdict to local decider-4b (:52347) — $0 cloud.
# Fail-open: if the decider is unreachable, classification falls back to NEW (the
# pre-bitemporal behavior) so memory writes are never blocked by a missing local model.
DECIDER_URL = os.getenv("NAH_DECIDER_URL", "http://127.0.0.1:52347")
DECIDER_MODEL = os.getenv("NAH_DECIDER_MODEL", "decider-4b")
DECIDER_TIMEOUT_S = float(os.getenv("NAH_DECIDER_TIMEOUT_S", "5.0"))
# Cosine-similarity floor at which an existing row is considered a candidate duplicate
# worth sending to the decider. Below this, the arrival is treated as NEW.
ARRIVAL_SIMILARITY_THRESHOLD = float(os.getenv("NAH_ARRIVAL_SIMILARITY", "0.90"))
ARRIVAL_VERDICTS = ("NEW", "CONFIRM", "SUPERSEDE", "CONTRADICT")


def parse_arrival_verdict(text: str) -> str:
    """Parse a decider-4b Arrival verdict into one of NEW|CONFIRM|SUPERSEDE|CONTRADICT.

    Pure and deterministic so the hermetic suite can lock the classifier contract without
    a live model. Unrecognized output defaults to NEW (fail-open to the plain-insert path).
    Word-boundary matching keeps the exact verdict ``NEW`` from swallowing ``newer`` /
    ``news``, which map to SUPERSEDE / NEW respectively via the synonym fallback.
    """
    if not text:
        return "NEW"
    upper = text.strip().upper()
    for verdict in ARRIVAL_VERDICTS:
        if re.search(rf"\b{verdict}\b", upper):
            return verdict
    # tolerate a bare "same"/"reinforce"/"confirm" and "replace"/"outdated"/"conflict" synonyms
    if any(tok in upper for tok in ("SAME", "REINFORC", "DUPLICATE", "AGREE", "MATCH")):
        return "CONFIRM"
    if any(tok in upper for tok in ("REPLACE", "OUTDATED", "SUPERSEDE", "NEWER", "OVERRIDE")):
        return "SUPERSEDE"
    if any(tok in upper for tok in ("CONFLICT", "CONTRADICT", "DISAGREE", "OPPOSE")):
        return "CONTRADICT"
    return "NEW"


def _build_arrival_prompt(existing_content: str, incoming_content: str, similarity: float) -> str:
    """Construct the decider-4b classification prompt for a near-duplicate arrival.

    Uses a forced single-token output contract (max_tokens=8 in the caller) because the
    4b decider otherwise rambles; the returned verdict word is parsed back with
    ``parse_arrival_verdict``.
    """
    return (
        "You are a bitemporal memory classifier. Classify the relationship between an "
        "incoming fact and an existing stored fact.\n\n"
        f'Existing fact:\n"""{existing_content[:1200]}"""\n\n'
        f'Incoming fact:\n"""{incoming_content[:1200]}"""\n\n'
        f"Cosine similarity: {similarity:.4f}\n\n"
        "Choose the single word that best describes the relationship:\n"
        "- CONFIRM if the incoming fact agrees with and reinforces the existing fact.\n"
        "- SUPERSEDE if the incoming fact is a newer/corrected version that replaces it.\n"
        "- CONTRADICT if the incoming fact directly conflicts with the existing fact.\n"
        "- NEW if the two facts are actually distinct and should coexist.\n\n"
        "Output only the single word, nothing else."
    )


class NahMemoryMCPServer:
    """Unified Memory MCP Server with JSON-RPC Implementation"""

    # Default DSN when DATABASE_URL is empty, unset, or an unresolved template
    DEFAULT_DB_URL = "postgresql://human:@localhost/notahuman"

    @staticmethod
    def _resolve_db_url() -> str:
        """Get database URL, falling back to default if env var is empty or unresolved."""
        url = os.getenv("DATABASE_URL", "")
        # Handle empty, unset, or unresolved ${...} template strings
        if not url or url.startswith("${"):
            return NahMemoryMCPServer.DEFAULT_DB_URL
        return url

    def __init__(self):
        self.db_url = self._resolve_db_url()
        self.pool = None
        self.http_client = None
        logger.info(f"NAH Memory Unified MCP Server initializing (db: {self.db_url})...")

    async def setup(self):
        """Initialize connection pool and HTTP client"""
        try:
            self.pool = await asyncpg.create_pool(
                self.db_url,
                min_size=POOL_MIN_SIZE,
                max_size=POOL_MAX_SIZE,
                command_timeout=COMMAND_TIMEOUT,
            )
            self.http_client = httpx.AsyncClient(timeout=30.0)
            logger.info(f"PostgreSQL pool created: {self.db_url}")
            logger.info(f"OmniRoute endpoint: {NAH_MODEL_GATEWAY_URL}")
            logger.info(
                f"Embedding model: {EMBEDDING_MODEL} (fallback: {EMBEDDING_MODEL_FALLBACK})"
            )
            # Ensure negative_constraints table exists (Phase C)
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS nah_remember.negative_constraints (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        pattern TEXT NOT NULL,
                        trigger_context TEXT NOT NULL,
                        severity TEXT DEFAULT 'warning',
                        weight FLOAT DEFAULT 0.8,
                        source_session_id VARCHAR(255) REFERENCES nah_remember.sessions(session_id) ON DELETE SET NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW(),
                        hit_count INTEGER DEFAULT 0,
                        last_hit_at TIMESTAMPTZ,
                        CONSTRAINT uq_negative_constraints_pattern_context UNIQUE (pattern, trigger_context)
                    );
                    CREATE INDEX IF NOT EXISTS idx_negative_constraints_context
                        ON nah_remember.negative_constraints
                        USING gin(to_tsvector('english', trigger_context));
                    CREATE INDEX IF NOT EXISTS idx_negative_constraints_pattern
                        ON nah_remember.negative_constraints
                        USING gin(to_tsvector('english', pattern));
                """)
                logger.info("negative_constraints table ensured")
        except Exception as e:
            logger.error(f"Setup error: {e}")
            raise

    async def ensure_pool(self):
        """Lazy pool initialization — retry if pool is None or closed.

        When launched on-demand via mcp-gateway, the initial setup() may fail
        due to transient issues (PostgreSQL not ready, env vars not resolved).
        This method retries pool creation on each tool call if needed.
        """
        if self.pool is not None:
            return
        # Re-resolve db_url in case __init__ ran with stale env
        self.db_url = self._resolve_db_url()
        logger.warning(f"Pool is None — attempting lazy initialization with db_url={self.db_url!r}")
        try:
            self.pool = await asyncpg.create_pool(
                self.db_url,
                min_size=POOL_MIN_SIZE,
                max_size=POOL_MAX_SIZE,
                command_timeout=COMMAND_TIMEOUT,
            )
            logger.info(f"Lazy pool initialization succeeded: {self.db_url}")
        except Exception as e:
            logger.error(f"Lazy pool initialization failed (db_url={self.db_url!r}): {e}")
            raise RuntimeError(f"Database connection unavailable (db_url={self.db_url!r}): {e}")
        if self.http_client is None:
            self.http_client = httpx.AsyncClient(timeout=30.0)

    async def cleanup(self):
        """Cleanup resources"""
        if self.pool:
            await self.pool.close()
        if self.http_client:
            await self.http_client.aclose()

    # ==================== EMBEDDING FUNCTIONS ====================

    async def generate_embedding(
        self, text: str, use_fallback: bool = False
    ) -> Optional[List[float]]:
        """Generate an embedding through OmniRoute."""

        async def _generate_via_omniroute(model: str) -> Optional[List[float]]:
            # R2 (#564): bounded retry with backoff on 429 (rate limit). Previously a 429 fell straight
            # through to None → a loud R1 failure → a dropped memory. Retrying keeps embeddings reliable.
            delay = 1.0
            for _attempt in range(5):
                response = await self.http_client.post(
                    EMBEDDING_URL,
                    headers={
                        **(
                            {"Authorization": f"Bearer {EMBEDDING_API_KEY}"}
                            if EMBEDDING_API_KEY
                            else {}
                        ),
                        "Content-Type": "application/json",
                    },
                    json={"model": model, "input": text},
                )
                if response.status_code == 429:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 20.0)
                    continue
                response.raise_for_status()
                data = response.json()
                if "data" in data and len(data["data"]) > 0:
                    embedding = data["data"][0].get("embedding", [])
                    logger.debug(
                        f"Generated OmniRoute embedding with {len(embedding)} dimensions using {model}"
                    )
                    return embedding
                logger.warning(f"Unexpected OmniRoute embedding response format: {data}")
                return None
            logger.error("OmniRoute embedding rate-limited (429) after retries")
            return None

        omniroute_model = EMBEDDING_MODEL_FALLBACK if use_fallback else EMBEDDING_MODEL

        try:
            embedding = await _generate_via_omniroute(omniroute_model)
            if embedding:
                return embedding
        except httpx.HTTPStatusError as e:
            if not use_fallback and e.response.status_code >= 500:
                logger.warning(f"Primary OmniRoute embedding failed, trying fallback: {e}")
                return await self.generate_embedding(text, use_fallback=True)
            logger.error(f"OmniRoute embedding generation failed: {e}")
            return None
        except Exception as e:
            if not use_fallback:
                logger.warning(f"Primary OmniRoute embedding failed, trying fallback: {e}")
                return await self.generate_embedding(text, use_fallback=True)
            logger.error(f"OmniRoute embedding generation failed: {e}")
            return None

        return None

    def _normalize_embedding(self, embedding: List[float]) -> List[float]:
        """Resize an embedding to the configured PostgreSQL vector dimension."""
        if len(embedding) > EMBEDDING_DIM:
            return embedding[:EMBEDDING_DIM]
        if len(embedding) < EMBEDDING_DIM:
            return embedding + [0.0] * (EMBEDDING_DIM - len(embedding))
        return embedding

    def _format_vector(self, embedding: List[float]) -> str:
        """Format embedding as PostgreSQL vector string."""
        normalized = self._normalize_embedding(embedding)
        return f"[{','.join(str(x) for x in normalized)}]"

    # ==================== BITEMPORAL ARRIVAL PATH (M10-P3b / W3B.2) ====================

    async def _decide_arrival(
        self, existing_content: str, incoming_content: str, similarity: float
    ) -> str:
        """Ask local decider-4b (:52347) to classify a near-duplicate arrival.

        Fails open to NEW on any transport/model error so memory writes are never blocked
        by a missing local model.
        """
        prompt = _build_arrival_prompt(existing_content, incoming_content, similarity)
        body = {
            "model": DECIDER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8,
            "temperature": 0.0,
        }
        try:
            resp = await self.http_client.post(
                f"{DECIDER_URL}/v1/chat/completions",
                json=body,
                timeout=DECIDER_TIMEOUT_S,
            )
            if resp.status_code != 200:
                logger.debug(
                    f"decider-4b arrival probe returned {resp.status_code}; fail-open to NEW"
                )
                return "NEW"
            data = resp.json()
            content = data["choices"][0]["message"]["content"] or ""
            return parse_arrival_verdict(content)
        except Exception as e:  # noqa: BLE001 — fail-open is the contract
            logger.debug(f"decider-4b arrival probe unavailable ({e}); fail-open to NEW")
            return "NEW"

    async def _arrival_classify(
        self, conn: Any, content: str, embedding_str: str
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Classify an incoming memory against the active-bitemporal near-duplicate set.

        Returns ``(verdict, existing_row)`` where verdict is one of NEW|CONFIRM|SUPERSEDE|
        CONTRADICT. NEW returns ``(NEW, None)``. The nearest live row is found by cosine
        similarity against the embedding; only rows above the similarity threshold are sent
        to the decider. The whole method is fail-open: any schema drift (pre-004 columns),
        transport error, or unexpected row shape degrades to NEW so a memory write is never
        blocked by the Arrival probe.
        """
        try:
            existing = await conn.fetchrow(
                """
                SELECT id, content, reinforcement_score, importance_score,
                       1 - (embedding <=> $1::vector) AS similarity
                FROM nah_remember.semantic_memories
                WHERE archived = FALSE
                  AND tx_until IS NULL
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> $1::vector
                LIMIT 1
                """,
                embedding_str,
            )
            if not existing:
                return "NEW", None

            similarity = float(existing.get("similarity") or 0.0)
            if similarity < ARRIVAL_SIMILARITY_THRESHOLD:
                return "NEW", None

            verdict = await self._decide_arrival(existing.get("content") or "", content, similarity)
            if verdict == "NEW":
                return "NEW", None
            return verdict, dict(existing)
        except Exception as e:  # noqa: BLE001 — fail-open is the contract
            logger.debug(f"arrival near-duplicate scan skipped ({e}); fail-open NEW")
            return "NEW", None

    async def _apply_arrival(
        self,
        conn: Any,
        verdict: str,
        existing: Dict[str, Any],
        content: str,
        user_id: str,
        agent_id: Optional[str],
        memory_type: Optional[str],
        category: Optional[str],
        tags_arr: List[str],
        metadata_json: str,
        importance_score: float,
        embedding_str: str,
    ) -> Dict:
        """Apply a non-NEW bitemporal Arrival verdict (CONFIRM | SUPERSEDE | CONTRADICT).

        * CONFIRM    — reinforce the existing row (bump reinforcement_score, access_count);
                      no new row is written.
        * SUPERSEDE  — insert the new row, then close the old row's transaction-time and
                      valid-time intervals and point ``superseded_by`` at the new row.
        * CONTRADICT — insert the new row, close the old row (superseded_by), and dual-write
                      a negative_constraint recording the contradiction.
        """
        existing_id = existing["id"]

        if verdict == "CONFIRM":
            await conn.execute(
                """
                UPDATE nah_remember.semantic_memories
                SET reinforcement_score = LEAST(reinforcement_score + 0.1, 1.0),
                    access_count = access_count + 1,
                    last_retrieved_at = NOW(),
                    updated_at = NOW()
                WHERE id = $1
                """,
                existing_id,
            )
            logger.info(f"Arrival CONFIRM: reinforced existing memory {existing_id}")
            return {
                "success": True,
                "memory_id": str(existing_id),
                "arrival_verdict": "CONFIRM",
                "user_id": user_id,
                "has_embedding": True,
            }

        # SUPERSEDE / CONTRADICT both write the new row, then retire the old row.
        new_id = uuid.uuid4()
        await conn.execute(
            """
            INSERT INTO nah_remember.semantic_memories
            (id, user_id, agent_id, content, memory_type, category,
             tags, metadata, importance_score, embedding, retrieval_count,
             reinforcement_score, valid_from, tx_from)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10::vector, 0, 0.0, NOW(), NOW())
            """,
            new_id,
            user_id,
            agent_id,
            content,
            memory_type,
            category,
            tags_arr,
            metadata_json,
            importance_score,
            embedding_str,
        )
        # Close the superseded/contradicted row: transaction-time AND valid-time both end now.
        await conn.execute(
            """
            UPDATE nah_remember.semantic_memories
            SET tx_until = NOW(),
                valid_until = NOW(),
                superseded_by = $2,
                updated_at = NOW()
            WHERE id = $1 AND tx_until IS NULL
            """,
            existing_id,
            new_id,
        )
        # Record the supersession in memory_history for auditability.
        await conn.execute(
            """
            INSERT INTO nah_remember.memory_history
            (memory_id, version, previous_content, new_content, change_type, changed_by)
            SELECT $1, COALESCE(MAX(version), 0) + 1, $2, $3, 'update', $4
            FROM nah_remember.memory_history WHERE memory_id = $1
            """,
            existing_id,
            existing.get("content"),
            content,
            agent_id or user_id,
        )

        if verdict == "CONTRADICT":
            try:
                await conn.execute(
                    """
                    INSERT INTO nah_remember.negative_constraints
                    (pattern, trigger_context, severity, weight)
                    VALUES ($1, $2, 'critical', 1.0)
                    ON CONFLICT (pattern, trigger_context)
                    DO UPDATE SET hit_count = nah_remember.negative_constraints.hit_count + 1,
                                  last_hit_at = NOW()
                    """,
                    content[:100],
                    "bitemporal_arrival_contradiction",
                )
            except Exception as nc_err:  # noqa: BLE001 — non-blocking dual-write
                logger.warning(f"CONTRADICT negative_constraint dual-write failed: {nc_err}")

        logger.info(f"Arrival {verdict}: superseded {existing_id} with new memory {new_id}")
        return {
            "success": True,
            "memory_id": str(new_id),
            "arrival_verdict": verdict,
            "superseded_by": str(new_id),
            "superseded_memory_id": str(existing_id),
            "user_id": user_id,
            "has_embedding": True,
        }

    # ==================== SESSION MANAGEMENT ====================

    async def session_start(
        self,
        session_id: str,
        application: str,
        user_id: str = "default_user",
        project_context: Optional[str] = None,
        working_directory: Optional[str] = None,
        git_branch: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Start or resume a session"""
        try:
            metadata_json = json.dumps(metadata) if metadata else "{}"

            query = """
                INSERT INTO nah_remember.sessions
                (session_id, application, user_id, project_context, working_directory, git_branch, metadata)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                ON CONFLICT (session_id) DO UPDATE SET
                    status = 'active',
                    updated_at = NOW()
                RETURNING id, session_id, application, user_id, status, created_at, updated_at
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(
                    query,
                    session_id,
                    application,
                    user_id,
                    project_context,
                    working_directory,
                    git_branch,
                    metadata_json,
                )

            logger.info(f"Session started/resumed: {session_id}")
            return {
                "success": True,
                "session_id": result["session_id"],
                "application": result["application"],
                "status": result["status"],
                "created_at": result["created_at"].isoformat() if result["created_at"] else None,
            }
        except Exception as e:
            logger.error(f"Error starting session: {e}")
            raise

    async def session_end(self, session_id: str, summary: Optional[str] = None) -> Dict:
        """End a session"""
        try:
            query = """
                UPDATE nah_remember.sessions
                SET status = 'ended', ended_at = NOW(), summary = COALESCE($2, summary), updated_at = NOW()
                WHERE session_id = $1
                RETURNING session_id, status, ended_at, total_messages
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(query, session_id, summary)

            if result:
                logger.info(f"Session ended: {session_id}")
                return {
                    "success": True,
                    "session_id": result["session_id"],
                    "status": result["status"],
                    "total_messages": result["total_messages"],
                }
            else:
                return {"success": False, "error": "Session not found"}
        except Exception as e:
            logger.error(f"Error ending session: {e}")
            raise

    async def session_get_context(self, session_id: str, message_limit: int = 50) -> Dict:
        """Get full session context for restoration"""
        try:
            query = "SELECT * FROM nah_remember.get_session_context($1, $2)"

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(query, session_id, message_limit)

            return {
                "success": True,
                "session_info": result["session_info"],
                "recent_messages": result["recent_messages"],
                "latest_snapshot": result["latest_snapshot"],
                "relevant_entities": result["relevant_entities"],
            }
        except Exception as e:
            logger.error(f"Error getting session context: {e}")
            raise

    # ==================== MESSAGE MANAGEMENT ====================

    async def message_save(
        self,
        session_id: str,
        role: str,
        content: str,
        message_index: Optional[int] = None,
        tool_calls: Optional[Dict] = None,
        tool_results: Optional[Dict] = None,
        importance_score: float = 0.5,
        metadata: Optional[Dict] = None,
        generate_embedding: bool = True,
    ) -> Dict:
        """Save a message to the session"""
        try:
            # Get next message index if not provided
            if message_index is None:
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    result = await conn.fetchval(
                        "SELECT COALESCE(MAX(message_index), 0) + 1 FROM nah_remember.messages WHERE session_id = $1",
                        session_id,
                    )
                    message_index = result or 1

            # Generate embedding if requested
            embedding = None
            if generate_embedding and content:
                embedding = await self.generate_embedding(content)
                if embedding is None:
                    # R1b (write integrity, #564): embedding was REQUESTED but failed — refuse to
                    # persist a silently-unsearchable message as success. (A NULL embedding is only
                    # legitimate when generate_embedding is False, i.e. not requested.)
                    logger.error(
                        "message_save: requested embedding unavailable — refusing NULL-as-success insert"
                    )
                    return {
                        "success": False,
                        "error": "embedding_unavailable",
                        "has_embedding": False,
                    }

            tool_calls_json = json.dumps(tool_calls) if tool_calls else None
            tool_results_json = json.dumps(tool_results) if tool_results else None
            metadata_json = json.dumps(metadata) if metadata else "{}"
            token_count = len(content.split()) * 1.3  # Rough estimate

            query = """
                INSERT INTO nah_remember.messages
                (session_id, message_index, role, content, tool_calls, tool_results,
                 token_count, importance_score, metadata, embedding)
                VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb, $7, $8, $9::jsonb, $10::vector)
                RETURNING message_id, message_index, role, created_at
            """

            embedding_str = self._format_vector(embedding) if embedding else None

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(
                    query,
                    session_id,
                    message_index,
                    role,
                    content,
                    tool_calls_json,
                    tool_results_json,
                    int(token_count),
                    importance_score,
                    metadata_json,
                    embedding_str,
                )

                # Update session message count
                await conn.execute(
                    "UPDATE nah_remember.sessions SET total_messages = total_messages + 1, updated_at = NOW() WHERE session_id = $1",
                    session_id,
                )

            logger.info(f"Message saved: {result['message_id']} (index {message_index})")
            return {
                "success": True,
                "message_id": str(result["message_id"]),
                "message_index": result["message_index"],
                "role": result["role"],
                "has_embedding": embedding is not None,
            }
        except Exception as e:
            logger.error(f"Error saving message: {e}")
            raise

    async def message_search(
        self, query_text: str, session_id: Optional[str] = None, limit: int = 10
    ) -> List[Dict]:
        """Search messages by semantic similarity"""
        try:
            embedding = await self.generate_embedding(query_text)
            if not embedding:
                return {"success": False, "error": "Failed to generate query embedding"}

            embedding_str = self._format_vector(embedding)

            if session_id:
                query = """
                    SELECT message_id, session_id, role, content,
                           1 - (embedding <=> $1::vector) as similarity,
                           created_at
                    FROM nah_remember.messages
                    WHERE session_id = $2 AND embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $3
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(query, embedding_str, session_id, limit)
            else:
                query = """
                    SELECT message_id, session_id, role, content,
                           1 - (embedding <=> $1::vector) as similarity,
                           created_at
                    FROM nah_remember.messages
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $2
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(query, embedding_str, limit)

            return {
                "success": True,
                "results": [
                    {
                        "message_id": str(r["message_id"]),
                        "session_id": r["session_id"],
                        "role": r["role"],
                        "content": r["content"][:500] + "..."
                        if len(r["content"]) > 500
                        else r["content"],
                        "similarity": float(r["similarity"]),
                        "created_at": r["created_at"].isoformat(),
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error searching messages: {e}")
            raise

    # ==================== CONTEXT SNAPSHOTS ====================

    async def context_save(
        self,
        session_id: str,
        snapshot_type: str,
        context_data: Dict,
        context_summary: Optional[str] = None,
        key_entities: Optional[List[str]] = None,
        action_items: Optional[List[str]] = None,
        decisions_made: Optional[List[str]] = None,
    ) -> Dict:
        """Save a context snapshot"""
        try:
            context_json = json.dumps(context_data)
            working_dir = context_data.get("working_directory")
            active_files = context_data.get("active_files", [])
            git_state = json.dumps(context_data.get("git_state", {}))
            todo_state = json.dumps(context_data.get("todo_state", {}))
            task_master_state = json.dumps(context_data.get("task_master_state", {}))

            query = """
                INSERT INTO nah_remember.context_snapshots
                (session_id, snapshot_type, context_data, working_directory, active_files,
                 git_state, todo_state, task_master_state, context_summary,
                 key_entities, action_items, decisions_made)
                VALUES ($1, $2, $3::jsonb, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb, $9, $10, $11, $12)
                RETURNING id, snapshot_type, created_at
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(
                    query,
                    session_id,
                    snapshot_type,
                    context_json,
                    working_dir,
                    active_files,
                    git_state,
                    todo_state,
                    task_master_state,
                    context_summary,
                    key_entities,
                    action_items,
                    decisions_made,
                )

            logger.info(f"Context snapshot saved: {result['id']} ({snapshot_type})")
            return {
                "success": True,
                "snapshot_id": result["id"],
                "snapshot_type": result["snapshot_type"],
                "created_at": result["created_at"].isoformat(),
            }
        except Exception as e:
            logger.error(f"Error saving context: {e}")
            raise

    # ==================== ENTITY MANAGEMENT ====================

    async def entity_add(
        self,
        name: str,
        entity_type: Optional[str] = None,
        description: Optional[str] = None,
        source_session_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
        generate_embedding: bool = True,
    ) -> Dict:
        """Add or update an entity"""
        try:
            # Generate embedding from name + description
            embedding = None
            if generate_embedding:
                embed_text = f"{name}: {description}" if description else name
                embedding = await self.generate_embedding(embed_text)
                if embedding is None:
                    # R1b (write integrity, #564): embedding requested but failed — refuse to persist
                    # a silently-unsearchable entity as success.
                    logger.error(
                        "entity_add: requested embedding unavailable — refusing NULL-as-success insert"
                    )
                    return {
                        "success": False,
                        "error": "embedding_unavailable",
                        "has_embedding": False,
                    }

            metadata_json = json.dumps(metadata) if metadata else "{}"
            embedding_str = self._format_vector(embedding) if embedding else None

            query = """
                INSERT INTO nah_remember.entities
                (name, entity_type, description, source_session_id, metadata, embedding)
                VALUES ($1, $2, $3, $4, $5::jsonb, $6::vector)
                ON CONFLICT (name, entity_type) DO UPDATE SET
                    description = COALESCE($3, nah_remember.entities.description),
                    metadata = $5::jsonb,
                    embedding = COALESCE($6::vector, nah_remember.entities.embedding),
                    updated_at = NOW(),
                    access_count = nah_remember.entities.access_count + 1,
                    last_accessed_at = NOW()
                RETURNING id, name, entity_type, created_at, updated_at
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(
                    query,
                    name,
                    entity_type,
                    description,
                    source_session_id,
                    metadata_json,
                    embedding_str,
                )

            logger.info(f"Entity added/updated: {name}")
            return {
                "success": True,
                "entity_id": str(result["id"]),
                "name": result["name"],
                "entity_type": result["entity_type"],
                "has_embedding": embedding is not None,
            }
        except Exception as e:
            logger.error(f"Error adding entity: {e}")
            raise

    async def entity_get(self, name: str) -> Dict:
        """Get entity by name"""
        try:
            query = """
                UPDATE nah_remember.entities
                SET access_count = access_count + 1, last_accessed_at = NOW()
                WHERE name = $1
                RETURNING id, name, entity_type, description, metadata,
                          created_at, updated_at, access_count, importance_score
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                result = await conn.fetchrow(query, name)

            if result:
                return {
                    "success": True,
                    "entity": {
                        "id": str(result["id"]),
                        "name": result["name"],
                        "entity_type": result["entity_type"],
                        "description": result["description"],
                        "metadata": result["metadata"],
                        "access_count": result["access_count"],
                        "importance_score": result["importance_score"],
                    },
                }
            else:
                return {"success": False, "error": "Entity not found"}
        except Exception as e:
            logger.error(f"Error getting entity: {e}")
            raise

    async def entity_search(
        self, query_text: str, entity_type: Optional[str] = None, limit: int = 10
    ) -> List[Dict]:
        """Search entities by semantic similarity"""
        try:
            embedding = await self.generate_embedding(query_text)
            if not embedding:
                # Fallback to text search
                return await self._entity_text_search(query_text, entity_type, limit)

            embedding_str = self._format_vector(embedding)

            if entity_type:
                query = """
                    SELECT id, name, entity_type, description,
                           1 - (embedding <=> $1::vector) as similarity
                    FROM nah_remember.entities
                    WHERE entity_type = $2 AND embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $3
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(query, embedding_str, entity_type, limit)
            else:
                query = """
                    SELECT id, name, entity_type, description,
                           1 - (embedding <=> $1::vector) as similarity
                    FROM nah_remember.entities
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $2
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(query, embedding_str, limit)

            return {
                "success": True,
                "results": [
                    {
                        "id": str(r["id"]),
                        "name": r["name"],
                        "entity_type": r["entity_type"],
                        "description": r["description"],
                        "similarity": float(r["similarity"]),
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error searching entities: {e}")
            raise

    async def _entity_text_search(
        self, query_text: str, entity_type: Optional[str], limit: int
    ) -> Dict:
        """Fallback text search for entities"""
        if entity_type:
            query = """
                SELECT id, name, entity_type, description
                FROM nah_remember.entities
                WHERE entity_type = $2 AND (name ILIKE $1 OR description ILIKE $1)
                LIMIT $3
            """
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                results = await conn.fetch(query, f"%{query_text}%", entity_type, limit)
        else:
            query = """
                SELECT id, name, entity_type, description
                FROM nah_remember.entities
                WHERE name ILIKE $1 OR description ILIKE $1
                LIMIT $2
            """
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                results = await conn.fetch(query, f"%{query_text}%", limit)

        return {
            "success": True,
            "results": [
                {
                    "id": str(r["id"]),
                    "name": r["name"],
                    "entity_type": r["entity_type"],
                    "description": r["description"],
                    "similarity": None,  # Text search, no similarity score
                }
                for r in results
            ],
        }

    # ==================== RELATIONSHIP MANAGEMENT ====================

    async def relationship_add(
        self,
        source_name: str,
        target_name: str,
        relationship_type: str,
        description: Optional[str] = None,
        strength: float = 1.0,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Add a relationship between entities"""
        try:
            metadata_json = json.dumps(metadata) if metadata else "{}"

            # Get or create source entity
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                source = await conn.fetchrow(
                    "SELECT id FROM nah_remember.entities WHERE name = $1", source_name
                )
                if not source:
                    # Create source entity
                    source = await conn.fetchrow(
                        "INSERT INTO nah_remember.entities (name) VALUES ($1) RETURNING id",
                        source_name,
                    )

                target = await conn.fetchrow(
                    "SELECT id FROM nah_remember.entities WHERE name = $1", target_name
                )
                if not target:
                    target = await conn.fetchrow(
                        "INSERT INTO nah_remember.entities (name) VALUES ($1) RETURNING id",
                        target_name,
                    )

                # Create relationship
                query = """
                    INSERT INTO nah_remember.relationships
                    (source_entity_id, target_entity_id, relationship_type, description, strength, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                    ON CONFLICT (source_entity_id, target_entity_id, relationship_type) DO UPDATE SET
                        description = COALESCE($4, nah_remember.relationships.description),
                        strength = $5,
                        metadata = $6::jsonb,
                        updated_at = NOW()
                    RETURNING id, relationship_type, created_at
                """

                result = await conn.fetchrow(
                    query,
                    source["id"],
                    target["id"],
                    relationship_type,
                    description,
                    strength,
                    metadata_json,
                )

            logger.info(
                f"Relationship added: {source_name} --[{relationship_type}]--> {target_name}"
            )
            return {
                "success": True,
                "relationship_id": str(result["id"]),
                "source": source_name,
                "target": target_name,
                "relationship_type": result["relationship_type"],
            }
        except Exception as e:
            logger.error(f"Error adding relationship: {e}")
            raise

    async def relationship_get(self, entity_name: str) -> Dict:
        """Get all relationships for an entity"""
        try:
            query = """
                SELECT r.id, r.relationship_type, r.description, r.strength,
                       se.name as source_name, te.name as target_name,
                       CASE WHEN se.name = $1 THEN 'outgoing' ELSE 'incoming' END as direction
                FROM nah_remember.relationships r
                JOIN nah_remember.entities se ON r.source_entity_id = se.id
                JOIN nah_remember.entities te ON r.target_entity_id = te.id
                WHERE se.name = $1 OR te.name = $1
                ORDER BY r.created_at DESC
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                results = await conn.fetch(query, entity_name)

            return {
                "success": True,
                "entity": entity_name,
                "relationships": [
                    {
                        "id": str(r["id"]),
                        "source": r["source_name"],
                        "target": r["target_name"],
                        "type": r["relationship_type"],
                        "description": r["description"],
                        "strength": r["strength"],
                        "direction": r["direction"],
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error getting relationships: {e}")
            raise

    # ==================== SEMANTIC MEMORY ====================

    async def memory_add(
        self,
        content: str,
        user_id: str = "default_user",
        agent_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
        importance_score: float = 0.5,
    ) -> Dict:
        """Add a semantic memory (replaces mem0_add_memory)"""
        try:
            embedding = await self.generate_embedding(content)
            # R1 (write integrity): NEVER persist a NULL-embedding row as success — a memory that is
            # stored but unsearchable is silent, unrecoverable data loss (LESSON-10). Fail LOUD so the
            # caller can retry; embed reliability (retry/backoff + key isolation) is hardened separately
            # in generate_embedding (R2). Invariant: no post-cutover row has NULL embedding + content.
            if embedding is None:
                logger.error(
                    "memory_add: embedding unavailable "
                    f"(content len={len(content)}, user={user_id}) — refusing NULL-as-success insert"
                )
                return {
                    "success": False,
                    "error": "embedding_unavailable",
                    "has_embedding": False,
                    "content": content,
                }
            embedding_str = self._format_vector(embedding)
            metadata_json = json.dumps(metadata) if metadata else "{}"
            tags_arr = tags or []

            query = """
                INSERT INTO nah_remember.semantic_memories
                (user_id, agent_id, content, memory_type, category,
                 tags, metadata, importance_score, embedding, retrieval_count, reinforcement_score)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9::vector, 0, 0.0)
                RETURNING id, user_id, created_at
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                # M10-P3b / W3B.2: bitemporal Arrival Path — classify before plain-inserting so a
                # near-duplicate arrival can CONFIRM / SUPERSEDE / CONTRADICT an existing fact
                # instead of always minting a new row. Fail-open NEW on any probe error.
                verdict, existing = await self._arrival_classify(conn, content, embedding_str)
                if verdict != "NEW" and existing is not None:
                    return await self._apply_arrival(
                        conn,
                        verdict,
                        existing,
                        content,
                        user_id,
                        agent_id,
                        memory_type,
                        category,
                        tags_arr,
                        metadata_json,
                        importance_score,
                        embedding_str,
                    )

                result = await conn.fetchrow(
                    query,
                    user_id,
                    agent_id,
                    content,
                    memory_type,
                    category,
                    tags_arr,
                    metadata_json,
                    importance_score,
                    embedding_str,
                )

                # Record in history
                await conn.execute(
                    """
                    INSERT INTO nah_remember.memory_history
                    (memory_id, version, new_content, change_type, changed_by)
                    VALUES ($1, 1, $2, 'create', $3)
                    """,
                    result["id"],
                    content,
                    agent_id or user_id,
                )

                # Dual-insert negative constraints if tagged or categorized as such
                if (
                    category == "negative_constraint"
                    or memory_type == "negative_constraint"
                    or "negative_constraint" in tags_arr
                ):
                    try:
                        nc_pattern = content.replace("NEGATIVE CONSTRAINT: ", "").strip()
                        nc_context = (
                            ", ".join([t for t in tags_arr if t != "negative_constraint"])
                            if tags_arr
                            else (category or "general")
                        )
                        await conn.execute(
                            """
                            INSERT INTO nah_remember.negative_constraints
                            (pattern, trigger_context, severity, weight)
                            VALUES ($1, $2, 'critical', 1.0)
                            ON CONFLICT (pattern, trigger_context)
                            DO UPDATE SET hit_count = nah_remember.negative_constraints.hit_count + 1, last_hit_at = NOW()
                        """,
                            nc_pattern,
                            nc_context or "general",
                        )
                    except Exception as nc_err:
                        logger.warning(
                            f"Dual-insert into negative_constraints failed (non-blocking): {nc_err}"
                        )

            logger.info(f"Semantic memory added: {result['id']}")
            return {
                "success": True,
                "memory_id": str(result["id"]),
                "user_id": result["user_id"],
                "has_embedding": embedding is not None,
            }
        except Exception as e:
            logger.error(f"Error adding memory: {e}")
            raise

    async def memory_search(
        self,
        query: str,
        user_id: str = "default_user",
        agent_id: Optional[str] = None,
        limit: int = 10,
    ) -> Dict:
        """Search semantic memories (replaces mem0_search_memory)"""
        try:
            embedding = await self.generate_embedding(query)
            if not embedding:
                return {"success": False, "error": "Failed to generate query embedding"}

            embedding_str = self._format_vector(embedding)

            if agent_id:
                sql = """
                    SELECT id, content, memory_type, category, tags, metadata,
                           1 - (embedding <=> $1::vector) as similarity,
                           created_at, access_count, reinforcement_score, last_retrieved_at
                    FROM nah_remember.semantic_memories
                    WHERE user_id = $2 AND agent_id = $3 AND embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $4
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(sql, embedding_str, user_id, agent_id, limit)
            else:
                sql = """
                    SELECT id, content, memory_type, category, tags, metadata,
                           1 - (embedding <=> $1::vector) as similarity,
                           created_at, access_count, reinforcement_score, last_retrieved_at
                    FROM nah_remember.semantic_memories
                    WHERE user_id = $2 AND embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $3
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(sql, embedding_str, user_id, limit)

            # Update access counts
            if results:
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    for r in results:
                        await conn.execute(
                            "UPDATE nah_remember.semantic_memories SET access_count = access_count + 1, last_accessed_at = NOW(), reinforcement_score = LEAST(reinforcement_score + 0.05, 1.0), last_retrieved_at = NOW() WHERE id = $1",
                            r["id"],
                        )

            return {
                "success": True,
                "results": [
                    {
                        "memory_id": str(r["id"]),
                        "content": r["content"],
                        "memory_type": r["memory_type"],
                        "category": r["category"],
                        "tags": r["tags"],
                        "similarity": float(r["similarity"]),
                        "created_at": r["created_at"].isoformat(),
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error searching memories: {e}")
            raise

    async def memory_get_all(
        self, user_id: str = "default_user", agent_id: Optional[str] = None
    ) -> Dict:
        """Get all memories for a user/agent"""
        try:
            if agent_id:
                query = """
                    SELECT id, content, memory_type, category, tags, metadata,
                           created_at, access_count, importance_score, reinforcement_score, last_retrieved_at
                    FROM nah_remember.semantic_memories
                    WHERE user_id = $1 AND agent_id = $2
                    ORDER BY importance_score DESC, created_at DESC
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(query, user_id, agent_id)
            else:
                query = """
                    SELECT id, content, memory_type, category, tags, metadata,
                           created_at, access_count, importance_score
                    FROM nah_remember.semantic_memories
                    WHERE user_id = $1
                    ORDER BY importance_score DESC, created_at DESC
                """
                async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                    results = await conn.fetch(query, user_id)

            return {
                "success": True,
                "memories": [
                    {
                        "memory_id": str(r["id"]),
                        "content": r["content"],
                        "memory_type": r["memory_type"],
                        "category": r["category"],
                        "tags": r["tags"],
                        "access_count": r["access_count"],
                        "importance_score": r["importance_score"],
                        "created_at": r["created_at"].isoformat(),
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error getting memories: {e}")
            raise

    async def memory_update(
        self,
        memory_id: str,
        content: str,
        user_id: str = "default_user",
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Update a semantic memory"""
        try:
            # Get current version
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                current = await conn.fetchrow(
                    "SELECT content FROM nah_remember.semantic_memories WHERE id = $1",
                    uuid.UUID(memory_id),
                )
                if not current:
                    return {"success": False, "error": "Memory not found"}

                # Get current version number
                version = await conn.fetchval(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM nah_remember.memory_history WHERE memory_id = $1",
                    uuid.UUID(memory_id),
                )

                # Generate new embedding
                embedding = await self.generate_embedding(content)
                if embedding is None:
                    # R1b (write integrity, #564): on UPDATE, a failed embedding would SET embedding=NULL
                    # — wiping a previously-searchable memory AND desyncing content vs vector. Refuse the
                    # update and keep the prior good row intact.
                    logger.error(
                        f"memory_update: embedding unavailable for {memory_id} — refusing update that "
                        "would null the existing embedding"
                    )
                    return {
                        "success": False,
                        "error": "embedding_unavailable",
                        "has_embedding": False,
                    }
                embedding_str = self._format_vector(embedding)
                metadata_json = json.dumps(metadata) if metadata else None

                # Update memory
                if metadata_json:
                    await conn.execute(
                        """
                        UPDATE nah_remember.semantic_memories
                        SET content = $2, embedding = $3::vector, metadata = $4::jsonb, updated_at = NOW()
                        WHERE id = $1
                    """,
                        uuid.UUID(memory_id),
                        content,
                        embedding_str,
                        metadata_json,
                    )
                else:
                    await conn.execute(
                        """
                        UPDATE nah_remember.semantic_memories
                        SET content = $2, embedding = $3::vector, updated_at = NOW()
                        WHERE id = $1
                    """,
                        uuid.UUID(memory_id),
                        content,
                        embedding_str,
                    )

                # Record history
                await conn.execute(
                    """
                    INSERT INTO nah_remember.memory_history
                    (memory_id, version, previous_content, new_content, change_type, changed_by)
                    VALUES ($1, $2, $3, $4, 'update', $5)
                """,
                    uuid.UUID(memory_id),
                    version,
                    current["content"],
                    content,
                    user_id,
                )

            logger.info(f"Memory updated: {memory_id} (version {version})")
            return {"success": True, "memory_id": memory_id, "version": version}
        except Exception as e:
            logger.error(f"Error updating memory: {e}")
            raise

    async def memory_delete(self, memory_id: str, user_id: str = "default_user") -> Dict:
        """Delete a semantic memory"""
        try:
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                # Get content for history
                current = await conn.fetchrow(
                    "SELECT content FROM nah_remember.semantic_memories WHERE id = $1",
                    uuid.UUID(memory_id),
                )
                if not current:
                    return {"success": False, "error": "Memory not found"}

                version = await conn.fetchval(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM nah_remember.memory_history WHERE memory_id = $1",
                    uuid.UUID(memory_id),
                )

                # Record deletion in history before deleting
                await conn.execute(
                    """
                    INSERT INTO nah_remember.memory_history
                    (memory_id, version, previous_content, new_content, change_type, changed_by)
                    VALUES ($1, $2, $3, '', 'delete', $4)
                """,
                    uuid.UUID(memory_id),
                    version,
                    current["content"],
                    user_id,
                )

                # Delete memory (history entries cascade)
                await conn.execute(
                    "DELETE FROM nah_remember.semantic_memories WHERE id = $1", uuid.UUID(memory_id)
                )

            logger.info(f"Memory deleted: {memory_id}")
            return {"success": True, "memory_id": memory_id, "deleted": True}
        except Exception as e:
            logger.error(f"Error deleting memory: {e}")
            raise

    async def memory_get_history(self, memory_id: str, user_id: str = "default_user") -> Dict:
        """Get memory version history"""
        try:
            query = """
                SELECT version, previous_content, new_content, change_type, changed_by, created_at
                FROM nah_remember.memory_history
                WHERE memory_id = $1
                ORDER BY version DESC
            """

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                results = await conn.fetch(query, uuid.UUID(memory_id))

            return {
                "success": True,
                "memory_id": memory_id,
                "history": [
                    {
                        "version": r["version"],
                        "previous_content": r["previous_content"],
                        "new_content": r["new_content"],
                        "change_type": r["change_type"],
                        "changed_by": r["changed_by"],
                        "created_at": r["created_at"].isoformat(),
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error getting memory history: {e}")
            raise

    # ==================== UNIFIED SEARCH ====================

    async def unified_search(
        self, query: str, memory_types: Optional[List[str]] = None, limit_per_type: int = 5
    ) -> Dict:
        """Search across all memory types"""
        try:
            if memory_types is None:
                memory_types = [
                    "messages",
                    "entities",
                    "semantic",
                    "procedures",
                    "episodes",
                    "negative_constraints",
                ]

            embedding = await self.generate_embedding(query)
            if not embedding:
                return {"success": False, "error": "Failed to generate query embedding"}

            embedding_str = self._format_vector(embedding)

            results = []

            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                if "messages" in memory_types:
                    results.extend(
                        await conn.fetch(
                            """
                        SELECT
                            'messages' as memory_type,
                            message_id::text as id,
                            content,
                            1 - (embedding <=> $1::vector) as similarity,
                            metadata,
                            created_at
                        FROM nah_remember.messages
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> $1::vector
                        LIMIT $2
                    """,
                            embedding_str,
                            limit_per_type,
                        )
                    )

                if "entities" in memory_types:
                    results.extend(
                        await conn.fetch(
                            """
                        SELECT
                            'entities' as memory_type,
                            id::text as id,
                            COALESCE(description, name) as content,
                            1 - (embedding <=> $1::vector) as similarity,
                            metadata,
                            created_at
                        FROM nah_remember.entities
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> $1::vector
                        LIMIT $2
                    """,
                            embedding_str,
                            limit_per_type,
                        )
                    )

                if "semantic" in memory_types:
                    results.extend(
                        await conn.fetch(
                            """
                        SELECT
                            COALESCE(memory_type, 'semantic') as memory_type,
                            id::text as id,
                            content,
                            1 - (embedding <=> $1::vector) as similarity,
                            metadata,
                            created_at
                        FROM nah_remember.semantic_memories
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> $1::vector
                        LIMIT $2
                    """,
                            embedding_str,
                            limit_per_type,
                        )
                    )

                if "procedures" in memory_types:
                    results.extend(
                        await conn.fetch(
                            """
                        SELECT
                            'procedures' as memory_type,
                            id::text as id,
                            COALESCE(description, name) as content,
                            1 - (embedding <=> $1::vector) as similarity,
                            metadata,
                            created_at
                        FROM nah_remember.procedures
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> $1::vector
                        LIMIT $2
                    """,
                            embedding_str,
                            limit_per_type,
                        )
                    )

                if "episodes" in memory_types:
                    ep_sql = """
                        SELECT
                            'episodes' as memory_type,
                            id::text as id,
                            COALESCE(title || ': ' || goal || ' - ' || COALESCE(narrative, ''), title) as content,
                            CASE WHEN embedding IS NOT NULL THEN (1 - (embedding <=> $1::vector))::float ELSE 0.5 END as similarity,
                            metadata,
                            created_at
                        FROM nah_remember.episodes
                        WHERE (embedding IS NOT NULL AND (1 - (embedding <=> $1::vector)) > 0.1)
                           OR (tsv @@ plainto_tsquery('english', $3))
                        ORDER BY similarity DESC
                        LIMIT $2
                    """
                    results.extend(await conn.fetch(ep_sql, embedding_str, limit_per_type, query))

                if "negative_constraints" in memory_types:
                    nc_sql = """
                        SELECT
                            'negative_constraints' as memory_type,
                            id::text as id,
                            pattern || ' (Trigger: ' || trigger_context || ')' as content,
                            CASE WHEN to_tsvector('english', trigger_context || ' ' || pattern) @@ plainto_tsquery('english', $1) THEN 0.95 ELSE 0.6 END as similarity,
                            jsonb_build_object('severity', severity, 'weight', weight, 'hit_count', hit_count) as metadata,
                            created_at
                        FROM nah_remember.negative_constraints
                        WHERE to_tsvector('english', trigger_context || ' ' || pattern) @@ plainto_tsquery('english', $1)
                        ORDER BY weight DESC, hit_count DESC
                        LIMIT $2
                    """
                    results.extend(await conn.fetch(nc_sql, query, limit_per_type))

            return {
                "success": True,
                "query": query,
                "results": [
                    {
                        "memory_type": r["memory_type"],
                        "id": r["id"],
                        "content": r["content"][:500] + "..."
                        if r["content"] and len(r["content"]) > 500
                        else r["content"],
                        "similarity": float(r["similarity"]) if r["similarity"] else None,
                        "metadata": r["metadata"],
                        "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    }
                    for r in results
                ],
            }
        except Exception as e:
            logger.error(f"Error in unified search: {e}")
            raise

    # ==================== COHERENCE CHECK ====================

    async def negative_search(self, query: str, limit: int = 10) -> Dict:
        """
        Search negative constraints by matching trigger_context.

        Returns ordered warnings for known failure patterns that match
        the query context. Used by agents before plan execution to avoid
        repeating past mistakes.

        Args:
            query: Natural language query describing the planned action
            limit: Max constraints to return (default 10)

        Returns:
            Dict with matched constraints and their severities
        """
        try:
            tsquery = " & ".join(query.split()[:10])
            sql = """
                SELECT id, pattern, trigger_context, severity, weight,
                       hit_count, last_hit_at, created_at
                FROM nah_remember.negative_constraints
                WHERE to_tsvector('english', trigger_context) @@ to_tsquery('english', $1)
                   OR to_tsvector('english', pattern) @@ to_tsquery('english', $1)
                ORDER BY weight DESC, hit_count DESC
                LIMIT $2
            """
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                results = await conn.fetch(sql, tsquery, limit)

            return {
                "success": True,
                "constraints": [
                    {
                        "id": str(r["id"]),
                        "pattern": r["pattern"][:200],
                        "severity": r["severity"],
                        "weight": float(r["weight"]),
                        "hit_count": r["hit_count"],
                        "created_at": r["created_at"].isoformat(),
                    }
                    for r in results
                ],
                "count": len(results),
            }
        except Exception as e:
            logger.error(f"negative_search failed: {e}")
            return {"success": False, "error": str(e), "constraints": [], "count": 0}

    async def negative_constraint_add(
        self,
        pattern: str,
        trigger_context: str,
        severity: str = "warning",
        weight: float = 0.8,
        source_session_id: Optional[str] = None,
    ) -> Dict:
        """Add or update a negative constraint / failure invariant."""
        try:
            query = """
                INSERT INTO nah_remember.negative_constraints
                (pattern, trigger_context, severity, weight, source_session_id)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (pattern, trigger_context)
                DO UPDATE SET
                    hit_count = nah_remember.negative_constraints.hit_count + 1,
                    last_hit_at = NOW(),
                    severity = EXCLUDED.severity,
                    weight = EXCLUDED.weight
                RETURNING id, pattern, trigger_context, severity, weight, hit_count, created_at
            """
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                row = await conn.fetchrow(
                    query,
                    pattern,
                    trigger_context,
                    severity,
                    weight,
                    source_session_id,
                )
            return {
                "success": True,
                "id": str(row["id"]),
                "pattern": row["pattern"],
                "trigger_context": row["trigger_context"],
                "severity": row["severity"],
                "weight": float(row["weight"]),
                "hit_count": row["hit_count"],
                "created_at": row["created_at"].isoformat(),
            }
        except Exception as e:
            logger.error(f"negative_constraint_add failed: {e}")
            return {"success": False, "error": str(e)}

    async def decay_memories(self, dry_run: bool = False) -> Dict:
        """Eviction and apoptosis — soft-delete stale memories, condense old episodes."""
        results = {
            "soft_deleted": 0,
            "hard_deleted": 0,
            "condensed": 0,
            "errors": [],
            "dry_run": dry_run,
        }
        try:
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                if dry_run:
                    # Non-destructive counts only — zero mutations during dry-run
                    soft_count = await conn.fetchval("""
                        SELECT count(*) FROM nah_remember.semantic_memories
                        WHERE (importance_score < 0.1 OR importance_score IS NULL)
                          AND (reinforcement_score < 0.1 OR reinforcement_score IS NULL)
                          AND (last_accessed_at IS NULL OR last_accessed_at < NOW() - INTERVAL '90 days')
                          AND (archived IS NULL OR archived = false)
                    """)
                    hard_count = await conn.fetchval("""
                        SELECT count(*) FROM nah_remember.semantic_memories
                        WHERE (importance_score < 0.05 OR importance_score IS NULL)
                          AND (last_accessed_at IS NULL OR last_accessed_at < NOW() - INTERVAL '180 days')
                          AND archived = true
                    """)
                    cond_count = await conn.fetchval("""
                        SELECT count(*) FROM nah_remember.context_snapshots
                        WHERE created_at < NOW() - INTERVAL '90 days'
                          AND (context_data->>'condensed' IS NULL OR context_data->>'condensed' != 'true')
                    """)
                    results["soft_deleted"] = soft_count or 0
                    results["hard_deleted"] = hard_count or 0
                    results["condensed"] = cond_count or 0
                else:
                    async with conn.transaction():
                        soft = await conn.execute("""
                            UPDATE nah_remember.semantic_memories
                            SET archived = true, updated_at = NOW()
                            WHERE (importance_score < 0.1 OR importance_score IS NULL)
                              AND (reinforcement_score < 0.1 OR reinforcement_score IS NULL)
                              AND (last_accessed_at IS NULL OR last_accessed_at < NOW() - INTERVAL '90 days')
                              AND (archived IS NULL OR archived = false)
                        """)
                        s = str(soft).split()[-1] if hasattr(soft, "split") else "0"
                        results["soft_deleted"] = int(s) if s.isdigit() else 0

                        hard = await conn.execute("""
                            DELETE FROM nah_remember.semantic_memories
                            WHERE (importance_score < 0.05 OR importance_score IS NULL)
                              AND (last_accessed_at IS NULL OR last_accessed_at < NOW() - INTERVAL '180 days')
                              AND archived = true
                        """)
                        h = str(hard).split()[-1] if hasattr(hard, "split") else "0"
                        results["hard_deleted"] = int(h) if h.isdigit() else 0

                        cond = await conn.execute("""
                            UPDATE nah_remember.context_snapshots
                            SET context_data = jsonb_build_object(
                                'condensed', true,
                                'original', substring(context_data::text, 1, 500)
                            )
                            WHERE created_at < NOW() - INTERVAL '90 days'
                              AND (context_data->>'condensed' IS NULL OR context_data->>'condensed' != 'true')
                        """)
                        c = str(cond).split()[-1] if hasattr(cond, "split") else "0"
                        results["condensed"] = int(c) if c.isdigit() else 0

            results["success"] = True
            logger.info(
                f"Phase E decay (dry_run={dry_run}): soft={results['soft_deleted']} hard={results['hard_deleted']} condensed={results['condensed']}"
            )
        except Exception as e:
            logger.error(f"Phase E decay failed: {e}")
            results["success"] = False
            results["errors"].append(str(e))
        return results

    async def coherence_check(self, query: str, limit: int = 5) -> Dict:
        """
        Phase 3 coherence check: cross-query nah-remember and nah-knows for the same concept.

        Surfaces:
        - nah-remember results (semantic search)
        - GraphRAG entity matches (name + description)
        - Coverage: which entities appear in one system but not the other
        - Freshness gap: nah-remember updated_at vs GraphRAG index build time
        - Score delta: nah-remember composite score vs GraphRAG frequency/degree

        Args:
            query: Natural language query
            limit: Max results from each system (default 5)

        Returns:
            Coherence report dict with divergence analysis
        """
        import os
        import pandas as pd
        from datetime import timezone

        try:
            # 1. Generate embedding for query
            embedding = await self.generate_embedding(query)
            if not embedding:
                return {"success": False, "error": "Failed to generate embedding for query"}

            embedding_str = self._format_vector(embedding)

            # 2. Query nah-remember: semantic memories + entities
            remember_results = []
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                # Semantic memories
                sem_rows = await conn.fetch(
                    """
                    SELECT
                        'semantic_memory' as source,
                        id::text as id,
                        content,
                        importance_score,
                        access_count,
                        updated_at,
                        1 - (embedding <=> $1::vector) as similarity
                    FROM nah_remember.semantic_memories
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $2
                """,
                    embedding_str,
                    limit,
                )

                # Entities
                ent_rows = await conn.fetch(
                    """
                    SELECT
                        'entity' as source,
                        id::text as id,
                        COALESCE(description, name) as content,
                        importance_score,
                        access_count,
                        updated_at,
                        1 - (embedding <=> $1::vector) as similarity
                    FROM nah_remember.entities
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $2
                """,
                    embedding_str,
                    limit,
                )

                # Also get entity names for GraphRAG lookup
                entity_names = await conn.fetch(
                    """
                    SELECT name FROM nah_remember.entities
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> $1::vector
                    LIMIT $2
                """,
                    embedding_str,
                    limit * 2,
                )

            for r in sem_rows:
                remember_results.append(
                    {
                        "source": r["source"],
                        "id": r["id"],
                        "content": (r["content"] or "")[:300],
                        "importance_score": float(r["importance_score"])
                        if r["importance_score"]
                        else 0.5,
                        "access_count": int(r["access_count"]) if r["access_count"] else 0,
                        "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                        "similarity": float(r["similarity"]) if r["similarity"] else 0.0,
                    }
                )

            for r in ent_rows:
                remember_results.append(
                    {
                        "source": r["source"],
                        "id": r["id"],
                        "content": (r["content"] or "")[:300],
                        "importance_score": float(r["importance_score"])
                        if r["importance_score"]
                        else 0.5,
                        "access_count": int(r["access_count"]) if r["access_count"] else 0,
                        "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                        "similarity": float(r["similarity"]) if r["similarity"] else 0.0,
                    }
                )

            # Sort by similarity, take top limit
            remember_results.sort(key=lambda x: x["similarity"], reverse=True)
            remember_results = remember_results[:limit]

            # 3. Query GraphRAG entities parquet
            graphrag_results = []
            graphrag_entity_names = set()
            graphrag_index_timestamp = None
            graphrag_total_entities = 0

            graphrag_output_path = os.environ.get(
                "GRAPHRAG_OUTPUT_PATH", "/Users/human/notahuman/data-management/graphrag/output"
            )
            entities_parquet = os.path.join(graphrag_output_path, "entities.parquet")
            stats_json = os.path.join(graphrag_output_path, "stats.json")

            if os.path.exists(entities_parquet):
                try:
                    entities_df = pd.read_parquet(entities_parquet)
                    graphrag_total_entities = len(entities_df)

                    # Get index timestamp from stats.json
                    if os.path.exists(stats_json):
                        import json as _json

                        with open(stats_json) as f:
                            stats_data = _json.load(f)
                        # stats.json may have 'timestamp' or file mtime fallback
                        graphrag_index_timestamp = stats_data.get("timestamp") or stats_data.get(
                            "end_time"
                        )

                    if not graphrag_index_timestamp:
                        # Fall back to file mtime
                        mtime = os.path.getmtime(entities_parquet)
                        graphrag_index_timestamp = datetime.fromtimestamp(
                            mtime, tz=timezone.utc
                        ).isoformat()

                    # Build set of all GraphRAG entity titles (uppercased for matching)
                    set(entities_df["title"].str.upper().tolist())

                    # Text search: find entities matching the query keywords
                    query_words = query.lower().split()
                    mask = entities_df["title"].str.lower().apply(
                        lambda t: any(w in t for w in query_words)
                    ) | entities_df["description"].str.lower().apply(
                        lambda d: any(w in str(d).lower() for w in query_words)
                    )
                    matched = entities_df[mask].head(limit)

                    for _, row in matched.iterrows():
                        title = str(row.get("title", ""))
                        graphrag_entity_names.add(title.upper())
                        graphrag_results.append(
                            {
                                "source": "graphrag",
                                "id": str(row.get("id", "")),
                                "title": title,
                                "type": str(row.get("type", "")),
                                "content": (str(row.get("description", "")) or "")[:300],
                                "frequency": int(row.get("frequency", 0))
                                if pd.notna(row.get("frequency"))
                                else 0,
                                "degree": int(row.get("degree", 0))
                                if pd.notna(row.get("degree"))
                                else 0,
                            }
                        )

                except Exception as e:
                    logger.warning(f"GraphRAG parquet read failed: {e}")
                    graphrag_results = [{"error": str(e)}]
            else:
                graphrag_results = [{"error": f"GraphRAG output not found at {entities_parquet}"}]

            # 4. Coverage analysis
            # Which nah-remember entities appear in GraphRAG?
            {r["content"].upper()[:50] for r in remember_results if r["source"] == "entity"}
            top_entity_names = {str(r["name"]).upper() for r in entity_names}

            in_both = top_entity_names & graphrag_entity_names if graphrag_entity_names else set()
            only_in_remember = (
                top_entity_names - graphrag_entity_names
                if graphrag_entity_names
                else top_entity_names
            )
            only_in_graphrag = graphrag_entity_names - top_entity_names

            coverage_score = (
                len(in_both) / max(len(top_entity_names), 1) if top_entity_names else 0.0
            )

            # 5. Freshness gap
            freshness_gap = None
            if graphrag_index_timestamp and remember_results:
                most_recent_remember = max(
                    (r["updated_at"] for r in remember_results if r["updated_at"]), default=None
                )
                if most_recent_remember:
                    try:
                        graphrag_dt = datetime.fromisoformat(
                            str(graphrag_index_timestamp).replace("Z", "+00:00")
                        )
                        remember_dt = datetime.fromisoformat(most_recent_remember)
                        if remember_dt.tzinfo is None:
                            remember_dt = remember_dt.replace(tzinfo=timezone.utc)
                        if graphrag_dt.tzinfo is None:
                            graphrag_dt = graphrag_dt.replace(tzinfo=timezone.utc)
                        gap_days = (remember_dt - graphrag_dt).days
                        freshness_gap = {
                            "graphrag_index_time": graphrag_index_timestamp,
                            "most_recent_remember_update": most_recent_remember,
                            "gap_days": gap_days,
                            "assessment": (
                                "IN_SYNC"
                                if abs(gap_days) <= 1
                                else "REMEMBER_AHEAD"
                                if gap_days > 0
                                else "GRAPHRAG_AHEAD"
                            ),
                        }
                    except Exception as e:
                        freshness_gap = {"error": f"Could not compute gap: {e}"}

            # 6. Score delta (normalized comparison)
            # nah-remember uses composite score; GraphRAG uses frequency + degree
            score_comparison = {}
            if (
                remember_results
                and graphrag_results
                and not any("error" in r for r in graphrag_results)
            ):
                avg_remember_similarity = sum(r["similarity"] for r in remember_results) / len(
                    remember_results
                )
                avg_graphrag_freq = sum(r.get("frequency", 0) for r in graphrag_results) / len(
                    graphrag_results
                )
                max_possible_freq = max(r.get("frequency", 0) for r in graphrag_results) or 1
                normalized_graphrag = avg_graphrag_freq / max_possible_freq
                score_comparison = {
                    "avg_remember_similarity": round(avg_remember_similarity, 4),
                    "avg_graphrag_frequency": round(avg_graphrag_freq, 2),
                    "normalized_graphrag_score": round(normalized_graphrag, 4),
                    "score_delta": round(avg_remember_similarity - normalized_graphrag, 4),
                    "note": "Positive delta = nah-remember rates this concept higher than GraphRAG frequency",
                }

            return {
                "success": True,
                "query": query,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "nah_remember": {"results": remember_results, "count": len(remember_results)},
                "graphrag": {
                    "results": graphrag_results,
                    "count": len(graphrag_results),
                    "total_entities_in_index": graphrag_total_entities,
                    "index_timestamp": graphrag_index_timestamp,
                },
                "coherence": {
                    "coverage_score": round(coverage_score, 4),
                    "entities_in_both": sorted(list(in_both)),
                    "only_in_nah_remember": sorted(list(only_in_remember)),
                    "only_in_graphrag": sorted(list(only_in_graphrag)),
                    "freshness_gap": freshness_gap,
                    "score_comparison": score_comparison,
                    "assessment": (
                        "COHERENT"
                        if coverage_score >= 0.5
                        else "PARTIAL"
                        if coverage_score >= 0.2
                        else "DIVERGENT"
                    ),
                },
            }

        except Exception as e:
            logger.error(f"Coherence check failed: {e}")
            return {"success": False, "error": str(e), "query": query}

    # ==================== STATS ====================

    async def get_stats(self) -> Dict:
        """Get memory system statistics"""
        try:
            stats = {}
            async with self.pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT) as conn:
                # Table counts
                for table in [
                    "sessions",
                    "messages",
                    "context_snapshots",
                    "entities",
                    "relationships",
                    "semantic_memories",
                    "procedures",
                ]:
                    count = await conn.fetchval(f"SELECT COUNT(*) FROM nah_remember.{table}")
                    stats[table] = count

                # Embedding coverage
                for table in ["messages", "entities", "semantic_memories"]:
                    total = await conn.fetchval(f"SELECT COUNT(*) FROM nah_remember.{table}")
                    with_embedding = await conn.fetchval(
                        f"SELECT COUNT(*) FROM nah_remember.{table} WHERE embedding IS NOT NULL"
                    )
                    stats[f"{table}_embedding_coverage"] = f"{with_embedding}/{total}"

            return {
                "success": True,
                "stats": stats,
                "omniroute_endpoint": NAH_MODEL_GATEWAY_URL,
                "embedding_model": EMBEDDING_MODEL,
                "embedding_dim": EMBEDDING_DIM,
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            raise


# ==================== MCP JSON-RPC HANDLER ====================


class MCPHandler:
    """JSON-RPC handler for MCP protocol"""

    def __init__(
        self,
        server: NahMemoryMCPServer,
        engine: Optional[NahRememberEngine] = None,
        phase3: Optional[NahRememberEngine] = None,
    ):
        self.server = server
        self.engine = engine or phase3
        self.phase3 = self.engine
        self.tools = {
            # Session management
            "nah_session_start": self.server.session_start,
            "nah_session_end": self.server.session_end,
            "nah_session_context": self.server.session_get_context,
            # Message management
            "nah_message_save": self.server.message_save,
            "nah_message_search": self.server.message_search,
            # Context snapshots
            "nah_context_save": self.server.context_save,
            # Entity management
            "nah_entity_add": self.server.entity_add,
            "nah_entity_get": self.server.entity_get,
            "nah_entity_search": self.server.entity_search,
            # Relationship management
            "nah_relationship_add": self.server.relationship_add,
            "nah_relationship_get": self.server.relationship_get,
            # Semantic memory (replaces mem0)
            "nah_remember_add": self.server.memory_add,
            "nah_remember_search": self.server.memory_search,
            "nah_remember_get_all": self.server.memory_get_all,
            "nah_remember_update": self.server.memory_update,
            "nah_remember_delete": self.server.memory_delete,
            "nah_remember_history": self.server.memory_get_history,
            # Unified search
            "nah_unified_search": self.server.unified_search,
            # Stats
            "nah_stats": self.server.get_stats,
            # Negative constraints (Phase C)
            "nah_remember_negative_search": self.server.negative_search,
            "nah_negative_constraint_add": self.server.negative_constraint_add,
            "nah_remember_negative_add": self.server.negative_constraint_add,
            # Coherence check (Phase 3)
            "nah_coherence_check": self.server.coherence_check,
            # Phase E: Memory decay / eviction
            "nah_memory_decay": self.server.decay_memories,
            # Cookbook-canonical save_memory (NAH-388 / #191)
            "save_memory": self._handle_save_memory,
            # ── Gateway alias names (mcp-gateway TOOL_CATALOG exposes these shorter
            #    names; without server-side aliases they 404 → message saves were
            #    silently dropped (17 sessions / 8 messages). Servo item 2, 2026-06-06).
            #    Same handlers, alternate keys.
            "episodic_session_start": self.server.session_start,
            "episodic_session_end": self.server.session_end,
            "episodic_message_save": self.server.message_save,
            "episodic_search": self.server.message_search,
            "remember_add": self.server.memory_add,
            "remember_search": self.server.memory_search,
            "remember_get_all": self.server.memory_get_all,
            "entity_add": self.server.entity_add,
            "entity_search": self.server.entity_search,
            "entity_relate": self.server.relationship_add,
        }

        # Register Cognitive Engine tools if available
        if self.engine:
            add_engine_tools_to_mcp(self.tools, self.engine, self.server.generate_embedding)
            logger.info("Cognitive Engine tools registered with MCP handler")

    def get_tools_list(self) -> List[Dict]:
        """Return MCP tools list for initialization"""
        return [
            {
                "name": "nah_session_start",
                "description": "Start or resume a session for conversation tracking",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Unique session identifier",
                        },
                        "application": {
                            "type": "string",
                            "description": "Application name (claude-desktop, opencode-framework, etc.)",
                        },
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                        "project_context": {
                            "type": "string",
                            "description": "Project context path",
                        },
                        "working_directory": {
                            "type": "string",
                            "description": "Current working directory",
                        },
                        "git_branch": {"type": "string", "description": "Current git branch"},
                        "metadata": {"type": "object", "description": "Additional metadata"},
                    },
                    "required": ["session_id", "application"],
                },
            },
            {
                "name": "nah_session_end",
                "description": "End a session with optional summary",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Session to end"},
                        "summary": {"type": "string", "description": "Session summary"},
                    },
                    "required": ["session_id"],
                },
            },
            {
                "name": "nah_session_context",
                "description": "Get full session context for restoration (messages, snapshots, entities)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Session ID"},
                        "message_limit": {
                            "type": "integer",
                            "description": "Max messages to return",
                            "default": 50,
                        },
                    },
                    "required": ["session_id"],
                },
            },
            {
                "name": "nah_message_save",
                "description": "Save a message to the current session with optional embedding",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Session ID"},
                        "role": {
                            "type": "string",
                            "description": "Message role (user, assistant, system)",
                        },
                        "content": {"type": "string", "description": "Message content"},
                        "message_index": {"type": "integer", "description": "Message order index"},
                        "tool_calls": {"type": "object", "description": "Tool calls made"},
                        "tool_results": {"type": "object", "description": "Tool results"},
                        "importance_score": {
                            "type": "number",
                            "description": "Importance 0.0-1.0",
                            "default": 0.5,
                        },
                        "generate_embedding": {
                            "type": "boolean",
                            "description": "Generate embedding",
                            "default": True,
                        },
                    },
                    "required": ["session_id", "role", "content"],
                },
            },
            {
                "name": "nah_message_search",
                "description": "Search messages by semantic similarity",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query_text": {"type": "string", "description": "Search query"},
                        "session_id": {"type": "string", "description": "Limit to session"},
                        "limit": {"type": "integer", "description": "Max results", "default": 10},
                    },
                    "required": ["query_text"],
                },
            },
            {
                "name": "nah_context_save",
                "description": "Save a context snapshot (working state checkpoint)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Session ID"},
                        "snapshot_type": {
                            "type": "string",
                            "description": "Type: checkpoint, milestone, completion",
                        },
                        "context_data": {"type": "object", "description": "Full context data"},
                        "context_summary": {
                            "type": "string",
                            "description": "Human-readable summary",
                        },
                        "key_entities": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Key entities mentioned",
                        },
                        "action_items": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Pending actions",
                        },
                        "decisions_made": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Decisions recorded",
                        },
                    },
                    "required": ["session_id", "snapshot_type", "context_data"],
                },
            },
            {
                "name": "nah_entity_add",
                "description": "Add or update a knowledge graph entity",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Entity name (unique with type)"},
                        "entity_type": {
                            "type": "string",
                            "description": "Entity type (person, project, concept, etc.)",
                        },
                        "description": {"type": "string", "description": "Entity description"},
                        "source_session_id": {
                            "type": "string",
                            "description": "Session where entity was discovered",
                        },
                        "metadata": {"type": "object", "description": "Additional metadata"},
                        "generate_embedding": {
                            "type": "boolean",
                            "description": "Generate embedding",
                            "default": True,
                        },
                    },
                    "required": ["name"],
                },
            },
            {
                "name": "nah_entity_get",
                "description": "Get entity by name",
                "inputSchema": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "Entity name"}},
                    "required": ["name"],
                },
            },
            {
                "name": "nah_entity_search",
                "description": "Search entities by semantic similarity",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query_text": {"type": "string", "description": "Search query"},
                        "entity_type": {"type": "string", "description": "Filter by type"},
                        "limit": {"type": "integer", "description": "Max results", "default": 10},
                    },
                    "required": ["query_text"],
                },
            },
            {
                "name": "nah_relationship_add",
                "description": "Add a relationship between two entities",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_name": {"type": "string", "description": "Source entity name"},
                        "target_name": {"type": "string", "description": "Target entity name"},
                        "relationship_type": {"type": "string", "description": "Relationship type"},
                        "description": {
                            "type": "string",
                            "description": "Relationship description",
                        },
                        "strength": {
                            "type": "number",
                            "description": "Relationship strength 0.0-1.0",
                            "default": 1.0,
                        },
                        "metadata": {"type": "object", "description": "Additional metadata"},
                    },
                    "required": ["source_name", "target_name", "relationship_type"],
                },
            },
            {
                "name": "nah_relationship_get",
                "description": "Get all relationships for an entity",
                "inputSchema": {
                    "type": "object",
                    "properties": {"entity_name": {"type": "string", "description": "Entity name"}},
                    "required": ["entity_name"],
                },
            },
            {
                "name": "nah_remember_add",
                "description": "Add a semantic memory (long-term knowledge)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Memory content"},
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                        "agent_id": {"type": "string", "description": "Agent identifier"},
                        "memory_type": {"type": "string", "description": "Memory type category"},
                        "category": {"type": "string", "description": "Memory category"},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Tags for categorization",
                        },
                        "metadata": {"type": "object", "description": "Additional metadata"},
                        "importance_score": {
                            "type": "number",
                            "description": "Importance 0.0-1.0",
                            "default": 0.5,
                        },
                    },
                    "required": ["content"],
                },
            },
            {
                "name": "nah_remember_search",
                "description": "Search semantic memories by similarity",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                        "agent_id": {"type": "string", "description": "Agent identifier"},
                        "limit": {"type": "integer", "description": "Max results", "default": 10},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "nah_remember_get_all",
                "description": "Get all memories for a user/agent",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                        "agent_id": {"type": "string", "description": "Agent identifier"},
                    },
                },
            },
            {
                "name": "nah_remember_update",
                "description": "Update a semantic memory (creates version history)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "Memory UUID"},
                        "content": {"type": "string", "description": "New content"},
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                        "metadata": {"type": "object", "description": "Updated metadata"},
                    },
                    "required": ["memory_id", "content"],
                },
            },
            {
                "name": "nah_remember_delete",
                "description": "Delete a semantic memory",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "Memory UUID"},
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                    },
                    "required": ["memory_id"],
                },
            },
            {
                "name": "nah_remember_history",
                "description": "Get version history for a memory",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "Memory UUID"},
                        "user_id": {
                            "type": "string",
                            "description": "User identifier",
                            "default": "default_user",
                        },
                    },
                    "required": ["memory_id"],
                },
            },
            {
                "name": "nah_unified_search",
                "description": "Search across all memory types (messages, entities, semantic, procedures)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "memory_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["messages", "entities", "semantic", "procedures"],
                            },
                            "description": "Memory types to search",
                        },
                        "limit_per_type": {
                            "type": "integer",
                            "description": "Results per type",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "nah_stats",
                "description": "Get memory system statistics",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "save_memory",
                "description": (
                    "Save an important finding or learned pattern to persistent memory for future sessions. "
                    "Use this whenever you discover a pattern, fix, error, or best practice worth preserving."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Short identifier for this memory (e.g. 'uv-sync-canonical-command')",
                        },
                        "value": {
                            "type": "string",
                            "description": "The learning or finding to preserve in full",
                        },
                        "category": {
                            "type": "string",
                            "enum": ["pattern", "finding", "error", "best_practice"],
                            "description": "Category: pattern=reusable approach, finding=discovered fact, error=failure mode, best_practice=recommended technique",
                        },
                    },
                    "required": ["key", "value", "category"],
                },
            },
            {
                "name": "nah_remember_negative_search",
                "description": (
                    "Search negative constraints by trigger context for failure avoidance. "
                    "Returns known failure patterns matching the query context. "
                    "Use BEFORE executing a plan to avoid repeating past mistakes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Context describing the planned action",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Max constraints to return (default 10)",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "nah_negative_constraint_add",
                "description": (
                    "Add or record a negative constraint / failure invariant. "
                    "Use to record hard prohibitions, fatal error patterns, or rules "
                    "that MUST NOT be violated across future agent sessions."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Prohibited pattern or failure description (e.g. 'Never assume Omo runs on OpenCode')",
                        },
                        "trigger_context": {
                            "type": "string",
                            "description": "Trigger keywords/context when this prohibition applies (e.g. 'agent roster, omo platform')",
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["warning", "high", "critical"],
                            "description": "Severity level (default: warning)",
                        },
                        "weight": {
                            "type": "number",
                            "description": "Avoidance weight 0.0 to 1.0 (default 0.8)",
                        },
                        "source_session_id": {
                            "type": "string",
                            "description": "Optional session ID where failure occurred",
                        },
                    },
                    "required": ["pattern", "trigger_context"],
                },
            },
            {
                "name": "nah_memory_decay",
                "description": (
                    "Eviction and apoptosis: soft-delete stale memories, hard-delete archived ones, "
                    "condense old context snapshots. Use --dry-run to preview without changes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "dry_run": {
                            "type": "boolean",
                            "description": "Preview only — no changes made",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "nah_coherence_check",
                "description": (
                    "Phase 3 coherence check: cross-query nah-remember and nah-knows (GraphRAG) for the same concept. "
                    "Returns: nah-remember semantic results, GraphRAG entity matches, coverage score (overlap), "
                    "freshness gap (nah-remember vs GraphRAG index timestamp), and score delta. "
                    "Use to diagnose alignment between the two memory systems."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language query to check coherence for",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Max results per system (default 5)",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "nah_remember_search_ranked",
                "description": (
                    "Bet 2 ranked multi-layer memory retrieval with situational affinity scoring. "
                    "Searches across ephemeral, episodic, semantic, procedural, and meta layers with "
                    "multiplicative usage reinforcement (score * (1 + beta * usage_count))."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language query (vector embedding generated automatically)",
                        },
                        "query_embedding": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Direct 1024-dim query vector (optional if query text is provided)",
                        },
                        "memory_type": {
                            "type": "string",
                            "enum": [
                                "ephemeral",
                                "episodic",
                                "semantic",
                                "procedural",
                                "meta",
                                "all",
                            ],
                            "default": "all",
                            "description": "Target memory cognitive layer",
                        },
                        "limit": {
                            "type": "integer",
                            "default": 10,
                            "description": "Max ranked results to return",
                        },
                        "task_type": {
                            "type": "string",
                            "description": "Filter by task type signature (e.g. 'code_refactor', 'incident')",
                        },
                        "agent_id": {
                            "type": "string",
                            "description": "Filter by agent ID (e.g. 'astro', 'omo')",
                        },
                        "hunt_context": {
                            "type": "string",
                            "description": "Filter by search/hunt target context",
                        },
                        "pressure": {
                            "type": "number",
                            "description": "Environmental/session pressure (0.0 to 1.0)",
                        },
                        "similarity_weight": {"type": "number", "default": 0.4},
                        "significance_weight": {"type": "number", "default": 0.3},
                        "recency_weight": {"type": "number", "default": 0.2},
                        "access_weight": {"type": "number", "default": 0.1},
                        "beta": {
                            "type": "number",
                            "default": 1.2,
                            "description": "Usage reinforcement multiplier",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "nah_remember_episode_open",
                "description": "Open a discrete episodic memory container for a session task or autonomous run.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Title of the episode"},
                        "goal": {"type": "string", "description": "Goal or intended objective"},
                        "session_id": {"type": "string", "description": "Session identifier"},
                        "task_type": {"type": "string", "description": "Categorical task type"},
                        "agent_id": {
                            "type": "string",
                            "description": "Agent initiating the episode",
                        },
                        "hunt_context": {"type": "string", "description": "Problem/hunt domain"},
                        "initial_pressure": {
                            "type": "number",
                            "default": 0.5,
                            "description": "Initial pressure level",
                        },
                        "metadata": {
                            "type": "object",
                            "description": "Arbitrary metadata dictionary",
                        },
                    },
                    "required": ["title"],
                },
            },
            {
                "name": "nah_remember_episode_append_event",
                "description": "Append a timeline event beat (action, observation, error, pivot, breakthrough, decision) to an open episode.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "episode_id": {
                            "type": "string",
                            "description": "UUID of the active episode",
                        },
                        "event_type": {
                            "type": "string",
                            "enum": [
                                "action",
                                "observation",
                                "error",
                                "pivot",
                                "breakthrough",
                                "decision",
                            ],
                            "description": "Event classification type",
                        },
                        "description": {
                            "type": "string",
                            "description": "Human/agent-readable description",
                        },
                        "details": {
                            "type": "object",
                            "description": "Event payload or telemetry details",
                        },
                        "pressure": {"type": "number", "description": "Updated pressure level"},
                        "tool_name": {
                            "type": "string",
                            "description": "Tool invoked, if applicable",
                        },
                        "tool_input": {"type": "object", "description": "Tool parameters"},
                        "tool_result": {"type": "object", "description": "Tool output/result"},
                    },
                    "required": ["episode_id", "event_type"],
                },
            },
            {
                "name": "nah_remember_episode_close",
                "description": "Close an episodic memory container with outcome, narrative summary, and lessons learned.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "episode_id": {
                            "type": "string",
                            "description": "UUID of the episode to close",
                        },
                        "outcome": {
                            "type": "string",
                            "enum": ["success", "failure", "partial", "aborted"],
                            "default": "success",
                            "description": "Terminal outcome of the episode",
                        },
                        "final_summary": {
                            "type": "string",
                            "description": "Narrative synthesis of what happened",
                        },
                        "retrospective": {
                            "type": "string",
                            "description": "Retrospective reflections",
                        },
                        "lessons_learned": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Extracted durable lessons",
                        },
                        "embedding": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Optional 1024-dim embedding of the final summary",
                        },
                    },
                    "required": ["episode_id"],
                },
            },
            {
                "name": "nah_remember_procedure_save",
                "description": "Store a crystallized, reusable multi-step workflow into Layer 4 (Procedural Memory) with automatic vector embedding and trigger patterns.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Unique, descriptive name for the procedure (e.g. 'Deploy FastAPI LaunchAgent Service')",
                        },
                        "description": {
                            "type": "string",
                            "description": "Detailed explanation of what the procedure accomplishes and when to use it",
                        },
                        "steps": {
                            "type": "array",
                            "description": "Sequential steps or actions comprising this executable procedure",
                        },
                        "trigger_conditions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Keyword patterns or situation cues that trigger this playbook",
                        },
                        "procedure_type": {
                            "type": "string",
                            "default": "workflow",
                            "description": "Type of procedure (e.g. 'workflow', 'troubleshooting', 'verification', 'template')",
                        },
                        "initial_success_rate": {
                            "type": "number",
                            "default": 1.0,
                            "description": "Initial prior success rate in [0.0, 1.0]",
                        },
                        "agent_id": {
                            "type": "string",
                            "description": "Agent who crystallized this procedure",
                        },
                        "metadata": {
                            "type": "object",
                            "description": "Optional metadata payload",
                        },
                    },
                    "required": ["name", "description", "steps"],
                },
            },
            {
                "name": "nah_remember_procedure_execute",
                "description": "Log an execution run of a learned procedure in Layer 4, dynamically updating its success_rate and execution_count.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "procedure_id": {
                            "type": "string",
                            "description": "UUID of the procedure that was executed",
                        },
                        "success": {
                            "type": "boolean",
                            "description": "Whether the procedure execution succeeded or failed",
                        },
                        "duration_ms": {
                            "type": "number",
                            "description": "Execution runtime duration in milliseconds",
                        },
                        "session_id": {
                            "type": "string",
                            "description": "Session in which the execution occurred",
                        },
                        "error_message": {
                            "type": "string",
                            "description": "Error details if the execution failed",
                        },
                        "input_data": {
                            "type": "object",
                            "description": "Input parameters passed to the procedure",
                        },
                        "output_data": {
                            "type": "object",
                            "description": "Result output returned by the procedure",
                        },
                    },
                    "required": ["procedure_id", "success"],
                },
            },
        ]

    async def _handle_save_memory(self, key: str, value: str, category: str, **_kwargs) -> Dict:
        """Cookbook-canonical save_memory handler (NAH-388 / #191).

        Thin wrapper over memory_add that accepts the cookbook key/value/category
        schema instead of raw ``content``.
        """
        content = f"[{category.upper()}] {key}: {value}"
        return await self.server.memory_add(
            content=content,
            memory_type=category,
            tags=[key, category],
            importance_score=0.7,
        )

    async def handle_request(self, request: Dict) -> Optional[Dict]:
        """Handle incoming JSON-RPC request or notification"""
        method = request.get("method", "")
        params = request.get("params", {})
        request_id = request.get("id")

        # Notifications don't have IDs and should not be responded to
        is_notification = request_id is None

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "nah-memory-unified", "version": "1.0.0"},
                    },
                }
            elif method == "notifications/initialized":
                # Notification - no response needed
                return None
            elif method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"tools": self.get_tools_list()},
                }
            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments", {})

                if tool_name not in self.tools:
                    return {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    }

                try:
                    # Ensure database pool is available (lazy init if setup() failed)
                    await self.server.ensure_pool()
                    result = await self.tools[tool_name](**arguments)
                    return {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(result, default=str)}]
                        },
                    }
                except Exception as tool_error:
                    logger.error(f"Tool {tool_name} failed: {tool_error}")
                    return {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32603,
                            "message": f"Tool {tool_name} failed: {str(tool_error)}",
                        },
                    }
            else:
                # Only return error if it's a request (has ID), not a notification
                if is_notification:
                    return None  # Ignore unknown notifications
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Unknown method: {method}"},
                }

        except Exception as e:
            logger.error(f"Error handling request: {e}")
            safe_id = request_id if request_id is not None else "error"
            return {"jsonrpc": "2.0", "id": safe_id, "error": {"code": -32603, "message": str(e)}}


async def main():
    """Main entry point for MCP server"""
    server = NahMemoryMCPServer()
    engine = None
    try:
        await server.setup()
        # Initialize Cognitive Engine with the same pool
        engine = NahRememberEngine(server.pool)
        logger.info("NahRememberEngine initialized successfully")
    except Exception as e:
        logger.error(f"Server setup failed: {e}")
        # Continue anyway - server can handle some operations without full setup
    handler = MCPHandler(server, engine=engine)

    logger.info("NAH Memory Unified MCP Server started (stdio mode)")

    # Read from stdin, write to stdout (synchronous I/O like rag-memory)
    request_id = 0  # Track request ID for error responses

    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break

            try:
                request = json.loads(line.strip())
                request_id = request.get("id", request_id)  # Preserve last known ID
                response = await handler.handle_request(request)

                # Only send response if it's not None (notifications return None)
                if response is not None:
                    print(json.dumps(response), flush=True)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON: {e}")
                # Return MCP-compliant error response
                print(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": request_id if request_id else 0,
                            "error": {"code": -32700, "message": f"Parse error: {str(e)}"},
                        }
                    ),
                    flush=True,
                )
                continue
            except Exception as e:
                logger.error(f"Request handling error: {e}")
                # Return MCP-compliant error response
                print(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": request_id if request_id else 0,
                            "error": {"code": -32603, "message": f"Internal error: {str(e)}"},
                        }
                    ),
                    flush=True,
                )

        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Server error: {e}")
            break

    # Cleanup on exit
    await server.cleanup()


def main_cli():
    """Entry point for CLI execution."""
    asyncio.run(main())


if __name__ == "__main__":
    main_cli()
