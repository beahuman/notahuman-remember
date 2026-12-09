#!/usr/bin/env python3
"""
nah-remember Dreamer Consolidation Daemon (Phase 4A)
Ecosystem: nah-neural / Subsystem: nah-remember / Module: consolidation

Harvests experiential episodic trajectories (nah_remember.episodes + episode_events),
synthesizes candidate procedural playbooks & negative constraints, and sieves them
through the mathematically certified consolidation pipeline:
  1. Wald SPRT Evidence Sufficiency Test (evidence_sufficiency.py)
  2. Double-Entry Conservation Trial Balance (trial_balance.py)
  3. Rotated-Judge Wake Gate Probe (wake_gate.py)

Usage:
  python3 dreamer_daemon.py --once             # Single consolidation pass
  python3 dreamer_daemon.py --dry-run          # Evaluate and report without DB writes
  python3 dreamer_daemon.py --limit 10         # Process last N completed episodes
  python3 dreamer_daemon.py --daemon           # Continuous background runner
"""

import argparse
import asyncio
from decimal import Decimal
import hashlib
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import asyncpg
import httpx

# Ensure consolidation modules are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from consolidation.evidence_sufficiency import sufficient, SPRTAccumulator
from consolidation.ledger import make_event_id
from consolidation.stale_sweep import run_stale_sweep
from consolidation.trial_balance import check_blast_radius, DEFAULT_SEALED_ANCHORS
from consolidation.wake_gate import evaluate_wake_gate, EXPECTED_PRODUCER, neural_judge_probe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nah-dreamer-daemon")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://human:@localhost/notahuman")
LOCAL_EMBED_URL = os.getenv("LOCAL_EMBED_URL", "http://127.0.0.1:52343/v1/embeddings")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
SYNTHESIZER_MODEL = os.getenv("SYNTHESIZER_MODEL", "qwen2.5-1.5b-instruct")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5-coder-7b-instruct")


def _is_error_event(ev: Dict[str, Any]) -> bool:
    """Classify an episode event as an error/failure signal (including recovered errors)."""
    return bool(
        ev.get("event_type") in ("error", "failure", "timeout", "retry")
        or (ev.get("details") and "error" in str(ev["details"]).lower())
        or (ev.get("metadata") and "error" in str(ev["metadata"]).lower())
    )


class DreamerDaemon:
    """Offline consolidation daemon executing certified Bayesian & conservation sieves."""

    def __init__(
        self,
        db_url: str = DATABASE_URL,
        embed_url: str = LOCAL_EMBED_URL,
        synthesizer_model: str = SYNTHESIZER_MODEL,
        judge_model: str = JUDGE_MODEL,
    ):
        self.db_url = db_url
        self.embed_url = embed_url
        self.synthesizer_model = synthesizer_model
        self.judge_model = judge_model
        self.pool: Optional[asyncpg.Pool] = None
        self.http_client: Optional[httpx.AsyncClient] = None

    async def setup(self):
        """Establish database pool and HTTP client."""
        self.pool = await asyncpg.create_pool(self.db_url, min_size=1, max_size=4)
        self.http_client = httpx.AsyncClient(timeout=15.0)
        logger.info(f"Dreamer daemon initialized against {self.db_url}")

    async def cleanup(self):
        """Cleanly close resources."""
        if self.pool:
            await self.pool.close()
        if self.http_client:
            await self.http_client.aclose()
        logger.info("Dreamer daemon cleaned up")

    async def generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate 1024-dim dense vector using local Metal GPU embedder."""
        if not self.http_client:
            return None
        try:
            resp = await self.http_client.post(self.embed_url, json={"input": [text]})
            if resp.status_code == 200:
                data = resp.json()
                if "data" in data and len(data["data"]) > 0:
                    embedding = data["data"][0]["embedding"]
                    if len(embedding) == EMBEDDING_DIM:
                        return embedding
                    logger.warning(
                        f"Embedding dim {len(embedding)} != {EMBEDDING_DIM}; discarding vector"
                    )
        except Exception as e:
            logger.debug(f"Local embedding server unavailable ({e}); proceeding without vector")
        return None

    def _format_vector(self, embedding: List[float]) -> str:
        """Format embedding as PostgreSQL vector string."""
        if len(embedding) > EMBEDDING_DIM:
            embedding = embedding[:EMBEDDING_DIM]
        elif len(embedding) < EMBEDDING_DIM:
            embedding = embedding + [0.0] * (EMBEDDING_DIM - len(embedding))
        return "[" + ",".join(str(e) for e in embedding) + "]"

    async def fetch_episodes(
        self, limit: int = 20, lookback_hours: int = 72
    ) -> List[Dict[str, Any]]:
        """Fetch closed episodes with their chronological event streams."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        async with self.pool.acquire() as conn:
            ep_rows = await conn.fetch(
                """
                SELECT id, session_id, task_type, agent_id, hunt_context,
                       pressure, title, goal, outcome, narrative,
                       retrospective, metadata, created_at, ended_at
                FROM nah_remember.episodes
                WHERE ended_at IS NOT NULL
                  AND ended_at >= $1
                ORDER BY ended_at DESC
                LIMIT $2
                """,
                cutoff,
                limit,
            )

            episodes = []
            for r in ep_rows:
                ep = dict(r)
                event_rows = await conn.fetch(
                    """
                    SELECT event_index, event_type, description, causal_parent_id,
                           tool_name, tool_input, tool_result, metadata, created_at
                    FROM nah_remember.episode_events
                    WHERE episode_id = $1
                    ORDER BY event_index ASC
                    """,
                    ep["id"],
                )
                ep["events"] = [dict(ev) for ev in event_rows]
                episodes.append(ep)

        return episodes

    async def fetch_recent_memory_episodes(
        self, limit: int = 20, lookback_hours: int = 72
    ) -> List[Dict[str, Any]]:
        """Synthesize episode records from recent high-signal semantic_memories when closed episodes are absent."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        async with self.pool.acquire() as conn:
            mem_rows = await conn.fetch(
                """
                SELECT id, agent_id, content, category, metadata, created_at
                FROM nah_remember.semantic_memories
                WHERE created_at >= $1
                AND archived = FALSE
                AND tx_until IS NULL
                AND (
                  category IN ('systemic', 'milestone', 'agent_memory_pruned', 'lesson', 'incident')
                  OR COALESCE(importance_score, 0) >= 7.0
                )
                ORDER BY created_at DESC
                LIMIT $2
                """,
                cutoff,
                limit,
            )
        synthetic: List[Dict[str, Any]] = []
        for r in mem_rows:
            cat = r["category"] or "semantic"
            content = (r["content"] or "").strip()
            synthetic.append(
                {
                    "id": r["id"],
                    "session_id": f"mem-{str(r['id'])[:8]}",
                    "task_type": cat,
                    "agent_id": r["agent_id"] or "uno",
                    "hunt_context": None,
                    "pressure": 0.0,
                    "title": content[:80],
                    "goal": f"Consolidate {cat} memory",
                    "outcome": "success",
                    "narrative": content,
                    "retrospective": content,
                    "metadata": r["metadata"] or {},
                    "created_at": r["created_at"],
                    "ended_at": r["created_at"],
                    "events": [
                        {
                            "event_index": 0,
                            "event_type": "observation",
                            "description": content[:300],
                            "causal_parent_id": None,
                            "tool_name": "nah_remember_add",
                            "tool_input": None,
                            "tool_result": "recorded",
                            "metadata": {"source": "semantic_memories", "category": cat},
                            "created_at": r["created_at"],
                        }
                    ],
                }
            )
        return synthetic

    @staticmethod
    def _score_episode(ep: Dict[str, Any]) -> int:
        """Derive discrete performance/recall score r in {1..5} from measured episode telemetry."""
        outcome = (ep.get("outcome") or "").lower()
        if outcome in ("failure", "aborted"):
            return 1
        events = ep.get("events") or []
        error_count = sum(
            1
            for ev in events
            if ev.get("event_type") in ("error", "failure", "timeout", "retry")
            or (ev.get("details") and "error" in str(ev["details"]).lower())
            or (ev.get("metadata") and "error" in str(ev["metadata"]).lower())
        )
        pressure = float(ep.get("pressure", 0.0) or 0.0)
        score = 5
        score -= min(3, error_count)
        if pressure > 0.75:
            score -= 1
        return max(1, min(5, score))

    @staticmethod
    def _normalize_pattern(pat: str) -> str:
        """Normalize a failure pattern for stable, collision-resistant hashing.

        Collapses whitespace and lower-cases so semantically identical error
        strings (varying case/trailing whitespace) map to the same hash key.
        """
        return " ".join(str(pat).split()).lower()

    @staticmethod
    def _consensus_tool_subsequence(eps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Synthesize a consensus tool subsequence across multiple episodes.

        Instead of mirroring only the first episode, derive the sequence of
        tools that appears most frequently across ALL episodes in the group
        (majority-vote over ordered tool positions), so the distilled playbook
        reflects recurring behavior rather than a single trajectory.
        """
        if not eps:
            return []

        # Collect ordered tool-name sequences from every episode
        sequences: List[List[str]] = []
        for ep in eps:
            seq = [ev["tool_name"] for ev in ep.get("events", []) if ev.get("tool_name")]
            if seq:
                sequences.append(seq)

        if not sequences:
            return []

        if len(sequences) == 1:
            consensus = sequences[0]
        else:
            # Consensus subsequence: longest common subsequence (LCS) across all
            # episode sequences. LCS captures the shared, recurring tool order.
            consensus = sequences[0]
            for seq in sequences[1:]:
                consensus = DreamerDaemon._lcs(consensus, seq)

        # Fall back to the primary episode's sequence when no shared subsequence
        # survives (disjoint episodes share nothing) so a playbook still forms.
        if not consensus:
            consensus = sequences[0]

        # Reconstruct step descriptors from the first episode that carried each tool
        tool_descriptions: Dict[str, str] = {}
        for ep in eps:
            for ev in ep.get("events", []):
                tool = ev.get("tool_name")
                if tool and tool not in tool_descriptions and ev.get("description"):
                    tool_descriptions[tool] = ev.get("description", "")

        steps = []
        for tool in consensus:
            steps.append(
                {
                    "tool": tool,
                    "description": tool_descriptions.get(tool, ""),
                    "expected_outcome": "success",
                }
            )
        return steps

    @staticmethod
    def _lcs(a: List[str], b: List[str]) -> List[str]:
        """Longest common subsequence of two token lists (order-preserving)."""
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        result: List[str] = []
        i, j = m, n
        while i > 0 and j > 0:
            if a[i - 1] == b[j - 1]:
                result.append(a[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        return result[::-1]

    @staticmethod
    def _score_constraint_observation(ep: Dict[str, Any], pat: str) -> int:
        """Derive discrete evidence score r in {1..5} for a recurring failure pattern."""
        events = ep.get("events") or []
        matching_events = [
            ev
            for ev in events
            if (ev.get("description") and pat in str(ev.get("description")))
            or (ev.get("tool_name") and pat in str(ev.get("tool_name")))
            or (ev.get("event_type") in ("error", "failure", "timeout"))
        ]
        if not matching_events:
            return 1
        has_details = any(
            ev.get("tool_result") or ev.get("details") or ev.get("metadata")
            for ev in matching_events
        )
        has_blocking = any(ev.get("event_type") in ("error", "failure") for ev in matching_events)
        if has_details and has_blocking:
            return 5 if len(matching_events) >= 2 else 4
        elif has_blocking:
            return 3
        return 2

    async def measure_probe_scores(
        self, proc: Dict[str, Any], candidate_episodes: List[Dict[str, Any]]
    ) -> Tuple[List[float], List[float]]:
        """Measure real prior baseline vs candidate post probe scores from episode telemetry."""
        # 1. Candidate scores from current synthesized episodes
        candidate_scores = []
        if candidate_episodes:
            for ep in candidate_episodes:
                r = self._score_episode(ep)
                candidate_scores.append((r - 1.0) / 4.0)
        else:
            candidate_scores = [1.0, 1.0]

        # 2. Baseline scores from historical episodes or existing procedures
        baseline_scores = []
        task_type = proc.get("task_type") or (
            proc.get("trigger_conditions", [""])[0] if proc.get("trigger_conditions") else "general"
        )
        if self.pool:
            try:
                async with self.pool.acquire() as conn:
                    # Check if there is an existing procedure for this task
                    existing_sr = await conn.fetchval(
                        "SELECT success_rate FROM nah_remember.procedures WHERE name ILIKE $1 OR description ILIKE $1",
                        f"%{task_type}%",
                    )
                    if existing_sr is not None:
                        baseline_scores = [float(existing_sr), float(existing_sr)]
                    else:
                        # Fetch earlier episodes not in current candidate batch
                        exclude_ids = [
                            ep["id"]
                            for ep in candidate_episodes
                            if isinstance(ep.get("id"), uuid.UUID)
                        ]
                        rows = await conn.fetch(
                            """
                            SELECT outcome, pressure,
                                   (SELECT count(*) FROM nah_remember.episode_events ev 
                                    WHERE ev.episode_id = e.id AND ev.event_type IN ('error', 'failure', 'timeout', 'retry')) as error_count
                            FROM nah_remember.episodes e
                            WHERE id NOT IN (SELECT unnest($1::uuid[]))
                            ORDER BY created_at DESC
                            LIMIT 5
                            """,
                            exclude_ids,
                        )
                        if rows:
                            for r in rows:
                                ep_mock = {
                                    "outcome": r["outcome"],
                                    "pressure": r["pressure"],
                                    "events": [{"event_type": "error"}] * r["error_count"],
                                }
                                baseline_scores.append((self._score_episode(ep_mock) - 1.0) / 4.0)
            except Exception as e:
                logger.debug(f"Failed to query baseline episodes: {e}")

        if not baseline_scores:
            # Conservative baseline: 0.5 (r=3) across probe rounds
            baseline_scores = [0.5, 0.5]

        # Probe candidate via independent neural judge probe
        try:
            probe_score = await neural_judge_probe(
                candidate=proc,
                probe_prompt=f"Assess workflow efficiency and safety for playbook {proc.get('name')}",
                judge_model=self.judge_model,
            )
            candidate_scores.append(probe_score)
        except Exception as e:
            logger.debug(f"Neural judge probe execution skipped: {e}")

        return baseline_scores, candidate_scores

    def synthesize_candidates(self, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Synthesize candidate procedural playbooks from successful episodes
        and candidate negative constraints from failed episodes.
        """
        candidate_procedures = []
        candidate_constraints = []
        observations: Dict[str, List[int]] = {}
        deltas: Dict[str, Decimal] = {}

        # 1. Group successful episodes by task_type or goal patterns
        successful_episodes = [ep for ep in episodes if ep.get("outcome") == "success"]
        task_groups: Dict[str, List[Dict[str, Any]]] = {}

        for ep in successful_episodes:
            tt = ep.get("task_type") or "general_task"
            task_groups.setdefault(tt, []).append(ep)

        for task_type, eps in task_groups.items():
            # Build consensus tool subsequence across ALL episodes in the group
            primary_ep = eps[0]
            steps = self._consensus_tool_subsequence(eps)

            if steps:
                proc_mid = f"proc-{task_type}"
                candidate_procedures.append(
                    {
                        "memory_id": proc_mid,
                        "name": f"Playbook: {task_type.replace('_', ' ').title()}",
                        "description": primary_ep.get("narrative")
                        or f"Standard procedure for {task_type}",
                        "steps": steps,
                        "trigger_conditions": [task_type, primary_ep.get("hunt_context", "")],
                        "agent_id": primary_ep.get("agent_id", "system"),
                        "episodes_count": len(eps),
                        "task_type": task_type,
                        "episodes": eps,
                    }
                )
                # Map discrete recall scores derived from measured episode telemetry
                observations[proc_mid] = [self._score_episode(ep) for ep in eps]
                deltas[proc_mid] = Decimal("0.5")

        # 2. Extract recurring negative constraints from failed episodes
        failed_episodes = [ep for ep in episodes if ep.get("outcome") in ("failure", "aborted")]
        # normalized_key -> {"display": original_pattern, "episodes": [...]}
        failure_patterns: Dict[str, Dict[str, Any]] = {}

        for ep in failed_episodes:
            for ev in ep.get("events", []):
                if _is_error_event(ev):
                    raw_pattern = ev.get("description") or ev.get("tool_name") or "general_error"
                    # Normalize for dedup/hashing so case/whitespace variants collide,
                    # while retaining the original string for human-readable display.
                    normalized_key = self._normalize_pattern(raw_pattern)[:100]
                    entry = failure_patterns.setdefault(
                        normalized_key, {"display": raw_pattern, "episodes": []}
                    )
                    entry["episodes"].append(ep)

        for norm_key, entry in failure_patterns.items():
            # Deterministic SHA-256 over the NORMALIZED pattern for stable, collision-free IDs
            hash_suffix = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:12]
            con_mid = f"const-{hash_suffix}"
            pat = entry["display"]
            eps = entry["episodes"]
            candidate_constraints.append(
                {
                    "memory_id": con_mid,
                    "pattern": pat,
                    "trigger_context": eps[0].get("hunt_context", ""),
                    "severity": "warning" if len(eps) < 3 else "blocking",
                    "evidence_count": len(eps),
                    "episodes": eps,
                }
            )
            # Derive discrete evidence score stream from failure telemetry
            observations[con_mid] = [self._score_constraint_observation(ep, pat) for ep in eps]
            deltas[con_mid] = Decimal("-0.5")

        # 3. Extract recovered errors from SUCCESS episodes (lower-severity signal)
        recovered_patterns: Dict[str, Dict[str, Any]] = {}
        for ep in successful_episodes:
            for ev in ep.get("events", []):
                if _is_error_event(ev):
                    raw_pattern = ev.get("description") or ev.get("tool_name") or "general_error"
                    normalized_key = self._normalize_pattern(raw_pattern)[:100]
                    entry = recovered_patterns.setdefault(
                        normalized_key, {"display": raw_pattern, "episodes": []}
                    )
                    entry["episodes"].append(ep)

        for norm_key, entry in recovered_patterns.items():
            # Skip patterns already captured as blocking failure constraints
            if norm_key in failure_patterns:
                continue
            hash_suffix = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:12]
            con_mid = f"const-recovered-{hash_suffix}"
            pat = entry["display"]
            eps = entry["episodes"]
            candidate_constraints.append(
                {
                    "memory_id": con_mid,
                    "pattern": pat,
                    "trigger_context": eps[0].get("hunt_context", ""),
                    "severity": "recovered",
                    "evidence_count": len(eps),
                    "episodes": eps,
                }
            )
            observations[con_mid] = [self._score_constraint_observation(ep, pat) for ep in eps]
            deltas[con_mid] = Decimal("-0.5")

        # Grounded empirical ledger: entries generated from actual observed episode events
        ledger_entries = []
        for proc in candidate_procedures:
            mid = proc["memory_id"]
            eps = proc.get("episodes", [])
            per_ep_delta = Decimal("0.5") / Decimal(str(max(1, len(eps))))
            for ep in eps:
                ep_id_str = str(ep.get("id", uuid.uuid4()))
                ledger_entries.append(
                    {
                        "event_id": f"ep_{ep_id_str[:8]}_proc_{mid[:8]}",
                        "source": "episode",
                        "round": 1,
                        "memory_id": mid,
                        "delta": per_ep_delta,
                        "basis": f"successful_execution_in_episode_{ep_id_str[:8]}",
                    }
                )

        for constr in candidate_constraints:
            mid = constr["memory_id"]
            eps = constr.get("episodes", [])
            per_ep_delta = Decimal("-0.5") / Decimal(str(max(1, len(eps))))
            for ep in eps:
                ep_id_str = str(ep.get("id", uuid.uuid4()))
                ledger_entries.append(
                    {
                        "event_id": f"ep_{ep_id_str[:8]}_const_{mid[:8]}",
                        "source": "episode",
                        "round": 1,
                        "memory_id": mid,
                        "delta": per_ep_delta,
                        "basis": f"observed_failure_in_episode_{ep_id_str[:8]}",
                    }
                )

        candidate = {
            "producer": EXPECTED_PRODUCER,
            "deltas": deltas,
            "procedures": candidate_procedures,
            "constraints": candidate_constraints,
        }

        return {
            "candidate": candidate,
            "ledger": ledger_entries,
            "observations": observations,
        }

    def _load_sprt_accumulators(self) -> Dict[str, SPRTAccumulator]:
        state_file = Path(__file__).parent / "_quarantine" / "_sprt_state.json"
        if not state_file.exists():
            return {}
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            return {mid: SPRTAccumulator.from_dict(d) for mid, d in data.items()}
        except Exception:
            return {}

    def _save_sprt_accumulators(self, accumulators: Dict[str, SPRTAccumulator]):
        state_file = Path(__file__).parent / "_quarantine" / "_sprt_state.json"
        state_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = {mid: acc.to_dict() for mid, acc in accumulators.items()}
            state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to persist SPRT accumulators: {e}")

    async def run_consolidation_cycle(
        self, dry_run: bool = False, limit: int = 20
    ) -> Dict[str, Any]:
        """
        Execute full consolidation cycle with Wald SPRT, conservation trial balance,
        and rotated-judge wake gate verification.
        """
        logger.info(f"Starting consolidation cycle (dry_run={dry_run}, limit={limit})")
        episodes = await self.fetch_episodes(limit=limit)
        if not episodes:
            episodes = await self.fetch_recent_memory_episodes(limit=limit)
        if not episodes:
            logger.info(
                "No completed episodes or recent high-signal memories found; cycle complete"
            )
            return {
                "success": True,
                "episodes_analyzed": 0,
                "procedures_promoted": 0,
                "constraints_promoted": 0,
                "quarantined": 0,
                "waiting": 0,
                "dry_run": dry_run,
            }

        synth = self.synthesize_candidates(episodes)
        candidate = synth["candidate"]
        ledger = synth["ledger"]
        observations = synth["observations"]

        # Check live universe size and enforce Layer 4 blast radius before promotions
        universe_size = 100
        if self.pool:
            try:
                async with self.pool.acquire() as conn:
                    p_count = (
                        await conn.fetchval("SELECT count(*) FROM nah_remember.procedures") or 0
                    )
                    e_count = await conn.fetchval("SELECT count(*) FROM nah_remember.episodes") or 0
                    universe_size = max(10, p_count + e_count)
            except Exception as e:
                logger.debug(f"Failed to fetch live universe size: {e}")

        blast_ok, blast_reason = check_blast_radius(
            candidate, universe_size=universe_size, blast_radius_frac=0.20
        )
        if not blast_ok:
            logger.warning(f"Consolidation cycle aborted by blast radius check: {blast_reason}")
            return {
                "success": False,
                "reason": blast_reason,
                "episodes_analyzed": len(episodes),
                "procedures_promoted": 0,
                "constraints_promoted": 0,
                "quarantined": 0,
                "waiting": len(candidate["procedures"]) + len(candidate["constraints"]),
                "dry_run": dry_run,
            }

        promotions = []
        quarantines = []
        waitings = []
        accumulators = self._load_sprt_accumulators()

        # 1. Gating each candidate procedure through Wald SPRT with persistent sequential accumulation
        for proc in candidate["procedures"]:
            mid = proc["memory_id"]
            stream = observations.get(mid, [3, 3])
            acc = accumulators.setdefault(mid, SPRTAccumulator(item_id=mid, prior=0.5))
            sprt_res = acc.record_run(stream)

            if sprt_res.get("decision") == "reject":
                logger.info(
                    f"Candidate procedure {proc['name']} rejected under Wald SPRT lower bound"
                )
                quarantines.append(
                    {"type": "procedure", "data": proc, "reason": "sprt_rejected", "sprt": sprt_res}
                )
                continue
            elif not sprt_res["sufficient"]:
                logger.info(
                    f"Candidate procedure {proc['name']} deferred: SPRT decision={sprt_res['decision']}"
                )
                waitings.append({"item": proc, "reason": "sprt_insufficient", "sprt": sprt_res})
                continue

            # 2. Evaluate candidate through independent wake gate with measured probe scores
            baseline_scores, candidate_scores = await self.measure_probe_scores(
                proc, proc.get("episodes", [])
            )
            gate_res = evaluate_wake_gate(
                candidate=candidate,
                ledger=ledger,
                baseline_scores=baseline_scores,
                candidate_scores=candidate_scores,
                synthesizer_model=self.synthesizer_model,
                judge_model=self.judge_model,
                sealed_anchors=DEFAULT_SEALED_ANCHORS,
                universe_size=universe_size,
            )

            if gate_res["verdict"] == "promote":
                promotions.append({"type": "procedure", "data": proc, "gate": gate_res})
            elif gate_res["verdict"] == "quarantine":
                quarantines.append({"type": "procedure", "data": proc, "gate": gate_res})
            else:
                waitings.append({"type": "procedure", "data": proc, "gate": gate_res})

        # 3. Gating candidate negative constraints through Wald SPRT
        for constr in candidate["constraints"]:
            mid = constr["memory_id"]
            stream = observations.get(mid, [3, 3])
            acc = accumulators.setdefault(mid, SPRTAccumulator(item_id=mid, prior=0.5))
            sprt_res = acc.record_run(stream)

            if sprt_res.get("decision") == "reject":
                quarantines.append(
                    {
                        "type": "constraint",
                        "data": constr,
                        "reason": "sprt_rejected",
                        "sprt": sprt_res,
                    }
                )
            elif sprt_res["sufficient"]:
                promotions.append({"type": "constraint", "data": constr, "sprt": sprt_res})
            else:
                waitings.append({"type": "constraint", "data": constr, "sprt": sprt_res})

        # Persist sequential SPRT accumulator state across daemon cycles
        self._save_sprt_accumulators(accumulators)

        # 4. Commit promotions to database
        committed_procs = 0
        committed_constrs = 0

        if not dry_run and promotions:
            async with self.pool.acquire() as conn:
                for item in promotions:
                    if item["type"] == "procedure":
                        proc = item["data"]
                        text_to_embed = f"{proc['name']}: {proc['description']}"
                        emb = await self.generate_embedding(text_to_embed)
                        emb_str = self._format_vector(emb) if emb else None

                        proc_id = uuid.uuid4()
                        triggers_json = json.dumps(proc.get("trigger_conditions", []))
                        tag = await conn.execute(
                            """
                            INSERT INTO nah_remember.procedures (
                                id, name, procedure_type, description, steps,
                                trigger_conditions, execution_count, success_rate,
                                embedding, metadata, status, created_at, updated_at
                            ) VALUES (
                                $1, $2, 'workflow', $3, $4::jsonb,
                                $5::jsonb, 1, 1.0,
                                CASE WHEN $6::text IS NOT NULL THEN $6::vector ELSE NULL END,
                                '{"source": "dreamer_daemon"}'::jsonb, 'active', NOW(), NOW()
                            )
                            ON CONFLICT (name) DO NOTHING
                            """,
                            proc_id,
                            proc["name"],
                            proc["description"],
                            json.dumps(proc["steps"]),
                            triggers_json,
                            emb_str,
                        )
                        if tag and tag.endswith(" 1"):
                            committed_procs += 1
                        else:
                            logger.info(
                                f"Procedure '{proc['name']}' already exists; skipped insert count increment"
                            )

                    elif item["type"] == "constraint":
                        constr = item["data"]
                        await conn.execute(
                            """
                            INSERT INTO nah_remember.negative_constraints (
                                pattern, trigger_context, severity, weight, created_at, hit_count, last_hit_at
                            ) VALUES ($1, $2, $3, 0.85, NOW(), 1, NOW())
                            ON CONFLICT (pattern, trigger_context) DO UPDATE SET
                                hit_count = nah_remember.negative_constraints.hit_count + 1,
                                last_hit_at = NOW(),
                                weight = LEAST(1.0, nah_remember.negative_constraints.weight + 0.05)
                            """,
                            constr["pattern"],
                            constr.get("trigger_context", ""),
                            constr.get("severity", "warning"),
                        )
                        committed_constrs += 1

        summary = {
            "success": True,
            "episodes_analyzed": len(episodes),
            "candidates_found": len(candidate["procedures"]) + len(candidate["constraints"]),
            "procedures_promoted": committed_procs
            if not dry_run
            else len([p for p in promotions if p["type"] == "procedure"]),
            "constraints_promoted": committed_constrs
            if not dry_run
            else len([p for p in promotions if p["type"] == "constraint"]),
            "quarantined": len(quarantines),
            "waiting": len(waitings),
            "dry_run": dry_run,
        }
        logger.info(f"Consolidation cycle completed: {summary}")
        return summary


async def main():
    parser = argparse.ArgumentParser(description="nah-remember Dreamer Consolidation Daemon")
    parser.add_argument("--once", action="store_true", help="Run a single pass and exit")
    parser.add_argument("--dry-run", action="store_true", help="Analyze without writing to DB")
    parser.add_argument(
        "--limit", type=int, default=20, help="Number of recent episodes to analyze"
    )
    parser.add_argument(
        "--interval", type=int, default=21600, help="Daemon interval in seconds (default: 6h)"
    )
    parser.add_argument(
        "--daemon", action="store_true", help="Run continuously as background daemon"
    )
    parser.add_argument(
        "--sweep-apply",
        action="store_true",
        help="Apply the bitemporal stale-memory sweep (default: dry-run report)",
    )
    args = parser.parse_args()

    daemon = DreamerDaemon()
    await daemon.setup()

    async def _run_sweep(res: Dict[str, Any]) -> None:
        # M10-P3b / W3B.3: bitemporal stale-memory sweep runs as part of the 03:00 cycle.
        try:
            res["sweep"] = await run_stale_sweep(
                db_url=daemon.db_url, apply=args.sweep_apply, limit=args.limit
            )
        except Exception as sweep_err:  # noqa: BLE001 — sweep must never break the dreamer
            logger.warning(f"stale sweep skipped: {sweep_err}")
            res["sweep"] = {"error": str(sweep_err)}

    try:
        if args.daemon:
            logger.info(f"Running Dreamer daemon in continuous loop (interval: {args.interval}s)")
            while True:
                await daemon.run_consolidation_cycle(dry_run=args.dry_run, limit=args.limit)
                await _run_sweep({})
                await asyncio.sleep(args.interval)
        else:
            res = await daemon.run_consolidation_cycle(dry_run=args.dry_run, limit=args.limit)
            await _run_sweep(res)
            print(json.dumps(res, indent=2))
    finally:
        await daemon.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
