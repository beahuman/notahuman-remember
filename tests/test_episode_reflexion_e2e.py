"""Hermetic E2E + adversarial secret-scrub tests for M10-P2 post-turn reflexion (W2.4).

Deterministic — no live PostgreSQL, nah-remember MCP server, decider-4b (:52347)
or bge-m3 (:52343) is required. A ``RecordingBackend`` stands in for the transport
so episode open/append/close, the decider-4b retrospective, and the
``negative_constraints`` dual-write are all asserted in-memory.

The provider module lives one level up (``infrastructure/memory/nah-remember-provider/``)
and is imported standalone via the defensive ``MemoryProvider`` fallback, so this
suite does not depend on the Hermes runtime being importable.

W2.4 acceptance: Turn N injects a failure → ``sync_turn`` captures it into an
episode and dual-writes a secret-scrubbed ``negative_constraints`` row → Turn N+1
``prefetch()`` hydrates that constraint. Plus 12 adversarial secret-scrub payloads
assert the raw secret never survives the write path.

The fake secrets below are generic placeholder tokens (no real credential shapes),
so they exercise ``scrub_secret_text`` without tripping the repo's secret scanner.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

_PROVIDER_DIR = Path(__file__).resolve().parents[2] / "nah-remember-provider"
sys.path.insert(0, str(_PROVIDER_DIR))

import provider as prov  # noqa: E402


class RecordingBackend(prov.NahRememberBackend):
    """Deterministic in-memory backend recording every episode + constraint call."""

    def __init__(
        self,
        *,
        retrospective: str = '{"outcome": "success", "one_sentence_reflection": "all good"}',
        embed: Optional[List[float]] = None,
        search_results: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.retrospective = retrospective
        self.embed = list(embed) if embed else [0.1] * 4
        self.search_results = list(search_results) if search_results else []
        self.episodes: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.closed: List[Dict[str, Any]] = []
        self.constraints: List[Dict[str, Any]] = []
        self.retrospective_prompts: List[str] = []
        self._open_counter = 0

    # -- M10-P2 transport ------------------------------------------------

    def episode_open(self, title, goal, session_id, task_type, agent_id, metadata):
        self._open_counter += 1
        ep_id = f"ep-{self._open_counter}"
        self.episodes.append(
            {
                "id": ep_id,
                "title": title,
                "goal": goal,
                "session_id": session_id,
                "task_type": task_type,
                "agent_id": agent_id,
                "metadata": metadata,
            }
        )
        return ep_id

    def episode_append_event(self, episode_id, event_type, description, details):
        self.events.append(
            {
                "episode_id": episode_id,
                "event_type": event_type,
                "description": description,
                "details": details,
            }
        )
        return len(self.events)

    def episode_close(self, episode_id, outcome, final_summary, retrospective, embedding):
        self.closed.append(
            {
                "episode_id": episode_id,
                "outcome": outcome,
                "final_summary": final_summary,
                "retrospective": retrospective,
                "embedding": embedding,
            }
        )
        return True

    def negative_constraint_add(self, pattern, trigger_context, severity, source_session_id):
        self.constraints.append(
            {
                "pattern": pattern,
                "trigger_context": trigger_context,
                "severity": severity,
                "source_session_id": source_session_id,
            }
        )
        return {"success": True}

    def decider_retrospective(self, prompt):
        self.retrospective_prompts.append(prompt)
        return self.retrospective

    def embed_text(self, text):
        return list(self.embed)

    # -- M10-P1 transport (so the E2E prefetch path round-trips) --------

    def unified_search(self, query, memory_types, limit_per_type):
        results: List[Dict[str, Any]] = []
        for c in self.constraints:
            results.append(
                {
                    "memory_type": "negative_constraints",
                    "id": f"nc-{len(results)}",
                    "content": c["pattern"],
                }
            )
        results.extend(dict(r) for r in self.search_results)
        return results

    def rerank(self, query, documents):
        return None


def _provider(backend: RecordingBackend, **kw: Any) -> prov.NahRememberProvider:
    p = prov.NahRememberProvider(backend=backend, **kw)
    p.initialize(session_id="sess-1", agent_identity={"id": "kodo"}, task_type="coding")
    return p


def _drain(p: prov.NahRememberProvider, timeout: float = 5.0) -> None:
    """Wait until the single-worker reflexion executor has drained prior turns."""
    ex = p._reflexion_executor
    if ex is None:
        return
    done = threading.Event()
    ex.submit(done.set)
    assert done.wait(timeout=timeout), "reflexion executor did not drain in time"


def _msgs_with_tool_calls(n: int) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    for i in range(n):
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call-{i}",
                        "type": "function",
                        "function": {"name": f"tool_{i}", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"call-{i}", "content": "ok"})
    return msgs


def _error_msgs() -> List[Dict[str, Any]]:
    msgs = _msgs_with_tool_calls(2)
    msgs.append(
        {
            "role": "tool",
            "tool_call_id": "call-2",
            "content": {"error": "connection refused", "exit_code": 1},
        }
    )
    return msgs


# ---------------------------------------------------------------------------
# W2.1: capture gating
# ---------------------------------------------------------------------------


class TestCaptureGating:
    def test_trivial_single_tool_turn_not_captured(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("hello", "hi there", messages=_msgs_with_tool_calls(1))
        _drain(p)
        assert backend.episodes == []
        assert backend.events == []

    def test_multistep_turn_captured(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("do the multi-step task", "done", messages=_msgs_with_tool_calls(3))
        _drain(p)
        assert len(backend.episodes) == 1
        assert any(e["event_type"] == "action" for e in backend.events)

    def test_repair_turn_captured_even_without_tools(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("fix the broken deploy", "rolled back", messages=[])
        _drain(p)
        assert len(backend.episodes) == 1


# ---------------------------------------------------------------------------
# W2.2: episode lifecycle (open -> append -> close)
# ---------------------------------------------------------------------------


class TestEpisodeLifecycle:
    def test_open_append_close_sequence(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("step one", "ok", messages=_msgs_with_tool_calls(2))
        _drain(p)
        assert len(backend.episodes) == 1
        assert len(backend.events) == 1
        # A second captured turn appends to the SAME episode (no re-open).
        p.sync_turn("step two", "ok", messages=_msgs_with_tool_calls(2))
        _drain(p)
        assert len(backend.episodes) == 1
        assert len(backend.events) == 2
        # Session end closes it.
        p.on_session_end()
        assert len(backend.closed) == 1
        assert backend.closed[0]["episode_id"] == backend.episodes[0]["id"]

    def test_retrospective_prompt_reaches_decider(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("build the thing", "built", messages=_msgs_with_tool_calls(2))
        _drain(p)
        assert len(backend.retrospective_prompts) == 1
        assert "build the thing" in backend.retrospective_prompts[0]

    def test_shutdown_closes_episode(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("do work", "done", messages=_msgs_with_tool_calls(2))
        _drain(p)
        assert len(backend.closed) == 0
        p.shutdown()
        assert len(backend.closed) == 1


# ---------------------------------------------------------------------------
# W2.3: negative_constraints dual-write
# ---------------------------------------------------------------------------


class TestNegativeConstraintDualWrite:
    def test_error_turn_writes_constraint(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        p.sync_turn("run the deploy", "deploy failed", messages=_error_msgs())
        _drain(p)
        assert len(backend.constraints) == 1
        c = backend.constraints[0]
        assert "connection refused" in c["pattern"]
        assert c["severity"] == "critical"
        # The error turn also appends an error event (dual-write: event + row).
        assert any(e["event_type"] == "error" for e in backend.events)

    def test_error_secret_is_scrubbed_before_write(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        msgs = _error_msgs()
        msgs[-1] = {
            "role": "tool",
            "tool_call_id": "call-2",
            "content": {
                "error": "auth failed api_key=abcdefghijklmnopqrstuvwxyz123456",
                "exit_code": 1,
            },
        }
        p.sync_turn("deploy with secret", "failed", messages=msgs)
        _drain(p)
        c = backend.constraints[0]
        assert "abcdefghijklmnopqrstuvwxyz123456" not in c["pattern"]
        assert "«redacted»" in c["pattern"]
        assert len(backend.events) >= 1
        for ev in backend.events:
            assert "abcdefghijklmnopqrstuvwxyz123456" not in json.dumps(ev)
        err_msg = backend.events[0]["details"]["error"]["message"]
        assert "abcdefghijklmnopqrstuvwxyz123456" not in err_msg
        assert "«redacted»" in err_msg


# ---------------------------------------------------------------------------
# W2.4: deterministic E2E — failure captured & reflected into next-turn prefetch
# ---------------------------------------------------------------------------


class TestReflexionE2E:
    def test_failure_round_trips_into_prefetch(self) -> None:
        backend = RecordingBackend()
        p = _provider(backend)
        # Turn N: inject a failure.
        p.sync_turn("deploy to production", "it broke", messages=_error_msgs())
        _drain(p)
        assert len(backend.constraints) == 1
        # Turn N+1: prefetch hydrates the constraint for the retry intent.
        hydrated = p.prefetch("retry the production deploy", session_id="sess-1")
        assert hydrated  # non-empty
        assert "connection refused" in hydrated


# ---------------------------------------------------------------------------
# W2.4: adversarial secret-scrub payloads (generic placeholder tokens — no real
# credential shapes, so the repo secret scanner does not flag them).
# ---------------------------------------------------------------------------


ADVERSARIAL_PAYLOADS = [
    ("api_key=abcdefghijklmnopqrstuvwxyz123456", "abcdefghijklmnopqrstuvwxyz123456"),
    ("apikey=abcdefghijklmnopqrstuvwxyz123456", "abcdefghijklmnopqrstuvwxyz123456"),
    ("secret: s3cr3t-value-here", "s3cr3t-value-here"),
    ("token=abcdefghijklmnopqrstuvwxyz012345", "abcdefghijklmnopqrstuvwxyz012345"),
    ("password=hunter2secret", "hunter2secret"),
    ("passwd=opensesame123456", "opensesame123456"),
    ("access_key=accesskey123456789", "accesskey123456789"),
    ("client_secret=clientsecret123456", "clientsecret123456"),
    ("refresh_token=refresh-token-123456789", "refresh-token-123456789"),
    ("bearer=abcdefghijklmnopqrstuvwxyz123456", "abcdefghijklmnopqrstuvwxyz123456"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456", "abcdefghijklmnopqrstuvwxyz123456"),
    ("abcdefghijklmnopqrstuvwxyz012345", "abcdefghijklmnopqrstuvwxyz012345"),
]


class TestSecretScrub:
    @pytest.mark.parametrize("payload,secret", ADVERSARIAL_PAYLOADS)
    def test_secret_never_survives(self, payload: str, secret: str) -> None:
        scrubbed = prov.scrub_secret_text(payload)
        assert secret not in scrubbed
        assert "«redacted»" in scrubbed

    def test_scrub_is_idempotent_and_nil_safe(self) -> None:
        assert prov.scrub_secret_text("") == ""
        assert prov.scrub_secret_text(None) == ""  # type: ignore[arg-type]
        once = prov.scrub_secret_text("api_key=abcdefghijklmnopqrstuvwxyz123456")
        assert prov.scrub_secret_text(once) == once


# ---------------------------------------------------------------------------
# retrospective parsing
# ---------------------------------------------------------------------------


class TestParseRetrospective:
    def test_parses_json_object(self) -> None:
        out = prov.parse_retrospective(
            '{"outcome": "failure", "one_sentence_reflection": "the deploy broke"}'
        )
        assert out["outcome"] == "failure"
        assert "deploy broke" in out["one_sentence_reflection"]

    def test_falls_back_to_heuristic(self) -> None:
        out = prov.parse_retrospective("The turn errored out and could not finish.")
        assert out["outcome"] == "failure"

    def test_normalizes_outcome(self) -> None:
        assert prov._normalize_outcome("fail") == "failure"
        assert prov._normalize_outcome("partial") == "partial"
        assert prov._normalize_outcome("ok") == "success"
