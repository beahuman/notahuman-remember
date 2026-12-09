"""Hermetic unit + latency tests for ``NahRememberProvider`` (M10-P1, W1.4).

No live PostgreSQL, embed server, or rerank server is required: the transport
backend is faked so schema, trivial-prompt skip, timeout fallback, circuit-breaker
and p95 latency are all measured deterministically.

The provider module lives one level up (``infrastructure/memory/nah-remember-provider/``)
and is imported standalone via the defensive ``MemoryProvider`` fallback, so this
suite does not depend on the Hermes runtime being importable.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

_PROVIDER_DIR = Path(__file__).resolve().parents[2] / "nah-remember-provider"
sys.path.insert(0, str(_PROVIDER_DIR))

import provider as prov  # noqa: E402


class FakeBackend(prov.NahRememberBackend):
    """Deterministic in-memory backend with controllable failure and latency."""

    def __init__(
        self,
        results: Optional[List[Dict[str, Any]]] = None,
        *,
        search_delay_s: float = 0.0,
        raise_on_search: Optional[Exception] = None,
        rerank_order: Optional[List[int]] = None,
    ) -> None:
        self.results = list(results) if results else []
        self.search_delay_s = search_delay_s
        self.raise_on_search = raise_on_search
        self.rerank_order = rerank_order
        self.search_calls: List[str] = []

    def unified_search(
        self, query: str, memory_types: Sequence[str], limit_per_type: int
    ) -> List[Dict[str, Any]]:
        self.search_calls.append(query)
        if self.raise_on_search is not None:
            raise self.raise_on_search
        if self.search_delay_s:
            time.sleep(self.search_delay_s)
        return [dict(r) for r in self.results]

    def rerank(self, query: str, documents: Sequence[str]) -> Optional[List[int]]:
        if self.rerank_order is None:
            return None
        return list(self.rerank_order)


def _result(idx: int, content: str, mtype: str = "semantic") -> Dict[str, Any]:
    return {"memory_type": mtype, "id": f"id-{idx}", "content": content}


def _provider(backend: FakeBackend, **kw: Any) -> prov.NahRememberProvider:
    p = prov.NahRememberProvider(backend=backend, **kw)
    p.initialize(session_id="test-session")
    return p


# ---------------------------------------------------------------------------
# W1.4: schema validation
# ---------------------------------------------------------------------------


class TestSerializeSchema:
    def test_empty_results_returns_empty_block(self) -> None:
        out = prov.serialize_memory_context([])
        assert out == '<memory-context source="nah-remember">\n\n</memory-context>'

    def test_block_has_required_source_attribute(self) -> None:
        out = prov.serialize_memory_context([_result(1, "hello")])
        assert out.startswith('<memory-context source="nah-remember">')
        assert out.endswith("</memory-context>")

    def test_results_are_typed_and_newline_joined(self) -> None:
        out = prov.serialize_memory_context(
            [_result(1, "alpha", "semantic"), _result(2, "beta", "procedures")]
        )
        assert "[semantic] alpha" in out
        assert "[procedures] beta" in out

    def test_newlines_in_content_are_flattened(self) -> None:
        out = prov.serialize_memory_context([_result(1, "line one\nline two")])
        assert "\nline two" not in out

    def test_context_capped_at_1200_chars(self) -> None:
        blob = "x" * 5000
        out = prov.serialize_memory_context([_result(1, blob)])
        assert len(out) <= prov.MAX_CONTEXT_CHARS
        assert out.startswith('<memory-context source="nah-remember">')
        assert out.endswith("</memory-context>")


# ---------------------------------------------------------------------------
# W1.4: is_trivial_prompt() skip
# ---------------------------------------------------------------------------


class TestTrivialPromptSkip:
    @pytest.mark.parametrize("prompt", ["hi", "ok", "thanks", "yes", "done", "/help", ""])
    def test_trivial_prompts_never_hit_backend(self, prompt: str) -> None:
        backend = FakeBackend([_result(1, "should not be read")])
        p = _provider(backend)
        assert p.prefetch(prompt, session_id="test-session") == ""
        assert backend.search_calls == []

    def test_substantive_prompt_hits_backend(self) -> None:
        backend = FakeBackend([_result(1, "a real memory")])
        p = _provider(backend)
        out = p.prefetch("how do I deploy the launch agent?", session_id="test-session")
        assert backend.search_calls == ["how do I deploy the launch agent?"]
        assert "a real memory" in out


# ---------------------------------------------------------------------------
# W1.4: timeout fallback
# ---------------------------------------------------------------------------


class TestTimeoutFallback:
    def test_slow_backend_fails_open_to_empty(self) -> None:
        # Deadline far shorter than the backend latency -> fail open, no exception.
        backend = FakeBackend([_result(1, "late memory")], search_delay_s=0.2)
        p = _provider(backend, deadline_ms=5)
        out = p.prefetch("slow query", session_id="test-session")
        assert out == ""
        assert p.recall_status() is not None

    def test_transport_error_fails_open_and_opens_circuit(self) -> None:
        backend = FakeBackend(raise_on_search=RuntimeError("boom"))
        p = _provider(backend)
        out = p.prefetch("will fail", session_id="test-session")
        assert out == ""
        # Three failures within the window must open the circuit.
        p.prefetch("will fail", session_id="test-session")
        p.prefetch("will fail", session_id="test-session")
        assert p._breaker.state == prov.CircuitBreaker.OPEN


# ---------------------------------------------------------------------------
# W1.3: circuit breaker
# ---------------------------------------------------------------------------


class TestCircuitBreaker:
    def test_three_failures_open_then_fail_open_fast(self) -> None:
        cb = prov.CircuitBreaker(failure_threshold=3, open_seconds=30.0)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == prov.CircuitBreaker.OPEN
        assert cb.allow() is False

    def test_success_resets_to_closed(self) -> None:
        cb = prov.CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == prov.CircuitBreaker.CLOSED
        cb.record_success()
        assert cb.state == prov.CircuitBreaker.CLOSED

    def test_half_open_admits_single_trial(self) -> None:
        cb = prov.CircuitBreaker(failure_threshold=3, open_seconds=30.0)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == prov.CircuitBreaker.OPEN
        # Simulate the 30 s open window elapsing.
        cb._opened_at = time.monotonic() - 31.0
        assert cb.state == prov.CircuitBreaker.HALF_OPEN
        assert cb.allow() is True  # the one trial
        assert cb.state == prov.CircuitBreaker.OPEN  # re-opened pending the trial
        assert cb.allow() is False  # no second trial while open

    def test_open_short_circuit_skips_backend(self) -> None:
        backend = FakeBackend(raise_on_search=RuntimeError("boom"))
        p = _provider(backend)
        for _ in range(3):
            p.prefetch("x", session_id="test-session")
        # Circuit open: further prefetches must not touch the backend.
        backend.search_calls.clear()
        out = p.prefetch("another", session_id="test-session")
        assert out == ""
        assert backend.search_calls == []

    def test_span_is_emitted_on_hydration(self) -> None:
        backend = FakeBackend([_result(1, "memory")])
        p = _provider(backend)
        p.prefetch("substantive query", session_id="test-session")
        assert p._last_span is not None
        assert p._last_span["name"] == prov.SPAN_NAME
        assert "duration_ms" in p._last_span
        assert p._last_span["state"] in (
            prov.CircuitBreaker.CLOSED,
            prov.CircuitBreaker.OPEN,
            prov.CircuitBreaker.HALF_OPEN,
        )


# ---------------------------------------------------------------------------
# W1.4: p95 latency benchmark (< 150 ms aggregate deadline)
# ---------------------------------------------------------------------------


class TestLatencyBenchmark:
    def test_p95_hydration_under_150ms(self) -> None:
        backend = FakeBackend(
            [
                _result(1, "memory one"),
                _result(2, "memory two"),
                _result(3, "memory three"),
            ]
        )
        p = _provider(backend)
        # Warm-up + measure N prefetch round-trips.
        samples: List[float] = []
        n = 60
        for _ in range(n):
            start = time.perf_counter()
            p.prefetch("benchmark query about memory hydration", session_id="test-session")
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        p95 = samples[int(n * 0.95) - 1]
        assert p95 < 150.0, f"p95 hydration {p95:.2f} ms exceeded 150 ms deadline"

    def test_rerank_reorders_results(self) -> None:
        backend = FakeBackend(
            [_result(1, "first"), _result(2, "second"), _result(3, "third")],
            rerank_order=[2, 0, 1],
        )
        p = _provider(backend)
        out = p.prefetch("reorder me", session_id="test-session")
        assert out.index("third") < out.index("first") < out.index("second")


# ---------------------------------------------------------------------------
# W1.1: provider contract
# ---------------------------------------------------------------------------


class TestProviderContract:
    def test_name_and_availability(self) -> None:
        p = _provider(FakeBackend())
        assert p.name == "nah-remember-provider"
        assert p.is_available() is True

    def test_recall_status_reports_count(self) -> None:
        backend = FakeBackend([_result(1, "a"), _result(2, "b")])
        p = _provider(backend)
        p.prefetch("count me", session_id="test-session")
        status = p.recall_status()
        assert status is not None
        assert status.provider_label == "nah-remember-provider"
        assert status.count == 2

    def test_queue_prefetch_populates_cache(self) -> None:
        backend = FakeBackend([_result(1, "cached memory")])
        p = _provider(backend)
        p.queue_prefetch("preload this", session_id="test-session")
        # The queue runs on a daemon thread; wait briefly for it to land.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not p._cache.get("test-session"):
            time.sleep(0.01)
        assert "cached memory" in p._cache.get("test-session", "")
        # The next prefetch consumes the cache without another backend call.
        backend.search_calls.clear()
        out = p.prefetch("different prompt", session_id="test-session")
        assert "cached memory" in out
        assert backend.search_calls == []
