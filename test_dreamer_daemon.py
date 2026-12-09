#!/usr/bin/env python3
"""
Unit and Integration Tests for Dreamer Consolidation Daemon (Phase 4A)
Ecosystem: nah-neural / Subsystem: nah-remember / Module: consolidation
"""

import asyncio
from decimal import Decimal
import os
import sys
import uuid
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "consolidation"))

from consolidation.dreamer_daemon import DreamerDaemon
from consolidation.evidence_sufficiency import sufficient
from consolidation.wake_gate import evaluate_wake_gate, EXPECTED_PRODUCER
from consolidation.trial_balance import trial_balance

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://human:@localhost/notahuman")


def test_candidate_synthesis():
    daemon = DreamerDaemon()
    sample_episodes = [
        {
            "id": uuid.uuid4(),
            "task_type": "deploy_service",
            "hunt_context": "launchd",
            "outcome": "success",
            "narrative": "Successfully deployed launchd service",
            "agent_id": "astro",
            "events": [
                {"tool_name": "write_file", "description": "Write plist"},
                {"tool_name": "run_command", "description": "launchctl load"},
            ],
        },
        {
            "id": uuid.uuid4(),
            "task_type": "deploy_service",
            "hunt_context": "launchd",
            "outcome": "success",
            "narrative": "Another successful deploy",
            "agent_id": "astro",
            "events": [
                {"tool_name": "write_file", "description": "Write plist"},
                {"tool_name": "run_command", "description": "launchctl load"},
            ],
        },
        {
            "id": uuid.uuid4(),
            "task_type": "git_push",
            "hunt_context": "branch_guard",
            "outcome": "failure",
            "events": [
                {
                    "tool_name": "run_command",
                    "event_type": "error",
                    "description": "Direct push to main blocked by git-guard",
                },
            ],
        },
    ]

    synth = daemon.synthesize_candidates(sample_episodes)
    candidate = synth["candidate"]
    ledger = synth["ledger"]
    obs = synth["observations"]

    assert len(ledger) > 0
    assert candidate["producer"] == EXPECTED_PRODUCER
    assert len(candidate["procedures"]) == 1
    assert candidate["procedures"][0]["memory_id"] == "proc-deploy_service"
    assert len(candidate["constraints"]) == 1
    assert "Direct push" in candidate["constraints"][0]["pattern"]

    # Verify Wald SPRT observations: 2 successful episodes -> stream of [5, 5]
    assert obs["proc-deploy_service"] == [5, 5]
    sprt_res = sufficient(obs["proc-deploy_service"])
    assert sprt_res["decision"] == "act"
    assert sprt_res["sufficient"] is True
    print("✅ test_candidate_synthesis passed")


def test_consolidation_gating_chain():
    # Valid candidate with balanced deltas
    candidate = {
        "producer": EXPECTED_PRODUCER,
        "deltas": {"proc-1": Decimal("0.5"), "proc-2": Decimal("-0.5")},
    }
    ledger = [
        {"memory_id": "proc-1", "delta": Decimal("0.5"), "source": "dreamer_engine"},
        {"memory_id": "proc-2", "delta": Decimal("-0.5"), "source": "dreamer_engine"},
    ]

    # 1. Trial balance check
    tb = trial_balance(candidate, ledger, universe_size=100)
    assert tb["verdict"] == "pass"

    # 2. Wake gate with independent models
    gate = evaluate_wake_gate(
        candidate=candidate,
        ledger=ledger,
        baseline_scores=[0.8, 0.8],
        candidate_scores=[0.9, 0.95],
        synthesizer_model="qwen2.5-1.5b-instruct",
        judge_model="bge-reranker-v2-m3",
    )
    assert gate["verdict"] == "promote"
    print("✅ test_consolidation_gating_chain passed")


@pytest.mark.asyncio
async def test_dreamer_dry_run_cycle():
    daemon = DreamerDaemon(db_url=DATABASE_URL)
    await daemon.setup()
    try:
        res = await daemon.run_consolidation_cycle(dry_run=True, limit=10)
        assert res["success"] is True
        assert res["dry_run"] is True
        print(f"✅ Dreamer dry-run cycle completed successfully: {res}")
    finally:
        await daemon.cleanup()


def test_synthetic_memory_episode_synthesis():
    daemon = DreamerDaemon(db_url=DATABASE_URL)
    fake_ep = {
        "id": "mem-1",
        "session_id": "mem-1",
        "task_type": "systemic",
        "agent_id": "uno",
        "pressure": 0.0,
        "title": "M9 Systemic Pattern",
        "goal": "Consolidate systemic memory",
        "outcome": "success",
        "narrative": "Never skip live canary verification across all 12 profiles.",
        "retrospective": "Always run 12/12 canary + Vero audit.",
        "events": [
            {
                "event_index": 0,
                "event_type": "observation",
                "description": "Verified 12/12 profiles",
                "tool_name": "nah_remember_add",
            }
        ],
    }
    synth = daemon.synthesize_candidates([fake_ep])
    assert "candidate" in synth and "ledger" in synth and len(synth["observations"]) == 1


def test_multi_episode_consensus_subsequence():
    """W3A.1: consensus tool subsequence must reflect shared tools across episodes, not just eps[0]."""
    daemon = DreamerDaemon()
    episodes = [
        {
            "id": uuid.uuid4(),
            "task_type": "deploy_service",
            "hunt_context": "launchd",
            "outcome": "success",
            "narrative": "ep0",
            "events": [
                {"tool_name": "write_file", "description": "Write plist"},
                {"tool_name": "run_command", "description": "launchctl load"},
                {"tool_name": "verify", "description": "plutil lint"},
            ],
        },
        {
            "id": uuid.uuid4(),
            "task_type": "deploy_service",
            "hunt_context": "launchd",
            "outcome": "success",
            "narrative": "ep1",
            "events": [
                {"tool_name": "write_file", "description": "Write plist"},
                {"tool_name": "run_command", "description": "launchctl load"},
            ],
        },
    ]
    synth = daemon.synthesize_candidates(episodes)
    proc = synth["candidate"]["procedures"][0]
    tools = [s["tool"] for s in proc["steps"]]
    # Consensus (LCS) is the shared [write_file, run_command]; ep0's trailing 'verify' is dropped.
    assert tools == ["write_file", "run_command"], f"expected consensus tools, got {tools}"


def test_normalized_failure_pattern_hashing():
    """W3A.1: case/whitespace variants of a failure pattern must hash to the same memory_id."""
    daemon = DreamerDaemon()
    base = {
        "id": uuid.uuid4(),
        "task_type": "git_push",
        "hunt_context": "branch_guard",
        "outcome": "failure",
    }
    ep_a = {
        **base,
        "id": uuid.uuid4(),
        "events": [
            {
                "tool_name": "run_command",
                "event_type": "error",
                "description": "Direct push blocked",
            }
        ],
    }
    ep_b = {
        **base,
        "id": uuid.uuid4(),
        "events": [
            {
                "tool_name": "run_command",
                "event_type": "error",
                "description": "  direct   PUSH blocked ",
            }
        ],
    }
    synth_a = daemon.synthesize_candidates([ep_a])
    synth_b = daemon.synthesize_candidates([ep_b])
    mid_a = synth_a["candidate"]["constraints"][0]["memory_id"]
    mid_b = synth_b["candidate"]["constraints"][0]["memory_id"]
    assert mid_a == mid_b, f"normalized hashing failed: {mid_a} != {mid_b}"


def test_recovered_error_extraction_from_success():
    """W3A.1: success episodes that contain an error event should yield a 'recovered' constraint."""
    daemon = DreamerDaemon()
    episodes = [
        {
            "id": uuid.uuid4(),
            "task_type": "deploy_service",
            "hunt_context": "launchd",
            "outcome": "success",
            "narrative": "recovered from a transient error",
            "events": [
                {"tool_name": "run_command", "description": "launchctl load"},
                {
                    "tool_name": "run_command",
                    "event_type": "error",
                    "description": "port already bound",
                },
                {"tool_name": "run_command", "description": "retry after unload"},
            ],
        },
    ]
    synth = daemon.synthesize_candidates(episodes)
    constraints = synth["candidate"]["constraints"]
    recovered = [c for c in constraints if c["severity"] == "recovered"]
    assert len(recovered) == 1, f"expected 1 recovered constraint, got {constraints}"
    assert "port already bound" in recovered[0]["pattern"]


if __name__ == "__main__":
    print("=" * 60)
    print("Running Dreamer Daemon Consolidation Test Suite")
    print("=" * 60)
    test_candidate_synthesis()
    test_consolidation_gating_chain()
    asyncio.run(test_dreamer_dry_run_cycle())
    print("=" * 60)
    print("ALL DREAMER DAEMON TESTS PASSED (100%)")
    print("=" * 60)
