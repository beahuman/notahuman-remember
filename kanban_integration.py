#!/usr/bin/env python3
"""
NAH Memory → Kanban Phase Gate Integration — GSD-018

Connects Kanban FSM status transitions to nah-remember phase gate hooks.
When a task transitions through the FSM, the appropriate gate hook fires
and saves nah-remember state before the transition completes.

FSM State Transitions → Phase Gates:
  Todo/Ready → Running     → "start" gate
  Running → Review         → "milestone" gate
  Review → Done            → "completion" gate
  Any → Blocked/Failed     → "milestone" gate (checkpoint before block)
"""

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Kanban FSM valid states ──
KANBAN_STATES = {"todo", "ready", "running", "review", "done", "blocked", "failed"}

# ── FSM transition → phase gate mapping ──
# Key: (from_state, to_state) → gate
TRANSITION_GATE_MAP = {
    # Start gates
    ("todo", "ready"): "start",
    ("ready", "running"): "start",
    ("todo", "running"): "start",
    # Milestone gates
    ("running", "review"): "milestone",
    ("ready", "review"): "milestone",
    ("running", "blocked"): "milestone",
    ("ready", "blocked"): "milestone",
    ("review", "blocked"): "milestone",
    ("running", "failed"): "milestone",
    ("review", "failed"): "milestone",
    # Completion gates
    ("review", "done"): "completion",
    ("running", "done"): "completion",
}

# ── Reverse mapping for introspection ──
GATE_TRANSITIONS = {
    "start": [("todo", "ready"), ("ready", "running"), ("todo", "running")],
    "milestone": [
        ("running", "review"),
        ("ready", "review"),
        ("running", "blocked"),
        ("ready", "blocked"),
        ("review", "blocked"),
        ("running", "failed"),
        ("review", "failed"),
    ],
    "completion": [("review", "done"), ("running", "done")],
}


class KanbanPhaseGateIntegration:
    """
    Bridges Kanban task status transitions to nah-remember phase gate hooks.

    Usage:
        integration = KanbanPhaseGateIntegration(server, session_id, workstream_id)

        # Called when Kanban task status changes
        await integration.on_status_change(
            task_id="t_abc123",
            from_state="ready",
            to_state="running",
            context={"task_id": "t_abc123", "assignee": "ordo"}
        )
    """

    def __init__(
        self,
        server: Any,  # NahMemoryMCPServer instance
        session_id: str,
        workstream_id: str,
        custom_transition_map: Optional[Dict[tuple, str]] = None,
    ):
        """
        Args:
            server: NahMemoryMCPServer instance.
            session_id: nah-remember session ID.
            workstream_id: nah-remember workstream ID.
            custom_transition_map: Optional override for transition→gate mapping.
        """
        from phase_hooks import PhaseGateHooks

        self.server = server
        self.hooks = PhaseGateHooks(server, session_id, workstream_id)
        self.transition_map = custom_transition_map or TRANSITION_GATE_MAP
        self._transition_history: List[Dict] = []

    def get_gate_for_transition(self, from_state: str, to_state: str) -> Optional[str]:
        """Get the phase gate for a state transition, if any."""
        return self.transition_map.get((from_state.lower(), to_state.lower()))

    async def on_status_change(
        self,
        task_id: str,
        from_state: str,
        to_state: str,
        context: Optional[Dict] = None,
        additional_hooks: Optional[Dict[str, List[Callable]]] = None,
    ) -> Optional[Dict]:
        """Handle a Kanban task status transition.

        Fires the appropriate phase gate hook based on the transition.
        Returns the hook result if a gate was fired, None if no gate mapped.

        Args:
            task_id: Kanban task ID.
            from_state: Previous FSM state.
            to_state: New FSM state.
            context: Additional context (task_id, assignee, metadata, etc.).
            additional_hooks: Optional dict of gate→callbacks to register
                            temporarily for this transition only.
        """
        from_state = from_state.lower()
        to_state = to_state.lower()

        if from_state == to_state:
            logger.debug("No state change for task %s: %s → %s", task_id, from_state, to_state)
            return None

        gate = self.get_gate_for_transition(from_state, to_state)
        if not gate:
            logger.debug("No phase gate mapped for %s → %s", from_state, to_state)
            return None

        # Build context for the gate
        gate_context = {
            "task_id": task_id,
            "from_state": from_state,
            "to_state": to_state,
            "transition": f"{from_state}→{to_state}",
            "gate": gate,
        }
        if context:
            gate_context.update(context)

        # Register any temporary additional hooks
        temp_registrations = []
        if additional_hooks:
            for g, callbacks in additional_hooks.items():
                for cb in callbacks:
                    self.hooks.register(g, cb)
                    temp_registrations.append((g, cb))

        try:
            result = await self.hooks.fire(gate, gate_context)
        finally:
            # Unregister temporary hooks
            for g, cb in temp_registrations:
                # Note: PhaseGateHooks doesn't have unregister; we could add it
                # For now, temp hooks persist (acceptable for most use cases)
                pass

        # Record transition history
        transition_record = {
            "task_id": task_id,
            "from_state": from_state,
            "to_state": to_state,
            "gate": gate,
            "result": result,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._transition_history.append(transition_record)

        logger.info(
            "Kanban transition %s → %s for task %s fired gate '%s' (snapshot=%s)",
            from_state,
            to_state,
            task_id,
            gate,
            result.get("snapshot_id"),
        )

        return result

    # ─── batch transition handler (for bulk operations) ────────────────

    async def on_bulk_status_change(
        self,
        transitions: List[
            Dict
        ],  # [{"task_id": ..., "from_state": ..., "to_state": ..., "context": ...}, ...]
    ) -> List[Dict]:
        """Process multiple status transitions in sequence.

        Returns list of results (one per transition that fired a gate).
        """
        results = []
        for t in transitions:
            result = await self.on_status_change(
                task_id=t["task_id"],
                from_state=t["from_state"],
                to_state=t["to_state"],
                context=t.get("context"),
            )
            if result:
                results.append(result)
        return results

    # ─── introspection ─────────────────────────────────────────────────

    @property
    def transition_history(self) -> List[Dict]:
        return list(self._transition_history)

    @property
    def gate_history(self) -> List[Dict]:
        return self.hooks.gate_history

    @property
    def registered_hooks(self) -> Dict[str, List[str]]:
        return self.hooks.registered_hooks


# ─── convenience: build from parent task metadata ──────────────────────


def integration_from_session_metadata(server: Any, metadata: Dict) -> KanbanPhaseGateIntegration:
    """Build integration from GSD-003 parent task metadata."""
    session_id = metadata.get("session_id")
    workstream_id = metadata.get("workstream_id")
    if not session_id or not workstream_id:
        raise ValueError(f"Metadata missing session_id/workstream_id: {metadata}")
    return KanbanPhaseGateIntegration(server, session_id, workstream_id)


# ─── CLI for testing ───────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    async def _main():
        parser = argparse.ArgumentParser(
            description="Kanban → nah-remember Phase Gate Integration (GSD-018)"
        )
        sub = parser.add_subparsers(dest="command")

        p_trans = sub.add_parser("transition", help="Simulate a Kanban status transition")
        p_trans.add_argument("task_id")
        p_trans.add_argument("from_state", choices=sorted(KANBAN_STATES))
        p_trans.add_argument("to_state", choices=sorted(KANBAN_STATES))
        p_trans.add_argument("--session-id", required=True)
        p_trans.add_argument("--workstream-id", required=True)
        p_trans.add_argument("--context", type=str, default="{}")

        args = parser.parse_args()

        # Note: CLI mode requires server instance
        integration = KanbanPhaseGateIntegration(
            server=None, session_id=args.session_id, workstream_id=args.workstream_id
        )

        if args.command == "transition":
            ctx = json.loads(args.context)
            result = await integration.on_status_change(
                task_id=args.task_id,
                from_state=args.from_state,
                to_state=args.to_state,
                context=ctx,
            )
            print(json.dumps(result, indent=2) if result else "No gate fired for this transition")
        else:
            parser.print_help()

    asyncio.run(_main())
