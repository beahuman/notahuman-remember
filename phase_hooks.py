#!/usr/bin/env python3
"""
NAH Memory Phase Gate Hooks — GSD-018 Save/Resume Hooks

Implements save/resume hooks for nah-remember Kanban integration.
Fires hooks at every phase gate (start, milestone, completion), saves
nah-remember state before each gate transition via context_save, and
supports session auto-resume after interruption.

Phase gates map to Kanban FSM transitions:
  - start:     Todo/Ready → Running     (task begins work)
  - milestone: intermediate checkpoints (checkpoint/Review states)
  - completion: Running/Review → Done   (task finished)

Usage:
    hooks = PhaseGateHooks(server, session_id, workstream_id)
    await hooks.fire("start", {"task_id": "...", "from_state": "Ready", "to_state": "Running"})
    await hooks.fire("milestone", {"task_id": "...", "checkpoint_data": {...}})
    await hooks.fire("completion", {"task_id": "...", "result": {...}})
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Gate → snapshot type mapping ──
GATE_SNAPSHOT_TYPE = {
    "start": "checkpoint",
    "milestone": "milestone",
    "completion": "completion",
}

# ── Kanban phase gate names ──
VALID_GATES = {"start", "milestone", "completion"}


class PhaseGateHooks:
    """
    Save/resume hooks for nah-remember Kanban phase gate transitions.

    Before each gate transition, nah-remember state is saved via context_save.
    Registered callbacks fire after the save completes.
    Supports auto-resume: load the latest saved snapshot for a session/workstream.
    """

    def __init__(
        self,
        server: Any,  # NahMemoryMCPServer instance
        session_id: str,
        workstream_id: str,
    ):
        """
        Args:
            server: NahMemoryMCPServer instance with context_save and session_get_context methods.
            session_id: nah-remember session ID (from GSD-003 bootstrap).
            workstream_id: nah-remember workstream ID.
        """
        self.server = server
        self.session_id = session_id
        self.workstream_id = workstream_id

        # Registered callbacks per gate
        self._hooks: Dict[str, List[Callable]] = {
            "start": [],
            "milestone": [],
            "completion": [],
        }

        # History of fired gates (for audit / auto-resume)
        self._gate_history: List[Dict] = []

    # ─── registration ──────────────────────────────────────────────────

    def register(self, gate: str, callback: Callable[[Dict], Any]) -> None:
        """Register a callback for a phase gate.

        Args:
            gate: One of 'start', 'milestone', 'completion'.
            callback: Async callable receiving context_data dict; may return
                      any value (collected in fire() results).
        """
        if gate not in VALID_GATES:
            raise ValueError(f"Invalid gate '{gate}'. Must be one of {VALID_GATES}")
        self._hooks[gate].append(callback)
        logger.info(
            "Registered hook for gate '%s' → %s", gate, getattr(callback, "__name__", str(callback))
        )

    def register_start(self, callback: Callable) -> None:
        self.register("start", callback)

    def register_milestone(self, callback: Callable) -> None:
        self.register("milestone", callback)

    def register_completion(self, callback: Callable) -> None:
        self.register("completion", callback)

    # ─── firing hooks ──────────────────────────────────────────────────

    async def fire(self, gate: str, context_data: Optional[Dict] = None) -> Dict:
        """Fire all hooks for a phase gate.

        Sequence:
          1. Build context_data (session/workstream + gate + timestamp).
          2. Save nah-remember state via context_save (snapshot before gate).
          3. Execute registered callbacks for the gate.
          4. Record in gate history.

        Args:
            gate: One of 'start', 'milestone', 'completion'.
            context_data: Additional context to pass to callbacks and save.

        Returns:
            Dict with gate, session_id, snapshot_id, hook_results.
        """
        if gate not in VALID_GATES:
            raise ValueError(f"Invalid gate '{gate}'. Must be one of {VALID_GATES}")

        context_data = context_data or {}
        context_data.update(
            {
                "gate": gate,
                "session_id": self.session_id,
                "workstream_id": self.workstream_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

        snapshot_type = GATE_SNAPSHOT_TYPE[gate]

        # ── Step 1: Save nah-remember state BEFORE gate transition ──
        snapshot_result = await self._save_context(gate, snapshot_type, context_data)

        # ── Step 2: Fire registered callbacks ──
        hook_results = []
        for callback in self._hooks.get(gate, []):
            try:
                result = await callback(context_data)
                hook_results.append(
                    {
                        "callback": getattr(callback, "__name__", str(callback)),
                        "result": result,
                        "status": "ok",
                    }
                )
            except Exception as exc:
                logger.exception("Hook callback failed for gate '%s'", gate)
                hook_results.append(
                    {
                        "callback": getattr(callback, "__name__", str(callback)),
                        "error": str(exc),
                        "status": "error",
                    }
                )

        # ── Step 3: Record gate history ──
        gate_record = {
            "gate": gate,
            "session_id": self.session_id,
            "workstream_id": self.workstream_id,
            "snapshot_type": snapshot_type,
            "snapshot_id": snapshot_result.get("snapshot_id")
            if snapshot_result.get("success")
            else None,
            "context_data": context_data,
            "hook_results": hook_results,
            "fired_at": datetime.now(timezone.utc).isoformat(),
        }
        self._gate_history.append(gate_record)

        logger.info(
            "Gate '%s' fired for session %s: snapshot=%s, hooks=%d",
            gate,
            self.session_id,
            gate_record["snapshot_id"],
            len(hook_results),
        )

        return {
            "gate": gate,
            "session_id": self.session_id,
            "workstream_id": self.workstream_id,
            "snapshot_type": snapshot_type,
            "snapshot_id": gate_record["snapshot_id"],
            "snapshot_ok": snapshot_result.get("success", False),
            "hook_results": hook_results,
        }

    # ─── auto-resume ───────────────────────────────────────────────────

    async def auto_resume(self) -> Optional[Dict]:
        """Attempt to auto-resume a session after interruption.

        Loads the latest context snapshot for the session/workstream and
        returns the saved context data, allowing the caller to reconstruct
        the interrupted state.

        Returns:
            Dict with session context if a snapshot exists, else None.
        """
        logger.info("Attempting auto-resume for session %s", self.session_id)

        try:
            result = await self.server.session_get_context(self.session_id)
        except Exception as exc:
            logger.error("Auto-resume failed: cannot query session context: %s", exc)
            return None

        if not result or not result.get("success"):
            logger.warning("Auto-resume: no session context found for %s", self.session_id)
            return None

        context = result.get("context", {})
        logger.info("Auto-resume successful: session %s context loaded", self.session_id)
        return {
            "session_id": self.session_id,
            "workstream_id": self.workstream_id,
            "context": context,
            "resumed_at": datetime.now(timezone.utc).isoformat(),
        }

    # ─── internal helpers ──────────────────────────────────────────────

    async def _save_context(
        self,
        gate: str,
        snapshot_type: str,
        context_data: Dict,
    ) -> Dict:
        """Save nah-remember context snapshot via server.context_save."""
        # Extract structured fields expected by context_save
        working_dir = context_data.get("working_directory")
        active_files = context_data.get("active_files", [])
        git_state = context_data.get("git_state", {})
        todo_state = context_data.get("todo_state", {})
        task_master_state = context_data.get("task_master_state", {})
        context_summary = context_data.get("context_summary")
        key_entities = context_data.get("key_entities")
        action_items = context_data.get("action_items")
        decisions_made = context_data.get("decisions_made")

        try:
            result = await self.server.context_save(
                session_id=self.session_id,
                snapshot_type=snapshot_type,
                context_data=context_data,
                context_summary=context_summary,
                key_entities=key_entities,
                action_items=action_items,
                decisions_made=decisions_made,
            )
            if result.get("success"):
                logger.debug(
                    "Context saved: gate=%s type=%s id=%s",
                    gate,
                    snapshot_type,
                    result.get("snapshot_id"),
                )
            return result
        except Exception as exc:
            logger.error("Failed to save context for gate '%s': %s", gate, exc)
            return {"ok": False, "error": str(exc), "snapshot_id": None}

    # ─── introspection ─────────────────────────────────────────────────

    @property
    def gate_history(self) -> List[Dict]:
        """Return the ordered list of fired gate records."""
        return list(self._gate_history)

    @property
    def registered_hooks(self) -> Dict[str, List[str]]:
        """Return gate → list of callback names."""
        return {
            gate: [getattr(cb, "__name__", str(cb)) for cb in cbs]
            for gate, cbs in self._hooks.items()
        }


# ─── convenience: build hooks from parent task metadata ────────────────


def hooks_from_session_metadata(server: Any, metadata: Dict) -> PhaseGateHooks:
    """Build a PhaseGateHooks instance from GSD-003 parent task metadata.

    Expects metadata with keys: session_id, workstream_id.
    """
    session_id = metadata.get("session_id")
    workstream_id = metadata.get("workstream_id")
    if not session_id or not workstream_id:
        raise ValueError(f"Metadata missing session_id/workstream_id: {metadata}")
    return PhaseGateHooks(server=server, session_id=session_id, workstream_id=workstream_id)


# ─── CLI entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    async def _main():
        parser = argparse.ArgumentParser(description="NAH Memory Phase Gate Hooks (GSD-018)")
        sub = parser.add_subparsers(dest="command")

        p_fire = sub.add_parser("fire", help="Fire a phase gate hook")
        p_fire.add_argument("gate", choices=["start", "milestone", "completion"])
        p_fire.add_argument("--session-id", required=True)
        p_fire.add_argument("--workstream-id", required=True)
        p_fire.add_argument("--context", type=str, default="{}", help="JSON context data")

        p_resume = sub.add_parser("resume", help="Attempt auto-resume")
        p_resume.add_argument("--session-id", required=True)
        p_resume.add_argument("--workstream-id", required=True)

        args = parser.parse_args()

        # Note: CLI mode requires a server instance; use for testing with a mock
        hooks = PhaseGateHooks(
            server=None, session_id=args.session_id, workstream_id=args.workstream_id
        )

        if args.command == "fire":
            ctx = json.loads(args.context)
            result = await hooks.fire(args.gate, ctx)
            print(json.dumps(result, indent=2))
        elif args.command == "resume":
            result = await hooks.auto_resume()
            print(json.dumps(result, indent=2) if result else "No session to resume")
        else:
            parser.print_help()

    asyncio.run(_main())
