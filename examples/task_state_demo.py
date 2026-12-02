"""Dependency-free, deterministic walkthrough of the original CoPE state engine."""

from __future__ import annotations

import json

from cope import (
    ConstraintSlot, ConstraintState, Insert, Override, Patch, PatchContext,
    Restore, Suspend, apply_patch, revalidate_slot, serialize_patch,
    serialize_state,
)


def slot(name: str, event: int, content: dict, *, parent: ConstraintSlot | None = None,
         overrides: bool = False) -> ConstraintSlot:
    return ConstraintSlot(
        slot_id=name, constraint_type="task_commitment", content=content,
        source="user", mode="active", priority=50,
        created_event_id=f"event-{event}", last_updated_event_id=f"event-{event}",
        parent_slot_id=parent.slot_id if parent else None,
        overrides_slot_ids=(parent.slot_id,) if parent and overrides else (),
        lineage=parent.lineage + (name,) if parent else (name,),
        evidence_refs=(f"user-event-{event}",),
    )


def commit(state: ConstraintState, event: int, *ops, reason: str):
    patch = Patch(
        patch_id=f"patch-{event}", event_id=f"event-{event}", reason=reason,
        operations=ops, generator="deterministic-demo", input_state_hash=state.state_hash,
        created_at=event,
    )
    result = apply_patch(state, patch, PatchContext.trusted("demo"))
    if not result.accepted:
        raise RuntimeError(f"{result.rejection_code}: {result.rejection_reason}")
    return result.state, patch


def show(label: str, state: ConstraintState, patch: Patch | None = None):
    print(f"\n{label} (revision {state.revision})")
    print("  " + ", ".join(f"{s.slot_id}={s.mode.value}" for s in state.slots))
    if patch:
        print("  changed: " + ", ".join(type(op).__name__ for op in patch.operations))


def main() -> None:
    state = ConstraintState.empty("tabletop-demo")
    goal = slot("place-cup", 1, {"goal": "place cup on shelf"})
    state, patch = commit(state, 1, Insert("op-1", goal), reason="initial task")
    show("Initial task state", state, patch)

    revised = slot("place-cup-revised", 2, {"goal": "place cup in cabinet"},
                   parent=goal, overrides=True)
    state, patch = commit(state, 2, Override("op-2", goal.slot_id, revised,
                                          "user changed destination"), reason="goal revision")
    show("Goal revision", state, patch)

    inserted = slot("close-cabinet", 3, {"goal": "close cabinet after cup placement"})
    state, patch = commit(state, 3, Insert("op-3", inserted), reason="task insertion")
    show("Task insertion", state, patch)

    state, patch = commit(state, 4, Suspend("op-4", revised.slot_id,
                                          "cup position uncertain"), reason="interruption")
    show("Task suspension", state, patch)

    # Only the affected commitment is checked; the inserted task stays untouched.
    def same_object(commitment: ConstraintSlot, evidence: dict) -> bool:
        return evidence.get("cup_visible") is True and commitment.content["goal"] == "place cup in cabinet"

    check = revalidate_slot(state, revised.slot_id,
                            {"cup_visible": True, "observation_id": "frame-5"}, same_object)
    state, patch = commit(state, 5, check.operation, reason="local revalidation")
    show("Local evidence update", state, patch)
    state, patch = commit(state, 6, Restore("op-6", revised.slot_id,
                                          check.validation_id, "cup found"),
                          reason="selective recovery")
    show("Selective recovery and resumption", state, patch)

    full_state_bytes = len(json.dumps(serialize_state(state), sort_keys=True))
    patch_bytes = len(json.dumps(serialize_patch(patch), sort_keys=True))
    print(f"\nIllustrative serialized payload: local patch {patch_bytes} bytes; "
          f"full state {full_state_bytes} bytes")
    print("This byte comparison is for this demo only; it is not the reported token experiment.")


if __name__ == "__main__":
    main()
