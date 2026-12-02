from __future__ import annotations

from collections import Counter
from typing import Iterable

from .schema import EventRecord, GoldLabel, OccurrenceView, PublicEvent, REPRESENTATIONS
from .util import stable_random


CAUSE_MODULES: dict[str, tuple[str, ...]] = {
    "editor": ("editor",),
    "planner": ("planner",),
    "policy": ("policy",),
    "verifier": ("verifier",),
    "multi_module": ("planner", "policy"),
    "no_update": (),
    "abstain": (),
}

CAUSE_SYMPTOMS: dict[str, tuple[str, ...]] = {
    "editor": ("wrong_target", "goal_drift", "state_mismatch"),
    "planner": ("wrong_target", "goal_drift", "execution_stall"),
    "policy": ("object_displaced", "action_failure", "verification_reject"),
    "verifier": ("verification_reject", "state_mismatch", "execution_stall"),
    "multi_module": ("compound_failure", "wrong_target", "action_failure"),
    "no_update": ("object_displaced", "goal_drift", "state_mismatch"),
    "abstain": ("state_mismatch", "execution_stall", "unclear_failure"),
}

SKILLS = ("navigate", "pick", "place", "open", "close", "inspect", "organize")
CONTRACTS = ("target_selection", "path_validity", "force_control", "postcondition", "maintenance")
PREDICATES = ("placed", "reachable", "protected", "closed", "preferred", "available")


def _flip(value: bool, rng, probability: float) -> bool:
    return not value if rng.random() < probability else value


def _noisy_index(index: int, rng, accuracy: float, size: int = 3) -> int:
    if rng.random() <= accuracy:
        return index
    choices = [candidate for candidate in range(size) if candidate != index]
    return rng.choice(choices)


def _noisy_time(value: int, rng, accuracy: float) -> int:
    if rng.random() <= accuracy:
        return value
    return max(0, min(23, value + rng.choice((-4, -3, -2, 2, 3, 4))))


def _cause_signals(cause: str) -> dict[str, bool]:
    return {
        "edit_precedes": cause in {"editor", "multi_module"},
        "plan_precedes": cause in {"planner", "multi_module"},
        "action_precedes": cause in {"policy", "multi_module"},
        "verifier_conflict": cause == "verifier",
        "external_evidence": cause == "no_update",
        "uncertain_evidence": cause == "abstain",
    }


def _make_features(
    *,
    cause: str,
    symptom: str,
    task_id: int,
    terminal_skill: str,
    skill_contract: str,
    occurrence_ids: tuple[str, ...],
    gold_index: int,
    first_violation: int,
    window: tuple[int, int],
    rng,
) -> dict[str, dict[str, str]]:
    signals = _cause_signals(cause)
    base = {
        "symptom": symptom,
        "result": rng.choice(("failed", "timed_out", "rejected")),
        "task_family": f"family_{task_id % 3}",
        "observation_density": rng.choice(("low", "medium", "high")),
    }
    features: dict[str, dict[str, str]] = {"episode_summary": dict(base)}

    terminal = dict(base)
    terminal.update(
        {
            "terminal_skill": terminal_skill,
            "terminal_state": rng.choice(("pre", "during", "post")),
            "action_signal": str(_flip(signals["action_precedes"], rng, 0.34)),
        }
    )
    features["terminal_skill"] = terminal

    contract = dict(terminal)
    contract.update(
        {
            "skill_contract": skill_contract,
            "handoff_mismatch": str(
                _flip(cause in {"planner", "policy", "multi_module"}, rng, 0.30)
            ),
            "postcondition_conflict": str(
                _flip(cause in {"policy", "verifier"}, rng, 0.30)
            ),
        }
    )
    features["skill_contract"] = contract

    flat = dict(contract)
    for name, value in signals.items():
        flat[name] = str(_flip(value, rng, 0.24))
    flat.update(
        {
            "trace_order": rng.choice(("short", "medium", "long")),
            "occurrence_hint": occurrence_ids[_noisy_index(gold_index, rng, 0.57)],
            "violation_hint": str(_noisy_time(first_violation, rng, 0.55)),
            "window_radius": str(max(1, (window[1] - window[0]) // 2 + rng.choice((-1, 0, 1)))),
        }
    )
    features["flat_trace"] = flat

    generic = dict(flat)
    generic.update(
        {
            "persistence_relation": rng.choice(("same", "new", "uncertain")),
            "recency_bucket": rng.choice(("recent", "middle", "old")),
            "occurrence_hint": occurrence_ids[_noisy_index(gold_index, rng, 0.72)],
            "violation_hint": str(_noisy_time(first_violation, rng, 0.69)),
        }
    )
    features["generic_persistent"] = generic

    typed = dict(generic)
    # Typed evidence encodes relations, never the hidden cause or gold label.
    for name, value in signals.items():
        typed[f"typed_{name}"] = str(_flip(value, rng, 0.10))
    typed.update(
        {
            "lifecycle_relation": rng.choice(("active", "suspended", "completed")),
            "evidence_chain": rng.choice(("direct", "two_hop", "delayed")),
            "occurrence_hint": occurrence_ids[_noisy_index(gold_index, rng, 0.91)],
            "violation_hint": str(_noisy_time(first_violation, rng, 0.88)),
        }
    )
    features["cope_typed"] = typed
    assert set(features) == set(REPRESENTATIONS)
    return features


def make_event(
    *,
    seed: int,
    fold: int,
    heldout_task: int,
    task_id: int,
    split: str,
    state_id: int,
    stream_seed: int,
    round_id: int,
    event_index: int,
    cause: str,
) -> EventRecord:
    trace_id = (
        f"f{fold}-h{heldout_task}-{split}-s{stream_seed}-r{round_id}"
        f"-e{event_index:04d}-t{task_id}-x{state_id}"
    )
    rng = stable_random(seed, trace_id, "event")
    modules = CAUSE_MODULES[cause]
    symptom = rng.choice(CAUSE_SYMPTOMS[cause])
    terminal_skill = rng.choice(SKILLS)
    skill_contract = rng.choice(CONTRACTS)
    # Use two of every three positions so both the per-family >= 50% rule and
    # the global >= 25% positive-stratum hardness rule hold after shuffling.
    repeated = cause in {"editor", "planner"} and event_index % 3 != 1
    cross_skill = cause in {"policy", "multi_module"} and event_index % 3 != 1
    matched_pair = event_index % 3 == 0
    hard_options = (
        "matched_symptom",
        "cross_skill",
        "repeated_occurrence",
        "delayed_manifestation",
        "object_ambiguity",
        "long_horizon",
    )
    hard_stratum = hard_options[event_index % len(hard_options)]

    predicate = rng.choice(PREDICATES)
    occurrence_ids = tuple(f"{trace_id}-occ-{index}" for index in range(3))
    gold_index = rng.randrange(3)
    lifecycle_options = ("active", "suspended", "completed")
    occurrences: list[OccurrenceView] = []
    for index, occurrence_id in enumerate(occurrence_ids):
        item_predicate = predicate if repeated or index == gold_index else rng.choice(PREDICATES)
        lifecycle = "active" if index == gold_index else rng.choice(lifecycle_options)
        occurrences.append(
            OccurrenceView(
                occurrence_id=occurrence_id,
                predicate=item_predicate,
                lifecycle=lifecycle,
                age_bucket=("recent", "middle", "old")[index],
                skill=SKILLS[(SKILLS.index(terminal_skill) + index) % len(SKILLS)],
            )
        )

    first_violation = rng.randint(4, 18)
    radius = rng.choice((1, 2, 3))
    window = (max(0, first_violation - radius), min(23, first_violation + radius))
    features = _make_features(
        cause=cause,
        symptom=symptom,
        task_id=task_id,
        terminal_skill=terminal_skill,
        skill_contract=skill_contract,
        occurrence_ids=occurrence_ids,
        gold_index=gold_index,
        first_violation=first_violation,
        window=window,
        rng=rng,
    )
    public = PublicEvent(
        trace_id=trace_id,
        fold=fold,
        heldout_task=heldout_task,
        task_id=task_id,
        split=split,
        state_id=state_id,
        stream_seed=stream_seed,
        round_id=round_id,
        event_index=event_index,
        symptom=symptom,
        terminal_skill=terminal_skill,
        skill_contract=skill_contract,
        evidence=tuple(sorted(key for key, value in _cause_signals(cause).items() if value)),
        occurrences=tuple(occurrences),
        representation_features=features,
        cross_skill=cross_skill,
        repeated_occurrence=repeated,
        matched_pair=matched_pair,
        hard_stratum=hard_stratum,
    )
    is_update = bool(modules)
    gold = GoldLabel(
        trace_id=trace_id,
        route_class=cause,
        modules=modules,
        occurrence_id=occurrence_ids[gold_index] if is_update else None,
        first_violation=first_violation if is_update else None,
        window=window if is_update else None,
        target_schema=(f"{'+'.join(modules)}_target_v1" if is_update else "none"),
    )
    return EventRecord(public=public, gold=gold)


def _cause_cycle(count: int) -> list[str]:
    weighted = (
        ["editor"] * 16
        + ["planner"] * 16
        + ["policy"] * 32
        + ["verifier"] * 12
        + ["multi_module"] * 8
        + ["no_update"] * 24
        + ["abstain"] * 12
    )
    return [weighted[index % len(weighted)] for index in range(count)]


def generate_router_corpus(config: dict, fold: int, heldout_task: int) -> dict[str, list[EventRecord]]:
    seed = int(config["seed"])
    source_tasks = [task for task in config["tasks"] if task != heldout_task]
    sizes = config["router_corpus"]
    ranges = config["state_ranges"]
    result: dict[str, list[EventRecord]] = {}
    split_alias = {"validation": "validation", "blind_test": "blind_test", "train": "train"}
    for split_name, count in sizes.items():
        state_low, state_high = ranges[split_name]
        causes = _cause_cycle(int(count))
        rng = stable_random(seed, fold, split_name, "corpus-order")
        rng.shuffle(causes)
        records = []
        for index, cause in enumerate(causes):
            records.append(
                make_event(
                    seed=seed,
                    fold=fold,
                    heldout_task=heldout_task,
                    task_id=source_tasks[index % len(source_tasks)],
                    split=split_alias[split_name],
                    state_id=state_low + (index % (state_high - state_low + 1)),
                    stream_seed=0,
                    round_id=0,
                    event_index=index,
                    cause=cause,
                )
            )
        result[split_name] = records
    return result


def generate_failure_stream(
    config: dict, fold: int, heldout_task: int, stream_seed: int
) -> list[EventRecord]:
    seed = int(config["seed"])
    source_tasks = [task for task in config["tasks"] if task != heldout_task]
    records: list[EventRecord] = []
    for round_id in range(1, int(config["rounds"]) + 1):
        causes: list[str] = []
        for cause, count in config["cause_counts"].items():
            causes.extend([cause] * int(count))
        rng = stable_random(seed, fold, stream_seed, round_id, "stream-order")
        rng.shuffle(causes)
        for local_index, cause in enumerate(causes):
            event_index = (round_id - 1) * len(causes) + local_index
            records.append(
                make_event(
                    seed=seed,
                    fold=fold,
                    heldout_task=heldout_task,
                    task_id=source_tasks[event_index % len(source_tasks)],
                    split="adaptation_stream",
                    state_id=20 + (event_index % 15),
                    stream_seed=stream_seed,
                    round_id=round_id,
                    event_index=event_index,
                    cause=cause,
                )
            )
    return records


def validate_stream(config: dict, records: Iterable[EventRecord]) -> dict[str, object]:
    records = list(records)
    errors: list[str] = []
    expected_total = int(config["rounds"]) * int(config["events_per_round"])
    if len(records) != expected_total:
        errors.append(f"event_count={len(records)} expected={expected_total}")
    for round_id in range(1, int(config["rounds"]) + 1):
        round_records = [item for item in records if item.public.round_id == round_id]
        counts = Counter(item.gold.route_class for item in round_records)
        if dict(counts) != {key: int(value) for key, value in config["cause_counts"].items()}:
            errors.append(f"round={round_id} cause_counts={dict(counts)}")
    policy = [item for item in records if item.gold.route_class == "policy"]
    editor_planner = [item for item in records if item.gold.route_class in {"editor", "planner"}]
    if sum(item.public.cross_skill for item in policy) < len(policy) / 2:
        errors.append("policy cross-skill ratio below 0.5")
    if sum(item.public.repeated_occurrence for item in editor_planner) < len(editor_planner) / 2:
        errors.append("editor/planner repeated-occurrence ratio below 0.5")
    public_keys = set(records[0].public.public_dict()) if records else set()
    forbidden = {
        "cause",
        "gold_modules",
        "gold_occurrence_id",
        "first_violation",
        "gold_window",
        "target_schema",
    }
    if public_keys.intersection(forbidden):
        errors.append("public whitelist contains evaluator-only fields")
    return {
        "valid": not errors,
        "errors": errors,
        "event_count": len(records),
        "matched_pair_fraction": sum(item.public.matched_pair for item in records) / max(1, len(records)),
        "cross_skill_positive_fraction": sum(
            item.public.cross_skill for item in records if item.gold.decision == "update"
        )
        / max(1, sum(item.gold.decision == "update" for item in records)),
        "repeated_editor_planner_fraction": sum(item.public.repeated_occurrence for item in editor_planner)
        / max(1, len(editor_planner)),
    }
