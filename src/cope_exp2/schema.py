from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


MODULES = ("editor", "planner", "policy", "verifier")
ROUTE_CLASSES = MODULES + ("multi_module", "no_update", "abstain")
DECISIONS = ("update", "no-update", "abstain")
REPRESENTATIONS = (
    "episode_summary",
    "terminal_skill",
    "skill_contract",
    "flat_trace",
    "generic_persistent",
    "cope_typed",
)


@dataclass(frozen=True)
class OccurrenceView:
    occurrence_id: str
    predicate: str
    lifecycle: str
    age_bucket: str
    skill: str


@dataclass(frozen=True)
class PublicEvent:
    """The only event object available to non-oracle methods."""

    trace_id: str
    fold: int
    heldout_task: int
    task_id: int
    split: str
    state_id: int
    stream_seed: int
    round_id: int
    event_index: int
    symptom: str
    terminal_skill: str
    skill_contract: str
    evidence: tuple[str, ...]
    occurrences: tuple[OccurrenceView, ...]
    representation_features: Mapping[str, Mapping[str, str]]
    cross_skill: bool
    repeated_occurrence: bool
    matched_pair: bool
    hard_stratum: str

    def features(self, representation: str) -> dict[str, str]:
        if representation not in REPRESENTATIONS:
            raise ValueError(f"unknown representation: {representation}")
        return dict(self.representation_features[representation])

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        forbidden = {
            "cause",
            "gold_modules",
            "gold_occurrence_id",
            "first_violation",
            "gold_window",
            "target_schema",
        }
        leaked = forbidden.intersection(data)
        if leaked:
            raise AssertionError(f"evaluator-only fields leaked: {sorted(leaked)}")
        return data


@dataclass(frozen=True)
class GoldLabel:
    """Evaluator-only record; never passed to non-oracle route methods."""

    trace_id: str
    route_class: str
    modules: tuple[str, ...]
    occurrence_id: str | None
    first_violation: int | None
    window: tuple[int, int] | None
    target_schema: str

    @property
    def decision(self) -> str:
        if self.route_class == "no_update":
            return "no-update"
        if self.route_class == "abstain":
            return "abstain"
        return "update"


@dataclass(frozen=True)
class EventRecord:
    public: PublicEvent
    gold: GoldLabel

    def __post_init__(self) -> None:
        if self.public.trace_id != self.gold.trace_id:
            raise ValueError("public/gold trace IDs differ")


@dataclass(frozen=True)
class RouteSpec:
    modules: tuple[str, ...]
    occurrences: tuple[str, ...]
    first_violation: int | None
    window: tuple[int, int] | None
    target_schema: str
    decision: str
    confidence: float
    predicted_class: str
    valid: bool = True
    errors: tuple[str, ...] = field(default_factory=tuple)

    def validate(self, event: PublicEvent) -> "RouteSpec":
        errors: list[str] = []
        occurrence_ids = {item.occurrence_id for item in event.occurrences}
        if self.decision not in DECISIONS:
            errors.append("invalid_decision")
        if any(module not in MODULES for module in self.modules):
            errors.append("invalid_module")
        if any(item not in occurrence_ids for item in self.occurrences):
            errors.append("unknown_occurrence")
        if self.decision == "update" and not self.modules:
            errors.append("update_without_module")
        if self.window is not None:
            start, end = self.window
            if start < 0 or end < start or end > 23:
                errors.append("invalid_window")
        return RouteSpec(
            modules=self.modules,
            occurrences=self.occurrences,
            first_violation=self.first_violation,
            window=self.window,
            target_schema=self.target_schema,
            decision=self.decision,
            confidence=self.confidence,
            predicted_class=self.predicted_class,
            valid=not errors,
            errors=tuple(errors),
        )


@dataclass(frozen=True)
class CorrectionPacket:
    packet_id: str
    trace_id: str
    module: str
    time_index: int
    occurrence_id: str | None
    skill: str
    input_ref: str
    supervision_target: str
    window: tuple[int, int]
    schema_version: str
    oracle_match: bool
    purity: float
    source: str


@dataclass(frozen=True)
class EvaluationOutcome:
    method: str
    fold: int
    heldout_task: int
    stream_seed: int
    checkpoint: int
    episode_id: int
    success: bool
    success_probability: float
    cross_skill: bool
    repeated_occurrence: bool
    source_task: bool


def route_class_from_modules(modules: tuple[str, ...], decision: str) -> str:
    if decision == "no-update":
        return "no_update"
    if decision == "abstain":
        return "abstain"
    if len(modules) > 1:
        return "multi_module"
    return modules[0] if modules else "abstain"

