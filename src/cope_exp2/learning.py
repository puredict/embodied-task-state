from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable

from .schema import CorrectionPacket, EvaluationOutcome, GoldLabel, MODULES, PublicEvent, RouteSpec
from .util import canonical_json, mean, stable_uniform


def window_iou(predicted: tuple[int, int] | None, gold: tuple[int, int] | None) -> float:
    if predicted is None or gold is None:
        return 0.0
    start = max(predicted[0], gold[0])
    end = min(predicted[1], gold[1])
    intersection = max(0, end - start + 1)
    union = max(predicted[1], gold[1]) - min(predicted[0], gold[0]) + 1
    return intersection / union if union else 0.0


def instantiate_packets(
    event: PublicEvent,
    gold: GoldLabel,
    route: RouteSpec,
    schema_version: str,
    source: str = "routed",
) -> list[CorrectionPacket]:
    if route.decision != "update" or not route.valid:
        return []
    occurrence = route.occurrences[0] if route.occurrences else None
    window = route.window or (0, 23)
    occurrence_match = occurrence == gold.occurrence_id
    time_iou = window_iou(window, gold.window)
    packets = []
    for module in route.modules:
        module_match = module in gold.modules
        purity = (1.0 if module_match else 0.0) * (
            0.55 * (1.0 if occurrence_match else 0.0) + 0.45 * time_iou
        )
        oracle_match = module_match and occurrence_match and time_iou >= 0.999
        packet_id = f"{event.trace_id}:{module}:{occurrence or 'none'}:{window[0]}-{window[1]}"
        packets.append(
            CorrectionPacket(
                packet_id=packet_id,
                trace_id=event.trace_id,
                module=module,
                time_index=route.first_violation if route.first_violation is not None else window[1],
                occurrence_id=occurrence,
                skill=event.terminal_skill,
                input_ref=f"public://{event.trace_id}",
                supervision_target=route.target_schema,
                window=window,
                schema_version=schema_version,
                oracle_match=oracle_match,
                purity=purity,
                source=source,
            )
        )
    return packets


@dataclass
class LearnerState:
    method: str
    fold: int
    stream_seed: int
    module_ability: dict[str, float] = field(
        default_factory=lambda: {module: 0.45 for module in MODULES}
    )
    stratum_ability: dict[str, float] = field(
        default_factory=lambda: {"ordinary": 0.45, "cross_skill": 0.42, "repeated": 0.42}
    )
    source_memory: dict[int, float] = field(default_factory=dict)
    optimizer_steps: dict[str, int] = field(
        default_factory=lambda: {module: 0 for module in MODULES}
    )
    harmful_updates: int = 0
    correct_updates: int = 0
    replay_updates: int = 0

    @classmethod
    def initialize(cls, method: str, fold: int, stream_seed: int, source_tasks: Iterable[int]):
        state = cls(method=method, fold=fold, stream_seed=stream_seed)
        state.source_memory = {int(task): 0.72 for task in source_tasks}
        return state

    def apply_packet(
        self,
        packet: CorrectionPacket,
        event: PublicEvent,
        learning_rate: float,
        harm_rate: float,
    ) -> float:
        module = packet.module
        self.optimizer_steps[module] += 1
        if packet.oracle_match:
            delta = learning_rate * (0.98 - self.module_ability[module])
            self.module_ability[module] = min(0.98, self.module_ability[module] + delta)
            stratum = "cross_skill" if event.cross_skill else "repeated" if event.repeated_occurrence else "ordinary"
            stratum_delta = learning_rate * (0.98 - self.stratum_ability[stratum])
            self.stratum_ability[stratum] = min(0.98, self.stratum_ability[stratum] + stratum_delta)
            if event.task_id in self.source_memory:
                self.source_memory[event.task_id] = min(
                    0.92, self.source_memory[event.task_id] + learning_rate * 0.08
                )
            self.correct_updates += 1
            return packet.purity

        damage = harm_rate * (1.0 - 0.35 * packet.purity)
        self.module_ability[module] = max(0.05, self.module_ability[module] - damage)
        stratum = "cross_skill" if event.cross_skill else "repeated" if event.repeated_occurrence else "ordinary"
        self.stratum_ability[stratum] = max(0.05, self.stratum_ability[stratum] - damage * 0.7)
        for task in self.source_memory:
            self.source_memory[task] = max(0.2, self.source_memory[task] - damage * 0.22)
        self.harmful_updates += 1
        return -1.0 + packet.purity

    def apply_replay(self, module: str, rate: float) -> None:
        self.optimizer_steps[module] += 1
        self.module_ability[module] += rate * (0.45 - self.module_ability[module])
        for task in self.source_memory:
            self.source_memory[task] += rate * (0.72 - self.source_memory[task])
        self.replay_updates += 1

    def heldout_probability(
        self, module: str, heldout_task: int, cross_skill: bool, repeated: bool
    ) -> float:
        strata = [self.stratum_ability["ordinary"]]
        if cross_skill:
            strata.append(self.stratum_ability["cross_skill"])
        if repeated:
            strata.append(self.stratum_ability["repeated"])
        latent = 0.72 * self.module_ability[module] + 0.28 * mean(strata)
        task_offset = {1: -0.015, 4: 0.0, 6: 0.012, 7: -0.005}[heldout_task]
        return max(0.02, min(0.98, 0.18 + 0.72 * latent + task_offset))

    def source_probability(self, task_id: int, module: str) -> float:
        latent = 0.40 * self.module_ability[module] + 0.60 * self.source_memory[task_id]
        return max(0.02, min(0.98, 0.18 + 0.72 * latent))

    def checkpoint_hash(self) -> str:
        payload = {
            "method": self.method,
            "fold": self.fold,
            "stream_seed": self.stream_seed,
            "module_ability": self.module_ability,
            "stratum_ability": self.stratum_ability,
            "source_memory": self.source_memory,
            "optimizer_steps": self.optimizer_steps,
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_matched_update(
    *,
    state: LearnerState,
    routed: list[tuple[CorrectionPacket, PublicEvent]],
    quota: int,
    learning_rate: float,
    harm_rate: float,
    replay_rate: float,
) -> dict[str, object]:
    by_module: dict[str, list[tuple[CorrectionPacket, PublicEvent]]] = {
        module: [] for module in MODULES
    }
    for packet, event in routed:
        by_module[packet.module].append((packet, event))
    gradient_cosines: list[float] = []
    used_packet_ids: list[str] = []
    replay_counts: dict[str, int] = {}
    dropped_counts: dict[str, int] = {}
    for module in MODULES:
        selected = by_module[module][:quota]
        dropped_counts[module] = max(0, len(by_module[module]) - quota)
        for packet, event in selected:
            gradient_cosines.append(state.apply_packet(packet, event, learning_rate, harm_rate))
            used_packet_ids.append(packet.packet_id)
        replay_count = quota - len(selected)
        replay_counts[module] = replay_count
        for _ in range(replay_count):
            state.apply_replay(module, replay_rate)
    return {
        "used_packet_ids": used_packet_ids,
        "replay_counts": replay_counts,
        "dropped_counts": dropped_counts,
        "optimizer_steps_this_round": quota * len(MODULES),
        "mean_gradient_cosine": mean(gradient_cosines),
    }


def evaluate_state(
    *,
    state: LearnerState,
    seed: int,
    heldout_task: int,
    checkpoint: int,
    source_tasks: list[int],
) -> list[EvaluationOutcome]:
    outcomes: list[EvaluationOutcome] = []
    for episode_id in range(4):
        module = MODULES[episode_id]
        cross_skill = episode_id in {0, 2}
        repeated = episode_id in {1, 2}
        probability = state.heldout_probability(module, heldout_task, cross_skill, repeated)
        uniform = stable_uniform(
            seed,
            state.fold,
            state.stream_seed,
            episode_id,
            "heldout-paired",
        )
        outcomes.append(
            EvaluationOutcome(
                method=state.method,
                fold=state.fold,
                heldout_task=heldout_task,
                stream_seed=state.stream_seed,
                checkpoint=checkpoint,
                episode_id=episode_id,
                success=uniform < probability,
                success_probability=probability,
                cross_skill=cross_skill,
                repeated_occurrence=repeated,
                source_task=False,
            )
        )
    for episode_id in range(4):
        module = MODULES[episode_id]
        task = source_tasks[episode_id % len(source_tasks)]
        probability = state.source_probability(task, module)
        uniform = stable_uniform(
            seed,
            state.fold,
            state.stream_seed,
            episode_id,
            "source-paired",
        )
        outcomes.append(
            EvaluationOutcome(
                method=state.method,
                fold=state.fold,
                heldout_task=heldout_task,
                stream_seed=state.stream_seed,
                checkpoint=checkpoint,
                episode_id=episode_id,
                success=uniform < probability,
                success_probability=probability,
                cross_skill=episode_id in {0, 2},
                repeated_occurrence=episode_id in {1, 2},
                source_task=True,
            )
        )
    return outcomes
