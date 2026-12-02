from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from .schema import GoldLabel, MODULES, PublicEvent, ROUTE_CLASSES, RouteSpec
from .util import mean


CLASS_MODULES: dict[str, tuple[str, ...]] = {
    "editor": ("editor",),
    "planner": ("planner",),
    "policy": ("policy",),
    "verifier": ("verifier",),
    "multi_module": ("planner", "policy"),
    "no_update": (),
    "abstain": (),
}

METHOD_REPRESENTATIONS = {
    "terminal_skill": "terminal_skill",
    "skill_contract": "skill_contract",
    "flat_trace": "flat_trace",
    "generic_persistent": "generic_persistent",
    "cope_typed": "cope_typed",
}

EXP2A_METHODS = {
    "episode_level": "episode_summary",
    "terminal_skill": "terminal_skill",
    "skill_contract": "skill_contract",
    "flat_trace": "flat_trace",
    "generic_persistent": "generic_persistent",
    "cope_typed": "cope_typed",
    "oracle": "oracle",
}

EXP2B_METHODS = {
    "episode_summary": "episode_summary",
    "terminal_skill": "terminal_skill",
    "skill_contract": "skill_contract",
    "flat_trace": "flat_trace",
    "generic_persistent": "generic_persistent",
    "cope_typed": "cope_typed",
    "oracle": "oracle",
}

EXP2C_METHODS = (
    "no_adaptation",
    "all_failure_episode",
    "advantage_filtered",
    "terminal_skill",
    "skill_contract",
    "flat_trace",
    "generic_persistent",
    "cope_typed",
    "oracle",
)


class CategoricalNaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self.vocabulary: dict[str, set[str]] = defaultdict(set)
        self.total = 0

    def fit(self, examples: Iterable[tuple[Mapping[str, str], str]]) -> None:
        for features, label in examples:
            self.total += 1
            self.class_counts[label] += 1
            for name, value in features.items():
                value = str(value)
                self.vocabulary[name].add(value)
                self.feature_counts[name][label][value] += 1

    def probabilities(self, features: Mapping[str, str]) -> dict[str, float]:
        if not self.total:
            raise RuntimeError("router was not fitted")
        logs: dict[str, float] = {}
        classes = tuple(ROUTE_CLASSES)
        for label in classes:
            class_count = self.class_counts[label]
            logp = math.log((class_count + self.alpha) / (self.total + self.alpha * len(classes)))
            for name, value in features.items():
                vocab_size = len(self.vocabulary.get(name, ())) + 1
                count = self.feature_counts[name][label][str(value)]
                logp += math.log((count + self.alpha) / (class_count + self.alpha * vocab_size))
            logs[label] = logp
        max_log = max(logs.values())
        exps = {label: math.exp(value - max_log) for label, value in logs.items()}
        normalizer = sum(exps.values())
        return {label: value / normalizer for label, value in exps.items()}


def _macro_f1(gold: list[str], predicted: list[str]) -> float:
    scores = []
    for label in ROUTE_CLASSES:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return mean(scores)


def localize(event: PublicEvent, representation: str) -> tuple[tuple[str, ...], int, tuple[int, int]]:
    ids = tuple(item.occurrence_id for item in event.occurrences)
    if representation == "oracle":
        raise ValueError("oracle localization needs a GoldLabel")
    features = event.features(representation)
    if "occurrence_hint" in features and features["occurrence_hint"] in ids:
        occurrence = features["occurrence_hint"]
    elif representation == "episode_summary":
        occurrence = ids[0]
    elif representation == "terminal_skill":
        matching = [item.occurrence_id for item in event.occurrences if item.skill == event.terminal_skill]
        occurrence = matching[0] if matching else ids[-1]
    else:
        occurrence = ids[1]

    if "violation_hint" in features:
        first = int(features["violation_hint"])
    elif representation == "episode_summary":
        first = 23
    elif representation == "terminal_skill":
        first = 19
    else:
        first = 15
    radius = int(features.get("window_radius", "3"))
    if representation == "episode_summary":
        window = (0, 23)
    elif representation == "terminal_skill":
        window = (max(0, first - 2), 23)
    else:
        window = (max(0, first - radius), min(23, first + radius))
    return (occurrence,), first, window


@dataclass
class LearnedRouter:
    representation: str
    model: CategoricalNaiveBayes
    threshold: float
    validation_macro_f1: float

    def classify(self, event: PublicEvent) -> tuple[str, float]:
        probabilities = self.model.probabilities(event.features(self.representation))
        predicted = max(probabilities, key=probabilities.get)
        confidence = probabilities[predicted]
        if predicted not in {"no_update", "abstain"} and confidence < self.threshold:
            predicted = "abstain"
        return predicted, confidence

    def route(self, event: PublicEvent) -> RouteSpec:
        predicted, confidence = self.classify(event)
        modules = CLASS_MODULES[predicted]
        if predicted == "no_update":
            decision = "no-update"
        elif predicted == "abstain":
            decision = "abstain"
        else:
            decision = "update"
        occurrences: tuple[str, ...] = ()
        first = None
        window = None
        if decision == "update":
            occurrences, first, window = localize(event, self.representation)
        target = f"{'+'.join(modules)}_target_v1" if modules else "none"
        return RouteSpec(
            modules=modules,
            occurrences=occurrences,
            first_violation=first,
            window=window,
            target_schema=target,
            decision=decision,
            confidence=confidence,
            predicted_class=predicted,
        ).validate(event)


def fit_router(representation: str, train, validation) -> LearnedRouter:
    model = CategoricalNaiveBayes(alpha=1.0)
    model.fit((record.public.features(representation), record.gold.route_class) for record in train)
    thresholds = (0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
    gold = [record.gold.route_class for record in validation]
    candidates: list[tuple[float, float]] = []
    for threshold in thresholds:
        predicted: list[str] = []
        for record in validation:
            probabilities = model.probabilities(record.public.features(representation))
            label = max(probabilities, key=probabilities.get)
            confidence = probabilities[label]
            if label not in {"no_update", "abstain"} and confidence < threshold:
                label = "abstain"
            predicted.append(label)
        score = _macro_f1(gold, predicted)
        candidates.append((score, threshold))
    score, threshold = max(candidates, key=lambda item: (item[0], -item[1]))
    return LearnedRouter(representation, model, threshold, score)


def fit_all_routers(train, validation) -> dict[str, LearnedRouter]:
    return {
        representation: fit_router(representation, train, validation)
        for representation in (
            "episode_summary",
            "terminal_skill",
            "skill_contract",
            "flat_trace",
            "generic_persistent",
            "cope_typed",
        )
    }


def oracle_route(event: PublicEvent, gold: GoldLabel) -> RouteSpec:
    occurrences = (gold.occurrence_id,) if gold.occurrence_id else ()
    return RouteSpec(
        modules=gold.modules,
        occurrences=occurrences,
        first_violation=gold.first_violation,
        window=gold.window,
        target_schema=gold.target_schema,
        decision=gold.decision,
        confidence=1.0,
        predicted_class=gold.route_class,
    ).validate(event)


SKILL_MODULE = {
    "navigate": "planner",
    "pick": "policy",
    "place": "policy",
    "open": "policy",
    "close": "policy",
    "inspect": "verifier",
    "organize": "editor",
}


def baseline_route(method: str, event: PublicEvent) -> RouteSpec:
    if method == "no_adaptation":
        return RouteSpec((), (), None, None, "none", "no-update", 1.0, "no_update").validate(event)
    module = SKILL_MODULE[event.terminal_skill]
    occurrences, first, window = localize(event, "episode_summary")
    if method == "all_failure_episode":
        return RouteSpec(
            (module,), occurrences, first, window, f"{module}_target_v1", "update", 0.5, module
        ).validate(event)
    if method == "advantage_filtered":
        flat = event.features("flat_trace")
        uncertain = flat.get("uncertain_evidence") == "True"
        external = flat.get("external_evidence") == "True"
        action = flat.get("action_precedes") == "True"
        if uncertain:
            return RouteSpec((), (), None, None, "none", "abstain", 0.55, "abstain").validate(event)
        if external and not action:
            return RouteSpec((), (), None, None, "none", "no-update", 0.6, "no_update").validate(event)
        occurrences, first, window = localize(event, "flat_trace")
        return RouteSpec(
            (module,), occurrences, first, window, f"{module}_target_v1", "update", 0.6, module
        ).validate(event)
    raise ValueError(f"unknown baseline: {method}")


def route_method(
    method: str,
    event: PublicEvent,
    gold: GoldLabel,
    routers: Mapping[str, LearnedRouter],
) -> RouteSpec:
    if method == "oracle":
        return oracle_route(event, gold)
    if method in {"no_adaptation", "all_failure_episode", "advantage_filtered"}:
        return baseline_route(method, event)
    return routers[METHOD_REPRESENTATIONS[method]].route(event)


def oracle_module_with_localizer(
    event: PublicEvent, gold: GoldLabel, representation: str
) -> RouteSpec:
    if gold.decision != "update":
        return oracle_route(event, gold)
    if representation == "oracle":
        return oracle_route(event, gold)
    occurrences, first, window = localize(event, representation)
    return RouteSpec(
        modules=gold.modules,
        occurrences=occurrences,
        first_violation=first,
        window=window,
        target_schema=gold.target_schema,
        decision="update",
        confidence=1.0,
        predicted_class=gold.route_class,
    ).validate(event)


def standardized_packet_route(
    event: PublicEvent, gold: GoldLabel, route: RouteSpec
) -> RouteSpec:
    """Exp2B: preserve selected module/decision but Oracle-localize packet content."""
    if route.decision != "update":
        return route
    return RouteSpec(
        modules=route.modules,
        occurrences=(gold.occurrence_id,) if gold.occurrence_id else (),
        first_violation=gold.first_violation,
        window=gold.window,
        target_schema=f"{'+'.join(route.modules)}_target_v1",
        decision="update",
        confidence=route.confidence,
        predicted_class=route.predicted_class,
    ).validate(event)

