from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Iterable, Mapping, Sequence

from .learning import instantiate_packets, window_iou
from .routers import CategoricalNaiveBayes
from .schema import EvaluationOutcome, ROUTE_CLASSES
from .util import mean, percentile, safe_div


def macro_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    scores = []
    for label in ROUTE_CLASSES:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        scores.append(safe_div(2 * precision * recall, precision + recall))
    return mean(scores)


def score_routes(method: str, records, schema_version: str) -> dict[str, object]:
    gold_classes: list[str] = []
    predicted_classes: list[str] = []
    occurrence_hits: list[bool] = []
    first_hits: list[bool] = []
    window_scores: list[float] = []
    packet_purities: list[float] = []
    exogenous = 0
    exogenous_updates = 0
    endogenous = 0
    correct_updates = 0
    predicted_updates = 0
    correct_predicted_updates = 0
    no_update_tp = no_update_fp = no_update_fn = 0
    abstentions = 0
    selective_errors = 0
    selective_count = 0
    invalid = 0
    for event, gold, route in records:
        gold_classes.append(gold.route_class)
        predicted_classes.append(route.predicted_class)
        invalid += not route.valid
        if route.decision == "abstain":
            abstentions += 1
        else:
            selective_count += 1
            selective_errors += route.predicted_class != gold.route_class
        if gold.route_class == "no_update":
            exogenous += 1
            exogenous_updates += route.decision == "update"
        if gold.decision == "update":
            endogenous += 1
            module_correct = set(route.modules) == set(gold.modules)
            if route.decision == "update" and module_correct:
                correct_updates += 1
        if route.decision == "update":
            predicted_updates += 1
            if gold.decision == "update" and set(route.modules) == set(gold.modules):
                correct_predicted_updates += 1
        gold_no_update = gold.route_class == "no_update"
        predicted_no_update = route.decision == "no-update"
        no_update_tp += gold_no_update and predicted_no_update
        no_update_fp += not gold_no_update and predicted_no_update
        no_update_fn += gold_no_update and not predicted_no_update
        if gold.decision == "update":
            predicted_occurrence = route.occurrences[0] if route.occurrences else None
            occurrence_hits.append(predicted_occurrence == gold.occurrence_id)
            first_hits.append(route.first_violation == gold.first_violation)
            window_scores.append(window_iou(route.window, gold.window))
        packets = instantiate_packets(event, gold, route, schema_version)
        packet_purities.extend(packet.purity for packet in packets)
    update_precision = safe_div(correct_predicted_updates, predicted_updates)
    update_recall = safe_div(correct_updates, endogenous)
    return {
        "method": method,
        "events": len(records),
        "module_macro_f1": macro_f1(gold_classes, predicted_classes),
        "occurrence_accuracy": mean(occurrence_hits),
        "first_violation_accuracy": mean(first_hits),
        "window_iou": mean(window_scores),
        "packet_purity": mean(packet_purities),
        "fur": safe_div(exogenous_updates, exogenous),
        "cur": update_recall,
        "correct_update_f1": safe_div(2 * update_precision * update_recall, update_precision + update_recall),
        "no_update_precision": safe_div(no_update_tp, no_update_tp + no_update_fp),
        "no_update_recall": safe_div(no_update_tp, no_update_tp + no_update_fn),
        "abstention_coverage": safe_div(abstentions, len(records)),
        "selective_risk": safe_div(selective_errors, selective_count),
        "invalid_output_rate": safe_div(invalid, len(records)),
        "raw_exogenous": exogenous,
        "raw_exogenous_updates": exogenous_updates,
        "raw_endogenous": endogenous,
        "raw_correct_updates": correct_updates,
    }


def _balanced_accuracy(gold: Sequence[str], predicted: Sequence[str]) -> float:
    recalls = []
    for label in ROUTE_CLASSES:
        positives = sum(item == label for item in gold)
        hits = sum(g == label and p == label for g, p in zip(gold, predicted))
        recalls.append(safe_div(hits, positives))
    return mean(recalls)


def hardness_report(train, blind) -> dict[str, object]:
    # The one-feature probe is deliberately evaluated only on common episode-level
    # public facts, not method-specific persistent representations.
    feature_names = ("symptom", "result", "task_family", "observation_density")
    single_scores: dict[str, float] = {}
    for feature in feature_names:
        value_labels: dict[str, Counter[str]] = defaultdict(Counter)
        for record in train:
            value = record.public.features("episode_summary")[feature]
            value_labels[value][record.gold.route_class] += 1
        gold = []
        predicted = []
        fallback = Counter(item.gold.route_class for item in train).most_common(1)[0][0]
        for record in blind:
            value = record.public.features("episode_summary")[feature]
            counts = value_labels.get(value)
            label = counts.most_common(1)[0][0] if counts else fallback
            gold.append(record.gold.route_class)
            predicted.append(label)
        single_scores[feature] = _balanced_accuracy(gold, predicted)

    flat_probe = CategoricalNaiveBayes(alpha=1.0)
    local_features = ("symptom", "terminal_skill", "skill_contract", "terminal_state")
    flat_probe.fit(
        (
            {key: record.public.features("flat_trace")[key] for key in local_features},
            record.gold.route_class,
        )
        for record in train
    )
    gold = []
    predicted = []
    for record in blind:
        features = {key: record.public.features("flat_trace")[key] for key in local_features}
        probabilities = flat_probe.probabilities(features)
        gold.append(record.gold.route_class)
        predicted.append(max(probabilities, key=probabilities.get))
    flat_score = _balanced_accuracy(gold, predicted)
    matched = mean(record.public.matched_pair for record in blind)
    positives = [record for record in blind if record.gold.decision == "update"]
    editor_planner = [
        record for record in blind if record.gold.route_class in {"editor", "planner"}
    ]
    report = {
        "matched_pair_fraction": matched,
        "cross_skill_positive_fraction": mean(record.public.cross_skill for record in positives),
        "repeated_editor_planner_fraction": mean(
            record.public.repeated_occurrence for record in editor_planner
        ),
        "single_feature_balanced_accuracy": single_scores,
        "single_feature_max": max(single_scores.values()),
        "flat_local_probe_balanced_accuracy": flat_score,
    }
    report["passes"] = (
        report["matched_pair_fraction"] >= 0.25
        and report["cross_skill_positive_fraction"] >= 0.25
        and report["repeated_editor_planner_fraction"] >= 0.25
        and report["single_feature_max"] <= 0.80
        and report["flat_local_probe_balanced_accuracy"] <= 0.85
    )
    return report


def _rates_by_checkpoint(outcomes: Sequence[EvaluationOutcome], source: bool) -> dict[int, float]:
    grouped: dict[int, list[bool]] = defaultdict(list)
    for item in outcomes:
        if item.source_task == source:
            grouped[item.checkpoint].append(item.success)
    return {checkpoint: mean(values) for checkpoint, values in sorted(grouped.items())}


def normalized_auc(rates: Mapping[int, float]) -> float:
    points = sorted(rates.items())
    if len(points) < 2:
        return points[0][1] if points else 0.0
    area = 0.0
    for (left_x, left_y), (right_x, right_y) in zip(points, points[1:]):
        area += (right_x - left_x) * (left_y + right_y) / 2
    span = points[-1][0] - points[0][0]
    return area / span if span else points[-1][1]


def summarize_behavior(outcomes: Sequence[EvaluationOutcome]) -> list[dict[str, object]]:
    by_method: dict[str, list[EvaluationOutcome]] = defaultdict(list)
    for item in outcomes:
        by_method[item.method].append(item)
    rows = []
    for method, items in sorted(by_method.items()):
        heldout_rates = _rates_by_checkpoint(items, source=False)
        source_rates = _rates_by_checkpoint(items, source=True)
        final_checkpoint = max(heldout_rates)
        final_items = [
            item for item in items if not item.source_task and item.checkpoint == final_checkpoint
        ]
        rows.append(
            {
                "method": method,
                "heldout_auc": normalized_auc(heldout_rates),
                "final_heldout_success": heldout_rates[final_checkpoint],
                "source_retention_change": source_rates[final_checkpoint] - source_rates[min(source_rates)],
                "negative_transfer": max(0.0, source_rates[min(source_rates)] - source_rates[final_checkpoint]),
                "cross_skill_success": mean(item.success for item in final_items if item.cross_skill),
                "repeated_occurrence_success": mean(
                    item.success for item in final_items if item.repeated_occurrence
                ),
                "heldout_episode_count": sum(not item.source_task for item in items),
                "source_episode_count": sum(item.source_task for item in items),
                **{f"success_checkpoint_{key}": value for key, value in heldout_rates.items()},
            }
        )
    return rows


def _stream_metric(outcomes: Sequence[EvaluationOutcome], method: str, metric: str) -> dict[tuple[int, int], float]:
    grouped: dict[tuple[int, int], list[EvaluationOutcome]] = defaultdict(list)
    for item in outcomes:
        if item.method == method:
            grouped[(item.fold, item.stream_seed)].append(item)
    values = {}
    for key, items in grouped.items():
        if metric == "auc":
            values[key] = normalized_auc(_rates_by_checkpoint(items, source=False))
        elif metric == "final":
            final_checkpoint = max(item.checkpoint for item in items)
            values[key] = mean(
                item.success
                for item in items
                if not item.source_task and item.checkpoint == final_checkpoint
            )
        elif metric == "cross":
            final_checkpoint = max(item.checkpoint for item in items)
            values[key] = mean(
                item.success
                for item in items
                if not item.source_task and item.checkpoint == final_checkpoint and item.cross_skill
            )
        elif metric == "repeated":
            final_checkpoint = max(item.checkpoint for item in items)
            values[key] = mean(
                item.success
                for item in items
                if not item.source_task and item.checkpoint == final_checkpoint and item.repeated_occurrence
            )
        elif metric == "retention":
            source_rates = _rates_by_checkpoint(items, source=True)
            values[key] = source_rates[max(source_rates)] - source_rates[min(source_rates)]
        else:
            raise ValueError(metric)
    return values


def paired_bootstrap(
    outcomes: Sequence[EvaluationOutcome],
    left: str,
    right: str,
    metric: str,
    samples: int,
    seed: int,
) -> dict[str, float]:
    left_values = _stream_metric(outcomes, left, metric)
    right_values = _stream_metric(outcomes, right, metric)
    keys = sorted(set(left_values).intersection(right_values))
    differences = [left_values[key] - right_values[key] for key in keys]
    rng = random.Random(seed)
    boot = []
    for _ in range(samples):
        selected = [rng.choice(differences) for _ in differences]
        boot.append(mean(selected))
    return {
        "difference": mean(differences),
        "ci_lower": percentile(boot, 0.025),
        "ci_upper": percentile(boot, 0.975),
        "clusters": len(keys),
    }


def exact_mcnemar(outcomes: Sequence[EvaluationOutcome], left: str, right: str) -> dict[str, float]:
    def key(item: EvaluationOutcome):
        return (item.fold, item.stream_seed, item.checkpoint, item.episode_id, item.source_task)

    left_items = {
        key(item): item
        for item in outcomes
        if item.method == left and not item.source_task and item.checkpoint == 6
    }
    right_items = {
        key(item): item
        for item in outcomes
        if item.method == right and not item.source_task and item.checkpoint == 6
    }
    left_only = right_only = 0
    for item_key in set(left_items).intersection(right_items):
        left_success = left_items[item_key].success
        right_success = right_items[item_key].success
        left_only += left_success and not right_success
        right_only += right_success and not left_success
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(0, min(left_only, right_only) + 1))
        p_value = min(1.0, 2.0 * tail / (2**discordant))
    return {
        "left_only_success": left_only,
        "right_only_success": right_only,
        "discordant": discordant,
        "exact_p_value": p_value,
    }


def coverage_harm_curve(route_records, thresholds=(0.0, 0.35, 0.50, 0.65, 0.80, 0.90)):
    rows = []
    for threshold in thresholds:
        retained = []
        exogenous_updates = exogenous = correct = endogenous = 0
        for _event, gold, route in route_records:
            abstain = route.decision == "abstain" or (
                route.decision == "update" and route.confidence < threshold
            )
            retained.append(not abstain)
            if gold.route_class == "no_update":
                exogenous += 1
                exogenous_updates += route.decision == "update" and not abstain
            if gold.decision == "update":
                endogenous += 1
                correct += (
                    route.decision == "update"
                    and not abstain
                    and set(route.modules) == set(gold.modules)
                )
        coverage = mean(retained)
        cur = safe_div(correct, endogenous)
        harm = safe_div(exogenous_updates, exogenous)
        rows.append(
            {
                "threshold": threshold,
                "coverage": coverage,
                "harmful_update_rate": harm,
                "correct_update_recall": cur,
                "heldout_success_proxy": max(0.0, min(1.0, 0.48 + 0.24 * cur - 0.30 * harm)),
            }
        )
    return rows

