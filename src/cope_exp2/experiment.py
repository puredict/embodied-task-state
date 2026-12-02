from __future__ import annotations

import json
import os
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .generator import generate_failure_stream, generate_router_corpus, validate_stream
from .learning import LearnerState, compute_matched_update, evaluate_state, instantiate_packets
from .metrics import (
    coverage_harm_curve,
    exact_mcnemar,
    hardness_report,
    paired_bootstrap,
    score_routes,
    summarize_behavior,
)
from .routers import (
    EXP2A_METHODS,
    EXP2B_METHODS,
    EXP2C_METHODS,
    fit_all_routers,
    oracle_module_with_localizer,
    oracle_route,
    standardized_packet_route,
)
from .schema import EvaluationOutcome, MODULES
from .util import canonical_json, jsonable, mean, sha256_bytes, sha256_file, stable_uniform, write_csv, write_json, write_jsonl_gz


REQUIRED_ARTIFACTS = (
    "manifest.json",
    "router_fits.json",
    "hardness_report.json",
    "stream_validation.json",
    "exp2a_metrics.csv",
    "exp2b_metrics.csv",
    "exp2c_router_metrics.csv",
    "exp2c_behavior.csv",
    "coverage_harm.csv",
    "comparisons.json",
    "claim_gate.json",
    "closed_loop.csv",
    "routes.jsonl.gz",
    "packets.jsonl.gz",
    "checkpoints.jsonl.gz",
    "evaluations.jsonl.gz",
    "report.md",
)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text())
    if config.get("mode") != "synthetic_reference":
        raise ValueError("this implementation only accepts mode=synthetic_reference")
    if sum(config["cause_counts"].values()) != config["events_per_round"]:
        raise ValueError("cause counts do not sum to events_per_round")
    if sorted(config["tasks"]) != [1, 4, 6, 7]:
        raise ValueError("Experiment 2 tasks must be [1, 4, 6, 7]")
    return config


def _prepare_output(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)


def _source_hash(project_root: Path) -> str:
    digest_parts = []
    for path in sorted((project_root / "src" / "cope_exp2").glob("*.py")):
        digest_parts.append((str(path.relative_to(project_root)), sha256_file(path)))
    return sha256_bytes(canonical_json(digest_parts).encode("utf-8"))


def _route_log(method, event, gold, route, subexperiment):
    return {
        "subexperiment": subexperiment,
        "method": method,
        "trace_id": event.trace_id,
        "fold": event.fold,
        "stream_seed": event.stream_seed,
        "round": event.round_id,
        "public": {
            "task_id": event.task_id,
            "state_id": event.state_id,
            "symptom": event.symptom,
            "terminal_skill": event.terminal_skill,
            "skill_contract": event.skill_contract,
            "cross_skill": event.cross_skill,
            "repeated_occurrence": event.repeated_occurrence,
            "matched_pair": event.matched_pair,
        },
        "method_output": jsonable(route),
        "evaluator_only": {
            "route_class": gold.route_class,
            "modules": gold.modules,
            "occurrence_id": gold.occurrence_id,
            "first_violation": gold.first_violation,
            "window": gold.window,
        },
    }


def _checkpoint_log(state: LearnerState, checkpoint: int, update_summary: dict | None):
    return {
        "method": state.method,
        "fold": state.fold,
        "stream_seed": state.stream_seed,
        "checkpoint": checkpoint,
        "checkpoint_hash": state.checkpoint_hash(),
        "module_ability": dict(state.module_ability),
        "stratum_ability": dict(state.stratum_ability),
        "source_memory": dict(state.source_memory),
        "optimizer_steps": dict(state.optimizer_steps),
        "correct_updates": state.correct_updates,
        "harmful_updates": state.harmful_updates,
        "replay_updates": state.replay_updates,
        "update_summary": update_summary,
    }


def _run_closed_loop(config: dict, fitted_by_fold: dict, streams_by_fold: dict) -> list[dict[str, object]]:
    raw: dict[str, list[dict[str, float]]] = defaultdict(list)
    seed = int(config["seed"])
    for fold, heldout_task in enumerate(config["tasks"]):
        routers = fitted_by_fold[fold]
        source_tasks = [task for task in config["tasks"] if task != heldout_task]
        for stream_seed in config["stream_seeds"]:
            round_one = streams_by_fold[(fold, stream_seed)][:60]
            for method in EXP2C_METHODS:
                from .routers import route_method

                state = LearnerState.initialize(method, fold, stream_seed, source_tasks)
                routed = []
                exogenous = exogenous_updates = 0
                round_one_success = []
                for record in round_one:
                    route = route_method(method, record.public, record.gold, routers)
                    packets = instantiate_packets(
                        record.public, record.gold, route, config["schema_version"], source="closed_loop"
                    )
                    routed.extend((packet, record.public) for packet in packets)
                    if record.gold.route_class == "no_update":
                        exogenous += 1
                        exogenous_updates += route.decision == "update"
                    module = record.gold.modules[0] if record.gold.modules else "policy"
                    probability = state.heldout_probability(
                        module, heldout_task, record.public.cross_skill, record.public.repeated_occurrence
                    )
                    round_one_success.append(
                        stable_uniform(seed, fold, stream_seed, record.public.event_index, "cl-r1")
                        < probability
                    )
                if method != "no_adaptation":
                    compute_matched_update(
                        state=state,
                        routed=routed,
                        quota=max(1, int(config["module_quota_per_round"]) // 2),
                        learning_rate=float(config["learning_rate"]),
                        harm_rate=float(config["harm_rate"]),
                        replay_rate=float(config["clean_replay_rate"]),
                    )
                round_two_success = []
                for episode_id in range(24):
                    module = MODULES[episode_id % len(MODULES)]
                    cross = episode_id % 4 in {0, 2}
                    repeated = episode_id % 4 in {1, 2}
                    probability = state.heldout_probability(module, heldout_task, cross, repeated)
                    round_two_success.append(
                        stable_uniform(seed, fold, stream_seed, episode_id, "cl-r2-paired")
                        < probability
                    )
                raw[method].append(
                    {
                        "round1_success": mean(round_one_success),
                        "round2_success": mean(round_two_success),
                        "fur": exogenous_updates / exogenous if exogenous else 0.0,
                    }
                )
    return [
        {
            "method": method,
            "streams": len(rows),
            "round1_success": mean(row["round1_success"] for row in rows),
            "round2_success": mean(row["round2_success"] for row in rows),
            "round2_minus_round1": mean(
                row["round2_success"] - row["round1_success"] for row in rows
            ),
            "exogenous_fur": mean(row["fur"] for row in rows),
        }
        for method, rows in sorted(raw.items())
    ]


def _build_claim_gate(config, route_metrics, behavior_rows, outcomes):
    behavior = {row["method"]: row for row in behavior_rows}
    routes = {row["method"]: row for row in route_metrics}
    nonpersistent_behavior = (
        "no_adaptation",
        "all_failure_episode",
        "advantage_filtered",
        "terminal_skill",
        "skill_contract",
        "flat_trace",
    )
    adaptive_nonpersistent = tuple(
        name for name in nonpersistent_behavior if name != "no_adaptation"
    )
    behavior_comparator = max(
        nonpersistent_behavior, key=lambda name: behavior[name]["heldout_auc"]
    )
    routing_comparator = max(
        adaptive_nonpersistent, key=lambda name: behavior[name]["heldout_auc"]
    )
    bootstrap_samples = int(config["bootstrap_samples"])
    seed = int(config["seed"])
    comparisons = {
        metric: paired_bootstrap(
            outcomes, "cope_typed", behavior_comparator, metric, bootstrap_samples, seed + index
        )
        for index, metric in enumerate(("auc", "final", "cross", "repeated", "retention"))
    }
    comparisons["generic_auc"] = paired_bootstrap(
        outcomes, "cope_typed", "generic_persistent", "auc", bootstrap_samples, seed + 101
    )
    comparisons["generic_final"] = paired_bootstrap(
        outcomes, "cope_typed", "generic_persistent", "final", bootstrap_samples, seed + 102
    )
    comparisons["mcnemar_final"] = exact_mcnemar(
        outcomes, "cope_typed", behavior_comparator
    )
    gate_config = config["claim_gate"]
    comparator_fur = float(routes[routing_comparator]["fur"])
    cope_fur = float(routes["cope_typed"]["fur"])
    fur_relative = (comparator_fur - cope_fur) / comparator_fur if comparator_fur else 0.0
    checks = {
        "auc_gain": comparisons["auc"]["difference"] * 100 >= gate_config["auc_gain_points"],
        "auc_ci_lower_positive": comparisons["auc"]["ci_lower"] > 0,
        "final_gain": comparisons["final"]["difference"] * 100 >= gate_config["final_gain_points"],
        "fur_absolute": cope_fur <= gate_config["fur_max"],
        "fur_relative": fur_relative >= gate_config["fur_relative_reduction"],
        "retention": behavior["cope_typed"]["source_retention_change"] * 100
        >= gate_config["retention_margin_points"],
        "cur_non_decrease": routes["cope_typed"]["cur"]
        >= routes[routing_comparator]["cur"],
        "cross_skill_gain": comparisons["cross"]["difference"] * 100
        >= gate_config["stratum_gain_points"],
        "repeated_gain": comparisons["repeated"]["difference"] * 100
        >= gate_config["stratum_gain_points"],
        "generic_auc_noninferior": comparisons["generic_auc"]["difference"] * 100
        >= gate_config["generic_noninferiority_margin_points"],
        "generic_final_noninferior": comparisons["generic_final"]["difference"] * 100
        >= gate_config["generic_noninferiority_margin_points"],
    }
    gate = {
        "scope": "synthetic reference only; never a paper-level empirical claim",
        "strongest_nonpersistent_behavior_comparator": behavior_comparator,
        "strongest_adaptive_nonpersistent_comparator": routing_comparator,
        "cope_fur": cope_fur,
        "comparator_fur": comparator_fur,
        "fur_relative_reduction": fur_relative,
        "checks": checks,
        "all_numeric_thresholds_pass": all(checks.values()),
        "scientific_claim_allowed": False,
        "scientific_claim_blocker": "No real environment, checkpoints, frozen real failures, or human-adjudicated gold were supplied.",
    }
    return comparisons, gate


def _report(config, exp2a, exp2b, route_metrics, behavior, gate, elapsed, counts):
    def pct(value):
        return f"{100 * float(value):.1f}%"

    behavior_map = {row["method"]: row for row in behavior}
    route_map = {row["method"]: row for row in route_metrics}
    behavior_comparator = gate["strongest_nonpersistent_behavior_comparator"]
    routing_comparator = gate["strongest_adaptive_nonpersistent_comparator"]
    cope_behavior = behavior_map["cope_typed"]
    cope_route = route_map["cope_typed"]
    lines = [
        "# CoPE Experiment 2 synthetic reference report",
        "",
        "> **Scope warning:** These results come from the repository's deterministic synthetic",
        "> reference simulator. They validate the protocol and implementation only; they are not",
        "> evidence for H2 on a real model, robot, or human-adjudicated benchmark.",
        "",
        "## Run summary",
        "",
        f"- Folds: 4; stream seeds: 3; rounds: 6; methods: {len(EXP2C_METHODS)}.",
        f"- Main failure events exposed per method: {counts['main_events_per_method']:,}.",
        f"- Held-out episodes per method: {counts['heldout_episodes_per_method']:,} (expected 240).",
        f"- Event-level route records: {counts['route_records']:,}; packet records: {counts['packet_records']:,}.",
        f"- Wall-clock runtime: {elapsed:.2f} seconds on {platform.platform()}.",
        "",
        "## Main synthetic outcomes",
        "",
        f"The strongest nonpersistent behavior comparator by held-out AUC was `{behavior_comparator}`;",
        f"the strongest adaptive nonpersistent routing comparator was `{routing_comparator}`. In this",
        f"simulator, CoPE achieved AUC {pct(cope_behavior['heldout_auc'])}, final success",
        f"{pct(cope_behavior['final_heldout_success'])}, FUR {pct(cope_route['fur'])}, and CUR",
        f"{pct(cope_route['cur'])}. The numeric gate pass flag was",
        f"`{gate['all_numeric_thresholds_pass']}`; the scientific-claim flag remains hard-coded",
        "to `false` because the required real assets are absent.",
        "",
        "## Factorized experiments",
        "",
        f"- Exp2A evaluated {len(exp2a)} credit-unit/localization methods on the blind split.",
        f"- Exp2B evaluated {len(exp2b)} module/no-update representations with Oracle-localized packets.",
        f"- Exp2C evaluated {len(route_metrics)} full systems with real mismatched synthetic updates.",
        "",
        "## Reuse boundary",
        "",
        "Replace the generator with real `PublicEvent`/sealed `GoldLabel` adapters and replace",
        "`LearnerState` with actual module checkpoints. The frozen manifests, routers, packet",
        "factory, compute matcher, metrics, paired statistics, and audit writers can remain.",
        "",
    ]
    return "\n".join(lines)


def run_experiment(config_path: Path, output: Path) -> dict[str, Any]:
    start = time.perf_counter()
    config = load_config(config_path)
    _prepare_output(output)
    project_root = config_path.resolve().parent.parent
    config_bytes = canonical_json(config).encode("utf-8")

    route_logs: list[dict] = []
    packet_logs: list[dict] = []
    checkpoint_logs: list[dict] = []
    outcomes: list[EvaluationOutcome] = []
    exp2a_records: dict[str, list] = defaultdict(list)
    exp2b_records: dict[str, list] = defaultdict(list)
    exp2c_records: dict[str, list] = defaultdict(list)
    router_fits: list[dict] = []
    hardness: list[dict] = []
    stream_validation: list[dict] = []
    fitted_by_fold = {}
    streams_by_fold = {}
    route_cost_units: CounterLike = defaultdict(int)

    for fold, heldout_task in enumerate(config["tasks"]):
        corpus = generate_router_corpus(config, fold, heldout_task)
        routers = fit_all_routers(corpus["train"], corpus["validation"])
        fitted_by_fold[fold] = routers
        for representation, router in routers.items():
            router_fits.append(
                {
                    "fold": fold,
                    "heldout_task": heldout_task,
                    "representation": representation,
                    "threshold": router.threshold,
                    "validation_macro_f1": router.validation_macro_f1,
                }
            )
        fold_hardness = hardness_report(corpus["train"], corpus["blind_test"])
        fold_hardness.update({"fold": fold, "heldout_task": heldout_task})
        hardness.append(fold_hardness)

        for record in corpus["blind_test"]:
            for method, representation in EXP2A_METHODS.items():
                route = oracle_module_with_localizer(record.public, record.gold, representation)
                exp2a_records[method].append((record.public, record.gold, route))
            for method, representation in EXP2B_METHODS.items():
                learned = oracle_route(record.public, record.gold) if representation == "oracle" else routers[representation].route(record.public)
                route = standardized_packet_route(record.public, record.gold, learned)
                exp2b_records[method].append((record.public, record.gold, route))

        for stream_seed in config["stream_seeds"]:
            stream = generate_failure_stream(config, fold, heldout_task, int(stream_seed))
            streams_by_fold[(fold, int(stream_seed))] = stream
            validation = validate_stream(config, stream)
            validation.update({"fold": fold, "heldout_task": heldout_task, "stream_seed": stream_seed})
            stream_validation.append(validation)
            if not validation["valid"]:
                raise RuntimeError(f"invalid generated stream: {validation}")
            source_tasks = [task for task in config["tasks"] if task != heldout_task]
            for method in EXP2C_METHODS:
                from .routers import route_method

                state = LearnerState.initialize(method, fold, int(stream_seed), source_tasks)
                checkpoint_logs.append(_checkpoint_log(state, 0, None))
                outcomes.extend(
                    evaluate_state(
                        state=state,
                        seed=int(config["seed"]),
                        heldout_task=heldout_task,
                        checkpoint=0,
                        source_tasks=source_tasks,
                    )
                )
                for round_id in range(1, int(config["rounds"]) + 1):
                    round_records = [item for item in stream if item.public.round_id == round_id]
                    routed_packets = []
                    for record in round_records:
                        route = route_method(method, record.public, record.gold, routers)
                        exp2c_records[method].append((record.public, record.gold, route))
                        route_logs.append(_route_log(method, record.public, record.gold, route, "Exp2C"))
                        representation = {
                            "terminal_skill": "terminal_skill",
                            "skill_contract": "skill_contract",
                            "flat_trace": "flat_trace",
                            "generic_persistent": "generic_persistent",
                            "cope_typed": "cope_typed",
                        }.get(method, "episode_summary")
                        route_cost_units[method] += len(record.public.features(representation))
                        packets = instantiate_packets(
                            record.public, record.gold, route, config["schema_version"]
                        )
                        for packet in packets:
                            packet_logs.append(
                                {
                                    "method": method,
                                    "fold": fold,
                                    "stream_seed": stream_seed,
                                    "round": round_id,
                                    **jsonable(packet),
                                }
                            )
                            routed_packets.append((packet, record.public))
                    update_summary = None
                    if method != "no_adaptation":
                        update_summary = compute_matched_update(
                            state=state,
                            routed=routed_packets,
                            quota=int(config["module_quota_per_round"]),
                            learning_rate=float(config["learning_rate"]),
                            harm_rate=float(config["harm_rate"]),
                            replay_rate=float(config["clean_replay_rate"]),
                        )
                    checkpoint_logs.append(_checkpoint_log(state, round_id, update_summary))
                    if round_id in config["evaluation_checkpoints"]:
                        outcomes.extend(
                            evaluate_state(
                                state=state,
                                seed=int(config["seed"]),
                                heldout_task=heldout_task,
                                checkpoint=round_id,
                                source_tasks=source_tasks,
                            )
                        )

    exp2a_metrics = [
        score_routes(method, records, config["schema_version"])
        for method, records in sorted(exp2a_records.items())
    ]
    exp2b_metrics = [
        score_routes(method, records, config["schema_version"])
        for method, records in sorted(exp2b_records.items())
    ]
    route_metrics = [
        score_routes(method, records, config["schema_version"])
        for method, records in sorted(exp2c_records.items())
    ]
    behavior = summarize_behavior(outcomes)
    comparisons, gate = _build_claim_gate(config, route_metrics, behavior, outcomes)
    coverage = coverage_harm_curve(exp2c_records["cope_typed"])
    closed_loop = _run_closed_loop(config, fitted_by_fold, streams_by_fold)

    route_count = write_jsonl_gz(output / "routes.jsonl.gz", route_logs)
    packet_count = write_jsonl_gz(output / "packets.jsonl.gz", packet_logs)
    write_jsonl_gz(output / "checkpoints.jsonl.gz", checkpoint_logs)
    write_jsonl_gz(output / "evaluations.jsonl.gz", outcomes)
    write_csv(output / "exp2a_metrics.csv", exp2a_metrics)
    write_csv(output / "exp2b_metrics.csv", exp2b_metrics)
    write_csv(output / "exp2c_router_metrics.csv", route_metrics)
    write_csv(output / "exp2c_behavior.csv", behavior)
    write_csv(output / "coverage_harm.csv", coverage)
    write_csv(output / "closed_loop.csv", closed_loop)
    write_json(output / "router_fits.json", router_fits)
    write_json(output / "hardness_report.json", hardness)
    write_json(output / "stream_validation.json", stream_validation)
    write_json(output / "comparisons.json", comparisons)
    write_json(output / "claim_gate.json", gate)

    heldout_per_method = sum(
        not item.source_task and item.method == "cope_typed" for item in outcomes
    )
    elapsed = time.perf_counter() - start
    counts = {
        "route_records": route_count,
        "packet_records": packet_count,
        "checkpoint_records": len(checkpoint_logs),
        "evaluation_records": len(outcomes),
        "heldout_episodes_per_method": heldout_per_method,
        "main_events_per_method": len(exp2c_records["cope_typed"]),
    }
    cost = {
        "wall_clock_seconds": elapsed,
        "route_feature_units": dict(sorted(route_cost_units.items())),
        "route_records": route_count,
        "packet_records": packet_count,
        "storage_bytes_before_checksums": sum(
            path.stat().st_size for path in output.iterdir() if path.is_file()
        ),
        "note": "Feature units are a deterministic token-cost proxy; wall time is machine-dependent.",
    }
    write_json(output / "costs.json", cost)
    report = _report(config, exp2a_metrics, exp2b_metrics, route_metrics, behavior, gate, elapsed, counts)
    (output / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        "status": "COMPLETE_SYNTHETIC_REFERENCE",
        "scientific_scope": "pipeline validation only",
        "schema_version": config["schema_version"],
        "config_sha256": sha256_bytes(config_bytes),
        "source_sha256": _source_hash(project_root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": config["seed"],
        "tasks": config["tasks"],
        "stream_seeds": config["stream_seeds"],
        "counts": counts,
        "all_streams_valid": all(item["valid"] for item in stream_validation),
        "all_hardness_gates_pass": all(item["passes"] for item in hardness),
        "numeric_claim_gate_pass": gate["all_numeric_thresholds_pass"],
        "scientific_claim_allowed": False,
    }
    write_json(output / "manifest.json", manifest)
    checksums = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name not in {"checksums.sha256", "SUCCESS"}:
            checksums.append(f"{sha256_file(path)}  {path.name}")
    (output / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    (output / "SUCCESS").write_text("COMPLETE_SYNTHETIC_REFERENCE\n", encoding="utf-8")
    # Make files read-only to discourage silent overwrite; the directory remains removable.
    for path in output.iterdir():
        if path.is_file():
            path.chmod(0o444)
    return manifest


def verify_run(output: Path) -> dict[str, Any]:
    errors = []
    if not output.is_dir():
        return {"valid": False, "errors": [f"missing run directory: {output}"]}
    for name in REQUIRED_ARTIFACTS:
        if not (output / name).is_file():
            errors.append(f"missing artifact: {name}")
    checksum_path = output / "checksums.sha256"
    if checksum_path.is_file():
        for line in checksum_path.read_text().splitlines():
            expected, name = line.split("  ", 1)
            path = output / name
            if not path.is_file():
                errors.append(f"checksummed file missing: {name}")
            elif sha256_file(path) != expected:
                errors.append(f"checksum mismatch: {name}")
    else:
        errors.append("missing checksums.sha256")
    manifest = {}
    if (output / "manifest.json").is_file():
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("status") != "COMPLETE_SYNTHETIC_REFERENCE":
            errors.append("manifest status is not complete")
        counts = manifest.get("counts", {})
        if counts.get("heldout_episodes_per_method") != 240:
            errors.append("held-out episode count per method is not 240")
        if counts.get("main_events_per_method") != 8640:
            errors.append("main event count per method is not 8,640")
        if not manifest.get("all_streams_valid"):
            errors.append("one or more frozen streams failed validation")
    return {"valid": not errors, "errors": errors, "manifest": manifest}


# Type alias kept local to avoid adding a third-party typing dependency.
CounterLike = dict[str, int]
