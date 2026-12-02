# Task State Management for Embodied Agents

This repository shares a focused part of **CoPE (Constraint-state Patch Editing)**, an existing research project. It includes the task-state engine, a small tabletop example, planning code from the repeated-interruption runtime, and a synthetic benchmark for failure routing and adaptation.

[![Animated task-state walkthrough](docs/assets/task-state-walkthrough.gif)](docs/assets/task-state-walkthrough.mp4)

**[Watch the 14-second video](docs/assets/task-state-walkthrough.mp4)** · Symbolic walkthrough of the runnable demo; no robot or model call.

## Project overview

Imagine a robot carrying a cup to a shelf. Midway through, a person asks it to use a cabinet instead. Then the cup slips out of view. The robot needs to remember the new destination, pause the affected step, and check where the cup is before continuing. CoPE stores each ongoing task as a named record and changes only the records touched by an event. Each record keeps its ID, who requested it, its priority, its current status, and the evidence behind it.

## Motivation and problem definition

The problem is to update the robot's task list after a new request, interruption, or failure while keeping unrelated tasks intact. A changed goal must replace the old goal without losing its history. A paused task needs a fresh check before it resumes. When an action fails, the agent should identify which specific attempt failed before choosing whether to update a model module.

## Core method

The state engine applies small edits called patches. Its operations can add a task, pause it, replace it, lower its priority, check it, resume it, or end it. Before accepting a patch, the engine checks the current state, the requester's authority, the task's history, and any required evidence. Either the whole patch is accepted or nothing changes. The engine keeps an event history so changes can be inspected or replayed. Resuming a paused task requires a recorded check.

The repeated-interruption code compiles accepted task records into planning problems while keeping task IDs and dependencies. The separate `cope_exp2` package generates a synthetic stream of failures, compares ways to locate the responsible attempt, and simulates targeted model updates under matched compute budgets.

![Architecture: event, local patch, validator, persistent ledger, and next action](docs/assets/architecture.svg)

## Key features

- Persistent commitments with stable identity, lifecycle, lineage, source, and evidence references.
- Provenance-aware updates and atomic rejection of invalid or stale patches.
- Local suspension and guarded restoration for selective recovery.
- Planning-problem compilation that keeps occurrence IDs, dependencies, and completed work from the original repeated-interruption runtime.
- Deterministic replay, serialization, and invariants.
- Synthetic occurrence-level failure routing and module/no-update adaptation comparisons.

## Quick start

Requires Python 3.11 or later. The demo and runtime have no third-party dependencies.

```bash
git clone https://github.com/puredict/embodied-task-state.git
cd embodied-task-state
python3 -m pip install -e .
python3 examples/task_state_demo.py
```

For a checkout without installing: `PYTHONPATH=src python3 examples/task_state_demo.py`.

## Runnable examples

The tabletop walkthrough starts with “place cup on shelf,” revises the destination to a cabinet, inserts “close cabinet,” suspends the revised goal when the cup position is uncertain, revalidates it from a new observation, and restores only that commitment. It prints each ledger revision and a **demo-only** serialized-byte comparison with a full state snapshot. That byte comparison is not the measured token result below.

![Six revisions in the runnable task-state demo](docs/assets/task-state-timeline.svg)

The synthetic Exp2 reference runner is separate and can write a full set of generated audit artifacts:

```bash
PYTHONPATH=src python3 -m cope_exp2 run --config config/exp2_reference.json --output artifacts/exp2-local
PYTHONPATH=src python3 -m cope_exp2 verify artifacts/exp2-local
```

It may take longer than the walkthrough. Its synthetic outcomes must not be conflated with the formal prospective result.

## Experimental results

### Controlled state scaling

In one controlled study, a model updated task lists with 4, 16, or 32 ongoing commitments. At 32 commitments, CoPE's small edits used **6,891 output tokens** in total across 36 calls. Rewriting the whole state used **191,787**. CoPE used **96.4% fewer output tokens**. CoPE produced the correct state in 36/36 cases; whole-state rewriting did so in 8/36 after a documented scoring correction. Two other small-edit methods scored 34/36 and 33/36, so this study does not show a clear advantage over every small-edit method. See [state_scaling.csv](results/state_scaling.csv) and [evidence notes](docs/EVIDENCE.md).

![Correct final states and aggregate output tokens for all four methods](docs/assets/state-scaling.svg)

### Prospective failure routing

The formal Exp2A/Exp2B audit tested **1,200 records** containing different kinds of task events. The methods committed their decisions before receiving the correction answers. In four planned comparisons, CoPE's routing score was **6.67–11.50 percentage points** higher than a coarse baseline. Exp2A asked whether the method found the right failed attempt. Exp2B asked whether it chose the right model module or chose no update. [All comparisons](results/routing_comparisons.csv), including ones with no gain, are listed. This result measures routing decisions; the formal run did not test whether the later model update improved task success.

![All ten failure-routing comparisons with paired confidence intervals](docs/assets/failure-routing.svg)

## Reproduction instructions

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest -q tests
python3 examples/task_state_demo.py
python3 scripts/check_reported_results.py
```

To regenerate the figures and video from the released tables and demo sequence:

```bash
python3 -m pip install -e '.[visuals]'
python3 scripts/render_visuals.py
```

The script checks the numbers in the released summary tables. Repeating the original model-call study requires its frozen prompts, provider access, and archived outputs. Repeating the formal routing analysis requires the original records, hidden answer labels, frozen predictors, and evaluator logs. This release includes summary tables rather than those underlying materials. The local synthetic runner creates new, separate data. [Evidence notes](docs/EVIDENCE.md) list the source files and exact limits.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/cope/` | Original typed persistent-state engine |
| `src/cope_repeated_v2/` | Original planning and protected-state modules from the repeated-interruption runtime |
| `src/cope_exp2/` | Synthetic failure routing and adaptation reference |
| `examples/task_state_demo.py` | CPU-only task-state walkthrough |
| `config/exp2_reference.json` | Synthetic benchmark configuration |
| `results/` | Curated aggregate tables, including all audited routing comparisons |
| `tests/` | State-engine and synthetic benchmark tests |
| `docs/EVIDENCE.md` | Source, metric, and reproducibility boundaries |
| `docs/assets/` | Figures, animated walkthrough, and MP4 video |
| `scripts/render_visuals.py` | Rebuilds visuals from released tables and demo steps |

## Limitations

The demo uses given observations and a simple checker. It does not see images or move a robot. The synthetic benchmark uses generated events. The model-call study tested whether long task lists stayed correct after an edit. The formal routing study tested which failure should receive credit or a model update. Some other persistent-state methods match CoPE on semantic or task-success measures.

## Provenance and license

This is a focused release from the existing CoPE research project by Jingsu Li. The code preserves CoPE terminology and original implementation structure. Experimental collaborators, infrastructure, model providers, and third-party robotics assets are not represented as original code in this repository. Only locally authored, dependency-free code and aggregate result extracts are included. See [evidence notes](docs/EVIDENCE.md) for the source inventory. Released code is under the [MIT License](LICENSE); this license does not cover external datasets, model weights, or robotics assets.
