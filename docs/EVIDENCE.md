# Evidence, provenance, and reproduction boundary

## Code selection

The `cope` package is copied from the existing CoPE runtime repository's `cope/{__init__,errors,schema,operations,serialization,validator,recovery,replay,types}.py` at local commit `8a0fc9f`. These files implement persistent typed state, provenance fields, patch validation, atomic updates, guarded recovery, and replay. The selected `cope_repeated_v2` modules come from that repository's `cope_benchmark/repeated_v2/` directory and implement occurrence-aware state, protected projection, planning compilation, and a controlled symbolic backend. The source working tree had unrelated uncommitted runtime changes; this release does not copy them. `cope_exp2` comes from the local dependency-free synthetic reference implementation under `src/cope_exp2/`. The demo and this report are release-specific wrappers. No LIBERO, OpenVLA, model checkpoint, remote server artifact, paper draft, or reviewer file is distributed here.

The original local research directory had no root Git repository. Its separate runtime checkout had a Git history and was left untouched. The release has its own history.

## Controlled persistent-state scaling

Source records: `research/shared_envelope_scaling_2026-08-03/run_openrouter_v1/08_SCALING_RESULTS.csv` and `posthoc_semantic_audit_v1/00_ORDER_INSENSITIVE_RESCORE.csv` in the private local runtime archive. The release table `results/state_scaling.csv` combines only aggregate, non-identifying fields from those two files. The frozen protocol and report were `41_PERSISTENT_STATE_SCALING_PREREG.md` and `42_PERSISTENT_STATE_SCALING_RESULT.md` in the same archive.

- 108 common inputs: 36 matched transition programs at 4, 16, and 32 commitments; four arms and 432 assigned model calls.
- Arms: typed CoPE edit, neutral typed edit, compact transaction, complete semantic state regeneration (FSR). Same common input and trusted commit envelope; strict JSON schema, zero retries or repairs.
- Provider in the original run: OpenRouter `qwen/qwen3.5-flash-02-23`, temperature 0, reasoning disabled, seed 20260803, maximum 16,384 completion tokens per call. These are historical run settings, not requirements of this repository.
- Primary endpoint: first-pass semantic state correctness at 32 commitments, CoPE versus FSR, paired exact test. Corrected order-insensitive, duplicate-rejecting score: 36/36 versus 8/36; exact two-sided p = 7.45e-9.
- Secondary aggregate completion tokens: 6,891 versus 191,787 for 36 cases, computed reduction `(191787 - 6891) / 191787 = 96.407%`. This is **aggregate completion output**, not prompt tokens, total cost, latency, or an average per-call reduction.
- At 32 commitments, neutral typed and compact transaction scored 34/36 and 33/36. CoPE's small margins over these strong sparse controls were not statistically decisive. The 36 semantic transition families had been audited before; the new factor was state size.
- The original strict array-order scorer gave FSR 7/36 at size 32. A post-run audit correctly treated stable-ID arrays as order-insensitive, raising FSR to 8/36. Raw responses were retained unchanged.

The original prompt corpus, raw model responses, and provider access are absent here. This table and the checker reproduce arithmetic, not model outputs or the paired test. The experiment measures representation fidelity, not robot success.

The state-scaling SVG reads only `results/state_scaling.csv`; plotted values are the released aggregate counts and token totals.

## Prospective failure routing (formal Exp2A/Exp2B)

Source records: local `exp2_formal/formal_exp2ab_v4/FORMAL_RESULT_SUMMARY.md` and `remote_public_run/evaluator/{EXP2A_RESULTS_V7.json,EXP2B_RESULTS_V7.json,FORMAL_RESULT_RECEIPT.json,POSITIVE_RESULT_RECEIPT.json}`. The release `results/routing_comparisons.csv` contains **all ten comparator rows**, including null and negative results, extracted from the two final V7 audits. It contains no individual public record or sealed label.

- 1,200 prospective mixed-event records, 300 in each of four folds; 24 frozen predictors (six methods by four folds).
- 7,200 committed non-Oracle routes in each of Exp2A and Exp2B, 14,400 total. Routes were committed before correction information was available. Oracle carriers were evaluator-derived and excluded from the non-Oracle count.
- Exp2A primary metric: *joint credit accuracy*, requiring the correct credit unit for a record. Positive comparisons: typed CoPE versus all-failure episode +6.67 percentage points (paired 95% CI [1.25, 12.17]) and versus terminal skill +7.17 [4.17, 10.25].
- Exp2B primary metric: *exact module/decision accuracy*, requiring the correct module or no-update decision. Positive comparisons: typed CoPE versus all-failure episode +11.50 points [6.92, 16.25] and versus flat trace +10.25 [7.42, 13.25].
- Intervals are paired 10,000-sample bootstrap intervals across four folds; reported p values are Holm-adjusted exact paired tests. The positive-result receipt limits the claim to these four comparisons.
- Recovery disclosures in the source summary include a corpus split-enum fix, exclusion of evaluator-only Oracle carriers from a non-Oracle count gate, and a null-localization branch fix. The post-unseal V5 chain was disqualified; the final V7 package retains prior committed routes and full negative/null audit results.
- Exp2C, the formal continual-adaptation component, was **not started** in this formal run. No post-update VLA behavior improvement follows from these routing results.

Individual records, sealed gold labels, frozen predictor artifacts, and full evaluator chain are not distributed. Thus independent recomputation of paired intervals and exact p values is unavailable in this release. The local `cope_exp2` runner is a deterministic **synthetic reference** with different data and cannot reproduce these formal numbers. Its historical claim gate explicitly forbids treating synthetic outcomes as paper-level evidence.

The failure-routing SVG shows all ten rows from `results/routing_comparisons.csv`, including negative and null comparisons. Its interval bars are the reported intervals, not recalculated intervals.

## Other embodied evidence

The broader private CoPE archive contains LIBERO/OpenVLA integration pilots and simulator studies. Those scripts and assets have external runtime dependencies and unresolved release/attribution boundaries, so this curated repository does not distribute or claim to reproduce them. This repository's validated runnable surface is the task-state engine and synthetic reference runner.

The released MP4 and GIF are original symbolic animations of `examples/task_state_demo.py`. They show ledger revisions, not footage from a robot or simulator. The architecture and timeline figures are explanatory drawings. Run `python3 scripts/render_visuals.py` after installing the optional `visuals` dependencies to rebuild them.

## Release checks

The release was assembled from an explicit file allowlist. It omits original raw archives, private credentials, paper/review material, external datasets, and third-party robotics code. Automated scans and local tests are reported in the release handoff; a public reader should still inspect commit history and the license before reuse.
