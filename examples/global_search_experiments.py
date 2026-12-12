"""Reproducible quality/budget experiments for the global FSM search.

The report records raw seed-level results as well as aggregates. Search time is
reported separately from time inside proof checks. The scaling ladder is an
optional stress test and deliberately uses local proposals at one fixed budget
for all three sizes.

Example:

    PYTHONPATH=src python examples/global_search_experiments.py \
      --benchmark four-stage-identity-pipeline --seeds 0,1,2 --budget 80 \
      --multi-starts 4 --scaling --scaling-budget 2 --output /tmp/stage5.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Callable

from global_benchmarks import Benchmark, all_benchmarks
from zxc import (
    AutomatonIR,
    AutomatonState,
    GlobalCostModel,
    GlobalSearchResult,
    GlobalSearchStep,
    IRInstruction,
    Immediate,
    Register,
    Transition,
    mini_bitvector_isa,
    optimize_automaton_global,
)
from zxc.block_optimizer import optimize_automaton_blocks
from zxc.global_machine import verify_automaton_candidate


@dataclass(frozen=True, slots=True)
class Strategy:
    name: str
    global_probability: float
    temperature_schedule: str = "constant"
    starts: int = 1
    initial_temperature: float = 0.25
    final_temperature: float | None = None


_COMPARISON_STRATEGIES = (
    Strategy("local-only", global_probability=0.0),
    Strategy("guided-only", global_probability=1.0),
    Strategy("mixed-constant", global_probability=0.35),
    Strategy(
        "mixed-linear-cooling",
        global_probability=0.35,
        temperature_schedule="linear",
        final_temperature=0.025,
    ),
    Strategy(
        "mixed-geometric-cooling",
        global_probability=0.35,
        temperature_schedule="geometric",
        final_temperature=0.025,
    ),
)


def _parse_seeds(raw: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("provide at least one seed")
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds must be unique")
    return seeds


def _runtime_metadata() -> dict[str, Any]:
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # pragma: no cover - platform dependent
        affinity = None
    processor = platform.processor() or None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                processor = line.partition(":")[2].strip() or processor
                break
    except OSError:  # pragma: no cover - non-Linux platform
        pass
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": processor,
        "logical_cpu_count": os.cpu_count(),
        "process_cpu_affinity": affinity,
    }


def _event_record(step: GlobalSearchStep) -> dict[str, Any]:
    return {
        "iteration": step.iteration,
        "proposal_kind": step.proposal_kind,
        "outcome": step.outcome,
        "proof_status": (
            step.verification.status.value if step.verification is not None else None
        ),
        "candidate_cost": step.candidate_cost,
        "acceptance_probability": step.acceptance_probability,
        "current_cost": step.current_cost,
        "best_cost": step.best_cost,
        "temperature": step.temperature,
        "is_new_best": step.is_new_best,
        "detail": step.detail,
        "changes": list(step.changes),
    }


def _result_record(
    result: GlobalSearchResult,
    *,
    seed: int,
    trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "seed": seed,
        "initial_cost": result.initial_cost,
        "best_cost": result.best_cost,
        "final_cost": result.final_cost,
        "improvement": result.initial_cost - result.best_cost,
        "proposals": result.proposals,
        "candidate_verification_attempts": result.candidate_verification_attempts,
        "verified_candidates": result.verified_candidates,
        "candidate_proof_fraction": result.candidate_proof_fraction,
        "accepted_moves": result.accepted_moves,
        "initial_proof_status": result.initial_verification.status.value,
        "best_proof_status": result.best_verification.status.value,
        "cfg_simplification_applied": result.cfg_simplification_applied,
        "states_removed": result.states_removed,
        "transition_rows_removed": result.transition_rows_removed,
        "guards_removed": result.guards_removed,
        "cfg_shape_proposals": result.cfg_shape_proposals,
        "cfg_shape_verification_attempts": result.cfg_shape_verification_attempts,
        "cfg_shape_verified_candidates": result.cfg_shape_verified_candidates,
        "cfg_shape_improvements": result.cfg_shape_improvements,
        "cfg_shape_applied": result.cfg_shape_applied,
        "cfg_shape_move": result.cfg_shape_move,
        "cfg_shape_rows_added": result.cfg_shape_rows_added,
        "cfg_shape_rows_removed": result.cfg_shape_rows_removed,
        "cfg_shape_rows_reordered": result.cfg_shape_rows_reordered,
        "state_transform_proposals": result.state_transform_proposals,
        "state_transform_verification_attempts": result.state_transform_verification_attempts,
        "state_transform_verified_candidates": result.state_transform_verified_candidates,
        "state_transform_improvements": result.state_transform_improvements,
        "state_transform_applied": result.state_transform_applied,
        "state_transform_move": result.state_transform_move,
        "state_transform_states_added": result.state_transform_states_added,
        "state_transform_states_removed": result.state_transform_states_removed,
        "state_synthesis_proposals": result.state_synthesis_proposals,
        "state_synthesis_verification_attempts": result.state_synthesis_verification_attempts,
        "state_synthesis_verified_candidates": result.state_synthesis_verified_candidates,
        "state_synthesis_improvements": result.state_synthesis_improvements,
        "state_synthesis_applied": result.state_synthesis_applied,
        "state_synthesis_move": result.state_synthesis_move,
        "state_synthesis_states_added": result.state_synthesis_states_added,
        "state_specialization_proposals": result.state_specialization_proposals,
        "state_specialization_verification_attempts": (
            result.state_specialization_verification_attempts
        ),
        "state_specialization_verified_candidates": result.state_specialization_verified_candidates,
        "state_specialization_improvements": result.state_specialization_improvements,
        "state_specialization_applied": result.state_specialization_applied,
        "state_specialization_move": result.state_specialization_move,
        "state_specialization_states_added": result.state_specialization_states_added,
        "verification_step_cache_enabled": result.verification_step_cache_enabled,
        "verification_step_cache_hits": result.verification_step_cache_hits,
        "verification_step_cache_misses": result.verification_step_cache_misses,
        "verification_step_cache_evictions": result.verification_step_cache_evictions,
        "verification_step_cache_entries": result.verification_step_cache_entries,
        "verification_trace_cache_enabled": result.verification_trace_cache_enabled,
        "verification_trace_cache_hits": result.verification_trace_cache_hits,
        "verification_trace_cache_misses": result.verification_trace_cache_misses,
        "verification_trace_cache_invalidations": result.verification_trace_cache_invalidations,
        "verification_trace_cache_evictions": result.verification_trace_cache_evictions,
        "verification_trace_cache_entries": result.verification_trace_cache_entries,
        "simplification_proof_status": (
            result.simplification_verification.status.value
            if result.simplification_verification is not None
            else None
        ),
        "verification_attempts_including_seed": result.verification_attempts,
        "search_time_seconds": result.search_time_seconds,
        "verification_time_seconds": result.verification_time_seconds,
        "total_time_seconds": result.total_time_seconds,
    }
    if trace is not None:
        record["trace"] = trace
    return record


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    costs = [float(record["best_cost"]) for record in records]
    improvements = [float(record["improvement"]) for record in records]
    search_times = [float(record["search_time_seconds"]) for record in records]
    proof_times = [float(record["verification_time_seconds"]) for record in records]
    total_times = [float(record["total_time_seconds"]) for record in records]
    total_proposals = sum(int(record["proposals"]) for record in records)
    proof_attempts = sum(
        int(record["candidate_verification_attempts"]) for record in records
    )
    verified = sum(int(record["verified_candidates"]) for record in records)
    return {
        "seed_runs": len(records),
        "best_cost": {
            "mean": statistics.fmean(costs),
            "median": statistics.median(costs),
            "population_stddev": statistics.pstdev(costs),
            "min": min(costs),
            "max": max(costs),
        },
        "improvement": {
            "mean": statistics.fmean(improvements),
            "population_stddev": statistics.pstdev(improvements),
            "min": min(improvements),
            "max": max(improvements),
        },
        "search_time_seconds_mean": statistics.fmean(search_times),
        "verification_time_seconds_mean": statistics.fmean(proof_times),
        "total_time_seconds_mean": statistics.fmean(total_times),
        "proposals_total": total_proposals,
        "candidate_verification_attempts_total": proof_attempts,
        "verified_candidates_total": verified,
        "candidate_proof_fraction": verified / proof_attempts if proof_attempts else 0.0,
    }


def _run_global(
    benchmark: Benchmark,
    strategy: Strategy,
    *,
    seed: int,
    iterations: int,
    trace_mode: str,
) -> dict[str, Any]:
    trace: list[dict[str, Any]] | None = [] if trace_mode != "none" else None
    on_step: Callable[[GlobalSearchStep], None] | None = None
    on_best: Callable[[GlobalSearchStep], None] | None = None
    if trace is not None:
        if trace_mode == "full":
            on_step = lambda step: trace.append(_event_record(step))
        elif trace_mode == "best":
            on_best = lambda step: trace.append(_event_record(step))
        else:
            raise ValueError(f"unknown trace mode {trace_mode!r}")

    result = optimize_automaton_global(
        benchmark.ir,
        mini_bitvector_isa(benchmark.ir.width),
        extra_params=benchmark.extra_params,
        extra_instruction_slots=benchmark.extra_instruction_slots,
        iterations=iterations,
        gradient_steps=benchmark.gradient_steps,
        global_proposal_probability=strategy.global_probability,
        temperature=strategy.initial_temperature,
        temperature_schedule=strategy.temperature_schedule,
        final_temperature=strategy.final_temperature,
        simplify_cfg=False,
        transition_table_proposal_budget=0,
        state_transform_proposal_budget=0,
        cache_finite_verification_steps=False,
        max_exhaustive_bits=16,
        max_cost_exhaustive_bits=10,
        seed=seed,
        on_step=on_step,
        on_best=on_best,
    )
    if result.best_verification.status.value != "verified":
        raise RuntimeError(
            f"{benchmark.name}/{strategy.name}/{seed}: best candidate did not pass "
            f"the proof gate ({result.best_verification.status.value})"
        )
    return _result_record(result, seed=seed, trace=trace)


def _budgets(total: int, starts: int) -> tuple[int, ...]:
    base, remainder = divmod(total, starts)
    return tuple(base + (index < remainder) for index in range(starts))


def _run_multistart(
    benchmark: Benchmark,
    strategy: Strategy,
    *,
    root_seed: int,
    total_budget: int,
    starts: int,
    trace_mode: str,
) -> dict[str, Any]:
    run_records = []
    for index, budget in enumerate(_budgets(total_budget, starts)):
        start_seed = root_seed + 1_000_003 * (index + 1)
        run_records.append(
            _run_global(
                benchmark,
                strategy,
                seed=start_seed,
                iterations=budget,
                trace_mode=trace_mode,
            )
        )
    best = min(float(record["best_cost"]) for record in run_records)
    proposals = sum(int(record["proposals"]) for record in run_records)
    proof_attempts = sum(
        int(record["candidate_verification_attempts"]) for record in run_records
    )
    verified = sum(int(record["verified_candidates"]) for record in run_records)
    return {
        "seed": root_seed,
        "start_count": starts,
        "start_seeds": [int(record["seed"]) for record in run_records],
        "initial_cost": run_records[0]["initial_cost"],
        "best_cost": best,
        "improvement": float(run_records[0]["initial_cost"]) - best,
        "proposals": proposals,
        "candidate_verification_attempts": proof_attempts,
        "verified_candidates": verified,
        "candidate_proof_fraction": verified / proof_attempts if proof_attempts else 0.0,
        "accepted_moves": sum(int(record["accepted_moves"]) for record in run_records),
        "best_proof_status": "verified",
        "verification_attempts_including_seed": sum(
            int(record["verification_attempts_including_seed"]) for record in run_records
        ),
        "search_time_seconds": sum(
            float(record["search_time_seconds"]) for record in run_records
        ),
        "verification_time_seconds": sum(
            float(record["verification_time_seconds"]) for record in run_records
        ),
        "total_time_seconds": sum(float(record["total_time_seconds"]) for record in run_records),
        "starts": run_records,
    }


def _run_blockwise_previous(
    benchmark: Benchmark,
    *,
    seed: int,
    total_budget: int,
    baseline_cost: float,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    per_block_budget = total_budget // max(1, len(benchmark.ir.states))
    block_result = optimize_automaton_blocks(
        benchmark.ir,
        mini_bitvector_isa(benchmark.ir.width),
        extra_slots=benchmark.extra_instruction_slots,
        iterations=per_block_budget,
        gradient_steps=benchmark.gradient_steps,
        global_proposal_probability=benchmark.global_proposal_probability,
        max_exhaustive_bits=16,
        seed=seed,
    )
    block_searches = [
        block.search for block in block_result.blocks if block.search is not None
    ]
    search_proposals = sum(result.proposals for result in block_searches)
    verified_candidates = sum(result.verified_candidates for result in block_searches)
    candidate_attempts = sum(
        result.candidate_verification_attempts for result in block_searches
    )
    proof_seconds = sum(result.verification_time_seconds for result in block_searches)
    proof_attempts = sum(result.verification_attempts for result in block_searches)

    # Lower and score the blockwise result with the same whole-FSM cost model as
    # the global-search experiments, then independently check it against the
    # original unmodified FSM. Neither step can turn UNKNOWN into acceptance.
    lowered = optimize_automaton_global(
        block_result.ir,
        mini_bitvector_isa(benchmark.ir.width),
        extra_params=benchmark.extra_params,
        extra_instruction_slots=benchmark.extra_instruction_slots,
        iterations=0,
        gradient_steps=0,
        simplify_cfg=False,
        transition_table_proposal_budget=0,
        state_transform_proposal_budget=0,
        cache_finite_verification_steps=False,
        max_exhaustive_bits=16,
        max_cost_exhaustive_bits=10,
        seed=seed,
    )
    proof_started_at = time.perf_counter()
    final_proof = verify_automaton_candidate(
        benchmark.ir,
        lowered.best_machine,
        lowered.isa,
        max_exhaustive_bits=16,
        seed=seed,
    )
    final_proof_seconds = time.perf_counter() - proof_started_at
    if final_proof.status.value != "verified":
        raise RuntimeError(
            f"{benchmark.name}/blockwise/{seed}: final whole-FSM proof was "
            f"{final_proof.status.value}: {final_proof.detail}"
        )

    proof_seconds += lowered.verification_time_seconds + final_proof_seconds
    proof_attempts += lowered.verification_attempts + 1
    total_seconds = time.perf_counter() - started_at
    return {
        "seed": seed,
        "initial_cost": baseline_cost,
        "best_cost": lowered.best_cost,
        "final_cost": lowered.best_cost,
        "improvement": baseline_cost - lowered.best_cost,
        "proposals": search_proposals,
        "candidate_verification_attempts": candidate_attempts,
        "verified_candidates": verified_candidates,
        "candidate_proof_fraction": (
            verified_candidates / candidate_attempts if candidate_attempts else 0.0
        ),
        "accepted_moves": sum(result.accepted_moves for result in block_searches),
        "best_proof_status": final_proof.status.value,
        "proof_checks_including_seed_and_final": proof_attempts,
        "search_time_seconds": max(0.0, total_seconds - proof_seconds),
        "verification_time_seconds": proof_seconds,
        "total_time_seconds": total_seconds,
        "per_block_iterations": per_block_budget,
        "requested_proposal_budget": total_budget,
        "blockwise_proposals": search_proposals,
    }


def _scaling_benchmark(instruction_count: int) -> Benchmark:
    """A one-state, fixed-width identity chain with an exact action count."""
    width = 2
    instructions = []
    for index in range(instruction_count):
        source = Register(index)
        if index % 2 == 0:
            instructions.append(IRInstruction("ADD", index + 1, (source, Immediate(1))))
        else:
            instructions.append(IRInstruction("SUB", index + 1, (source, Immediate(1))))
    ir = AutomatonIR(
        width=width,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "chain",
                1,
                instruction_count + 1,
                tuple(instructions),
                (Transition(None, arguments=(Register(instruction_count),)),),
            ),
        ),
        initial_state="chain",
    )
    return Benchmark(
        name=f"scaling-{instruction_count}",
        description=f"A fixed one-block identity chain with {instruction_count} ALU actions.",
        ir=ir,
        iterations=0,
        gradient_steps=0,
        seed=0,
        global_proposal_probability=0.0,
        extra_params=0,
        extra_instruction_slots=1,
    )


def _run_scaling_ladder(seeds: tuple[int, ...], budget: int) -> dict[str, Any]:
    measurements = []
    for instruction_count in (20, 100, 1_000):
        benchmark = _scaling_benchmark(instruction_count)
        runs = [
            _run_global(
                benchmark,
                Strategy("scaling-local-fixed-budget", global_probability=0.0),
                seed=seed,
                iterations=budget,
                trace_mode="none",
            )
            for seed in seeds
        ]
        measurements.append(
            {
                "instruction_count": instruction_count,
                "proposal_budget_per_seed": budget,
                "proposal_kind": "local-only",
                "runs": runs,
                "aggregate": _aggregate(runs),
            }
        )
    return {
        "purpose": "stress test only; no minimum optimization gain is required",
        "seed_set": list(seeds),
        "fixed_proposal_budget_per_seed": budget,
        "search_configuration": {
            "width": 2,
            "num_inputs": 1,
            "num_outputs": 1,
            "extra_params": 0,
            "extra_instruction_slots": 1,
            "gradient_steps": 0,
            "cache_finite_verification_steps": False,
            "global_proposal_probability": 0.0,
            "temperature": 0.25,
            "max_exhaustive_bits": 16,
            "max_cost_exhaustive_bits": 10,
        },
        "sizes": measurements,
    }


def run_experiments(
    benchmark: Benchmark,
    *,
    seeds: tuple[int, ...],
    budget: int,
    multi_starts: int,
    trace_mode: str,
    include_scaling: bool,
    scaling_budget: int,
) -> dict[str, Any]:
    baseline = optimize_automaton_global(
        benchmark.ir,
        mini_bitvector_isa(benchmark.ir.width),
        extra_params=benchmark.extra_params,
        extra_instruction_slots=benchmark.extra_instruction_slots,
        iterations=0,
        gradient_steps=0,
        simplify_cfg=False,
        transition_table_proposal_budget=0,
        state_transform_proposal_budget=0,
        cache_finite_verification_steps=False,
        max_exhaustive_bits=16,
        max_cost_exhaustive_bits=10,
        seed=seeds[0],
    )
    if baseline.initial_verification.status.value == "refuted":
        raise RuntimeError(f"{benchmark.name}: baseline lowering was refuted")

    baseline_report = {
        "candidate_kind": "direct source-to-machine lowering without search proposals",
        "instruction_count": sum(len(state.instructions) for state in benchmark.ir.states),
        "state_count": len(benchmark.ir.states),
        "transition_rows": sum(len(state.transitions) for state in benchmark.ir.states),
        "cost": baseline.initial_cost,
        "proof_status": baseline.initial_verification.status.value,
        "proof_attempts": baseline.verification_attempts,
        "search_time_seconds": baseline.search_time_seconds,
        "verification_time_seconds": baseline.verification_time_seconds,
        "total_time_seconds": baseline.total_time_seconds,
    }

    strategies = [*_COMPARISON_STRATEGIES]
    multistart_strategy = Strategy(
        "mixed-multi-start",
        global_probability=0.35,
        starts=multi_starts,
    )
    results: list[dict[str, Any]] = []
    for strategy in (*strategies, multistart_strategy):
        records = []
        for seed in seeds:
            if strategy.starts > 1:
                record = _run_multistart(
                    benchmark,
                    strategy,
                    root_seed=seed,
                    total_budget=budget,
                    starts=strategy.starts,
                    trace_mode=trace_mode,
                )
            else:
                record = _run_global(
                    benchmark,
                    strategy,
                    seed=seed,
                    iterations=budget,
                    trace_mode=trace_mode,
                )
            records.append(record)
        results.append(
            {
                "name": strategy.name,
                "settings": {
                    "global_proposal_probability": strategy.global_probability,
                    "temperature_schedule": strategy.temperature_schedule,
                    "initial_temperature": strategy.initial_temperature,
                    "final_temperature": strategy.final_temperature,
                    "total_proposal_budget_per_seed": budget,
                    "starts": strategy.starts,
                },
                "runs": records,
                "aggregate": _aggregate(records),
            }
        )

    previous_algorithm_runs = [
        _run_blockwise_previous(
            benchmark,
            seed=seed,
            total_budget=budget,
            baseline_cost=baseline.initial_cost,
        )
        for seed in seeds
    ]
    report: dict[str, Any] = {
        "schema_version": 1,
        "runtime_environment": _runtime_metadata(),
        "benchmark": benchmark.name,
        "seed_set": list(seeds),
        "proposal_budget_per_seed": budget,
        "search_configuration": {
            "gradient_steps": benchmark.gradient_steps,
            "extra_params": benchmark.extra_params,
            "extra_instruction_slots": benchmark.extra_instruction_slots,
            "cache_finite_verification_steps": False,
            "initial_temperature": 0.25,
            "learning_rate": 0.15,
            "cost_weight": 0.02,
            "max_exhaustive_bits": 16,
            "random_trials": 512,
            "max_product_states": 100_000,
            "max_cost_exhaustive_bits": 10,
            "random_cost_cases": 64,
            "max_training_bits": 8,
            "random_training_cases": 96,
            "baseline_seed": seeds[0],
            "blockwise_global_proposal_probability": benchmark.global_proposal_probability,
        },
        "cost_model": asdict(GlobalCostModel()),
        "baseline_lowering": baseline_report,
        "whole_fsm_search": results,
        "previous_blockwise_optimizer": {
            "budget_note": "total block iterations are at most the requested budget; equally divided over source blocks",
            "runs": previous_algorithm_runs,
            "aggregate": _aggregate(previous_algorithm_runs),
        },
    }
    if include_scaling:
        report["scaling_ladder"] = _run_scaling_ladder(seeds, scaling_budget)
    return report


def main() -> None:
    benchmarks = all_benchmarks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=tuple(benchmark.name for benchmark in benchmarks),
        default="four-stage-identity-pipeline",
        help="fixed FSM used for the proposal/multi-start/temperature comparison",
    )
    parser.add_argument("--seeds", type=_parse_seeds, default=_parse_seeds("0,1,2"))
    parser.add_argument("--budget", type=int, default=80, help="proposal budget per seed/config")
    parser.add_argument("--multi-starts", type=int, default=4)
    parser.add_argument(
        "--trace-mode",
        choices=("none", "best", "full"),
        default="none",
        help="record no trace, only new bests, or every proposal",
    )
    parser.add_argument("--scaling", action="store_true", help="also run 20/100/1000-action stress ladder")
    parser.add_argument("--scaling-budget", type=int, default=2)
    parser.add_argument("--output", type=Path, help="write JSON here (default: stdout)")
    args = parser.parse_args()
    if args.budget < 0 or args.scaling_budget < 0:
        parser.error("budgets must be non-negative")
    if args.multi_starts < 2:
        parser.error("--multi-starts must be at least two")

    benchmark = next(item for item in benchmarks if item.name == args.benchmark)
    report = run_experiments(
        benchmark,
        seeds=args.seeds,
        budget=args.budget,
        multi_starts=args.multi_starts,
        trace_mode=args.trace_mode,
        include_scaling=args.scaling,
        scaling_budget=args.scaling_budget,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
