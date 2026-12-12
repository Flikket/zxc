"""Compare full whole-FSM verification with dependency-aware trace reuse.

The benchmark adds a guard that cannot match any input reaching the left
branch. This changes the left state but preserves whole-machine behavior.
Inputs routed through that branch must be rechecked; traces through the
unchanged right branch can be reused. Both paths verify the same candidate
sequence and must return the same result for every candidate.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Sequence

from zxc import (
    AutomatonIR,
    AutomatonState,
    Condition,
    Immediate,
    IRInstruction,
    InstructionSet,
    MachineAutomaton,
    Register,
    Transition,
    VerificationResult,
    mini_bitvector_isa,
    optimize_automaton_global,
    verify_automaton_candidate,
)
from zxc.global_machine import _ProductTraceCache


def _make_fixture(
    chain_length: int,
) -> tuple[AutomatonIR, InstructionSet, MachineAutomaton]:
    def identity_plus_zero_chain(name: str) -> AutomatonState:
        instructions = []
        previous = 0
        for index in range(chain_length):
            destination = index + 1
            instructions.append(
                IRInstruction("ADD", destination, (Register(previous), Immediate(0)))
            )
            previous = destination
        return AutomatonState(
            name,
            1,
            1 + chain_length,
            tuple(instructions),
            (Transition(None, arguments=(Register(previous),)),),
        )

    ir = AutomatonIR(
        width=8,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "entry",
                1,
                1,
                (),
                (
                    Transition(
                        "left",
                        Condition("ULT", Register(0), Immediate(128)),
                        (Register(0),),
                    ),
                    Transition("right", arguments=(Register(0),)),
                ),
            ),
            identity_plus_zero_chain("left"),
            identity_plus_zero_chain("right"),
        ),
        initial_state="entry",
    )
    seed = optimize_automaton_global(
        ir,
        mini_bitvector_isa(ir.width),
        extra_params=0,
        extra_instruction_slots=0,
        iterations=0,
        gradient_steps=0,
        simplify_cfg=False,
        max_exhaustive_bits=8,
        max_cost_exhaustive_bits=8,
    )
    return ir, seed.isa, seed.best_machine


def _candidate_sequence(
    machine: MachineAutomaton,
    repetitions: int,
) -> list[MachineAutomaton]:
    states_by_name = {state.name: state for state in machine.states}
    entry = states_by_name["entry"]
    left = states_by_name["left"]
    right = states_by_name["right"]
    candidates = [machine]
    for _ in range(repetitions):
        # Add a guard that is impossible on the left branch's actual inputs.
        # It changes the state object but not the whole machine's semantics:
        # left is reached only for x < 128, while this guard matches x == 255.
        # Thus left-input traces must be recomputed, but right-input summaries
        # remain reusable.
        impossible_on_left = Transition(
            None,
            Condition("EQ", Register(0), Immediate(255)),
            (Register(0),),
        )
        left = replace(left, transitions=(impossible_on_left, *left.transitions))
        candidates.append(
            replace(
                machine,
                states=(entry, left, right),
            )
        )
    return candidates


def _run_verifications(
    ir: AutomatonIR,
    isa: InstructionSet,
    candidates: Sequence[MachineAutomaton],
    *,
    max_exhaustive_bits: int,
    cache: _ProductTraceCache | None,
) -> tuple[list[VerificationResult], float]:
    results: list[VerificationResult] = []
    started = time.perf_counter()
    for candidate in candidates:
        results.append(
            verify_automaton_candidate(
                ir,
                candidate,
                isa,
                max_exhaustive_bits=max_exhaustive_bits,
                _step_cache=cache,
            )
        )
    elapsed = time.perf_counter() - started
    return results, elapsed


def run_benchmark(repetitions: int, chain_length: int) -> dict[str, object]:
    ir, isa, machine = _make_fixture(chain_length)
    candidates = _candidate_sequence(machine, repetitions)
    exhaustive_bits = ir.num_inputs * ir.width

    full_results, full_seconds = _run_verifications(
        ir,
        isa,
        candidates,
        max_exhaustive_bits=exhaustive_bits,
        cache=None,
    )
    trace_cache = _ProductTraceCache(
        ir,
        isa,
        cache_steps=False,
        cache_traces=True,
    )
    cached_results, cached_seconds = _run_verifications(
        ir,
        isa,
        candidates,
        max_exhaustive_bits=exhaustive_bits,
        cache=trace_cache,
    )

    equivalent_results = all(
        full.status is cached.status
        and full.checked_inputs == cached.checked_inputs
        and full.counterexample == cached.counterexample
        for full, cached in zip(full_results, cached_results)
    )
    if not equivalent_results:
        raise RuntimeError("cached and full verifier results diverged")
    if any(result.status.value != "verified" for result in cached_results):
        raise RuntimeError("benchmark fixture unexpectedly failed whole-FSM verification")

    return {
        "candidate_count": len(candidates),
        "source_operations_per_branch": chain_length,
        "isa_instructions_per_branch": chain_length + int(chain_length > 0),
        "input_domain_size": 1 << exhaustive_bits,
        "equivalent_results": equivalent_results,
        "full_verifier": {
            "elapsed_seconds": full_seconds,
            "seconds_per_candidate": full_seconds / len(candidates),
        },
        "trace_cache_verifier": {
            "elapsed_seconds": cached_seconds,
            "seconds_per_candidate": cached_seconds / len(candidates),
            "hits": trace_cache.trace_hits,
            "misses": trace_cache.trace_misses,
            "invalidations": trace_cache.trace_invalidations,
            "evictions": trace_cache.trace_evictions,
            "entries": trace_cache.trace_entries,
        },
        "speedup": full_seconds / cached_seconds if cached_seconds else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=20,
        help="number of changed-left-state candidates after the initial candidate",
    )
    parser.add_argument(
        "--chain-length",
        type=int,
        default=24,
        help="number of ADD-zero operations in each branch state",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="optional JSON output path (defaults to stdout)",
    )
    args = parser.parse_args()
    if args.repetitions < 0:
        parser.error("--repetitions must be non-negative")
    if args.chain_length < 0:
        parser.error("--chain-length must be non-negative")

    report = run_benchmark(args.repetitions, args.chain_length)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
