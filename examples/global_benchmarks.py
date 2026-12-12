"""Small deterministic FSM examples for exercising the global ISA search.

Includes a six-operation cancellable arithmetic chain and a four-block,
twenty-operation identity pipeline that lowers to direct parameter forwarding.

Run from the repository root with:

    PYTHONPATH=src python examples/global_benchmarks.py

The reported scores use the prototype latency model; they are not measured
wall-clock timings. All three domains are tiny enough for exhaustive checking.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace

from zxc import (
    AutomatonIR,
    AutomatonState,
    Condition,
    Immediate,
    IRInstruction,
    Register,
    Transition,
    VerificationStatus,
    mini_bitvector_isa,
    optimize_automaton_global,
)
from zxc.verify import all_inputs


@dataclass(frozen=True, slots=True)
class Benchmark:
    name: str
    description: str
    ir: AutomatonIR
    iterations: int
    gradient_steps: int
    seed: int
    global_proposal_probability: float = 0.35
    extra_params: int = 1
    extra_instruction_slots: int = 1


def redundant_guarded_identity() -> Benchmark:
    """Two blocks both add zero; an always-true guard observes the first sum."""
    ir = AutomatonIR(
        width=2,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "producer",
                1,
                2,
                (IRInstruction("ADD", 1, (Register(0), Immediate(0))),),
                (
                    Transition(
                        "consumer",
                        Condition("EQ", Register(1), Register(1)),
                        (Register(0),),
                    ),
                    Transition("consumer", arguments=(Register(0),)),
                ),
            ),
            AutomatonState(
                "consumer",
                1,
                2,
                (IRInstruction("ADD", 1, (Register(0), Immediate(0))),),
                (Transition(None, arguments=(Register(1),)),),
            ),
        ),
        initial_state="producer",
    )
    return Benchmark(
        "redundant-guarded-identity",
        "Remove redundant x + 0 work across a guarded two-block path.",
        ir,
        iterations=100,
        gradient_steps=0,
        global_proposal_probability=0.0,
        seed=0,
    )


def inter_block_sum_forwarding() -> Benchmark:
    """Producer and consumer both compute x + y; a spare edge slot can carry it."""
    ir = AutomatonIR(
        width=1,
        num_inputs=2,
        num_outputs=1,
        states=(
            AutomatonState(
                "producer",
                2,
                3,
                (IRInstruction("ADD", 2, (Register(0), Register(1))),),
                (Transition("consumer", arguments=(Register(0), Register(1))),),
            ),
            AutomatonState(
                "consumer",
                2,
                3,
                (IRInstruction("ADD", 2, (Register(0), Register(1))),),
                (Transition(None, arguments=(Register(2),)),),
            ),
        ),
        initial_state="producer",
    )
    return Benchmark(
        "inter-block-sum-forwarding",
        "Reuse a producer's sum through the explicit block-parameter map.",
        ir,
        iterations=250,
        gradient_steps=2,
        global_proposal_probability=0.35,
        seed=2,
    )


def two_bit_absolute_value() -> Benchmark:
    """A branchy two-bit absolute-value machine with a three-block CFG."""
    ir = AutomatonIR(
        width=2,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "dispatch",
                1,
                1,
                (),
                (
                    Transition(
                        "negative",
                        Condition("UGE", Register(0), Immediate(2)),
                        (Register(0),),
                    ),
                    Transition("nonnegative", arguments=(Register(0),)),
                ),
            ),
            AutomatonState(
                "negative",
                1,
                2,
                (IRInstruction("SUB", 1, (Immediate(0), Register(0))),),
                (Transition(None, arguments=(Register(1),)),),
            ),
            AutomatonState(
                "nonnegative",
                1,
                1,
                (),
                (Transition(None, arguments=(Register(0),)),),
            ),
        ),
        initial_state="dispatch",
    )
    return Benchmark(
        "two-bit-absolute-value",
        "Preserve a conditional result while simplifying a tiny branch path.",
        ir,
        iterations=1_000,
        gradient_steps=2,
        global_proposal_probability=0.35,
        seed=4,
    )


def cancellable_arithmetic_chain() -> Benchmark:
    """A six-instruction chain whose net effect is to return the input."""
    ir = AutomatonIR(
        width=2,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "main",
                1,
                7,
                (
                    IRInstruction("ADD", 1, (Register(0), Immediate(1))),
                    IRInstruction("SUB", 2, (Register(1), Immediate(1))),
                    IRInstruction("XOR", 3, (Register(2), Immediate(0))),
                    IRInstruction("AND", 4, (Register(3), Immediate(3))),
                    IRInstruction("OR", 5, (Register(4), Immediate(0))),
                    IRInstruction("ADD", 6, (Register(5), Immediate(0))),
                ),
                (Transition(None, arguments=(Register(6),)),),
            ),
        ),
        initial_state="main",
    )
    return Benchmark(
        "cancellable-arithmetic-chain",
        "Six serial arithmetic/bitwise operations cancel to the identity function.",
        ir,
        iterations=25,
        gradient_steps=0,
        global_proposal_probability=0.35,
        seed=2,
        extra_params=0,
        extra_instruction_slots=1,
    )


def four_stage_identity_pipeline() -> Benchmark:
    """A four-block pipeline with five cancellable operations in each block."""
    width = 4
    mask = (1 << width) - 1
    identity_chain = (
        ("ADD", 1),
        ("SUB", 1),
        ("XOR", 0),
        ("AND", mask),
        ("OR", 0),
    )
    states: list[AutomatonState] = []
    for stage in range(4):
        instructions: list[IRInstruction] = []
        source_register = 0
        for destination, (opcode, constant) in enumerate(identity_chain, start=1):
            instructions.append(
                IRInstruction(
                    opcode,
                    destination,
                    (Register(source_register), Immediate(constant)),
                )
            )
            source_register = destination
        target = f"stage_{stage + 1}" if stage < 3 else None
        states.append(
            AutomatonState(
                f"stage_{stage}",
                1,
                1 + len(instructions),
                tuple(instructions),
                (Transition(target, arguments=(Register(source_register),)),),
            )
        )

    ir = AutomatonIR(
        width=width,
        num_inputs=1,
        num_outputs=1,
        states=tuple(states),
        initial_state="stage_0",
    )
    return Benchmark(
        "four-stage-identity-pipeline",
        "Four blocks each run five identity-preserving operations before forwarding the value.",
        ir,
        iterations=2_000,
        gradient_steps=0,
        global_proposal_probability=0.35,
        seed=4,
        extra_params=0,
        extra_instruction_slots=1,
    )


def _format_source_ir(ir: AutomatonIR) -> list[str]:
    lines = [f"  entry map: {ir.entry_arguments}"]
    for state in ir.states:
        lines.append(f"  block {state.name}: {state.num_params} params")
        for instruction in state.instructions:
            lines.append(f"    r{instruction.dst} = {instruction.opcode}{instruction.operands}")
        for index, edge in enumerate(state.transitions):
            guard = "default" if edge.condition is None else str(edge.condition)
            target = "return" if edge.target is None else edge.target
            lines.append(f"    row {index}: {guard} -> {target}{edge.arguments}")
    return lines


def _format_machine(result) -> list[str]:
    lines: list[str] = [f"  entry map: {result.best_machine.entry_arguments}"]
    for state in result.best_machine.states:
        lines.append(
            f"  block {state.name}: {state.base_num_params} source params, "
            f"{state.num_params} total params"
        )
        lines.extend(
            "    " + line
            for line in state.program.format(result.isa, state.num_params).splitlines()
        )
        lines.append(f"    output map: {state.program.outputs}")
        for index, edge in enumerate(state.transitions):
            guard = "default" if edge.condition is None else str(edge.condition)
            target = "return" if edge.target is None else edge.target
            lines.append(
                f"    row {index}: {guard} -> {target}{edge.arguments}"
            )
    return lines


def _print_step(step) -> None:
    proof = step.verification.status.value if step.verification is not None else "-"
    candidate_cost = (
        "-" if step.candidate_cost is None else f"{step.candidate_cost:.3f}"
    )
    probability = (
        "-"
        if step.acceptance_probability is None
        else f"{step.acceptance_probability:.3f}"
    )
    print(
        f"  step {step.iteration:04d} {step.proposal_kind:6} "
        f"{step.outcome:11} proof={proof:8} candidate={candidate_cost:>7} "
        f"accept_p={probability:>5} current={step.current_cost:.3f} "
        f"best={step.best_cost:.3f}"
    )
    for change in step.changes:
        print(f"    {change}")
    if step.detail and step.outcome not in {"accepted", "no-op"}:
        print(f"    detail: {step.detail}")


def run_benchmark(benchmark: Benchmark, *, trace: bool = False) -> None:
    print(f"\n=== {benchmark.name} ===")
    print(benchmark.description)
    print("source FSM:")
    print("\n".join(_format_source_ir(benchmark.ir)))
    if trace:
        print("proposal trace:")

    isa = mini_bitvector_isa(benchmark.ir.width)
    result = optimize_automaton_global(
        benchmark.ir,
        isa,
        extra_params=benchmark.extra_params,
        extra_instruction_slots=benchmark.extra_instruction_slots,
        iterations=benchmark.iterations,
        gradient_steps=benchmark.gradient_steps,
        global_proposal_probability=benchmark.global_proposal_probability,
        max_exhaustive_bits=16,
        max_cost_exhaustive_bits=10,
        seed=benchmark.seed,
        on_step=_print_step if trace else None,
    )

    if result.best_verification.status is not VerificationStatus.VERIFIED:
        raise RuntimeError(
            f"{benchmark.name}: best candidate was not proved: "
            f"{result.best_verification.detail}"
        )
    candidate_ir = result.to_automaton_ir()
    for inputs in all_inputs(benchmark.ir.num_inputs, benchmark.ir.width):
        expected = benchmark.ir.execute(inputs)
        actual = result.best_machine.execute(result.isa, inputs)
        lowered = candidate_ir.execute(inputs)
        if actual != expected or lowered != expected:
            raise AssertionError(
                f"{benchmark.name}: mismatch for {inputs}: "
                f"source={expected}, machine={actual}, lowered={lowered}"
            )

    print(
        f"cost {result.initial_cost:.3f} -> {result.best_cost:.3f}; "
        f"verified {result.best_verification.checked_inputs} inputs; "
        f"accepted {result.accepted_moves}/{result.proposals} moves"
    )
    if result.guide_loss_before is not None:
        print(
            f"smooth-guide loss {result.guide_loss_before:.4f} "
            f"-> {result.guide_loss_after:.4f}"
        )
    print("best ISA machine (fixed search slots may include dead instructions):")
    print("\n".join(_format_machine(result)))
    print("lowered candidate IR (NOPs and dead instructions removed):")
    print("\n".join(_format_source_ir(candidate_ir)))


def all_benchmarks() -> tuple[Benchmark, ...]:
    """Return the deterministic suite shared by demos and native reports."""
    return (
        redundant_guarded_identity(),
        inter_block_sum_forwarding(),
        two_bit_absolute_value(),
        cancellable_arithmetic_chain(),
        four_stage_identity_pipeline(),
    )


def main() -> None:
    benchmarks = all_benchmarks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        choices=tuple(benchmark.name for benchmark in benchmarks),
        help="print every MCMC proposal and its field-by-field diff for this case",
    )
    parser.add_argument(
        "--trace-limit",
        type=int,
        default=100,
        help="cap proposals in the traced case (default: 100; use a larger value for the full run)",
    )
    args = parser.parse_args()
    if args.trace_limit < 0:
        parser.error("--trace-limit must be non-negative")

    print("Global FSM search examples (abstract latency scores, not wall-clock time).")
    for benchmark in benchmarks:
        tracing = benchmark.name == args.trace
        if tracing:
            traced_iterations = min(benchmark.iterations, args.trace_limit)
            if traced_iterations < benchmark.iterations:
                print(
                    f"\nTracing the first {traced_iterations} of "
                    f"{benchmark.iterations} proposals for {benchmark.name}."
                )
            benchmark = replace(benchmark, iterations=traced_iterations)
        run_benchmark(benchmark, trace=tracing)


if __name__ == "__main__":
    main()
