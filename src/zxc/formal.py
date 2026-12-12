"""Optional Z3 bit-vector equivalence checker.

The checker is deliberately fail-closed: only an UNSAT proof query returns
``VERIFIED``. A satisfying mismatch query returns ``REFUTED``; missing symbolic
semantics, solver ``unknown``, resource exhaustion, and encoding limits all
return ``UNKNOWN``. Importing this module does not require the optional
``z3-solver`` package.
"""

from __future__ import annotations

from itertools import count
from typing import Any, Sequence

from .automata import (
    AutomatonIR,
    AutomatonState,
    Condition,
    EntryOperand,
    Immediate,
    InputValue,
    IRInstruction,
    Operand,
    Register,
    Transition,
)
from .global_machine import MachineAutomaton, MachineState
from .ir import Program
from .isa import InstructionSet
from .verify import FunctionSpec, VerificationResult, VerificationStatus


_NAMESPACES = count()


class _UnsupportedSymbolicSemantics(Exception):
    """Raised when an ISA plug-in cannot be represented in the SMT backend."""


class Z3BitVectorChecker:
    """Callable proof checker for both existing ``formal_checker`` interfaces.

    Pass one instance to :func:`zxc.verify.verify` or
    :func:`zxc.verify_automaton_candidate`. The straight-line interface can be
    proved when its ``FunctionSpec`` has a reference program (usually via
    ``from_program``) or a matching ``symbolic_oracle``.
    Whole-automaton checks encode the complete reachable product machine,
    including loops, as Horn clauses and ask Z3 Spacer whether an inequivalent
    return is reachable.

    ``timeout_ms`` and ``resource_limit`` bound Z3's solver work. The
    structural limits bound Python-side encoding before the solver starts; any
    exceeded limit yields ``UNKNOWN``. ISA opcodes used by a candidate must
    provide ``Opcode.symbolic`` semantics matching their exact evaluator.
    """

    def __init__(
        self,
        *,
        timeout_ms: int = 5_000,
        resource_limit: int | None = 1_000_000,
        max_instructions: int = 100_000,
        max_state_pairs: int = 4_096,
        max_transition_pairs: int = 100_000,
    ) -> None:
        if timeout_ms < 1:
            raise ValueError("timeout_ms must be at least 1")
        if resource_limit is not None and resource_limit < 1:
            raise ValueError("resource_limit must be positive or None")
        if max_instructions < 1 or max_state_pairs < 1 or max_transition_pairs < 1:
            raise ValueError("structural encoding limits must be positive")
        self.timeout_ms = timeout_ms
        self.resource_limit = resource_limit
        self.max_instructions = max_instructions
        self.max_state_pairs = max_state_pairs
        self.max_transition_pairs = max_transition_pairs

    def __call__(self, *arguments: object) -> VerificationResult:
        """Dispatch using the argument shape of the established callbacks."""
        if len(arguments) != 3:
            return _unknown("expected three arguments from a formal_checker callback")
        first, second, third = arguments
        if isinstance(first, Program) and isinstance(second, InstructionSet) and isinstance(
            third, FunctionSpec
        ):
            return self.check_program(first, second, third)
        if isinstance(first, AutomatonIR) and isinstance(second, MachineAutomaton) and isinstance(
            third, InstructionSet
        ):
            return self.check_automaton(first, second, third)
        return _unknown("unsupported formal_checker argument types")

    def check_program(
        self, program: Program, isa: InstructionSet, spec: FunctionSpec
    ) -> VerificationResult:
        """Prove two straight-line programs equivalent for every bit-vector input."""
        if (
            spec.symbolic_oracle is None
            and (spec.reference_program is None or spec.reference_isa is None)
        ):
            return _unknown(
                "FunctionSpec has no symbolic reference; use from_program() or provide "
                "symbolic_oracle"
            )
        reference = spec.reference_program
        reference_isa = spec.reference_isa
        if reference_isa is not None and isa.width != reference_isa.width:
            return _unknown("candidate and symbolic reference use different bit widths")
        if reference is not None and len(reference.outputs) != spec.num_outputs:
            return _unknown("symbolic reference output count does not match FunctionSpec")
        if len(program.outputs) != spec.num_outputs:
            return VerificationResult(
                VerificationStatus.REFUTED,
                0,
                detail="candidate output count differs from the FunctionSpec",
            )
        instruction_count = len(program.instructions) + (
            len(reference.instructions) if reference is not None else 0
        )
        if instruction_count > self.max_instructions:
            return _unknown(
                f"SMT encoding has {instruction_count} instructions; limit is "
                f"{self.max_instructions}"
            )

        try:
            z3 = _load_z3()
            if reference is not None:
                assert reference_isa is not None
                reference.validate(reference_isa, spec.num_inputs)
            program.validate(isa, spec.num_inputs)
            prefix = f"zxc_smt_{next(_NAMESPACES)}_program"
            inputs = tuple(
                z3.BitVec(f"{prefix}_input_{index}", isa.width)
                for index in range(spec.num_inputs)
            )
            if reference is not None:
                expected = _symbolic_program(z3, reference, reference_isa, inputs)
            else:
                assert spec.symbolic_oracle is not None
                raw_expected = spec.symbolic_oracle(inputs, isa.width)
                expected = _normalize_symbolic_outputs(
                    z3, raw_expected, isa.width
                )
            if len(expected) != spec.num_outputs:
                return _unknown("symbolic reference returned the wrong number of outputs")
            actual = _symbolic_program(z3, program, isa, inputs)
            mismatch = z3.Or(
                *(left != right for left, right in zip(expected, actual))
            )
            solver = z3.Solver()
            _configure_solver(solver, self)
            solver.add(mismatch)
            outcome = solver.check()
            if outcome == z3.unsat:
                return VerificationResult(
                    VerificationStatus.VERIFIED,
                    0,
                    detail="Z3 proved bit-vector equivalence (mismatch is unsatisfiable)",
                )
            if outcome == z3.sat:
                model = solver.model()
                counterexample = tuple(
                    model.eval(value, model_completion=True).as_long()
                    for value in inputs
                )
                return VerificationResult(
                    VerificationStatus.REFUTED,
                    0,
                    counterexample,
                    "Z3 found a bit-vector counterexample",
                )
            return _unknown(f"Z3 returned unknown: {solver.reason_unknown()}")
        except _UnsupportedSymbolicSemantics as exc:
            return _unknown(str(exc))
        except Exception as exc:  # keep optional-backend failures fail-closed
            return _unknown(f"Z3 encoding/check failed: {type(exc).__name__}: {exc}")

    def check_automaton(
        self,
        reference: AutomatonIR,
        candidate: MachineAutomaton,
        isa: InstructionSet,
    ) -> VerificationResult:
        """Prove equivalence of two deterministic FSMs, including branch guards.

        For acyclic control graphs, a completed side stutters while the other
        runs, so different internal block counts are allowed. With cycles, a
        reachable one-sided return is conservatively ``UNKNOWN`` unless a
        finite-input check already refuted it; Spacer still proves aligned
        returns and matching divergence without confusing a timing difference
        for an output counterexample.
        """
        try:
            z3 = _load_z3()
            reference.validate()
            candidate.validate(isa)
            if (
                reference.width != candidate.width
                or reference.width != isa.width
                or reference.num_inputs != candidate.num_inputs
                or reference.num_outputs != candidate.num_outputs
            ):
                return _unknown("automaton signature or bit width does not match")

            ref_by_name = {state.name: state for state in reference.states}
            cand_by_name = {state.name: state for state in candidate.states}
            allow_stuttering = _control_graph_is_acyclic(
                reference.states, reference.initial_state
            ) and _control_graph_is_acyclic(candidate.states, candidate.initial_state)
            ref_controls: tuple[str | None, ...] = tuple(ref_by_name)
            cand_controls: tuple[str | None, ...] = tuple(cand_by_name)
            if allow_stuttering:
                ref_controls += (None,)
                cand_controls += (None,)

            state_pairs = len(ref_controls) * len(cand_controls)
            if state_pairs > self.max_state_pairs:
                return _unknown(
                    f"SMT encoding needs {state_pairs} state pairs; limit is "
                    f"{self.max_state_pairs}"
                )
            transition_pairs = sum(
                len(ref_state.transitions) * len(cand_state.transitions)
                for ref_state in reference.states
                for cand_state in candidate.states
            )
            if allow_stuttering:
                transition_pairs += sum(
                    len(state.transitions) for state in reference.states
                ) + sum(len(state.transitions) for state in candidate.states)
            if transition_pairs > self.max_transition_pairs:
                return _unknown(
                    f"SMT encoding needs {transition_pairs} transition pairs; limit is "
                    f"{self.max_transition_pairs}"
                )

            ref_factor = len(candidate.states) + int(allow_stuttering)
            cand_factor = len(reference.states) + int(allow_stuttering)
            expanded_instruction_count = sum(
                len(state.instructions) * ref_factor for state in reference.states
            ) + sum(
                len(state.program.instructions) * cand_factor
                for state in candidate.states
            )
            if expanded_instruction_count > self.max_instructions:
                return _unknown(
                    f"SMT encoding expands to {expanded_instruction_count} instructions; "
                    f"limit is {self.max_instructions}"
                )

            prefix = f"zxc_smt_{next(_NAMESPACES)}_fsm"
            fixedpoint = z3.Fixedpoint()
            _configure_solver(fixedpoint, self, engine="spacer")
            bad = z3.Function(f"{prefix}_bad", z3.BoolSort())
            fixedpoint.register_relation(bad)
            misaligned = None
            if not allow_stuttering:
                misaligned = z3.Function(f"{prefix}_misaligned", z3.BoolSort())
                fixedpoint.register_relation(misaligned)

            relation_by_pair: dict[tuple[str | None, str | None], Any] = {}
            bitvec_sort = z3.BitVecSort(reference.width)
            for ref_index, ref_name in enumerate(ref_controls):
                ref_params = (
                    reference.num_outputs
                    if ref_name is None
                    else ref_by_name[ref_name].num_params
                )
                for cand_index, cand_name in enumerate(cand_controls):
                    cand_params = (
                        candidate.num_outputs
                        if cand_name is None
                        else cand_by_name[cand_name].num_params
                    )
                    sorts = (bitvec_sort,) * (ref_params + cand_params)
                    relation = z3.Function(
                        f"{prefix}_reach_{ref_index}_{cand_index}",
                        *sorts,
                        z3.BoolSort(),
                    )
                    relation_by_pair[(ref_name, cand_name)] = relation
                    fixedpoint.register_relation(relation)

            input_vars = tuple(
                z3.BitVec(f"{prefix}_input_{index}", reference.width)
                for index in range(reference.num_inputs)
            )
            _declare_vars(fixedpoint, input_vars)
            ref_initial = ref_by_name[reference.initial_state]
            cand_initial = cand_by_name[candidate.initial_state]
            initial_ref_params = _symbolic_entry(
                z3, reference.entry_arguments or (), input_vars, reference.width
            )
            initial_cand_params = _symbolic_entry(
                z3, candidate.entry_arguments, input_vars, reference.width
            )
            initial_head = _relation_call(
                relation_by_pair[(ref_initial.name, cand_initial.name)],
                (*initial_ref_params, *initial_cand_params),
            )
            fixedpoint.rule(initial_head, z3.BoolVal(True))

            for ref_index, ref_name in enumerate(ref_controls):
                ref_state = ref_by_name.get(ref_name) if ref_name is not None else None
                for cand_index, cand_name in enumerate(cand_controls):
                    cand_state = cand_by_name.get(cand_name) if cand_name is not None else None
                    if ref_state is None and cand_state is None:
                        continue
                    pair_prefix = f"{prefix}_pair_{ref_index}_{cand_index}"
                    ref_arity = (
                        reference.num_outputs
                        if ref_state is None
                        else ref_state.num_params
                    )
                    cand_arity = (
                        candidate.num_outputs
                        if cand_state is None
                        else cand_state.num_params
                    )
                    ref_vars = tuple(
                        z3.BitVec(f"{pair_prefix}_r_{index}", reference.width)
                        for index in range(ref_arity)
                    )
                    cand_vars = tuple(
                        z3.BitVec(f"{pair_prefix}_c_{index}", reference.width)
                        for index in range(cand_arity)
                    )
                    _declare_vars(fixedpoint, (*ref_vars, *cand_vars))
                    current = _relation_call(
                        relation_by_pair[(ref_name, cand_name)],
                        (*ref_vars, *cand_vars),
                    )

                    if ref_state is None:
                        assert cand_state is not None
                        cand_edges = _symbolic_candidate_edges(
                            z3, cand_state, cand_vars, isa, reference.width
                        )
                        for cand_edge, cand_path, cand_values in cand_edges:
                            body = z3.And(current, cand_path)
                            if cand_edge.target is None:
                                mismatch = z3.Or(
                                    *(left != right for left, right in zip(ref_vars, cand_values))
                                )
                                fixedpoint.rule(bad(), z3.And(body, mismatch))
                            else:
                                next_head = _relation_call(
                                    relation_by_pair[(None, cand_edge.target)],
                                    (*ref_vars, *cand_values),
                                )
                                fixedpoint.rule(next_head, body)
                        continue

                    if cand_state is None:
                        ref_edges = _symbolic_reference_edges(
                            z3, ref_state, ref_vars, reference.width
                        )
                        for ref_edge, ref_path, ref_values in ref_edges:
                            body = z3.And(current, ref_path)
                            if ref_edge.target is None:
                                mismatch = z3.Or(
                                    *(left != right for left, right in zip(ref_values, cand_vars))
                                )
                                fixedpoint.rule(bad(), z3.And(body, mismatch))
                            else:
                                next_head = _relation_call(
                                    relation_by_pair[(ref_edge.target, None)],
                                    (*ref_values, *cand_vars),
                                )
                                fixedpoint.rule(next_head, body)
                        continue

                    ref_edges = _symbolic_reference_edges(
                        z3, ref_state, ref_vars, reference.width
                    )
                    cand_edges = _symbolic_candidate_edges(
                        z3, cand_state, cand_vars, isa, reference.width
                    )
                    for ref_edge, ref_path, ref_values in ref_edges:
                        for cand_edge, cand_path, cand_values in cand_edges:
                            body = z3.And(current, ref_path, cand_path)
                            ref_done = ref_edge.target is None
                            cand_done = cand_edge.target is None
                            if ref_done and cand_done:
                                mismatch = z3.Or(
                                    *(left != right for left, right in zip(ref_values, cand_values))
                                )
                                fixedpoint.rule(bad(), z3.And(body, mismatch))
                            elif ref_done and allow_stuttering:
                                next_head = _relation_call(
                                    relation_by_pair[(None, cand_edge.target)],
                                    (*ref_values, *cand_values),
                                )
                                fixedpoint.rule(next_head, body)
                            elif cand_done and allow_stuttering:
                                next_head = _relation_call(
                                    relation_by_pair[(ref_edge.target, None)],
                                    (*ref_values, *cand_values),
                                )
                                fixedpoint.rule(next_head, body)
                            elif ref_done or cand_done:
                                assert misaligned is not None
                                fixedpoint.rule(misaligned(), body)
                            else:
                                next_head = _relation_call(
                                    relation_by_pair[(ref_edge.target, cand_edge.target)],
                                    (*ref_values, *cand_values),
                                )
                                fixedpoint.rule(next_head, body)

            outcome = fixedpoint.query(bad())
            if outcome == z3.sat:
                return VerificationResult(
                    VerificationStatus.REFUTED,
                    0,
                    detail=(
                        "Z3 Spacer reached different return values; a counterexample exists "
                        "(the input witness is not extracted)"
                    ),
                )
            if outcome != z3.unsat:
                return _unknown(f"Z3 Spacer returned unknown: {fixedpoint.reason_unknown()}")

            if not allow_stuttering:
                assert misaligned is not None
                termination_outcome = fixedpoint.query(misaligned())
                if termination_outcome == z3.sat:
                    return _unknown(
                        "a one-sided return is reachable in a cyclic control graph; "
                        "termination equivalence was not proved"
                    )
                if termination_outcome != z3.unsat:
                    return _unknown(
                        f"Z3 Spacer returned unknown: {fixedpoint.reason_unknown()}"
                    )

            return VerificationResult(
                VerificationStatus.VERIFIED,
                0,
                detail=(
                    "Z3 Spacer proved whole-automaton equivalence by unbounded "
                    "product-state reachability"
                ),
            )
        except _UnsupportedSymbolicSemantics as exc:
            return _unknown(str(exc))
        except Exception as exc:  # keep optional-backend failures fail-closed
            return _unknown(f"Z3 encoding/check failed: {type(exc).__name__}: {exc}")


def _load_z3() -> Any:
    try:
        import z3
    except ImportError as exc:
        raise _UnsupportedSymbolicSemantics(
            "optional dependency missing; install zxc[smt] to use Z3BitVectorChecker"
        ) from exc
    return z3


def _configure_solver(
    solver: Any, checker: Z3BitVectorChecker, *, engine: str | None = None
) -> None:
    parameters: dict[str, object] = {"timeout": checker.timeout_ms}
    if checker.resource_limit is not None:
        parameters["rlimit"] = checker.resource_limit
    if engine is not None:
        parameters["engine"] = engine
    solver.set(**parameters)


def _unknown(detail: str) -> VerificationResult:
    return VerificationResult(VerificationStatus.UNKNOWN, 0, detail=detail)


def _declare_vars(fixedpoint: Any, variables: Sequence[Any]) -> None:
    if variables:
        fixedpoint.declare_var(*variables)


def _relation_call(relation: Any, values: Sequence[Any]) -> Any:
    return relation(*values)


def _control_graph_is_acyclic(
    states: Sequence[AutomatonState], initial_state: str
) -> bool:
    """Check only the control-flow graph reachable from its entry state."""
    by_name = {state.name: state for state in states}
    reachable: set[str] = set()
    pending = [initial_state]
    while pending:
        name = pending.pop()
        if name in reachable:
            continue
        reachable.add(name)
        pending.extend(
            edge.target
            for edge in by_name[name].transitions
            if edge.target is not None
        )

    indegree = {name: 0 for name in reachable}
    for name in reachable:
        for edge in by_name[name].transitions:
            if edge.target in reachable:
                indegree[edge.target] += 1
    ready = [name for name, degree in indegree.items() if degree == 0]
    index = 0
    visited = 0
    while index < len(ready):
        name = ready[index]
        index += 1
        visited += 1
        for edge in by_name[name].transitions:
            if edge.target in indegree:
                indegree[edge.target] -= 1
                if indegree[edge.target] == 0:
                    ready.append(edge.target)
    return visited == len(reachable)


def _bv_constant(z3: Any, value: int, width: int) -> Any:
    return z3.BitVecVal(value & ((1 << width) - 1), width)


def _check_bv(z3: Any, expression: Any, width: int, opcode: str) -> Any:
    if not z3.is_bv(expression) or expression.size() != width:
        raise _UnsupportedSymbolicSemantics(
            f"{opcode}.symbolic must return a {width}-bit bit-vector expression"
        )
    return expression


def _normalize_symbolic_outputs(
    z3: Any, result: object, width: int
) -> tuple[Any, ...]:
    if isinstance(result, int) or z3.is_bv(result):
        values = (result,)
    else:
        try:
            values = tuple(result)  # type: ignore[arg-type]
        except TypeError as exc:
            raise _UnsupportedSymbolicSemantics(
                "symbolic_oracle must return an integer or a sequence of outputs"
            ) from exc
    normalized: list[Any] = []
    for value in values:
        if isinstance(value, int):
            value = _bv_constant(z3, value, width)
        normalized.append(_check_bv(z3, value, width, "symbolic_oracle"))
    return tuple(normalized)


def _symbolic_program(
    z3: Any,
    program: Program,
    isa: InstructionSet,
    inputs: Sequence[Any],
) -> tuple[Any, ...]:
    registers = list(inputs)
    for instruction in program.instructions:
        opcode = isa.opcode(instruction.opcode)
        if opcode.symbolic is None:
            raise _UnsupportedSymbolicSemantics(
                f"opcode {opcode.name!r} has no symbolic semantics"
            )
        arguments = tuple(
            registers[reference]
            for reference in instruction.operands[: opcode.arity]
        )
        expression = opcode.symbolic(arguments, isa.width)
        expression = _check_bv(z3, expression, isa.width, opcode.name)
        registers.append(z3.simplify(expression))
    return tuple(registers[reference] for reference in program.outputs)


def _symbolic_entry(
    z3: Any,
    operands: Sequence[EntryOperand],
    inputs: Sequence[Any],
    width: int,
) -> tuple[Any, ...]:
    values: list[Any] = []
    for operand in operands:
        if isinstance(operand, InputValue):
            values.append(inputs[operand.index])
        elif isinstance(operand, Immediate):
            values.append(_bv_constant(z3, operand.value, width))
        else:  # validated callers should make this unreachable
            raise _UnsupportedSymbolicSemantics(
                f"unsupported entry operand {operand!r}"
            )
    return tuple(values)


def _symbolic_ir_operand(
    z3: Any, operand: Operand, registers: Sequence[Any], width: int
) -> Any:
    if isinstance(operand, Register):
        value = registers[operand.index]
        if value is None:
            raise _UnsupportedSymbolicSemantics(
                f"reference reads undefined register r{operand.index}"
            )
        return value
    if isinstance(operand, Immediate):
        return _bv_constant(z3, operand.value, width)
    raise _UnsupportedSymbolicSemantics(f"unsupported IR operand {operand!r}")


def _symbolic_reference_edges(
    z3: Any,
    state: AutomatonState[IRInstruction],
    parameters: Sequence[Any],
    width: int,
) -> tuple[tuple[Transition, Any, tuple[Any, ...]], ...]:
    registers: list[Any | None] = [None] * state.num_registers
    for index, value in enumerate(parameters):
        registers[index] = value
    for instruction in state.instructions:
        args = tuple(
            _symbolic_ir_operand(z3, operand, registers, width)
            for operand in instruction.operands
        )
        if instruction.opcode == "MOV":
            result = args[0]
        elif instruction.opcode == "NOT":
            result = ~args[0]
        elif instruction.opcode == "ADD":
            result = args[0] + args[1]
        elif instruction.opcode == "SUB":
            result = args[0] - args[1]
        elif instruction.opcode == "AND":
            result = args[0] & args[1]
        elif instruction.opcode == "OR":
            result = args[0] | args[1]
        elif instruction.opcode == "XOR":
            result = args[0] ^ args[1]
        else:  # validation currently limits reference IR to the operations above
            raise _UnsupportedSymbolicSemantics(
                f"unsupported reference instruction {instruction.opcode!r}"
            )
        registers[instruction.dst] = z3.simplify(result)

    return _symbolic_edges(
        z3,
        state.transitions,
        lambda operand: _symbolic_ir_operand(z3, operand, registers, width),
    )


def _symbolic_candidate_edges(
    z3: Any,
    state: MachineState,
    parameters: Sequence[Any],
    isa: InstructionSet,
    width: int,
) -> tuple[tuple[Transition, Any, tuple[Any, ...]], ...]:
    outputs = _symbolic_program(z3, state.program, isa, parameters)
    return _symbolic_edges(
        z3,
        state.transitions,
        lambda operand: _symbolic_machine_operand(z3, operand, outputs, width),
    )


def _symbolic_machine_operand(
    z3: Any, operand: Operand, outputs: Sequence[Any], width: int
) -> Any:
    if isinstance(operand, Register):
        return outputs[operand.index]
    if isinstance(operand, Immediate):
        return _bv_constant(z3, operand.value, width)
    raise _UnsupportedSymbolicSemantics(f"unsupported machine operand {operand!r}")


def _symbolic_edges(
    z3: Any,
    transitions: Sequence[Transition],
    read_operand: Any,
) -> tuple[tuple[Transition, Any, tuple[Any, ...]], ...]:
    result: list[tuple[Transition, Any, tuple[Any, ...]]] = []
    earlier_guards: list[Any] = []
    for edge in transitions:
        if edge.condition is None:
            path = z3.And(*(z3.Not(guard) for guard in earlier_guards))
        else:
            lhs = read_operand(edge.condition.lhs)
            rhs = read_operand(edge.condition.rhs)
            guard = _symbolic_condition(z3, edge.condition, lhs, rhs)
            path = z3.And(
                *(z3.Not(previous) for previous in earlier_guards),
                guard,
            )
            earlier_guards.append(guard)
        arguments = tuple(read_operand(operand) for operand in edge.arguments)
        result.append((edge, z3.simplify(path), arguments))
    return tuple(result)


def _symbolic_condition(z3: Any, condition: Condition, lhs: Any, rhs: Any) -> Any:
    if condition.opcode == "EQ":
        return lhs == rhs
    if condition.opcode == "NE":
        return lhs != rhs
    if condition.opcode == "ULT":
        return z3.ULT(lhs, rhs)
    if condition.opcode == "ULE":
        return z3.ULE(lhs, rhs)
    if condition.opcode == "UGT":
        return z3.UGT(lhs, rhs)
    if condition.opcode == "UGE":
        return z3.UGE(lhs, rhs)
    raise _UnsupportedSymbolicSemantics(
        f"unsupported branch condition {condition.opcode!r}"
    )
