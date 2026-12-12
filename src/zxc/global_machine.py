"""ISA-level finite-state candidates and whole-automaton verification.

The source :class:`AutomatonIR` remains the immutable reference. A
``MachineAutomaton`` is a separate search candidate: each block is a fixed-slot
SSA ``Program`` over a target ISA, while transition operands select entries in
that block's program-output vector. Extra internal parameters can be reserved
for MCMC dataflow moves without changing the source IR.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from typing import Callable, Sequence

from .automata import (
    AutomatonIR,
    AutomatonState,
    Condition,
    EntryOperand,
    ExecutionLimitError,
    Immediate,
    InputValue,
    IRInstruction,
    Operand,
    Register,
    Transition,
    _condition_holds,
    _read_operand,
    _validate_control_graph,
)
from .ir import Program
from .isa import InstructionSet
from .verify import (
    VerificationResult,
    VerificationStatus,
    all_inputs,
)


@dataclass(frozen=True, slots=True)
class MachineState:
    """A block-level ISA program plus its fixed transition table.

    ``Transition`` registers index the program's *output vector*, not its
    internal SSA register file. ``base_num_params`` records the source block's
    original interface; the remaining parameters are search-only slots.
    """

    name: str
    base_num_params: int
    num_params: int
    program: Program
    transitions: tuple[Transition, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("machine state name cannot be empty")
        object.__setattr__(self, "transitions", tuple(self.transitions))

    @property
    def num_registers(self) -> int:
        """Number of local SSA values, for shared control-graph validation."""
        return self.num_params + len(self.program.instructions)


@dataclass(frozen=True, slots=True)
class MachineAutomaton:
    """Finite-state target candidate. The source ``AutomatonIR`` is unchanged."""

    width: int
    num_inputs: int
    num_outputs: int
    states: tuple[MachineState, ...]
    initial_state: str
    entry_arguments: tuple[EntryOperand, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "entry_arguments", tuple(self.entry_arguments))

    def validate(self, isa: InstructionSet) -> None:
        if self.width != isa.width:
            raise ValueError(f"candidate width {self.width} does not match ISA width {isa.width}")
        if self.num_inputs < 0 or self.num_outputs < 1:
            raise ValueError("invalid candidate input/output count")
        if not self.states:
            raise ValueError("machine automaton must contain at least one state")
        if any(state.base_num_params < 0 or state.base_num_params > state.num_params for state in self.states):
            raise ValueError("base parameter count must be between zero and num_params")
        by_name = _validate_control_graph(self.states, self.initial_state, self.num_outputs)
        initial = by_name[self.initial_state]
        if len(self.entry_arguments) != initial.num_params:
            raise ValueError("entry argument count does not match initial machine parameters")
        for source in self.entry_arguments:
            if isinstance(source, InputValue):
                if source.index >= self.num_inputs:
                    raise ValueError(f"entry input {source.index} is out of range")
            elif not isinstance(source, Immediate):
                raise TypeError(f"unsupported machine entry operand: {source!r}")

        for state in self.states:
            state.program.validate(isa, state.num_params)
            output_count = len(state.program.outputs)
            for edge in state.transitions:
                if edge.condition is not None:
                    if edge.condition.opcode not in {"EQ", "NE", "ULT", "ULE", "UGT", "UGE"}:
                        raise ValueError(f"unsupported machine condition {edge.condition.opcode!r}")
                    values = (edge.condition.lhs, edge.condition.rhs)
                else:
                    values = ()
                values += edge.arguments
                for value in values:
                    if isinstance(value, Register):
                        if value.index >= output_count:
                            raise ValueError(
                                f"{state.name}: output slot {value.index} is out of range "
                                f"(there are {output_count} slots)"
                            )
                    elif not isinstance(value, Immediate):
                        raise TypeError(f"unsupported machine transition operand: {value!r}")

    def execute(
        self,
        isa: InstructionSet,
        inputs: Sequence[int],
        *,
        max_steps: int = 10_000,
    ) -> tuple[int, ...]:
        """Execute one target candidate with exact ISA semantics."""
        self.validate(isa)
        if len(inputs) != self.num_inputs:
            raise ValueError(f"expected {self.num_inputs} inputs, got {len(inputs)}")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        mask = (1 << self.width) - 1
        external = tuple(int(value) & mask for value in inputs)
        by_name = {state.name: state for state in self.states}
        state = by_name[self.initial_state]
        parameters = tuple(_read_entry(source, external, mask) for source in self.entry_arguments)

        for _ in range(max_steps):
            outputs = isa.execute(state.program, state.num_params, parameters)
            selected: Transition | None = None
            for edge in state.transitions:
                if edge.condition is None or _machine_condition_holds(edge.condition, outputs, mask):
                    selected = edge
                    break
            if selected is None:
                raise RuntimeError(f"{state.name}: machine transition table had no matching row")
            payload = tuple(_read_machine_operand(value, outputs, mask) for value in selected.arguments)
            if selected.target is None:
                return payload
            state = by_name[selected.target]
            parameters = payload

        raise ExecutionLimitError(
            f"machine automaton did not halt within {max_steps} block executions "
            f"(last state: {state.name!r})"
        )


def _read_entry(source: EntryOperand, inputs: Sequence[int], mask: int) -> int:
    if isinstance(source, InputValue):
        return inputs[source.index] & mask
    return source.value & mask


def _read_machine_operand(operand: Operand, outputs: Sequence[int], mask: int) -> int:
    if isinstance(operand, Register):
        return int(outputs[operand.index]) & mask
    return operand.value & mask


def _machine_condition_holds(
    condition: Condition, outputs: Sequence[int], mask: int
) -> bool:
    lhs = _read_machine_operand(condition.lhs, outputs, mask)
    rhs = _read_machine_operand(condition.rhs, outputs, mask)
    if condition.opcode == "EQ":
        return lhs == rhs
    if condition.opcode == "NE":
        return lhs != rhs
    if condition.opcode == "ULT":
        return lhs < rhs
    if condition.opcode == "ULE":
        return lhs <= rhs
    if condition.opcode == "UGT":
        return lhs > rhs
    return lhs >= rhs  # UGE


def _reachable_machine_states(machine: MachineAutomaton) -> frozenset[str]:
    states = {state.name: state for state in machine.states}
    reachable: set[str] = set()
    pending = [machine.initial_state]
    while pending:
        name = pending.pop()
        if name in reachable:
            continue
        reachable.add(name)
        pending.extend(
            edge.target
            for edge in states[name].transitions
            if edge.target is not None and edge.target not in reachable
        )
    return frozenset(reachable)


def _abstract_machine_outputs(
    state: MachineState,
    isa: InstructionSet,
    parameters: tuple[int | None, ...],
) -> tuple[int | None, ...]:
    """Evaluate constants through one ISA block; ``None`` means unknown."""
    mask = (1 << isa.width) - 1
    values = list(parameters)
    for instruction in state.program.instructions:
        opcode = isa.opcode(instruction.opcode)
        operands = tuple(values[index] for index in instruction.operands[: opcode.arity])
        result: int | None = None
        if all(value is not None for value in operands):
            try:
                evaluated = opcode.exact(*(int(value) for value in operands))
            except Exception:
                # A plugin's exact evaluator is authoritative; if it cannot
                # fold a constant here, retain an unknown instead of guessing.
                evaluated = None
            if isinstance(evaluated, int):
                result = evaluated & mask
        values.append(result)
    return tuple(values[index] for index in state.program.outputs)


def _abstract_operand(
    operand: Operand,
    outputs: tuple[int | None, ...],
    mask: int,
) -> int | None:
    if isinstance(operand, Immediate):
        return operand.value & mask
    return outputs[operand.index]


def _merge_constant_inputs(
    incoming: Sequence[tuple[int | None, ...]],
) -> tuple[int | None, ...]:
    if not incoming:
        raise ValueError("cannot merge an empty set of parameter values")
    merged: list[int | None] = []
    for values in zip(*incoming):
        first = values[0]
        merged.append(
            first
            if first is not None and all(value == first for value in values[1:])
            else None
        )
    return tuple(merged)


def _machine_parameter_constants(
    machine: MachineAutomaton,
    isa: InstructionSet,
    reachable: frozenset[str],
) -> dict[str, tuple[int | None, ...]]:
    """Conservatively propagate constants over every structurally reachable edge."""
    states = {state.name: state for state in machine.states}
    incoming: dict[str, dict[tuple[str, int], tuple[int | None, ...]]] = {
        name: {} for name in reachable
    }
    initial_values = tuple(
        None if isinstance(value, InputValue) else value.value & ((1 << machine.width) - 1)
        for value in machine.entry_arguments
    )
    incoming[machine.initial_state][("<entry>", -1)] = initial_values
    parameters: dict[str, tuple[int | None, ...] | None] = {
        name: None for name in reachable
    }
    parameters[machine.initial_state] = initial_values
    pending = deque((machine.initial_state,))
    queued = {machine.initial_state}
    mask = (1 << machine.width) - 1

    while pending:
        name = pending.popleft()
        queued.discard(name)
        state = states[name]
        state_parameters = parameters[name]
        if state_parameters is None:
            continue
        outputs = _abstract_machine_outputs(state, isa, state_parameters)
        for edge_index, edge in enumerate(state.transitions):
            if edge.target is None or edge.target not in reachable:
                continue
            edge_values = tuple(
                _abstract_operand(argument, outputs, mask)
                for argument in edge.arguments
            )
            incoming[edge.target][(name, edge_index)] = edge_values
            merged = _merge_constant_inputs(tuple(incoming[edge.target].values()))
            if merged != parameters[edge.target]:
                parameters[edge.target] = merged
                if edge.target not in queued:
                    pending.append(edge.target)
                    queued.add(edge.target)

    return {
        name: values if values is not None else (None,) * states[name].num_params
        for name, values in parameters.items()
    }


def _known_condition_result(
    condition: Condition,
    outputs: tuple[int | None, ...],
    mask: int,
) -> bool | None:
    if condition.lhs == condition.rhs:
        if condition.opcode in {"EQ", "ULE", "UGE"}:
            return True
        if condition.opcode in {"NE", "ULT", "UGT"}:
            return False
    lhs = _abstract_operand(condition.lhs, outputs, mask)
    rhs = _abstract_operand(condition.rhs, outputs, mask)
    if lhs is None or rhs is None:
        return None
    if condition.opcode == "EQ":
        return lhs == rhs
    if condition.opcode == "NE":
        return lhs != rhs
    if condition.opcode == "ULT":
        return lhs < rhs
    if condition.opcode == "ULE":
        return lhs <= rhs
    if condition.opcode == "UGT":
        return lhs > rhs
    return lhs >= rhs  # UGE


def _simplify_machine_cfg(machine: MachineAutomaton, isa: InstructionSet) -> MachineAutomaton:
    """Fold provably constant guards and remove unreachable states.

    This is a syntactic/abstract-interpretation proposal only. Callers must
    still run ``verify_automaton_candidate`` against the original source IR
    before accepting the returned machine.
    """
    machine.validate(isa)
    current = machine
    while True:
        reachable = _reachable_machine_states(current)
        reachable_states = tuple(
            state for state in current.states if state.name in reachable
        )
        pruned = (
            current
            if len(reachable_states) == len(current.states)
            else replace(current, states=reachable_states)
        )
        constants = _machine_parameter_constants(pruned, isa, reachable)
        simplified_states: list[MachineState] = []
        mask = (1 << pruned.width) - 1
        for state in pruned.states:
            outputs = _abstract_machine_outputs(state, isa, constants[state.name])
            transitions: list[Transition] = []
            for edge in state.transitions:
                if edge.condition is None:
                    transitions.append(edge)
                    break
                outcome = _known_condition_result(edge.condition, outputs, mask)
                if outcome is False:
                    continue
                if outcome is True:
                    transitions.append(
                        Transition(edge.target, None, edge.arguments)
                    )
                    break
                transitions.append(edge)
            simplified_states.append(
                state
                if tuple(transitions) == state.transitions
                else replace(state, transitions=tuple(transitions))
            )
        simplified = replace(pruned, states=tuple(simplified_states))
        simplified.validate(isa)
        if simplified == current:
            return current
        current = simplified


GlobalFormalChecker = Callable[
    [AutomatonIR, MachineAutomaton, InstructionSet], bool | VerificationResult | None
]


def _step_reference(
    ir: AutomatonIR,
    state_name: str,
    parameters: tuple[int, ...],
) -> tuple[str | None, tuple[int, ...]]:
    state = next(state for state in ir.states if state.name == state_name)
    mask = (1 << ir.width) - 1
    registers: list[int | None] = [None] * state.num_registers
    for index, value in enumerate(parameters):
        registers[index] = value & mask

    for instruction in state.instructions:
        args = tuple(_read_operand(operand, registers, mask) for operand in instruction.operands)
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
        else:  # XOR
            result = args[0] ^ args[1]
        registers[instruction.dst] = result & mask

    selected: Transition | None = None
    for edge in state.transitions:
        if edge.condition is None or _condition_holds(edge.condition, registers, mask):
            selected = edge
            break
    if selected is None:
        raise RuntimeError(f"{state.name}: reference transition table had no matching row")
    payload = tuple(_read_operand(operand, registers, mask) for operand in selected.arguments)
    return selected.target, payload


def _step_candidate(
    machine: MachineAutomaton,
    isa: InstructionSet,
    state_name: str,
    parameters: tuple[int, ...],
) -> tuple[str | None, tuple[int, ...]]:
    state = next(state for state in machine.states if state.name == state_name)
    mask = (1 << machine.width) - 1
    outputs = isa.execute(state.program, state.num_params, parameters)
    selected: Transition | None = None
    for edge in state.transitions:
        if edge.condition is None or _machine_condition_holds(edge.condition, outputs, mask):
            selected = edge
            break
    if selected is None:
        raise RuntimeError(f"{state.name}: candidate transition table had no matching row")
    payload = tuple(_read_machine_operand(operand, outputs, mask) for operand in selected.arguments)
    return selected.target, payload


@dataclass(frozen=True, slots=True)
class _InputTraceProof:
    """One successful exact product trace and its candidate-state dependencies."""

    candidate_dependencies: tuple[MachineState, ...]
    detail: str


class _ProductTraceCache:
    """Bounded run-local caches for exact steps and finite-input trace proofs.

    A cached input trace is only reused when the same initial product
    configuration is reached and every candidate state on the old trace is the
    same immutable object. This is a complete per-input summary, not a formal
    universal invariant; the enclosing verifier still covers the whole finite
    input domain.
    """

    def __init__(
        self,
        reference: AutomatonIR,
        isa: InstructionSet,
        *,
        cache_steps: bool,
        cache_traces: bool,
        max_entries_per_cache: int = 16_384,
    ) -> None:
        if max_entries_per_cache < 1:
            raise ValueError("max_entries_per_cache must be positive")
        if not cache_steps and not cache_traces:
            raise ValueError("at least one product-trace cache must be enabled")
        if not isa.cacheable_exact_semantics:
            raise ValueError(
                "verification caching requires cacheable exact ISA semantics"
            )
        self._reference = reference
        self._isa = isa
        self._reference_by_name = {state.name: state for state in reference.states}
        self._max_entries_per_cache = max_entries_per_cache
        self.cache_steps = cache_steps
        self.cache_traces = cache_traces
        self._reference_steps: OrderedDict[
            tuple[int, tuple[int, ...]],
            tuple[AutomatonState[IRInstruction], tuple[str | None, tuple[int, ...]]],
        ] = OrderedDict()
        self._candidate_steps: OrderedDict[
            tuple[int, tuple[int, ...]],
            tuple[MachineState, tuple[str | None, tuple[int, ...]]],
        ] = OrderedDict()
        self._input_trace_proofs: OrderedDict[
            tuple[int, tuple[int, ...], int, tuple[int, ...]],
            _InputTraceProof,
        ] = OrderedDict()
        self.step_hits = 0
        self.step_misses = 0
        self.step_evictions = 0
        self.trace_hits = 0
        self.trace_misses = 0
        self.trace_invalidations = 0
        self.trace_evictions = 0

    @property
    def step_entries(self) -> int:
        return len(self._reference_steps) + len(self._candidate_steps)

    @property
    def trace_entries(self) -> int:
        return len(self._input_trace_proofs)

    def matches_binding(self, reference: AutomatonIR, isa: InstructionSet) -> bool:
        """Whether this cache still belongs to the exact, certified semantics."""
        return (
            reference is self._reference
            and isa is self._isa
            and isa.cacheable_exact_semantics
        )

    def _get_or_compute_step(
        self,
        cache: OrderedDict[
            tuple[int, tuple[int, ...]],
            tuple[object, tuple[str | None, tuple[int, ...]]],
        ],
        state: object,
        parameters: tuple[int, ...],
        compute: Callable[[], tuple[str | None, tuple[int, ...]]],
    ) -> tuple[str | None, tuple[int, ...]]:
        key = (id(state), parameters)
        try:
            cached_state, cached_value = cache.pop(key)
        except KeyError:
            pass
        else:
            if cached_state is state:
                cache[key] = (state, cached_value)
                self.step_hits += 1
                return cached_value

        if self.cache_steps:
            self.step_misses += 1
        value = compute()
        if self.cache_steps:
            cache[key] = (state, value)
            if len(cache) > self._max_entries_per_cache:
                cache.popitem(last=False)
                self.step_evictions += 1
        return value

    def reference_step(
        self,
        state_name: str,
        parameters: tuple[int, ...],
    ) -> tuple[str | None, tuple[int, ...]]:
        state = self._reference_by_name[state_name]
        return self._get_or_compute_step(
            self._reference_steps,
            state,
            parameters,
            lambda: _step_reference(self._reference, state_name, parameters),
        )

    def candidate_step(
        self,
        machine: MachineAutomaton,
        state: MachineState,
        parameters: tuple[int, ...],
    ) -> tuple[str | None, tuple[int, ...]]:
        return self._get_or_compute_step(
            self._candidate_steps,
            state,
            parameters,
            lambda: _step_candidate(machine, self._isa, state.name, parameters),
        )

    @staticmethod
    def _input_trace_key(
        reference_state: AutomatonState[IRInstruction],
        reference_parameters: tuple[int, ...],
        candidate_state: MachineState,
        candidate_parameters: tuple[int, ...],
    ) -> tuple[int, tuple[int, ...], int, tuple[int, ...]]:
        return (
            id(reference_state),
            reference_parameters,
            id(candidate_state),
            candidate_parameters,
        )

    def lookup_input_trace(
        self,
        candidate: MachineAutomaton,
        reference_state: AutomatonState[IRInstruction],
        reference_parameters: tuple[int, ...],
        candidate_state: MachineState,
        candidate_parameters: tuple[int, ...],
    ) -> str | None:
        if not self.cache_traces:
            return None
        key = self._input_trace_key(
            reference_state,
            reference_parameters,
            candidate_state,
            candidate_parameters,
        )
        try:
            proof = self._input_trace_proofs.pop(key)
        except KeyError:
            self.trace_misses += 1
            return None

        current_states = {id(state): state for state in candidate.states}
        if all(
            current_states.get(id(state)) is state
            for state in proof.candidate_dependencies
        ):
            self._input_trace_proofs[key] = proof
            self.trace_hits += 1
            return proof.detail

        self.trace_invalidations += 1
        self.trace_misses += 1
        return None

    def remember_input_trace(
        self,
        candidate: MachineAutomaton,
        reference_state: AutomatonState[IRInstruction],
        reference_parameters: tuple[int, ...],
        candidate_state: MachineState,
        candidate_parameters: tuple[int, ...],
        candidate_dependencies: Sequence[MachineState],
        detail: str,
    ) -> None:
        if not self.cache_traces:
            return
        dependencies_by_id = {id(state): state for state in candidate_dependencies}
        proof = _InputTraceProof(tuple(dependencies_by_id.values()), detail)
        key = self._input_trace_key(
            reference_state,
            reference_parameters,
            candidate_state,
            candidate_parameters,
        )
        self._input_trace_proofs.pop(key, None)
        self._input_trace_proofs[key] = proof
        if len(self._input_trace_proofs) > self._max_entries_per_cache:
            self._input_trace_proofs.popitem(last=False)
            self.trace_evictions += 1


def _product_trace_matches(
    reference: AutomatonIR,
    candidate: MachineAutomaton,
    isa: InstructionSet,
    inputs: Sequence[int],
    max_product_states: int,
    *,
    step_cache: _ProductTraceCache | None = None,
) -> tuple[bool | None, str]:
    """Compare function outcomes while letting a returned side stutter.

    Internal block counts are not observable: one machine may reach its return
    before the other, provided the other eventually returns the same tuple. A
    repeated product configuration with both sides active means both diverge;
    with only one side active it proves a termination mismatch.
    """
    mask = (1 << reference.width) - 1
    external = tuple(int(value) & mask for value in inputs)
    reference_by_name = {state.name: state for state in reference.states}
    candidate_by_name = {state.name: state for state in candidate.states}
    reference_state: str | None = reference.initial_state
    candidate_state: str | None = candidate.initial_state
    reference_params = tuple(
        _read_entry(value, external, mask) for value in reference.entry_arguments or ()
    )
    candidate_params = tuple(
        _read_entry(value, external, mask) for value in candidate.entry_arguments
    )
    initial_reference_params = reference_params
    initial_candidate_params = candidate_params
    reference_initial_state = reference_by_name[reference.initial_state]
    candidate_initial_state = candidate_by_name[candidate.initial_state]
    if step_cache is not None and step_cache.cache_traces:
        cached_detail = step_cache.lookup_input_trace(
            candidate,
            reference_initial_state,
            initial_reference_params,
            candidate_initial_state,
            initial_candidate_params,
        )
        if cached_detail is not None:
            return True, cached_detail

    visited_candidate_states: dict[int, MachineState] = {}

    def remember_matching_trace(detail: str) -> None:
        if step_cache is not None and step_cache.cache_traces:
            step_cache.remember_input_trace(
                candidate,
                reference_initial_state,
                initial_reference_params,
                candidate_initial_state,
                initial_candidate_params,
                tuple(visited_candidate_states.values()),
                detail,
            )

    reference_return: tuple[int, ...] | None = None
    candidate_return: tuple[int, ...] | None = None
    seen: set[tuple[object, ...]] = set()

    for _ in range(max_product_states):
        configuration = (
            reference_state,
            reference_params,
            reference_return,
            candidate_state,
            candidate_params,
            candidate_return,
        )
        if configuration in seen:
            if reference_return is None and candidate_return is None:
                detail = "both executions enter a repeated product state"
                remember_matching_trace(detail)
                return True, detail
            diverging_side = (
                "candidate"
                if reference_return is not None
                else "reference"
            )
            return False, f"{diverging_side} diverges after the other execution returned"
        seen.add(configuration)

        if reference_return is None:
            if reference_state is None:
                return False, "reference execution lost its active state"
            if step_cache is None:
                next_reference, reference_payload = _step_reference(
                    reference, reference_state, reference_params
                )
            else:
                next_reference, reference_payload = step_cache.reference_step(
                    reference_state,
                    reference_params,
                )
            if next_reference is None:
                reference_state = None
                reference_params = ()
                reference_return = reference_payload
            elif next_reference not in reference_by_name:
                return False, "reference execution selected an unknown state"
            else:
                reference_state = next_reference
                reference_params = reference_payload

        if candidate_return is None:
            if candidate_state is None:
                return False, "candidate execution lost its active state"
            if step_cache is None:
                next_candidate, candidate_payload = _step_candidate(
                    candidate,
                    isa,
                    candidate_state,
                    candidate_params,
                )
            else:
                candidate_machine_state = candidate_by_name[candidate_state]
                if step_cache.cache_traces:
                    visited_candidate_states.setdefault(
                        id(candidate_machine_state), candidate_machine_state
                    )
                next_candidate, candidate_payload = step_cache.candidate_step(
                    candidate,
                    candidate_machine_state,
                    candidate_params,
                )
            if next_candidate is None:
                candidate_state = None
                candidate_params = ()
                candidate_return = candidate_payload
            elif next_candidate not in candidate_by_name:
                return False, "candidate execution selected an unknown state"
            else:
                candidate_state = next_candidate
                candidate_params = candidate_payload

        if reference_return is not None and candidate_return is not None:
            if reference_return == candidate_return:
                detail = "both executions return the same values"
                remember_matching_trace(detail)
                return True, detail
            return False, (
                f"reference returned {reference_return}; "
                f"candidate returned {candidate_return}"
            )

    return None, f"product-state exploration exceeded {max_product_states} configurations"


def verify_automaton_candidate(
    reference: AutomatonIR,
    candidate: MachineAutomaton,
    isa: InstructionSet,
    *,
    max_exhaustive_bits: int = 16,
    random_trials: int = 512,
    max_product_states: int = 100_000,
    formal_checker: GlobalFormalChecker | None = None,
    seed: int = 0,
    _step_cache: _ProductTraceCache | None = None,
) -> VerificationResult:
    """Compare an ISA-level FSM candidate against the unchanged source IR.

    For each input, a product-state walk lets a returned side stutter until the
    other returns, then compares values; a repeated product state detects joint
    divergence or a return-versus-divergence mismatch. Small external input
    domains are exhaustive. Larger domains are only refuted by random
    counterexamples; they remain ``UNKNOWN``
    without a caller-supplied formal checker.
    """
    reference.validate()
    candidate.validate(isa)
    if (
        reference.width != candidate.width
        or reference.num_inputs != candidate.num_inputs
        or reference.num_outputs != candidate.num_outputs
    ):
        raise ValueError("candidate external signature does not match the reference")
    if max_exhaustive_bits < 0 or random_trials < 0 or max_product_states < 1:
        raise ValueError("invalid verification limits")
    active_cache = (
        _step_cache
        if _step_cache is not None and _step_cache.matches_binding(reference, isa)
        else None
    )

    exhaustive = reference.num_inputs * reference.width <= max_exhaustive_bits
    if exhaustive:
        cases = all_inputs(reference.num_inputs, reference.width)
    else:
        import random

        rng = random.Random(seed)
        mask = (1 << reference.width) - 1
        cases = (
            tuple(rng.getrandbits(reference.width) & mask for _ in range(reference.num_inputs))
            for _ in range(max(0, random_trials))
        )

    checked = 0
    unknown_seen = False
    for inputs in cases:
        matches, detail = _product_trace_matches(
            reference,
            candidate,
            isa,
            inputs,
            max_product_states,
            step_cache=active_cache if exhaustive else None,
        )
        checked += 1
        if matches is False:
            return VerificationResult(
                VerificationStatus.REFUTED,
                checked,
                tuple(inputs),
                detail,
            )
        if matches is None:
            unknown_seen = True

    if exhaustive and not unknown_seen:
        return VerificationResult(
            VerificationStatus.VERIFIED,
            checked,
            detail="exhaustive product-state equivalence check",
        )
    if formal_checker is not None:
        proof_result = formal_checker(reference, candidate, isa)
        if isinstance(proof_result, VerificationResult):
            return VerificationResult(
                proof_result.status,
                checked + proof_result.checked_inputs,
                proof_result.counterexample,
                proof_result.detail or "whole-automaton formal checker returned a result",
            )
        if proof_result is True:
            return VerificationResult(
                VerificationStatus.VERIFIED,
                checked,
                detail="tests plus whole-automaton formal checker",
            )
        if proof_result is False:
            return VerificationResult(
                VerificationStatus.REFUTED,
                checked,
                detail="whole-automaton formal checker found inequivalence",
            )
    if unknown_seen:
        detail = "product-state limit reached on at least one input"
    elif checked:
        detail = "random checks passed, but no whole-automaton proof was obtained"
    else:
        detail = "no input samples were checked and no whole-automaton proof was obtained"
    return VerificationResult(VerificationStatus.UNKNOWN, checked, detail=detail)


def _dce_ssa_state(state: AutomatonState) -> AutomatonState:
    """Remove dead unique-destination IR actions and compact local registers."""
    producer = {instruction.dst: index for index, instruction in enumerate(state.instructions)}
    live: set[int] = set()
    pending: list[int] = []
    for edge in state.transitions:
        if edge.condition is not None:
            for operand in (edge.condition.lhs, edge.condition.rhs):
                if isinstance(operand, Register):
                    pending.append(operand.index)
        for operand in edge.arguments:
            if isinstance(operand, Register):
                pending.append(operand.index)
    while pending:
        register = pending.pop()
        if register < state.num_params:
            continue
        index = producer.get(register)
        if index is None or index in live:
            continue
        live.add(index)
        pending.extend(
            operand.index
            for operand in state.instructions[index].operands
            if isinstance(operand, Register)
        )

    remap = {index: index for index in range(state.num_params)}
    instructions: list[IRInstruction] = []
    for index, instruction in enumerate(state.instructions):
        if index not in live:
            continue
        operands = tuple(
            Register(remap[operand.index]) if isinstance(operand, Register) else operand
            for operand in instruction.operands
        )
        destination = state.num_params + len(instructions)
        remap[instruction.dst] = destination
        instructions.append(IRInstruction(instruction.opcode, destination, operands))

    def rewrite(operand: Operand) -> Operand:
        if isinstance(operand, Immediate):
            return operand
        return Register(remap[operand.index])

    transitions = tuple(
        Transition(
            edge.target,
            None
            if edge.condition is None
            else Condition(
                edge.condition.opcode,
                rewrite(edge.condition.lhs),
                rewrite(edge.condition.rhs),
            ),
            tuple(rewrite(operand) for operand in edge.arguments),
        )
        for edge in state.transitions
    )
    return AutomatonState(
        state.name,
        state.num_params,
        state.num_params + len(instructions),
        tuple(instructions),
        transitions,
    )


def machine_to_automaton_ir(
    machine: MachineAutomaton,
    isa: InstructionSet,
) -> AutomatonIR:
    """Lower a machine candidate back into the existing AutomatonIR contract.

    This creates a separate candidate IR; it never mutates the source IR.
    The default mini-ISA and NAND/NOR/XNOR expand to the current IR ALU. ISA
    extensions with non-constant operations need an explicit lowering before
    they can use the existing x86-64 backend.
    """
    machine.validate(isa)
    mask = (1 << machine.width) - 1
    lowered_states: list[AutomatonState] = []

    for state in machine.states:
        input_count = state.num_params
        local_values: dict[int, Operand] = {
            index: Register(index) for index in range(input_count)
        }
        instructions: list[IRInstruction] = []
        next_register = input_count

        def read_program_register(reference: int) -> Operand:
            if reference < input_count:
                return Register(reference)
            if reference not in local_values:
                raise ValueError(f"program reads unmapped register {reference}")
            return local_values[reference]

        for index, instruction in enumerate(state.program.instructions):
            op = isa.opcode(instruction.opcode)
            program_result = input_count + index
            if op.name == InstructionSet.NOP_NAME:
                local_values[program_result] = read_program_register(instruction.operands[0])
                continue
            if op.arity == 0:
                value = op.exact()
                if not isinstance(value, int):
                    raise TypeError(f"{op.name}.exact must return int")
                local_values[program_result] = Immediate(value & mask)
                continue

            operands = tuple(
                read_program_register(reference)
                for reference in instruction.operands[: op.arity]
            )
            if op.name in {"MOV", "NOT", "ADD", "SUB", "AND", "OR", "XOR"}:
                destination = next_register
                next_register += 1
                instructions.append(IRInstruction(op.name, destination, operands))
                local_values[program_result] = Register(destination)
            elif op.name in {"NAND", "NOR", "XNOR"}:
                primitive = {"NAND": "AND", "NOR": "OR", "XNOR": "XOR"}[op.name]
                intermediate = next_register
                next_register += 1
                instructions.append(IRInstruction(primitive, intermediate, operands))
                destination = next_register
                next_register += 1
                instructions.append(IRInstruction("NOT", destination, (Register(intermediate),)))
                local_values[program_result] = Register(destination)
            else:
                raise ValueError(f"no AutomatonIR lowering registered for ISA opcode {op.name!r}")

        def output_operand(operand: Operand) -> Operand:
            if isinstance(operand, Immediate):
                return Immediate(operand.value & mask)
            program_register = state.program.outputs[operand.index]
            return read_program_register(program_register)

        transitions = tuple(
            Transition(
                edge.target,
                None
                if edge.condition is None
                else Condition(
                    edge.condition.opcode,
                    output_operand(edge.condition.lhs),
                    output_operand(edge.condition.rhs),
                ),
                tuple(output_operand(value) for value in edge.arguments),
            )
            for edge in state.transitions
        )
        lowered_states.append(
            _dce_ssa_state(
                AutomatonState(
                    state.name,
                    state.num_params,
                    next_register,
                    tuple(instructions),
                    transitions,
                )
            )
        )

    result = AutomatonIR(
        width=machine.width,
        num_inputs=machine.num_inputs,
        num_outputs=machine.num_outputs,
        states=tuple(lowered_states),
        initial_state=machine.initial_state,
        entry_arguments=machine.entry_arguments,
    )
    result.validate()
    return result
