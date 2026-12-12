"""Gradient-guided MCMC over whole finite-state ISA candidates.

The source ``AutomatonIR`` is never mutated. Search candidates are separate
block-local SSA programs plus explicit transition tables. A fixed number of
extra parameter slots makes cross-block dataflow changes part of the MCMC state
without changing the source IR or the candidate dimensions during a chain.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
import time
from typing import Callable, Iterator, Sequence

from .automata import (
    AutomatonIR,
    Condition,
    Immediate,
    InputValue,
    Operand,
    Register,
    Transition,
)
from .global_machine import (
    GlobalFormalChecker,
    _ProductTraceCache,
    MachineAutomaton,
    MachineState,
    _machine_condition_holds,
    _read_entry,
    _read_machine_operand,
    _simplify_machine_cfg,
    machine_to_automaton_ir,
    verify_automaton_candidate,
)
from .ir import Program
from .isa import (
    Instruction,
    InstructionSet,
    Opcode,
    _z3_bitvec_constant,
    mini_bitvector_isa,
)
from .optimizer import SoftGuide, fit_guide, initialize_guide
from .verify import FunctionSpec, VerificationResult, VerificationStatus, all_inputs


@dataclass(frozen=True, slots=True)
class GlobalCostModel:
    """Simple whole-machine latency model; replace or calibrate for a target.

    Local instruction critical paths use opcode latencies from the ISA.
    ``edge_argument_latency`` is charged once per live target parameter on the
    selected edge. ``branch_latency`` is charged for each ordered guard tested;
    ``branch_mispredict_latency`` optionally adds an input-sample estimate based
    on the less frequent outcome at each static guard site. Repeated machine
    configurations cost a prefix plus one loop cycle, not an
    estimated full trip count; traces exceeding ``max_trace_steps`` are treated
    as infinite-cost. These defaults are placeholders, not hardware measurements.
    """

    edge_argument_latency: float = 0.25
    branch_latency: float = 0.25
    return_value_latency: float = 0.0
    aggregation: str = "mean"
    max_trace_steps: int = 20_000
    branch_mispredict_latency: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("edge_argument_latency", self.edge_argument_latency),
            ("branch_latency", self.branch_latency),
            ("branch_mispredict_latency", self.branch_mispredict_latency),
            ("return_value_latency", self.return_value_latency),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.aggregation not in {"mean", "worst"}:
            raise ValueError("aggregation must be 'mean' or 'worst'")
        if self.max_trace_steps < 1:
            raise ValueError("max_trace_steps must be at least 1")


AutomatonCostFunction = Callable[
    [MachineAutomaton, InstructionSet, Sequence[Sequence[int]]], float
]


def _all_immediates(ir: AutomatonIR) -> tuple[int, ...]:
    values = {0, 1, (1 << ir.width) - 1}
    for source in ir.entry_arguments or ():
        if isinstance(source, Immediate):
            values.add(source.value & ((1 << ir.width) - 1))
    for state in ir.states:
        for instruction in state.instructions:
            values.update(
                operand.value & ((1 << ir.width) - 1)
                for operand in instruction.operands
                if isinstance(operand, Immediate)
            )
        for edge in state.transitions:
            if edge.condition is not None:
                values.update(
                    operand.value & ((1 << ir.width) - 1)
                    for operand in (edge.condition.lhs, edge.condition.rhs)
                    if isinstance(operand, Immediate)
                )
            values.update(
                operand.value & ((1 << ir.width) - 1)
                for operand in edge.arguments
                if isinstance(operand, Immediate)
            )
    return tuple(sorted(values))


def _augment_isa_with_immediates(
    ir: AutomatonIR,
    isa: InstructionSet,
) -> tuple[InstructionSet, dict[int, str]]:
    if isa.width != ir.width:
        raise ValueError(f"ISA width {isa.width} does not match IR width {ir.width}")
    user_ops = [op for op in isa.opcodes if op.name != InstructionSet.NOP_NAME]
    names = {op.name for op in user_ops}
    constants: dict[int, str] = {}
    added: list[Opcode] = []
    for value in _all_immediates(ir):
        base_name = f"__zxc_global_const_{value:x}"
        name = base_name
        suffix = 0
        while name in names:
            suffix += 1
            name = f"{base_name}_{suffix}"
        names.add(name)
        bits = tuple(float((value >> bit) & 1) for bit in range(ir.width))
        added.append(
            Opcode(
                name,
                0,
                lambda value=value: value,
                lambda _args, bits=bits: bits,
                latency=0.0,
                symbolic=lambda _args, width, value=value: _z3_bitvec_constant(
                    value, width
                ),
            )
        )
        constants[value] = name
    return (
        InstructionSet(
            ir.width,
            (*user_ops, *added),
            cacheable_exact_semantics=isa.cacheable_exact_semantics,
        ),
        constants,
    )


def _seed_machine(
    ir: AutomatonIR,
    isa: InstructionSet,
    constants: dict[int, str],
    *,
    extra_params: int,
    extra_instruction_slots: int,
) -> MachineAutomaton:
    mask = (1 << ir.width) - 1
    seeded_states: list[MachineState] = []

    for state in ir.states:
        input_count = state.num_params + extra_params
        environment: dict[int, int] = {index: index for index in range(state.num_params)}
        instructions: list[Instruction] = []
        constant_registers: dict[int, int] = {}

        def constant_ref(value: int) -> int:
            normalized = value & mask
            if normalized not in constant_registers:
                instructions.append(isa.make_instruction(constants[normalized]))
                constant_registers[normalized] = input_count + len(instructions) - 1
            return constant_registers[normalized]

        def operand_ref(operand: Operand) -> int:
            if isinstance(operand, Register):
                return environment[operand.index]
            return constant_ref(operand.value)

        for source_instruction in state.instructions:
            if source_instruction.opcode == "MOV":
                environment[source_instruction.dst] = operand_ref(source_instruction.operands[0])
                continue
            target_opcode = isa.opcode(source_instruction.opcode)
            if target_opcode.arity != len(source_instruction.operands):
                raise ValueError(
                    f"target opcode {target_opcode.name} has arity {target_opcode.arity}, "
                    f"IR {source_instruction.opcode} has "
                    f"{len(source_instruction.operands)} operands"
                )
            refs = tuple(operand_ref(operand) for operand in source_instruction.operands)
            instructions.append(isa.make_instruction(source_instruction.opcode, *refs))
            environment[source_instruction.dst] = input_count + len(instructions) - 1

        if not instructions and input_count == 0:
            instructions.append(isa.make_instruction(constants[0]))
        slots = len(instructions) + extra_instruction_slots
        seed_program = Program(
            tuple(instructions), tuple(range(input_count + len(instructions)))
        ).padded(isa, input_count, slots)
        # The seed's transition table may address every local input and result;
        # expose those registers as a fixed output vector for subsequent moves.
        seed_program = Program(
            seed_program.instructions,
            tuple(range(input_count + slots)),
        )
        seed_program.validate(isa, input_count)

        def edge_operand(operand: Operand) -> Operand:
            if isinstance(operand, Immediate):
                return Immediate(operand.value & mask)
            return Register(environment[operand.index])

        transitions: list[Transition] = []
        for edge in state.transitions:
            condition = edge.condition
            if condition is not None:
                condition = Condition(
                    condition.opcode,
                    edge_operand(condition.lhs),
                    edge_operand(condition.rhs),
                )
            arguments = tuple(edge_operand(value) for value in edge.arguments)
            if edge.target is not None:
                arguments += (Immediate(0),) * extra_params
            transitions.append(Transition(edge.target, condition, arguments))

        seeded_states.append(
            MachineState(
                state.name,
                base_num_params=state.num_params,
                num_params=input_count,
                program=seed_program,
                transitions=tuple(transitions),
            )
        )

    entry_arguments = tuple(ir.entry_arguments or ()) + (Immediate(0),) * extra_params
    result = MachineAutomaton(
        width=ir.width,
        num_inputs=ir.num_inputs,
        num_outputs=ir.num_outputs,
        states=tuple(seeded_states),
        initial_state=ir.initial_state,
        entry_arguments=entry_arguments,
    )
    result.validate(isa)
    return result


def _live_input_parameters(
    machine: MachineAutomaton,
    isa: InstructionSet,
) -> dict[str, frozenset[int]]:
    """Inter-block liveness used to avoid charging dead edge transfers."""
    live: dict[str, set[int]] = {state.name: set() for state in machine.states}

    while True:
        changed = False
        for state in machine.states:
            roots: list[int] = []
            for edge in state.transitions:
                if edge.condition is not None:
                    for operand in (edge.condition.lhs, edge.condition.rhs):
                        if isinstance(operand, Register):
                            roots.append(state.program.outputs[operand.index])
                if edge.target is None:
                    target_positions = range(len(edge.arguments))
                else:
                    target_positions = live[edge.target]
                for position in target_positions:
                    operand = edge.arguments[position]
                    if isinstance(operand, Register):
                        roots.append(state.program.outputs[operand.index])

            current_live: set[int] = set()
            seen_instructions: set[int] = set()
            pending = roots[:]
            while pending:
                register = pending.pop()
                if register < state.num_params:
                    current_live.add(register)
                    continue
                instruction_index = register - state.num_params
                if instruction_index < 0 or instruction_index >= len(state.program.instructions):
                    continue
                if instruction_index in seen_instructions:
                    continue
                seen_instructions.add(instruction_index)
                instruction = state.program.instructions[instruction_index]
                op = isa.opcode(instruction.opcode)
                pending.extend(instruction.operands[: op.arity])

            if not current_live.issubset(live[state.name]):
                live[state.name].update(current_live)
                changed = True
        if not changed:
            break
    return {name: frozenset(parameters) for name, parameters in live.items()}


def _machine_step(
    machine: MachineAutomaton,
    isa: InstructionSet,
    state: MachineState,
    parameters: tuple[int, ...],
) -> tuple[int, tuple[int, ...]]:
    mask = (1 << machine.width) - 1
    outputs = isa.execute(state.program, state.num_params, parameters)
    for index, edge in enumerate(state.transitions):
        if edge.condition is None or _machine_condition_holds(edge.condition, outputs, mask):
            payload = tuple(_read_machine_operand(value, outputs, mask) for value in edge.arguments)
            return index, payload
    raise RuntimeError(f"{state.name}: no transition matched")


def _value_ready(
    operand: Operand,
    outputs: tuple[int, ...],
    ready: Sequence[float],
) -> float:
    if isinstance(operand, Immediate):
        return 0.0
    register = outputs[operand.index]
    return ready[register]


def _selected_edge_cost(
    isa: InstructionSet,
    state: MachineState,
    edge_index: int,
    live_params: dict[str, frozenset[int]],
    cost_model: GlobalCostModel,
) -> float:
    ready = [0.0] * state.num_params
    for instruction in state.program.instructions:
        op = isa.opcode(instruction.opcode)
        parents = [ready[index] for index in instruction.operands[: op.arity]]
        ready.append(max(parents, default=0.0) + op.latency)

    conditions_ready: list[float] = []
    condition_count = 0
    for edge in state.transitions[: edge_index + 1]:
        if edge.condition is None:
            continue
        condition_count += 1
        conditions_ready.append(
            max(
                _value_ready(edge.condition.lhs, state.program.outputs, ready),
                _value_ready(edge.condition.rhs, state.program.outputs, ready),
            )
        )
    control_ready = max(conditions_ready, default=0.0) + condition_count * cost_model.branch_latency

    edge = state.transitions[edge_index]
    if edge.target is None:
        used_positions = set(range(len(edge.arguments)))
    else:
        used_positions = set(live_params[edge.target])
    argument_ready = max(
        (
            _value_ready(argument, state.program.outputs, ready)
            for index, argument in enumerate(edge.arguments)
            if index in used_positions
        ),
        default=0.0,
    )
    local_latency = max(control_ready, argument_ready)
    if edge.target is None:
        transfer_latency = cost_model.return_value_latency * len(edge.arguments)
    else:
        transfer_latency = cost_model.edge_argument_latency * len(live_params[edge.target])
    return local_latency + transfer_latency


def _candidate_trace_cost(
    machine: MachineAutomaton,
    isa: InstructionSet,
    inputs: Sequence[int],
    live_params: dict[str, frozenset[int]],
    cost_model: GlobalCostModel,
) -> float:
    mask = (1 << machine.width) - 1
    external = tuple(int(value) & mask for value in inputs)
    states = {state.name: state for state in machine.states}
    state = states[machine.initial_state]
    parameters = tuple(
        _read_entry(value, external, mask) for value in machine.entry_arguments
    )
    costs: list[float] = []
    seen: dict[tuple[str, tuple[int, ...]], int] = {}

    for _ in range(cost_model.max_trace_steps):
        configuration = (state.name, parameters)
        if configuration in seen:
            loop_start = seen[configuration]
            prefix = sum(costs[:loop_start])
            cycle = sum(costs[loop_start:])
            return prefix + cycle
        seen[configuration] = len(costs)
        edge_index, payload = _machine_step(machine, isa, state, parameters)
        edge = state.transitions[edge_index]
        costs.append(
            _selected_edge_cost(isa, state, edge_index, live_params, cost_model)
        )
        if edge.target is None:
            return sum(costs)
        state = states[edge.target]
        parameters = payload
    # The trace exceeded the model's explicit work cap before a return or a
    # repeated configuration. Treat this censored path as infeasible so a
    # search proposal cannot crash or appear artificially cheap.
    return math.inf


def _cost_inputs(
    ir: AutomatonIR,
    *,
    max_exhaustive_bits: int,
    random_cases: int,
    seed: int,
) -> tuple[tuple[int, ...], ...]:
    if ir.num_inputs * ir.width <= max_exhaustive_bits:
        return tuple(all_inputs(ir.num_inputs, ir.width))
    rng = random.Random(seed)
    mask = (1 << ir.width) - 1
    return tuple(
        tuple(rng.getrandbits(ir.width) & mask for _ in range(ir.num_inputs))
        for _ in range(max(1, random_cases))
    )


def _branch_misprediction_penalty(
    machine: MachineAutomaton,
    isa: InstructionSet,
    inputs: Sequence[Sequence[int]],
    *,
    penalty: float,
    max_trace_steps: int,
) -> float:
    """Estimate a static-majority branch penalty from the cost input sample.

    At each guarded row, the less frequent of the true/false outcomes is used
    as the estimated misprediction count. This deliberately remains a profile
    heuristic: it does not model a particular CPU's dynamic predictor state.
    """
    if penalty == 0.0 or not inputs:
        return 0.0
    states = {state.name: state for state in machine.states}
    outcomes: dict[tuple[str, int], list[int]] = {}
    mask = (1 << machine.width) - 1

    for values in inputs:
        external = tuple(int(value) & mask for value in values)
        state = states[machine.initial_state]
        parameters = tuple(
            _read_entry(value, external, mask) for value in machine.entry_arguments
        )
        seen: set[tuple[str, tuple[int, ...]]] = set()
        for _ in range(max_trace_steps):
            configuration = (state.name, parameters)
            if configuration in seen:
                break
            seen.add(configuration)
            edge_index, payload = _machine_step(machine, isa, state, parameters)
            for guard_index, edge in enumerate(state.transitions[: edge_index + 1]):
                if edge.condition is None:
                    continue
                counts = outcomes.setdefault((state.name, guard_index), [0, 0])
                counts[0 if guard_index == edge_index else 1] += 1
            edge = state.transitions[edge_index]
            if edge.target is None:
                break
            state = states[edge.target]
            parameters = payload

    estimated_misses = sum(min(taken, not_taken) for taken, not_taken in outcomes.values())
    return penalty * estimated_misses / len(inputs)


def _candidate_cost(
    machine: MachineAutomaton,
    isa: InstructionSet,
    inputs: Sequence[Sequence[int]],
    cost_model: GlobalCostModel | AutomatonCostFunction,
) -> float:
    if callable(cost_model):
        value = float(cost_model(machine, isa, inputs))
    else:
        live = _live_input_parameters(machine, isa)
        path_costs = [
            _candidate_trace_cost(machine, isa, example, live, cost_model)
            for example in inputs
        ]
        if not path_costs:
            raise ValueError("global cost model received no inputs")
        if cost_model.aggregation == "worst":
            value = max(path_costs)
        else:
            value = sum(path_costs) / len(path_costs)
        value += _branch_misprediction_penalty(
            machine,
            isa,
            inputs,
            penalty=cost_model.branch_mispredict_latency,
            max_trace_steps=cost_model.max_trace_steps,
        )
    if math.isnan(value) or value < 0:
        raise ValueError("global cost model must return a non-negative value, not NaN")
    # Positive infinity marks a censored/over-budget trace. The search rejects
    # such proposals; an infinite seed cost is rejected by the caller.
    return value


def _guide_bank(
    machine: MachineAutomaton,
    isa: InstructionSet,
    *,
    gradient_steps: int,
    learning_rate: float,
    cost_weight: float,
    max_training_bits: int,
    random_training_cases: int,
    seed: int,
) -> tuple[dict[str, SoftGuide], float | None, float | None]:
    guides: dict[str, SoftGuide] = {}
    loss_before = 0.0
    loss_after = 0.0
    trained = False
    for index, state in enumerate(machine.states):
        slots = len(state.program.instructions)
        guide, seed_program = initialize_guide(
            state.program,
            isa,
            state.num_params,
            slots,
            len(state.program.outputs),
        )
        spec = FunctionSpec(
            state.num_params,
            len(seed_program.outputs),
            lambda *inputs, program=seed_program, count=state.num_params: isa.execute(
                program, count, inputs
            ),
        )
        if gradient_steps:
            before, after = fit_guide(
                guide,
                isa,
                spec,
                steps=gradient_steps,
                learning_rate=learning_rate,
                cost_weight=cost_weight,
                max_training_bits=max_training_bits,
                random_cases=random_training_cases,
                seed=seed + index,
            )
            loss_before += before
            loss_after += after
            trained = True
        guides[state.name] = guide
    return guides, (loss_before if trained else None), (loss_after if trained else None)


@dataclass(frozen=True, slots=True)
class _MutationCoordinate:
    kind: str
    domain: tuple[object, ...]
    state_index: int = -1
    instruction_index: int = -1
    operand_index: int = -1
    edge_index: int = -1


def _mutation_coordinates(
    machine: MachineAutomaton,
    isa: InstructionSet,
    constants: tuple[int, ...],
) -> tuple[_MutationCoordinate, ...]:
    coordinates: list[_MutationCoordinate] = []
    condition_names = ("EQ", "NE", "ULT", "ULE", "UGT", "UGE")

    for state_index, state in enumerate(machine.states):
        for instruction_index, instruction in enumerate(state.program.instructions):
            source_count = state.num_params + instruction_index
            op_choices = tuple(
                op.name for op in isa.opcodes if op.arity == 0 or source_count > 0
            )
            if len(op_choices) > 1:
                coordinates.append(
                    _MutationCoordinate(
                        "opcode", op_choices, state_index, instruction_index
                    )
                )
            if source_count > 1:
                for operand_index in range(isa.max_arity):
                    coordinates.append(
                        _MutationCoordinate(
                            "instruction_operand",
                            tuple(range(source_count)),
                            state_index,
                            instruction_index,
                            operand_index,
                        )
                    )
        register_count = state.num_params + len(state.program.instructions)
        if register_count > 1:
            for output_index in range(len(state.program.outputs)):
                coordinates.append(
                    _MutationCoordinate(
                        "program_output",
                        tuple(range(register_count)),
                        state_index,
                        output_index,
                    )
                )

        value_domain: tuple[object, ...] = tuple(
            [Register(index) for index in range(len(state.program.outputs))]
            + [Immediate(value) for value in constants]
        )
        for edge_index, edge in enumerate(state.transitions):
            compatible_targets: tuple[object, ...] = tuple(
                target.name
                for target in machine.states
                if len(edge.arguments) == target.num_params
            )
            if len(edge.arguments) == machine.num_outputs:
                compatible_targets += (None,)
            if len(compatible_targets) > 1:
                coordinates.append(
                    _MutationCoordinate(
                        "edge_target",
                        compatible_targets,
                        state_index,
                        edge_index=edge_index,
                    )
                )

            if edge.condition is not None:
                if len(condition_names) > 1:
                    coordinates.append(
                        _MutationCoordinate(
                            "condition_opcode",
                            condition_names,
                            state_index,
                            edge_index=edge_index,
                        )
                    )
                if len(value_domain) > 1:
                    coordinates.extend(
                        (
                            _MutationCoordinate(
                                "condition_lhs",
                                value_domain,
                                state_index,
                                edge_index=edge_index,
                            ),
                            _MutationCoordinate(
                                "condition_rhs",
                                value_domain,
                                state_index,
                                edge_index=edge_index,
                            ),
                        )
                    )
            if len(value_domain) > 1:
                for argument_index in range(len(edge.arguments)):
                    coordinates.append(
                        _MutationCoordinate(
                            "edge_argument",
                            value_domain,
                            state_index,
                            operand_index=argument_index,
                            edge_index=edge_index,
                        )
                    )

    entry_domain: tuple[object, ...] = tuple(
        [InputValue(index) for index in range(machine.num_inputs)]
        + [Immediate(value) for value in constants]
    )
    if len(entry_domain) > 1:
        for index in range(len(machine.entry_arguments)):
            coordinates.append(
                _MutationCoordinate("entry_argument", entry_domain, operand_index=index)
            )
    return tuple(coordinates)


def _coordinate_value(machine: MachineAutomaton, coordinate: _MutationCoordinate):
    if coordinate.kind == "entry_argument":
        return machine.entry_arguments[coordinate.operand_index]
    state = machine.states[coordinate.state_index]
    if coordinate.kind == "opcode":
        return state.program.instructions[coordinate.instruction_index].opcode
    if coordinate.kind == "instruction_operand":
        instruction = state.program.instructions[coordinate.instruction_index]
        return instruction.operands[coordinate.operand_index]
    if coordinate.kind == "program_output":
        return state.program.outputs[coordinate.instruction_index]
    edge = state.transitions[coordinate.edge_index]
    if coordinate.kind == "edge_target":
        return edge.target
    if coordinate.kind == "condition_opcode":
        return edge.condition.opcode
    if coordinate.kind == "condition_lhs":
        return edge.condition.lhs
    if coordinate.kind == "condition_rhs":
        return edge.condition.rhs
    if coordinate.kind == "edge_argument":
        return edge.arguments[coordinate.operand_index]
    raise ValueError(f"unknown mutation coordinate {coordinate.kind!r}")


def _apply_coordinate(
    machine: MachineAutomaton,
    coordinate: _MutationCoordinate,
    value: object,
) -> MachineAutomaton:
    if coordinate.kind == "entry_argument":
        entry = list(machine.entry_arguments)
        entry[coordinate.operand_index] = value  # type: ignore[assignment]
        return replace(machine, entry_arguments=tuple(entry))

    states = list(machine.states)
    state = states[coordinate.state_index]
    if coordinate.kind in {"opcode", "instruction_operand", "program_output"}:
        program = state.program
        instructions = list(program.instructions)
        outputs = list(program.outputs)
        if coordinate.kind == "opcode":
            old = instructions[coordinate.instruction_index]
            instructions[coordinate.instruction_index] = Instruction(str(value), old.operands)
        elif coordinate.kind == "instruction_operand":
            old = instructions[coordinate.instruction_index]
            operands = list(old.operands)
            operands[coordinate.operand_index] = int(value)
            instructions[coordinate.instruction_index] = Instruction(old.opcode, tuple(operands))
        else:
            outputs[coordinate.instruction_index] = int(value)
        states[coordinate.state_index] = replace(
            state,
            program=Program(tuple(instructions), tuple(outputs)),
        )
        return replace(machine, states=tuple(states))

    transitions = list(state.transitions)
    edge = transitions[coordinate.edge_index]
    if coordinate.kind == "edge_target":
        if value is not None and not isinstance(value, str):
            raise ValueError(f"invalid transition target {value!r}")
        transitions[coordinate.edge_index] = Transition(
            value,
            edge.condition,
            edge.arguments,
        )
    elif coordinate.kind == "condition_opcode":
        condition = Condition(str(value), edge.condition.lhs, edge.condition.rhs)
        transitions[coordinate.edge_index] = Transition(edge.target, condition, edge.arguments)
    elif coordinate.kind == "condition_lhs":
        condition = Condition(edge.condition.opcode, value, edge.condition.rhs)
        transitions[coordinate.edge_index] = Transition(edge.target, condition, edge.arguments)
    elif coordinate.kind == "condition_rhs":
        condition = Condition(edge.condition.opcode, edge.condition.lhs, value)
        transitions[coordinate.edge_index] = Transition(edge.target, condition, edge.arguments)
    elif coordinate.kind == "edge_argument":
        arguments = list(edge.arguments)
        arguments[coordinate.operand_index] = value
        transitions[coordinate.edge_index] = Transition(
            edge.target,
            edge.condition,
            tuple(arguments),
        )
    else:
        raise ValueError(f"unknown mutation coordinate {coordinate.kind!r}")
    states[coordinate.state_index] = replace(state, transitions=tuple(transitions))
    return replace(machine, states=tuple(states))


def _symmetric_mutation(
    machine: MachineAutomaton,
    coordinates: tuple[_MutationCoordinate, ...],
    rng: random.Random,
) -> MachineAutomaton:
    if not coordinates:
        return machine
    coordinate = rng.choice(coordinates)
    old = _coordinate_value(machine, coordinate)
    choices = tuple(value for value in coordinate.domain if value != old)
    if not choices:
        return machine
    return _apply_coordinate(machine, coordinate, rng.choice(choices))


def _replace_transition_table(
    machine: MachineAutomaton,
    state_index: int,
    transitions: Sequence[Transition],
) -> MachineAutomaton:
    states = list(machine.states)
    states[state_index] = replace(states[state_index], transitions=tuple(transitions))
    return replace(machine, states=tuple(states))


def _row_addition_candidates(
    machine: MachineAutomaton,
    constants: tuple[int, ...],
) -> Iterator[tuple[str, MachineAutomaton]]:
    condition_names = ("EQ", "NE", "ULT", "ULE", "UGT", "UGE")
    for state_index, state in enumerate(machine.states):
        default = state.transitions[-1]
        actions: list[tuple[str | None, tuple[Operand, ...]]] = []
        if len(default.arguments) == machine.num_outputs:
            actions.append((None, default.arguments))
        actions.extend(
            (target.name, default.arguments)
            for target in machine.states
            if len(default.arguments) == target.num_params
        )
        actions.extend(
            (edge.target, edge.arguments)
            for edge in state.transitions
            if edge.target != default.target or edge.arguments != default.arguments
        )
        unique_actions = tuple(dict.fromkeys(actions))
        unique_actions = tuple(
            action for action in unique_actions if action != (default.target, default.arguments)
        )
        if not unique_actions:
            continue

        output_indices = set(range(min(8, len(state.program.outputs))))
        condition_registers: set[int] = set()
        for edge in state.transitions:
            if edge.condition is None:
                continue
            condition_registers.update(
                operand.index
                for operand in (edge.condition.lhs, edge.condition.rhs)
                if isinstance(operand, Register)
            )
        output_indices.update(sorted(condition_registers)[:8])
        existing_conditions = {
            edge.condition for edge in state.transitions if edge.condition is not None
        }
        conditions: list[Condition] = []
        seen_conditions: set[Condition] = set()
        for output_index in sorted(output_indices):
            for constant in constants[:16]:
                for opcode in condition_names:
                    condition = Condition(opcode, Register(output_index), Immediate(constant))
                    if condition not in existing_conditions and condition not in seen_conditions:
                        conditions.append(condition)
                        seen_conditions.add(condition)
        for lhs_index in sorted(output_indices):
            for rhs_index in sorted(output_indices):
                if lhs_index >= rhs_index:
                    continue
                for opcode in ("EQ", "NE", "ULT", "ULE", "UGT", "UGE"):
                    condition = Condition(
                        opcode,
                        Register(lhs_index),
                        Register(rhs_index),
                    )
                    if condition not in existing_conditions and condition not in seen_conditions:
                        conditions.append(condition)
                        seen_conditions.add(condition)

        for condition in conditions:
            for target, arguments in unique_actions:
                edge = Transition(target, condition, arguments)
                if edge in state.transitions:
                    continue
                candidate = _replace_transition_table(
                    machine,
                    state_index,
                    (*state.transitions[:-1], edge, default),
                )
                yield "row-add", candidate


def _row_deletion_candidates(
    machine: MachineAutomaton,
) -> Iterator[tuple[str, MachineAutomaton]]:
    for state_index, state in enumerate(machine.states):
        for edge_index in range(len(state.transitions) - 1):
            candidate = _replace_transition_table(
                machine,
                state_index,
                state.transitions[:edge_index] + state.transitions[edge_index + 1 :],
            )
            yield "row-delete", candidate


def _row_reorder_candidates(
    machine: MachineAutomaton,
) -> Iterator[tuple[str, MachineAutomaton]]:
    for state_index, state in enumerate(machine.states):
        guarded_rows = len(state.transitions) - 1
        for first in range(guarded_rows):
            for second in range(first + 1, guarded_rows):
                transitions = list(state.transitions)
                transitions[first], transitions[second] = transitions[second], transitions[first]
                candidate = _replace_transition_table(machine, state_index, transitions)
                if candidate != machine:
                    yield "row-reorder", candidate


def _transition_table_candidates(
    machine: MachineAutomaton,
    constants: tuple[int, ...],
    limit: int,
) -> Iterator[tuple[str, MachineAutomaton]]:
    """Yield a bounded, round-robin neighborhood of row add/delete/reorder edits."""
    if limit <= 0:
        return
    generators = (
        iter(_row_addition_candidates(machine, constants)),
        iter(_row_deletion_candidates(machine)),
        iter(_row_reorder_candidates(machine)),
    )
    seen: set[MachineAutomaton] = {machine}
    yielded = 0
    while yielded < limit:
        made_progress = False
        for generator in generators:
            if yielded >= limit:
                break
            try:
                kind, candidate = next(generator)
            except StopIteration:
                continue
            made_progress = True
            if candidate in seen:
                continue
            seen.add(candidate)
            yielded += 1
            yield kind, candidate
        if not made_progress:
            return


def _constant_opcode_for_value(
    isa: InstructionSet,
    value: int,
    constants_by_value: dict[int, str],
) -> str | None:
    normalized = value & ((1 << isa.width) - 1)
    candidate = constants_by_value.get(normalized)
    if candidate is not None:
        opcode = isa.opcode(candidate)
        try:
            exact_value = opcode.exact() if opcode.arity == 0 else None
        except Exception:
            exact_value = None
        if isinstance(exact_value, int) and exact_value & isa.mask == normalized:
            return candidate
    for opcode in isa.opcodes:
        if opcode.arity != 0:
            continue
        try:
            exact_value = opcode.exact()
        except Exception:
            continue
        if isinstance(exact_value, int) and exact_value & isa.mask == normalized:
            return opcode.name
    return None


def _inline_small_block_candidates(
    machine: MachineAutomaton,
    isa: InstructionSet,
    constants_by_value: dict[int, str],
    *,
    max_inline_instructions: int = 4,
) -> Iterator[tuple[str, MachineAutomaton]]:
    states_by_name = {state.name: state for state in machine.states}
    for source_index, source in enumerate(machine.states):
        if len(source.transitions) != 1:
            continue
        edge = source.transitions[0]
        if edge.condition is not None or edge.target is None or edge.target == source.name:
            continue
        target = states_by_name[edge.target]
        if len(target.program.instructions) > max_inline_instructions:
            continue

        instructions = list(source.program.instructions)
        target_registers: dict[int, int] = {}
        can_inline = True
        for parameter_index, argument in enumerate(edge.arguments):
            if isinstance(argument, Register):
                target_registers[parameter_index] = source.program.outputs[argument.index]
                continue
            constant_opcode = _constant_opcode_for_value(
                isa,
                argument.value,
                constants_by_value,
            )
            if constant_opcode is None:
                can_inline = False
                break
            instructions.append(isa.make_instruction(constant_opcode))
            target_registers[parameter_index] = source.num_params + len(instructions) - 1
        if not can_inline:
            continue

        for instruction_index, instruction in enumerate(target.program.instructions):
            opcode = isa.opcode(instruction.opcode)
            operands = list(instruction.operands)
            try:
                for operand_index, register in enumerate(
                    instruction.operands[: opcode.arity]
                ):
                    operands[operand_index] = target_registers[register]
            except KeyError:
                can_inline = False
                break
            instructions.append(Instruction(instruction.opcode, tuple(operands)))
            target_registers[target.num_params + instruction_index] = (
                source.num_params + len(instructions) - 1
            )
        if not can_inline:
            continue

        output_count = source.num_params + len(instructions)
        combined_program = Program(
            tuple(instructions),
            tuple(range(output_count)),
        )

        def remap_target_operand(operand: Operand) -> Operand:
            if isinstance(operand, Immediate):
                return Immediate(operand.value & isa.mask)
            target_register = target.program.outputs[operand.index]
            return Register(target_registers[target_register])

        combined_transitions = tuple(
            Transition(
                target_edge.target,
                None
                if target_edge.condition is None
                else Condition(
                    target_edge.condition.opcode,
                    remap_target_operand(target_edge.condition.lhs),
                    remap_target_operand(target_edge.condition.rhs),
                ),
                tuple(remap_target_operand(value) for value in target_edge.arguments),
            )
            for target_edge in target.transitions
        )
        combined_state = replace(
            source,
            program=combined_program,
            transitions=combined_transitions,
        )
        states = list(machine.states)
        states[source_index] = combined_state
        yield "inline-small-block", replace(machine, states=tuple(states))


def _normalized_state_transitions(
    state: MachineState,
    first_name: str,
    second_name: str,
    canonical_name: str,
) -> tuple[Transition, ...]:
    return tuple(
        Transition(
            canonical_name
            if edge.target in {first_name, second_name}
            else edge.target,
            edge.condition,
            edge.arguments,
        )
        for edge in state.transitions
    )


def _merge_state_candidates(
    machine: MachineAutomaton,
) -> Iterator[tuple[str, MachineAutomaton]]:
    for keep_index, keep in enumerate(machine.states):
        for remove in machine.states[keep_index + 1 :]:
            if (
                keep.base_num_params != remove.base_num_params
                or keep.num_params != remove.num_params
                or keep.program != remove.program
            ):
                continue
            canonical_keep = _normalized_state_transitions(
                keep,
                keep.name,
                remove.name,
                keep.name,
            )
            canonical_remove = _normalized_state_transitions(
                remove,
                keep.name,
                remove.name,
                keep.name,
            )
            if canonical_keep != canonical_remove:
                continue

            merged_states: list[MachineState] = []
            for state in machine.states:
                if state.name == remove.name:
                    continue
                transitions = tuple(
                    Transition(
                        keep.name if edge.target == remove.name else edge.target,
                        edge.condition,
                        edge.arguments,
                    )
                    for edge in state.transitions
                )
                merged_states.append(
                    state
                    if transitions == state.transitions
                    else replace(state, transitions=transitions)
                )
            candidate = replace(
                machine,
                states=tuple(merged_states),
                initial_state=(
                    keep.name if machine.initial_state == remove.name else machine.initial_state
                ),
            )
            yield "state-merge", candidate


def _split_state_candidates(
    machine: MachineAutomaton,
) -> Iterator[tuple[str, MachineAutomaton]]:
    incoming: dict[str, list[tuple[int, int]]] = {state.name: [] for state in machine.states}
    for source_index, state in enumerate(machine.states):
        for edge_index, edge in enumerate(state.transitions):
            if edge.target is not None:
                incoming[edge.target].append((source_index, edge_index))

    occupied_names = {state.name for state in machine.states}
    for state_index, state in enumerate(machine.states):
        state_incoming = incoming[state.name]
        if len(state_incoming) < 2 and not (
            state.name == machine.initial_state and state_incoming
        ):
            continue
        suffix = 1
        clone_name = f"{state.name}__split"
        while clone_name in occupied_names:
            suffix += 1
            clone_name = f"{state.name}__split{suffix}"
        occupied_names.add(clone_name)

        clone_transitions = tuple(
            Transition(
                clone_name if edge.target == state.name else edge.target,
                edge.condition,
                edge.arguments,
            )
            for edge in state.transitions
        )
        clone = replace(state, name=clone_name, transitions=clone_transitions)
        for source_index, edge_index in state_incoming:
            source = machine.states[source_index]
            transitions = list(source.transitions)
            edge = transitions[edge_index]
            transitions[edge_index] = Transition(
                clone_name,
                edge.condition,
                edge.arguments,
            )
            states = list(machine.states)
            states[source_index] = replace(source, transitions=tuple(transitions))
            states.append(clone)
            yield "state-split", replace(machine, states=tuple(states))


def _state_transform_candidates(
    machine: MachineAutomaton,
    isa: InstructionSet,
    constants_by_value: dict[int, str],
    limit: int,
) -> Iterator[tuple[str, MachineAutomaton]]:
    """Yield a bounded, fair mix of inline, merge, and clone/split proposals."""
    if limit <= 0:
        return
    generators = (
        iter(_inline_small_block_candidates(machine, isa, constants_by_value)),
        iter(_merge_state_candidates(machine)),
        iter(_split_state_candidates(machine)),
    )
    seen: set[MachineAutomaton] = {machine}
    yielded = 0
    while yielded < limit:
        made_progress = False
        for generator in generators:
            if yielded >= limit:
                break
            try:
                kind, candidate = next(generator)
            except StopIteration:
                continue
            made_progress = True
            if candidate in seen:
                continue
            seen.add(candidate)
            yielded += 1
            yield kind, candidate
        if not made_progress:
            return


def _synthesize_constant_return_candidates(
    machine: MachineAutomaton,
    isa: InstructionSet,
    constants_by_value: dict[int, str],
    *,
    proposal_budget: int,
    max_candidate_states: int,
    max_state_instructions: int,
    max_state_output_slots: int,
) -> Iterator[tuple[str, MachineAutomaton]]:
    """Synthesize one zero-parameter constant-return state for a terminal row.

    This first shape-changing grammar rule factors a terminal row whose entire
    return tuple is immediate into a newly synthesized state. It adds exactly
    one state, gives it zero parameters and one unconditional row, and creates
    at most one zero-arity ISA instruction per distinct returned constant.
    """
    if proposal_budget <= 0 or len(machine.states) + 1 > max_candidate_states:
        return

    occupied_names = {state.name for state in machine.states}
    base_name = "__zxc_synth_return"
    name_suffix = 0
    while f"{base_name}_{name_suffix}" in occupied_names:
        name_suffix += 1
    synth_name = f"{base_name}_{name_suffix}"

    seen: set[MachineAutomaton] = {machine}
    yielded = 0
    mask = (1 << machine.width) - 1
    for source_index, source in enumerate(machine.states):
        for edge_index, edge in enumerate(source.transitions):
            if edge.target is not None or not edge.arguments:
                continue
            if not all(isinstance(value, Immediate) for value in edge.arguments):
                continue

            values = tuple(value.value & mask for value in edge.arguments)
            unique_values = tuple(dict.fromkeys(values))
            if (
                len(unique_values) > max_state_instructions
                or len(unique_values) > max_state_output_slots
            ):
                continue
            constant_opcodes = tuple(
                constants_by_value.get(value) for value in unique_values
            )
            if any(opcode is None for opcode in constant_opcodes):
                continue

            value_slots = {
                value: index for index, value in enumerate(unique_values)
            }
            program = Program(
                tuple(isa.make_instruction(opcode) for opcode in constant_opcodes),
                tuple(range(len(unique_values))),
            )
            synthesized_return = Transition(
                None,
                arguments=tuple(Register(value_slots[value]) for value in values),
            )
            synthesized_state = MachineState(
                synth_name,
                base_num_params=0,
                num_params=0,
                program=program,
                transitions=(synthesized_return,),
            )

            transitions = list(source.transitions)
            transitions[edge_index] = Transition(synth_name, edge.condition, ())
            states = list(machine.states)
            states[source_index] = replace(source, transitions=tuple(transitions))
            states.append(synthesized_state)
            candidate = replace(machine, states=tuple(states))
            if candidate in seen:
                continue
            seen.add(candidate)
            yielded += 1
            yield "synthesize-constant-return", candidate
            if yielded >= proposal_budget:
                return


def _synthesize_constant_parameter_clone_candidates(
    machine: MachineAutomaton,
    isa: InstructionSet,
    constants_by_value: dict[int, str],
    *,
    proposal_budget: int,
    max_candidate_states: int,
    max_state_instructions: int,
    max_state_output_slots: int,
    max_state_transition_rows: int,
) -> Iterator[tuple[str, MachineAutomaton]]:
    """Synthesize a zero-parameter clone for one non-self, all-immediate edge.

    For a target with ``N`` parameters, prepend ``N`` zero-arity constant
    instructions to its local program, then reuse the original body, output map,
    and transition table. The constants occupy registers ``0..N-1``, exactly the
    registers formerly occupied by the target parameters, so the body needs no
    operand remapping. The incoming edge is retargeted to the specialized clone
    with an empty payload; other edges continue to use the original state.
    """
    if proposal_budget <= 0 or len(machine.states) + 1 > max_candidate_states:
        return

    states_by_name = {state.name: state for state in machine.states}
    occupied_names = set(states_by_name)
    synthesized_names: dict[str, str] = {}
    seen: set[MachineAutomaton] = {machine}
    yielded = 0
    mask = (1 << machine.width) - 1

    for source_index, source in enumerate(machine.states):
        for edge_index, edge in enumerate(source.transitions):
            if edge.target is None or edge.target == source.name:
                continue
            target = states_by_name[edge.target]
            if target.num_params == 0 or len(edge.arguments) != target.num_params:
                continue
            if not all(isinstance(value, Immediate) for value in edge.arguments):
                continue
            synthesized_instruction_count = (
                target.num_params + len(target.program.instructions)
            )
            if synthesized_instruction_count > max_state_instructions:
                continue
            if len(target.program.outputs) > max_state_output_slots:
                continue
            if len(target.transitions) > max_state_transition_rows:
                continue

            values = tuple(value.value & mask for value in edge.arguments)
            constant_opcodes = tuple(
                constants_by_value.get(value) for value in values
            )
            if any(opcode is None for opcode in constant_opcodes):
                continue

            clone_name = synthesized_names.get(target.name)
            if clone_name is None:
                base_name = f"{target.name}__specialized"
                suffix = 0
                while f"{base_name}_{suffix}" in occupied_names:
                    suffix += 1
                clone_name = f"{base_name}_{suffix}"
                synthesized_names[target.name] = clone_name

            # The N constant results replace the old N parameter registers at
            # the same indices; all body operands and output-map entries remain
            # valid when the clone's formal parameter count becomes zero.
            specialized_program = Program(
                tuple(isa.make_instruction(opcode) for opcode in constant_opcodes)
                + target.program.instructions,
                target.program.outputs,
            )
            specialized_state = MachineState(
                clone_name,
                base_num_params=0,
                num_params=0,
                program=specialized_program,
                transitions=target.transitions,
            )

            transitions = list(source.transitions)
            transitions[edge_index] = Transition(clone_name, edge.condition, ())
            states = list(machine.states)
            states[source_index] = replace(source, transitions=tuple(transitions))
            states.append(specialized_state)
            candidate = replace(machine, states=tuple(states))
            if candidate in seen:
                continue
            seen.add(candidate)
            yielded += 1
            yield "synthesize-constant-parameter-clone", candidate
            if yielded >= proposal_budget:
                return


def _sample_global(
    machine: MachineAutomaton,
    isa: InstructionSet,
    guides: dict[str, SoftGuide],
    rng: random.Random,
) -> MachineAutomaton:
    states: list[MachineState] = []
    for state in machine.states:
        sampled = guides[state.name].sample(
            isa,
            state.num_params,
            len(state.program.outputs),
            rng,
        )
        states.append(replace(state, program=sampled))
    return replace(machine, states=tuple(states))


def _global_log_probability(
    machine: MachineAutomaton,
    isa: InstructionSet,
    guides: dict[str, SoftGuide],
) -> float:
    return sum(
        guides[state.name].log_probability(state.program, isa, state.num_params)
        for state in machine.states
    )


def _trace_value(value: object, *, output_slot: bool = False) -> str:
    if isinstance(value, Register):
        prefix = "out" if output_slot else "r"
        return f"{prefix}[{value.index}]" if output_slot else f"{prefix}{value.index}"
    if isinstance(value, Immediate):
        return f"imm({value.value})"
    if isinstance(value, InputValue):
        return f"input[{value.index}]"
    return repr(value)


def _describe_machine_changes(
    before: MachineAutomaton,
    after: MachineAutomaton,
) -> tuple[str, ...]:
    """Return stable, human-readable field diffs for one MCMC proposal."""
    changes: list[str] = []
    for index, (old, new) in enumerate(zip(before.entry_arguments, after.entry_arguments)):
        if old != new:
            changes.append(
                f"entry[{index}]: {_trace_value(old)} -> {_trace_value(new)}"
            )

    after_states = {state.name: state for state in after.states}
    for old_state in before.states:
        new_state = after_states.get(old_state.name)
        if new_state is None:
            changes.append(f"state {old_state.name}: removed")
            continue
        prefix = old_state.name
        for index, (old, new) in enumerate(
            zip(old_state.program.instructions, new_state.program.instructions)
        ):
            if old.opcode != new.opcode:
                changes.append(
                    f"{prefix}.instruction[{index}].opcode: {old.opcode} -> {new.opcode}"
                )
            for operand_index, (old_ref, new_ref) in enumerate(
                zip(old.operands, new.operands)
            ):
                if old_ref != new_ref:
                    changes.append(
                        f"{prefix}.instruction[{index}].operand[{operand_index}]: "
                        f"r{old_ref} -> r{new_ref}"
                    )
        for index, (old_ref, new_ref) in enumerate(
            zip(old_state.program.outputs, new_state.program.outputs)
        ):
            if old_ref != new_ref:
                changes.append(
                    f"{prefix}.output_map[{index}]: r{old_ref} -> r{new_ref}"
                )

        if len(old_state.transitions) != len(new_state.transitions):
            changes.append(
                f"{prefix}.transition_rows: {len(old_state.transitions)} -> "
                f"{len(new_state.transitions)}"
            )
        for edge_index, (old_edge, new_edge) in enumerate(
            zip(old_state.transitions, new_state.transitions)
        ):
            edge_prefix = f"{prefix}.edge[{edge_index}]"
            if old_edge.target != new_edge.target:
                changes.append(
                    f"{edge_prefix}.target: {old_edge.target!r} -> {new_edge.target!r}"
                )
            if (old_edge.condition is None) != (new_edge.condition is None):
                changes.append(f"{edge_prefix}.guard: changed guard presence")
            elif old_edge.condition is not None and new_edge.condition is not None:
                for field in ("opcode", "lhs", "rhs"):
                    old_value = getattr(old_edge.condition, field)
                    new_value = getattr(new_edge.condition, field)
                    if old_value != new_value:
                        old_text = _trace_value(old_value, output_slot=field != "opcode")
                        new_text = _trace_value(new_value, output_slot=field != "opcode")
                        changes.append(
                            f"{edge_prefix}.guard.{field}: {old_text} -> {new_text}"
                        )
            for argument_index, (old_value, new_value) in enumerate(
                zip(old_edge.arguments, new_edge.arguments)
            ):
                if old_value != new_value:
                    changes.append(
                        f"{edge_prefix}.argument[{argument_index}]: "
                        f"{_trace_value(old_value, output_slot=True)} -> "
                        f"{_trace_value(new_value, output_slot=True)}"
                    )
    before_names = {state.name for state in before.states}
    for new_state in after.states:
        if new_state.name not in before_names:
            changes.append(f"state {new_state.name}: added")
    return tuple(changes)


@dataclass(frozen=True, slots=True)
class GlobalSearchStep:
    """One proposal's exact diff and acceptance outcome.

    ``candidate_machine`` is a snapshot of the proposed candidate. A callback
    may inspect it synchronously; the optimizer does not retain the per-step
    snapshots itself.
    """

    iteration: int
    proposal_kind: str
    changes: tuple[str, ...]
    outcome: str
    candidate_machine: MachineAutomaton
    verification: VerificationResult | None
    candidate_cost: float | None
    acceptance_probability: float | None
    current_cost: float
    best_cost: float
    detail: str = ""
    temperature: float | None = None
    is_new_best: bool = False


GlobalSearchStepCallback = Callable[[GlobalSearchStep], None]
# Receives only strictly improving, proof-gated candidates.
GlobalSearchBestCallback = Callable[[GlobalSearchStep], None]


@dataclass(frozen=True, slots=True)
class GlobalSearchResult:
    """Best verified whole-automaton ISA candidate from one MCMC run."""

    best_machine: MachineAutomaton
    best_cost: float
    final_machine: MachineAutomaton
    final_cost: float
    initial_cost: float
    proposals: int
    verified_candidates: int
    accepted_moves: int
    guide_loss_before: float | None
    guide_loss_after: float | None
    initial_verification: VerificationResult
    best_verification: VerificationResult
    isa: InstructionSet
    candidate_verification_attempts: int = 0
    verification_attempts: int = 0
    search_time_seconds: float = 0.0
    verification_time_seconds: float = 0.0
    total_time_seconds: float = 0.0
    simplification_verification: VerificationResult | None = None
    cfg_simplification_applied: bool = False
    states_removed: int = 0
    transition_rows_removed: int = 0
    guards_removed: int = 0
    cfg_shape_proposals: int = 0
    cfg_shape_verification_attempts: int = 0
    cfg_shape_verified_candidates: int = 0
    cfg_shape_improvements: int = 0
    cfg_shape_applied: bool = False
    cfg_shape_move: str | None = None
    cfg_shape_rows_added: int = 0
    cfg_shape_rows_removed: int = 0
    cfg_shape_rows_reordered: int = 0
    state_transform_proposals: int = 0
    state_transform_verification_attempts: int = 0
    state_transform_verified_candidates: int = 0
    state_transform_improvements: int = 0
    state_transform_applied: bool = False
    state_transform_move: str | None = None
    state_transform_states_added: int = 0
    state_transform_states_removed: int = 0
    state_synthesis_proposals: int = 0
    state_synthesis_verification_attempts: int = 0
    state_synthesis_verified_candidates: int = 0
    state_synthesis_improvements: int = 0
    state_synthesis_applied: bool = False
    state_synthesis_move: str | None = None
    state_synthesis_states_added: int = 0
    state_specialization_proposals: int = 0
    state_specialization_verification_attempts: int = 0
    state_specialization_verified_candidates: int = 0
    state_specialization_improvements: int = 0
    state_specialization_applied: bool = False
    state_specialization_move: str | None = None
    state_specialization_states_added: int = 0
    verification_step_cache_enabled: bool = False
    verification_step_cache_hits: int = 0
    verification_step_cache_misses: int = 0
    verification_step_cache_evictions: int = 0
    verification_step_cache_entries: int = 0
    verification_trace_cache_enabled: bool = False
    verification_trace_cache_hits: int = 0
    verification_trace_cache_misses: int = 0
    verification_trace_cache_invalidations: int = 0
    verification_trace_cache_evictions: int = 0
    verification_trace_cache_entries: int = 0

    @property
    def candidate_proof_fraction(self) -> float:
        """Fraction of structurally valid proposals that obtained a proof."""
        if self.candidate_verification_attempts == 0:
            return 0.0
        return self.verified_candidates / self.candidate_verification_attempts

    def to_automaton_ir(self) -> AutomatonIR:
        """Return a separate IR candidate suitable for existing backends."""
        return machine_to_automaton_ir(self.best_machine, self.isa)


def _scheduled_temperature(
    initial: float,
    final: float,
    schedule: str,
    iteration: int,
    iterations: int,
) -> float:
    """Interpolate a positive simulated-annealing temperature for one proposal."""
    if schedule == "constant" or iterations <= 1:
        return initial
    progress = (iteration - 1) / (iterations - 1)
    if schedule == "linear":
        return (1.0 - progress) * initial + progress * final
    # Interpolate in log space to avoid overflow in final / initial.
    return math.exp(
        math.log(initial) + progress * (math.log(final) - math.log(initial))
    )


def optimize_automaton_global(
    ir: AutomatonIR,
    isa: InstructionSet | None = None,
    *,
    extra_params: int = 1,
    extra_instruction_slots: int = 1,
    iterations: int = 500,
    temperature: float = 0.25,
    temperature_schedule: str = "constant",
    final_temperature: float | None = None,
    global_proposal_probability: float = 0.35,
    gradient_steps: int = 5,
    learning_rate: float = 0.15,
    cost_weight: float = 0.02,
    max_exhaustive_bits: int = 16,
    random_trials: int = 512,
    max_product_states: int = 100_000,
    formal_checker: GlobalFormalChecker | None = None,
    cost_model: GlobalCostModel | AutomatonCostFunction | None = None,
    max_cost_exhaustive_bits: int = 10,
    random_cost_cases: int = 64,
    max_training_bits: int = 8,
    random_training_cases: int = 96,
    seed: int = 0,
    on_step: GlobalSearchStepCallback | None = None,
    on_best: GlobalSearchBestCallback | None = None,
    simplify_cfg: bool = True,
    transition_table_proposal_budget: int = 0,
    state_transform_proposal_budget: int = 0,
    state_synthesis_proposal_budget: int = 0,
    state_specialization_proposal_budget: int = 0,
    max_candidate_states: int = 64,
    max_synthesized_state_instructions: int = 8,
    max_synthesized_state_output_slots: int = 8,
    max_synthesized_state_transition_rows: int = 8,
    cache_finite_verification_steps: bool = False,
    cache_finite_verification_traces: bool = False,
) -> GlobalSearchResult:
    """Search one fixed-control-flow FSM globally over an ISA candidate.

    The source IR is never modified. All blocks share a fixed number of
    search-only parameter slots; their incoming edge arguments, local SSA
    programs, output maps, guards, transition targets, and payloads are part of
    one MCMC candidate. Candidate acceptance always uses the whole-automaton
    verifier, never a per-block proof. During the chain, state names/count and
    transition-row count/order stay fixed; targets may change to compatible
    existing states or to return. By default, a final proof-gated CFG pass
    removes unreachable states and statically impossible rows from the best
    candidate; set ``simplify_cfg=False`` when the constant-folding/pruning pass
    must be disabled. An optional bounded post-search neighborhood can add,
    delete, or reorder conditional transition rows; its proposal count is
    controlled by ``transition_table_proposal_budget`` (zero disables it).
    These shape proposals are accepted only after whole-automaton ``VERIFIED``
    and a strict cost improvement. A second bounded neighborhood, controlled
    by ``state_transform_proposal_budget``, explores inlining small successor
    blocks, merging identical states, and cloning shared states for one incoming
    edge. State transforms are accepted only when ``VERIFIED`` and strictly
    cheaper; equal-cost shape-only changes are rejected, so splitting needs a
    real configured cost improvement. A separate, opt-in
    ``state_synthesis_proposal_budget`` enables a first bounded synthesis rule:
    factor a terminal row returning only immediates into a newly created,
    zero-parameter constant-return state. Each proposal adds at most one state;
    ``max_candidate_states``, ``max_synthesized_state_instructions``,
    ``max_synthesized_state_output_slots``, and
    ``max_synthesized_state_transition_rows`` cap synthesized shapes. A second
    independent family, controlled by
    ``state_specialization_proposal_budget``, specializes one incoming edge
    with an all-immediate payload by synthesizing a
    zero-parameter clone of its parameterized target. It prepends one constant
    instruction per target parameter and reuses the target body, output map,
    and transitions. Both families share the state, instruction, output-slot,
    and transition-row caps, and require whole-FSM ``VERIFIED`` plus a strict
    cost improvement.

    ``cache_finite_verification_steps=True`` enables a bounded run-local cache
    of exact per-block transition results. Separately,
    ``cache_finite_verification_traces=True`` caches successful exact product
    traces for exhaustively checked finite inputs. A trace is reused only when
    the same initial product configuration is reached and every candidate state
    touched by the old trace is still the same immutable object; changing one of
    those states invalidates and recomputes that trace. The outer verifier still
    covers every external input, but may skip a whole unchanged per-input trace.
    Neither cache is used for random-only large-domain checks or formal proof
    obligations, and both are disabled by default. Exact-result caching is also
    disabled unless the ISA explicitly sets ``cacheable_exact_semantics=True``;
    that opt-in asserts all exact callbacks are deterministic, side-effect-free,
    and stable for the cache's lifetime. Custom callbacks without that explicit
    contract always take the full verifier path.

    Small finite input domains are proved exhaustively. On larger domains,
    candidates are accepted only if ``formal_checker`` supplies a proof. The
    optional ``linear``/``geometric`` temperature schedules implement simulated
    annealing; when omitted, ``final_temperature`` defaults to one tenth of the
    initial temperature. A changing temperature is a search heuristic, not a
    stationary MCMC chain. If ``on_step`` is provided, it receives the full
    MCMC proposal stream and any enabled CFG-shape, state-transform,
    state-synthesis, and state-specialization proposals appended after the
    chain; post-search events have no temperature. ``on_best`` receives only
    strict cost improvements that passed the proof gate, including any
    accepted shape rewrite. If both callbacks are supplied, both streams are
    emitted; neither callback stores a trace unless the caller does so.

    Returned timings split total wall time into search/setup/cost work and time
    spent in proof checks. The seed check, CFG simplification, and optional
    transition-table, state-transform, state-synthesis, and
    state-specialization proposals are included in ``verification_time_seconds``
    and ``verification_attempts``. MCMC proof statistics remain separate from
    the post-search proposal counts.
    """
    started_at = time.perf_counter()
    ir.validate()
    if iterations < 0 or gradient_steps < 0:
        raise ValueError("iteration counts must be non-negative")
    if on_step is not None and not callable(on_step):
        raise TypeError("on_step must be callable or None")
    if on_best is not None and not callable(on_best):
        raise TypeError("on_best must be callable or None")
    if not isinstance(simplify_cfg, bool):
        raise TypeError("simplify_cfg must be a bool")
    if not isinstance(cache_finite_verification_steps, bool):
        raise TypeError("cache_finite_verification_steps must be a bool")
    if not isinstance(cache_finite_verification_traces, bool):
        raise TypeError("cache_finite_verification_traces must be a bool")
    if (
        not isinstance(transition_table_proposal_budget, int)
        or isinstance(transition_table_proposal_budget, bool)
        or transition_table_proposal_budget < 0
    ):
        raise ValueError("transition_table_proposal_budget must be a non-negative integer")
    if (
        not isinstance(state_transform_proposal_budget, int)
        or isinstance(state_transform_proposal_budget, bool)
        or state_transform_proposal_budget < 0
    ):
        raise ValueError("state_transform_proposal_budget must be a non-negative integer")
    if (
        not isinstance(state_synthesis_proposal_budget, int)
        or isinstance(state_synthesis_proposal_budget, bool)
        or state_synthesis_proposal_budget < 0
    ):
        raise ValueError("state_synthesis_proposal_budget must be a non-negative integer")
    if (
        not isinstance(state_specialization_proposal_budget, int)
        or isinstance(state_specialization_proposal_budget, bool)
        or state_specialization_proposal_budget < 0
    ):
        raise ValueError("state_specialization_proposal_budget must be a non-negative integer")
    for cap_name, cap_value in (
        ("max_candidate_states", max_candidate_states),
        ("max_synthesized_state_instructions", max_synthesized_state_instructions),
        ("max_synthesized_state_output_slots", max_synthesized_state_output_slots),
        ("max_synthesized_state_transition_rows", max_synthesized_state_transition_rows),
    ):
        if (
            not isinstance(cap_value, int)
            or isinstance(cap_value, bool)
            or cap_value < 1
        ):
            raise ValueError(f"{cap_name} must be a positive integer")
    shape_synthesis_enabled = bool(
        state_synthesis_proposal_budget or state_specialization_proposal_budget
    )
    if shape_synthesis_enabled and len(ir.states) > max_candidate_states:
        raise ValueError(
            "initial automaton exceeds max_candidate_states for bounded state synthesis"
        )
    if extra_params < 0 or extra_instruction_slots < 0:
        raise ValueError("extra parameter and instruction-slot counts must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("MCMC temperature must be finite and positive")
    if temperature_schedule not in {"constant", "linear", "geometric"}:
        raise ValueError("temperature_schedule must be 'constant', 'linear', or 'geometric'")
    if final_temperature is not None and (
        not math.isfinite(final_temperature) or final_temperature <= 0
    ):
        raise ValueError("final_temperature must be finite and positive")
    if temperature_schedule == "constant":
        if final_temperature is not None and final_temperature != temperature:
            raise ValueError("constant temperature schedule cannot have a different final_temperature")
        scheduled_final_temperature = temperature
    else:
        scheduled_final_temperature = (
            final_temperature
            if final_temperature is not None
            else max(math.ulp(0.0), temperature * 0.1)
        )
    if (
        not math.isfinite(global_proposal_probability)
        or not 0.0 <= global_proposal_probability <= 1.0
    ):
        raise ValueError("global_proposal_probability must be between 0 and 1")
    if max_exhaustive_bits < 0 or random_trials < 0 or max_product_states < 1:
        raise ValueError("invalid verification limits")
    if max_cost_exhaustive_bits < 0 or random_cost_cases < 0:
        raise ValueError("invalid cost-sampling limits")
    if max_training_bits < 0 or random_training_cases < 0:
        raise ValueError("invalid guide-training limits")

    base_isa = isa if isa is not None else mini_bitvector_isa(ir.width)
    search_isa, constants_by_value = _augment_isa_with_immediates(ir, base_isa)
    source_constants = _all_immediates(ir)
    # Exact callbacks are arbitrary Python callables unless the ISA creator
    # explicitly certifies their referential transparency. Keep the normal
    # verifier path for uncertified/custom ISAs even when cache options were
    # requested.
    cache_steps_enabled = (
        cache_finite_verification_steps and search_isa.cacheable_exact_semantics
    )
    cache_traces_enabled = (
        cache_finite_verification_traces and search_isa.cacheable_exact_semantics
    )
    step_cache = (
        _ProductTraceCache(
            ir,
            search_isa,
            cache_steps=cache_steps_enabled,
            cache_traces=cache_traces_enabled,
        )
        if cache_steps_enabled or cache_traces_enabled
        else None
    )
    initial = _seed_machine(
        ir,
        search_isa,
        constants_by_value,
        extra_params=extra_params,
        extra_instruction_slots=extra_instruction_slots,
    )

    # This is a direct, mechanically lowered seed. A finite-domain refutation
    # would signal a compiler bug. On a large domain an UNKNOWN seed remains
    # trusted by construction, while all mutations still need a proof.
    verification_started_at = time.perf_counter()
    seed_check = verify_automaton_candidate(
        ir,
        initial,
        search_isa,
        max_exhaustive_bits=max_exhaustive_bits,
        random_trials=random_trials,
        max_product_states=max_product_states,
        formal_checker=formal_checker,
        seed=seed,
        _step_cache=step_cache,
    )
    verification_time_seconds = time.perf_counter() - verification_started_at
    verification_attempts = 1
    candidate_verification_attempts = 0
    if seed_check.status is VerificationStatus.REFUTED:
        raise RuntimeError(
            "initial ISA lowering failed whole-automaton verification: "
            f"{seed_check.detail}"
        )

    guides, guide_loss_before, guide_loss_after = _guide_bank(
        initial,
        search_isa,
        gradient_steps=gradient_steps,
        learning_rate=learning_rate,
        cost_weight=cost_weight,
        max_training_bits=max_training_bits,
        random_training_cases=random_training_cases,
        seed=seed,
    )
    cost_inputs = _cost_inputs(
        ir,
        max_exhaustive_bits=max_cost_exhaustive_bits,
        random_cases=random_cost_cases,
        seed=seed ^ 0x5EED,
    )
    active_cost_model = cost_model if cost_model is not None else GlobalCostModel()
    initial_cost = _candidate_cost(initial, search_isa, cost_inputs, active_cost_model)
    if not math.isfinite(initial_cost):
        raise ValueError(
            "the seed candidate has infinite cost; check the trace limit or custom cost_model"
        )
    current = initial
    current_cost = initial_cost
    best = initial
    best_cost = initial_cost
    best_verification = seed_check
    rng = random.Random(seed)
    constants = source_constants
    coordinates = _mutation_coordinates(initial, search_isa, constants)
    proposals = 0
    verified_candidates = 0
    accepted_moves = 0

    proposal_temperature = temperature

    def report_step(
        iteration: int,
        proposal_kind: str,
        changes: tuple[str, ...],
        outcome: str,
        candidate: MachineAutomaton,
        *,
        verification: VerificationResult | None = None,
        candidate_cost: float | None = None,
        acceptance_probability: float | None = None,
        detail: str = "",
        is_new_best: bool = False,
    ) -> None:
        if on_step is None and (on_best is None or not is_new_best):
            return
        event = GlobalSearchStep(
            iteration=iteration,
            proposal_kind=proposal_kind,
            changes=changes,
            outcome=outcome,
            candidate_machine=candidate,
            verification=verification,
            candidate_cost=candidate_cost,
            acceptance_probability=acceptance_probability,
            current_cost=current_cost,
            best_cost=best_cost,
            detail=detail,
            temperature=proposal_temperature,
            is_new_best=is_new_best,
        )
        if on_step is not None:
            on_step(event)
        if is_new_best and on_best is not None:
            on_best(event)

    def report_shape_step(
        iteration: int,
        proposal_kind: str,
        changes: tuple[str, ...],
        outcome: str,
        candidate: MachineAutomaton,
        *,
        verification: VerificationResult | None = None,
        candidate_cost: float | None = None,
        detail: str = "",
        is_new_best: bool = False,
    ) -> None:
        if on_step is None and (on_best is None or not is_new_best):
            return
        event = GlobalSearchStep(
            iteration=iteration,
            proposal_kind=proposal_kind,
            changes=changes,
            outcome=outcome,
            candidate_machine=candidate,
            verification=verification,
            candidate_cost=candidate_cost,
            acceptance_probability=None,
            current_cost=current_cost,
            best_cost=best_cost,
            detail=detail,
            temperature=None,
            is_new_best=is_new_best,
        )
        if on_step is not None:
            on_step(event)
        if is_new_best and on_best is not None:
            on_best(event)

    for iteration in range(1, iterations + 1):
        proposal_temperature = _scheduled_temperature(
            temperature,
            scheduled_final_temperature,
            temperature_schedule,
            iteration,
            iterations,
        )
        use_global = rng.random() < global_proposal_probability
        proposal_kind = "guided" if use_global else "local"
        if use_global:
            candidate = _sample_global(current, search_isa, guides, rng)
        else:
            candidate = _symmetric_mutation(current, coordinates, rng)
        proposals += 1
        changes = _describe_machine_changes(current, candidate) if on_step is not None else ()
        if candidate == current:
            report_step(
                iteration,
                proposal_kind,
                changes,
                "no-op",
                candidate,
                detail="proposal equals the current machine",
            )
            continue
        try:
            candidate.validate(search_isa)
        except (TypeError, ValueError, IndexError) as exc:
            report_step(
                iteration,
                proposal_kind,
                changes,
                "invalid",
                candidate,
                detail=str(exc),
            )
            continue

        verification_started_at = time.perf_counter()
        verification = verify_automaton_candidate(
            ir,
            candidate,
            search_isa,
            max_exhaustive_bits=max_exhaustive_bits,
            random_trials=random_trials,
            max_product_states=max_product_states,
            formal_checker=formal_checker,
            seed=seed,
            _step_cache=step_cache,
        )
        verification_time_seconds += time.perf_counter() - verification_started_at
        verification_attempts += 1
        candidate_verification_attempts += 1
        if verification.status is not VerificationStatus.VERIFIED:
            report_step(
                iteration,
                proposal_kind,
                changes,
                verification.status.value,
                candidate,
                verification=verification,
                detail=verification.detail,
            )
            continue
        verified_candidates += 1
        candidate_cost = _candidate_cost(candidate, search_isa, cost_inputs, active_cost_model)
        if not math.isfinite(candidate_cost):
            report_step(
                iteration,
                proposal_kind,
                changes,
                "over-budget",
                candidate,
                verification=verification,
                candidate_cost=candidate_cost,
                detail="cost is infinite or the trace exceeded its configured limit",
            )
            continue
        is_new_best = candidate_cost < best_cost
        if is_new_best:
            best = candidate
            best_cost = candidate_cost
            best_verification = verification
            if on_best is not None and on_step is None:
                # Keep best-only tracing cheap: compute a field diff only for
                # the candidate that will actually be emitted.
                changes = _describe_machine_changes(current, candidate)

        log_acceptance = -(candidate_cost - current_cost) / proposal_temperature
        if use_global:
            log_acceptance += _global_log_probability(current, search_isa, guides)
            log_acceptance -= _global_log_probability(candidate, search_isa, guides)
        acceptance_probability = (
            1.0 if log_acceptance >= 0.0 else math.exp(log_acceptance)
        )
        accepted = (
            log_acceptance >= 0.0
            or math.log(max(rng.random(), 1e-300)) < log_acceptance
        )
        if accepted:
            current = candidate
            current_cost = candidate_cost
            accepted_moves += 1
        report_step(
            iteration,
            proposal_kind,
            changes,
            "accepted" if accepted else "rejected",
            candidate,
            verification=verification,
            candidate_cost=candidate_cost,
            acceptance_probability=acceptance_probability,
            detail="" if accepted else f"log acceptance={log_acceptance:.6g}",
            is_new_best=is_new_best,
        )

    simplification_verification: VerificationResult | None = None
    cfg_simplification_applied = False
    states_removed = 0
    transition_rows_removed = 0
    guards_removed = 0
    if simplify_cfg:
        simplified_best = _simplify_machine_cfg(best, search_isa)
        if simplified_best != best:
            verification_started_at = time.perf_counter()
            simplification_verification = verify_automaton_candidate(
                ir,
                simplified_best,
                search_isa,
                max_exhaustive_bits=max_exhaustive_bits,
                random_trials=random_trials,
                max_product_states=max_product_states,
                formal_checker=formal_checker,
                seed=seed,
                _step_cache=step_cache,
            )
            verification_time_seconds += time.perf_counter() - verification_started_at
            verification_attempts += 1
            if simplification_verification.status is VerificationStatus.VERIFIED:
                simplified_cost = _candidate_cost(
                    simplified_best,
                    search_isa,
                    cost_inputs,
                    active_cost_model,
                )
                if math.isfinite(simplified_cost) and simplified_cost <= best_cost:
                    states_removed = len(best.states) - len(simplified_best.states)
                    transition_rows_removed = sum(
                        len(state.transitions) for state in best.states
                    ) - sum(
                        len(state.transitions) for state in simplified_best.states
                    )
                    guards_removed = sum(
                        edge.condition is not None
                        for state in best.states
                        for edge in state.transitions
                    ) - sum(
                        edge.condition is not None
                        for state in simplified_best.states
                        for edge in state.transitions
                    )
                    best = simplified_best
                    best_cost = simplified_cost
                    best_verification = simplification_verification
                    cfg_simplification_applied = True

    cfg_shape_proposals = 0
    cfg_shape_verification_attempts = 0
    cfg_shape_verified_candidates = 0
    cfg_shape_improvements = 0
    cfg_shape_applied = False
    cfg_shape_move: str | None = None
    cfg_shape_rows_added = 0
    cfg_shape_rows_removed = 0
    cfg_shape_rows_reordered = 0
    if transition_table_proposal_budget:
        shape_base = best
        for proposal_index, (move, proposed) in enumerate(
            _transition_table_candidates(
                shape_base,
                constants,
                transition_table_proposal_budget,
            ),
            start=1,
        ):
            cfg_shape_proposals += 1
            candidate = proposed
            try:
                candidate.validate(search_isa)
                if simplify_cfg:
                    candidate = _simplify_machine_cfg(candidate, search_isa)
                candidate.validate(search_isa)
            except (TypeError, ValueError, IndexError) as exc:
                changes = (
                    _describe_machine_changes(shape_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations + proposal_index,
                    move,
                    changes,
                    "invalid",
                    candidate,
                    detail=str(exc),
                )
                continue

            if candidate == shape_base:
                report_shape_step(
                    iterations + proposal_index,
                    move,
                    (),
                    "no-op",
                    candidate,
                    detail="CFG simplification removed the proposed row edit",
                )
                continue

            verification_started_at = time.perf_counter()
            verification = verify_automaton_candidate(
                ir,
                candidate,
                search_isa,
                max_exhaustive_bits=max_exhaustive_bits,
                random_trials=random_trials,
                max_product_states=max_product_states,
                formal_checker=formal_checker,
                seed=seed,
                _step_cache=step_cache,
            )
            verification_time_seconds += time.perf_counter() - verification_started_at
            verification_attempts += 1
            cfg_shape_verification_attempts += 1
            if verification.status is not VerificationStatus.VERIFIED:
                changes = (
                    _describe_machine_changes(shape_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations + proposal_index,
                    move,
                    changes,
                    verification.status.value,
                    candidate,
                    verification=verification,
                    detail=verification.detail,
                )
                continue

            cfg_shape_verified_candidates += 1
            candidate_cost = _candidate_cost(
                candidate,
                search_isa,
                cost_inputs,
                active_cost_model,
            )
            if not math.isfinite(candidate_cost):
                outcome = "over-budget"
                detail = "cost is infinite or the trace exceeded its configured limit"
                is_new_best = False
            elif candidate_cost < best_cost:
                outcome = "accepted"
                detail = ""
                is_new_best = True
                cfg_shape_improvements += 1
                cfg_shape_applied = True
                cfg_shape_move = move
                cfg_shape_rows_added = int(move == "row-add")
                cfg_shape_rows_removed = int(move == "row-delete")
                cfg_shape_rows_reordered = int(move == "row-reorder")
                best = candidate
                best_cost = candidate_cost
                best_verification = verification
            else:
                outcome = "rejected"
                detail = "verified candidate did not strictly improve best cost"
                is_new_best = False

            changes = (
                _describe_machine_changes(shape_base, candidate)
                if on_step is not None or (is_new_best and on_best is not None)
                else ()
            )
            report_shape_step(
                iterations + proposal_index,
                move,
                changes,
                outcome,
                candidate,
                verification=verification,
                candidate_cost=candidate_cost,
                detail=detail,
                is_new_best=is_new_best,
            )

    state_transform_proposals = 0
    state_transform_verification_attempts = 0
    state_transform_verified_candidates = 0
    state_transform_improvements = 0
    state_transform_applied = False
    state_transform_move: str | None = None
    state_transform_states_added = 0
    state_transform_states_removed = 0
    if state_transform_proposal_budget:
        transform_base = best
        for proposal_index, (move, proposed) in enumerate(
            _state_transform_candidates(
                transform_base,
                search_isa,
                constants_by_value,
                state_transform_proposal_budget,
            ),
            start=1,
        ):
            state_transform_proposals += 1
            candidate = proposed
            try:
                candidate.validate(search_isa)
                if simplify_cfg:
                    candidate = _simplify_machine_cfg(candidate, search_isa)
                candidate.validate(search_isa)
            except (TypeError, ValueError, IndexError) as exc:
                changes = (
                    _describe_machine_changes(transform_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations + cfg_shape_proposals + proposal_index,
                    move,
                    changes,
                    "invalid",
                    candidate,
                    detail=str(exc),
                )
                continue

            if shape_synthesis_enabled and len(candidate.states) > max_candidate_states:
                changes = (
                    _describe_machine_changes(transform_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations + cfg_shape_proposals + proposal_index,
                    move,
                    changes,
                    "over-budget",
                    candidate,
                    detail="candidate exceeds max_candidate_states",
                )
                continue

            if candidate == transform_base:
                report_shape_step(
                    iterations + cfg_shape_proposals + proposal_index,
                    move,
                    (),
                    "no-op",
                    candidate,
                    detail="CFG simplification removed the proposed state transform",
                )
                continue

            verification_started_at = time.perf_counter()
            verification = verify_automaton_candidate(
                ir,
                candidate,
                search_isa,
                max_exhaustive_bits=max_exhaustive_bits,
                random_trials=random_trials,
                max_product_states=max_product_states,
                formal_checker=formal_checker,
                seed=seed,
                _step_cache=step_cache,
            )
            verification_time_seconds += time.perf_counter() - verification_started_at
            verification_attempts += 1
            state_transform_verification_attempts += 1
            if verification.status is not VerificationStatus.VERIFIED:
                changes = (
                    _describe_machine_changes(transform_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations + cfg_shape_proposals + proposal_index,
                    move,
                    changes,
                    verification.status.value,
                    candidate,
                    verification=verification,
                    detail=verification.detail,
                )
                continue

            state_transform_verified_candidates += 1
            candidate_cost = _candidate_cost(
                candidate,
                search_isa,
                cost_inputs,
                active_cost_model,
            )
            if not math.isfinite(candidate_cost):
                outcome = "over-budget"
                detail = "cost is infinite or the trace exceeded its configured limit"
                is_new_best = False
            elif candidate_cost < best_cost:
                outcome = "accepted"
                detail = ""
                is_new_best = True
                state_transform_improvements += 1
                state_transform_applied = True
                state_transform_move = move
                state_transform_states_added = max(
                    0,
                    len(candidate.states) - len(transform_base.states),
                )
                state_transform_states_removed = max(
                    0,
                    len(transform_base.states) - len(candidate.states),
                )
                best = candidate
                best_cost = candidate_cost
                best_verification = verification
            else:
                outcome = "rejected"
                detail = "verified candidate did not strictly improve best cost"
                is_new_best = False

            changes = (
                _describe_machine_changes(transform_base, candidate)
                if on_step is not None or (is_new_best and on_best is not None)
                else ()
            )
            report_shape_step(
                iterations + cfg_shape_proposals + proposal_index,
                move,
                changes,
                outcome,
                candidate,
                verification=verification,
                candidate_cost=candidate_cost,
                detail=detail,
                is_new_best=is_new_best,
            )

    state_synthesis_proposals = 0
    state_synthesis_verification_attempts = 0
    state_synthesis_verified_candidates = 0
    state_synthesis_improvements = 0
    state_synthesis_applied = False
    state_synthesis_move: str | None = None
    state_synthesis_states_added = 0
    if state_synthesis_proposal_budget:
        synthesis_base = best
        for proposal_index, (move, proposed) in enumerate(
            _synthesize_constant_return_candidates(
                synthesis_base,
                search_isa,
                constants_by_value,
                proposal_budget=state_synthesis_proposal_budget,
                max_candidate_states=max_candidate_states,
                max_state_instructions=max_synthesized_state_instructions,
                max_state_output_slots=max_synthesized_state_output_slots,
            ),
            start=1,
        ):
            state_synthesis_proposals += 1
            candidate = proposed
            try:
                candidate.validate(search_isa)
                if simplify_cfg:
                    candidate = _simplify_machine_cfg(candidate, search_isa)
                candidate.validate(search_isa)
            except (TypeError, ValueError, IndexError) as exc:
                changes = (
                    _describe_machine_changes(synthesis_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations
                    + cfg_shape_proposals
                    + state_transform_proposals
                    + proposal_index,
                    move,
                    changes,
                    "invalid",
                    candidate,
                    detail=str(exc),
                )
                continue

            if candidate == synthesis_base:
                report_shape_step(
                    iterations
                    + cfg_shape_proposals
                    + state_transform_proposals
                    + proposal_index,
                    move,
                    (),
                    "no-op",
                    candidate,
                    detail="CFG simplification removed the synthesized state",
                )
                continue

            verification_started_at = time.perf_counter()
            verification = verify_automaton_candidate(
                ir,
                candidate,
                search_isa,
                max_exhaustive_bits=max_exhaustive_bits,
                random_trials=random_trials,
                max_product_states=max_product_states,
                formal_checker=formal_checker,
                seed=seed,
                _step_cache=step_cache,
            )
            verification_time_seconds += time.perf_counter() - verification_started_at
            verification_attempts += 1
            state_synthesis_verification_attempts += 1
            if verification.status is not VerificationStatus.VERIFIED:
                changes = (
                    _describe_machine_changes(synthesis_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations
                    + cfg_shape_proposals
                    + state_transform_proposals
                    + proposal_index,
                    move,
                    changes,
                    verification.status.value,
                    candidate,
                    verification=verification,
                    detail=verification.detail,
                )
                continue

            state_synthesis_verified_candidates += 1
            candidate_cost = _candidate_cost(
                candidate,
                search_isa,
                cost_inputs,
                active_cost_model,
            )
            if not math.isfinite(candidate_cost):
                outcome = "over-budget"
                detail = "cost is infinite or the trace exceeded its configured limit"
                is_new_best = False
            elif candidate_cost < best_cost:
                outcome = "accepted"
                detail = ""
                is_new_best = True
                state_synthesis_improvements += 1
                state_synthesis_applied = True
                state_synthesis_move = move
                state_synthesis_states_added = max(
                    0,
                    len(candidate.states) - len(synthesis_base.states),
                )
                best = candidate
                best_cost = candidate_cost
                best_verification = verification
            else:
                outcome = "rejected"
                detail = "verified candidate did not strictly improve best cost"
                is_new_best = False

            changes = (
                _describe_machine_changes(synthesis_base, candidate)
                if on_step is not None or (is_new_best and on_best is not None)
                else ()
            )
            report_shape_step(
                iterations
                + cfg_shape_proposals
                + state_transform_proposals
                + proposal_index,
                move,
                changes,
                outcome,
                candidate,
                verification=verification,
                candidate_cost=candidate_cost,
                detail=detail,
                is_new_best=is_new_best,
            )

    state_specialization_proposals = 0
    state_specialization_verification_attempts = 0
    state_specialization_verified_candidates = 0
    state_specialization_improvements = 0
    state_specialization_applied = False
    state_specialization_move: str | None = None
    state_specialization_states_added = 0
    if state_specialization_proposal_budget:
        specialization_base = best
        for proposal_index, (move, proposed) in enumerate(
            _synthesize_constant_parameter_clone_candidates(
                specialization_base,
                search_isa,
                constants_by_value,
                proposal_budget=state_specialization_proposal_budget,
                max_candidate_states=max_candidate_states,
                max_state_instructions=max_synthesized_state_instructions,
                max_state_output_slots=max_synthesized_state_output_slots,
                max_state_transition_rows=max_synthesized_state_transition_rows,
            ),
            start=1,
        ):
            state_specialization_proposals += 1
            candidate = proposed
            try:
                candidate.validate(search_isa)
                if simplify_cfg:
                    candidate = _simplify_machine_cfg(candidate, search_isa)
                candidate.validate(search_isa)
            except (TypeError, ValueError, IndexError) as exc:
                changes = (
                    _describe_machine_changes(specialization_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations
                    + cfg_shape_proposals
                    + state_transform_proposals
                    + state_synthesis_proposals
                    + proposal_index,
                    move,
                    changes,
                    "invalid",
                    candidate,
                    detail=str(exc),
                )
                continue

            if candidate == specialization_base:
                report_shape_step(
                    iterations
                    + cfg_shape_proposals
                    + state_transform_proposals
                    + state_synthesis_proposals
                    + proposal_index,
                    move,
                    (),
                    "no-op",
                    candidate,
                    detail="CFG simplification removed the specialized clone",
                )
                continue

            verification_started_at = time.perf_counter()
            verification = verify_automaton_candidate(
                ir,
                candidate,
                search_isa,
                max_exhaustive_bits=max_exhaustive_bits,
                random_trials=random_trials,
                max_product_states=max_product_states,
                formal_checker=formal_checker,
                seed=seed,
                _step_cache=step_cache,
            )
            verification_time_seconds += time.perf_counter() - verification_started_at
            verification_attempts += 1
            state_specialization_verification_attempts += 1
            if verification.status is not VerificationStatus.VERIFIED:
                changes = (
                    _describe_machine_changes(specialization_base, candidate)
                    if on_step is not None
                    else ()
                )
                report_shape_step(
                    iterations
                    + cfg_shape_proposals
                    + state_transform_proposals
                    + state_synthesis_proposals
                    + proposal_index,
                    move,
                    changes,
                    verification.status.value,
                    candidate,
                    verification=verification,
                    detail=verification.detail,
                )
                continue

            state_specialization_verified_candidates += 1
            candidate_cost = _candidate_cost(
                candidate,
                search_isa,
                cost_inputs,
                active_cost_model,
            )
            if not math.isfinite(candidate_cost):
                outcome = "over-budget"
                detail = "cost is infinite or the trace exceeded its configured limit"
                is_new_best = False
            elif candidate_cost < best_cost:
                outcome = "accepted"
                detail = ""
                is_new_best = True
                state_specialization_improvements += 1
                state_specialization_applied = True
                state_specialization_move = move
                state_specialization_states_added = max(
                    0,
                    len(candidate.states) - len(specialization_base.states),
                )
                best = candidate
                best_cost = candidate_cost
                best_verification = verification
            else:
                outcome = "rejected"
                detail = "verified candidate did not strictly improve best cost"
                is_new_best = False

            changes = (
                _describe_machine_changes(specialization_base, candidate)
                if on_step is not None or (is_new_best and on_best is not None)
                else ()
            )
            report_shape_step(
                iterations
                + cfg_shape_proposals
                + state_transform_proposals
                + state_synthesis_proposals
                + proposal_index,
                move,
                changes,
                outcome,
                candidate,
                verification=verification,
                candidate_cost=candidate_cost,
                detail=detail,
                is_new_best=is_new_best,
            )

    total_time_seconds = time.perf_counter() - started_at
    return GlobalSearchResult(
        best_machine=best,
        best_cost=best_cost,
        final_machine=current,
        final_cost=current_cost,
        initial_cost=initial_cost,
        proposals=proposals,
        verified_candidates=verified_candidates,
        accepted_moves=accepted_moves,
        guide_loss_before=guide_loss_before,
        guide_loss_after=guide_loss_after,
        initial_verification=seed_check,
        best_verification=best_verification,
        isa=search_isa,
        candidate_verification_attempts=candidate_verification_attempts,
        verification_attempts=verification_attempts,
        search_time_seconds=max(0.0, total_time_seconds - verification_time_seconds),
        verification_time_seconds=verification_time_seconds,
        total_time_seconds=total_time_seconds,
        simplification_verification=simplification_verification,
        cfg_simplification_applied=cfg_simplification_applied,
        states_removed=states_removed,
        transition_rows_removed=transition_rows_removed,
        guards_removed=guards_removed,
        cfg_shape_proposals=cfg_shape_proposals,
        cfg_shape_verification_attempts=cfg_shape_verification_attempts,
        cfg_shape_verified_candidates=cfg_shape_verified_candidates,
        cfg_shape_improvements=cfg_shape_improvements,
        cfg_shape_applied=cfg_shape_applied,
        cfg_shape_move=cfg_shape_move,
        cfg_shape_rows_added=cfg_shape_rows_added,
        cfg_shape_rows_removed=cfg_shape_rows_removed,
        cfg_shape_rows_reordered=cfg_shape_rows_reordered,
        state_transform_proposals=state_transform_proposals,
        state_transform_verification_attempts=state_transform_verification_attempts,
        state_transform_verified_candidates=state_transform_verified_candidates,
        state_transform_improvements=state_transform_improvements,
        state_transform_applied=state_transform_applied,
        state_transform_move=state_transform_move,
        state_transform_states_added=state_transform_states_added,
        state_transform_states_removed=state_transform_states_removed,
        state_synthesis_proposals=state_synthesis_proposals,
        state_synthesis_verification_attempts=state_synthesis_verification_attempts,
        state_synthesis_verified_candidates=state_synthesis_verified_candidates,
        state_synthesis_improvements=state_synthesis_improvements,
        state_synthesis_applied=state_synthesis_applied,
        state_synthesis_move=state_synthesis_move,
        state_synthesis_states_added=state_synthesis_states_added,
        state_specialization_proposals=state_specialization_proposals,
        state_specialization_verification_attempts=state_specialization_verification_attempts,
        state_specialization_verified_candidates=state_specialization_verified_candidates,
        state_specialization_improvements=state_specialization_improvements,
        state_specialization_applied=state_specialization_applied,
        state_specialization_move=state_specialization_move,
        state_specialization_states_added=state_specialization_states_added,
        verification_step_cache_enabled=cache_steps_enabled,
        verification_step_cache_hits=step_cache.step_hits if step_cache is not None else 0,
        verification_step_cache_misses=step_cache.step_misses if step_cache is not None else 0,
        verification_step_cache_evictions=(
            step_cache.step_evictions if step_cache is not None else 0
        ),
        verification_step_cache_entries=(
            step_cache.step_entries
            if step_cache is not None and cache_steps_enabled
            else 0
        ),
        verification_trace_cache_enabled=cache_traces_enabled,
        verification_trace_cache_hits=step_cache.trace_hits if step_cache is not None else 0,
        verification_trace_cache_misses=step_cache.trace_misses if step_cache is not None else 0,
        verification_trace_cache_invalidations=(
            step_cache.trace_invalidations if step_cache is not None else 0
        ),
        verification_trace_cache_evictions=(
            step_cache.trace_evictions if step_cache is not None else 0
        ),
        verification_trace_cache_entries=(
            step_cache.trace_entries
            if step_cache is not None and cache_traces_enabled
            else 0
        ),
    )
