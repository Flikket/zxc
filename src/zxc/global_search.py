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
from typing import Callable, Sequence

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
    MachineAutomaton,
    MachineState,
    _machine_condition_holds,
    _read_entry,
    _read_machine_operand,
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
    return InstructionSet(ir.width, (*user_ops, *added)), constants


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


GlobalSearchStepCallback = Callable[[GlobalSearchStep], None]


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

    def to_automaton_ir(self) -> AutomatonIR:
        """Return a separate IR candidate suitable for existing backends."""
        return machine_to_automaton_ir(self.best_machine, self.isa)


def optimize_automaton_global(
    ir: AutomatonIR,
    isa: InstructionSet | None = None,
    *,
    extra_params: int = 1,
    extra_instruction_slots: int = 1,
    iterations: int = 500,
    temperature: float = 0.25,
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
) -> GlobalSearchResult:
    """Search one fixed-control-flow FSM globally over an ISA candidate.

    The source IR is never modified. All blocks share a fixed number of
    search-only parameter slots; their incoming edge arguments, local SSA
    programs, output maps, guards, transition targets, and payloads are part of
    one MCMC candidate. Candidate acceptance always uses the whole-automaton
    verifier, never a per-block proof. State names/count and transition-row
    count/order stay fixed; targets may change to compatible existing states or
    to return, while the guard-table shape is preserved.

    Small finite input domains are proved exhaustively. On larger domains,
    candidates are accepted only if ``formal_checker`` supplies a proof. If
    ``on_step`` is provided, it receives one :class:`GlobalSearchStep` per MCMC
    proposal, including rejected/invalid moves and a field-by-field diff.
    """
    ir.validate()
    if iterations < 0 or gradient_steps < 0:
        raise ValueError("iteration counts must be non-negative")
    if on_step is not None and not callable(on_step):
        raise TypeError("on_step must be callable or None")
    if extra_params < 0 or extra_instruction_slots < 0:
        raise ValueError("extra parameter and instruction-slot counts must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("MCMC temperature must be finite and positive")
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
    seed_check = verify_automaton_candidate(
        ir,
        initial,
        search_isa,
        max_exhaustive_bits=max_exhaustive_bits,
        random_trials=random_trials,
        max_product_states=max_product_states,
        formal_checker=formal_checker,
        seed=seed,
    )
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
    ) -> None:
        if on_step is None:
            return
        on_step(
            GlobalSearchStep(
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
            )
        )

    for iteration in range(1, iterations + 1):
        use_global = rng.random() < global_proposal_probability
        proposal_kind = "guided" if use_global else "local"
        if use_global:
            candidate = _sample_global(current, search_isa, guides, rng)
        else:
            candidate = _symmetric_mutation(current, coordinates, rng)
        proposals += 1
        changes = _describe_machine_changes(current, candidate) if on_step else ()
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

        verification = verify_automaton_candidate(
            ir,
            candidate,
            search_isa,
            max_exhaustive_bits=max_exhaustive_bits,
            random_trials=random_trials,
            max_product_states=max_product_states,
            formal_checker=formal_checker,
            seed=seed,
        )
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
        if candidate_cost < best_cost:
            best = candidate
            best_cost = candidate_cost
            best_verification = verification

        log_acceptance = -(candidate_cost - current_cost) / temperature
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
        )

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
    )
