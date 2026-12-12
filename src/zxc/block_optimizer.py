"""Lift the straight-line superoptimizer to individual automaton blocks.

A block is optimized as a pure function from its parameters to the values read
by its guards and outgoing edge payloads. Literal immediates become temporary
zero-latency constant opcodes during search, then are folded back to IR
immediates. The block's transition table remains intact except for rewriting
its local register references to equivalent values.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .automata import (
    AutomatonIR,
    AutomatonState,
    Condition,
    Immediate,
    IRInstruction,
    Operand,
    Register,
    Transition,
)
from .ir import Program
from .isa import Instruction, InstructionSet, Opcode, _z3_bitvec_constant
from .optimizer import CostModel, OptimizationResult, optimize
from .verify import FormalChecker, FunctionSpec


@dataclass(frozen=True, slots=True)
class BlockOptimizationResult:
    state_name: str
    observable_registers: tuple[int, ...]
    search: OptimizationResult | None
    changed: bool = False


@dataclass(frozen=True, slots=True)
class AutomatonOptimizationResult:
    ir: AutomatonIR
    blocks: tuple[BlockOptimizationResult, ...]


def _observable_registers(state: AutomatonState) -> tuple[int, ...]:
    registers: set[int] = set()
    for edge in state.transitions:
        if edge.condition is not None:
            for operand in (edge.condition.lhs, edge.condition.rhs):
                if isinstance(operand, Register):
                    registers.add(operand.index)
        for operand in edge.arguments:
            if isinstance(operand, Register):
                registers.add(operand.index)
    return tuple(sorted(registers))


def _block_oracle(state: AutomatonState, observable: Sequence[int], width: int):
    mask = (1 << width) - 1

    def oracle(*inputs: int) -> tuple[int, ...]:
        if len(inputs) != state.num_params:
            raise ValueError(f"expected {state.num_params} block parameters, got {len(inputs)}")
        registers: list[int | None] = [None] * state.num_registers
        for index, value in enumerate(inputs):
            registers[index] = int(value) & mask

        def read(operand: Operand) -> int:
            if isinstance(operand, Immediate):
                return operand.value & mask
            value = registers[operand.index]
            if value is None:
                raise RuntimeError(f"read of undefined local register r{operand.index}")
            return value

        for instruction in state.instructions:
            args = tuple(read(operand) for operand in instruction.operands)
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

        return tuple(int(registers[index]) for index in observable)

    return oracle


def _block_symbolic_oracle(
    state: AutomatonState, observable: Sequence[int], width: int
):
    """Return a lazy Z3 encoding of the original block's observable values."""
    mask = (1 << width) - 1

    def symbolic_oracle(inputs: Sequence[object], symbolic_width: int) -> tuple[object, ...]:
        if symbolic_width != width:
            raise ValueError("symbolic block width does not match its source IR")
        try:
            import z3
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("z3-solver is required for symbolic block checking") from exc

        registers: list[object | None] = [None] * state.num_registers
        for index, value in enumerate(inputs):
            registers[index] = value

        def read(operand: Operand) -> object:
            if isinstance(operand, Immediate):
                return z3.BitVecVal(operand.value & mask, width)
            value = registers[operand.index]
            if value is None:
                raise RuntimeError(f"read of undefined local register r{operand.index}")
            return value

        for instruction in state.instructions:
            args = tuple(read(operand) for operand in instruction.operands)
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
            registers[instruction.dst] = result

        return tuple(registers[index] for index in observable)

    return symbolic_oracle


def _augment_with_constants(
    isa: InstructionSet, state: AutomatonState, width: int
) -> tuple[InstructionSet, dict[int, str]]:
    mask = (1 << width) - 1
    constants = sorted(
        {
            operand.value & mask
            for instruction in state.instructions
            for operand in instruction.operands
            if isinstance(operand, Immediate)
        }
    )
    existing = {op.name for op in isa.opcodes if op.name != InstructionSet.NOP_NAME}
    constant_names: dict[int, str] = {}
    added: list[Opcode] = []

    for value in constants:
        base = f"__zxc_imm_{value:x}"
        name = base
        suffix = 0
        while name in existing:
            suffix += 1
            name = f"{base}_{suffix}"
        existing.add(name)
        bits = tuple(float((value >> bit) & 1) for bit in range(width))
        added.append(
            Opcode(
                name=name,
                arity=0,
                exact=lambda value=value: value,
                smooth=lambda _args, bits=bits: bits,
                latency=0.0,
                symbolic=lambda _args, result_width, value=value: _z3_bitvec_constant(
                    value, result_width
                ),
            )
        )
        constant_names[value] = name

    user_opcodes = [op for op in isa.opcodes if op.name != InstructionSet.NOP_NAME]
    return (
        InstructionSet(
            width,
            (*user_opcodes, *added),
            cacheable_exact_semantics=isa.cacheable_exact_semantics,
        ),
        constant_names,
    )


def _seed_block_program(
    state: AutomatonState,
    isa: InstructionSet,
    constants: dict[int, str],
    width: int,
    observable: Sequence[int],
) -> Program:
    mask = (1 << width) - 1
    environment: dict[int, int] = {index: index for index in range(state.num_params)}
    instructions: list[Instruction] = []
    constant_registers: dict[int, int] = {}

    def constant_ref(value: int) -> int:
        normalized = value & mask
        if normalized in constant_registers:
            return constant_registers[normalized]
        opcode = constants[normalized]
        instructions.append(isa.make_instruction(opcode))
        reference = state.num_params + len(instructions) - 1
        constant_registers[normalized] = reference
        return reference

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
                f"IR {source_instruction.opcode} has arity {len(source_instruction.operands)}"
            )
        source_refs = tuple(operand_ref(arg) for arg in source_instruction.operands)
        instructions.append(isa.make_instruction(source_instruction.opcode, *source_refs))
        environment[source_instruction.dst] = state.num_params + len(instructions) - 1

    outputs = tuple(environment[register] for register in observable)
    program = Program(tuple(instructions), outputs)
    program.validate(isa, state.num_params)
    return program


def _program_value_to_ir_operand(
    reference: int,
    state: AutomatonState,
    local_values: dict[int, Operand],
) -> Operand:
    if reference < state.num_params:
        return Register(reference)
    if reference not in local_values:
        raise ValueError(f"unmapped optimizer register {reference}")
    return local_values[reference]


def _lower_op_to_ir(
    opcode: str,
    dst: int,
    operands: tuple[Operand, ...],
    op: Opcode,
    mask: int,
) -> list[IRInstruction]:
    if op.arity == 0:
        return [IRInstruction("MOV", dst, (Immediate(op.exact() & mask),))]
    if opcode in {"MOV", "ADD", "SUB", "AND", "OR", "XOR", "NOT"}:
        return [IRInstruction(opcode, dst, operands)]
    if opcode in {"NAND", "NOR", "XNOR"}:
        primitive = {"NAND": "AND", "NOR": "OR", "XNOR": "XOR"}[opcode]
        return [
            IRInstruction(primitive, dst, operands),
            IRInstruction("NOT", dst, (Register(dst),)),
        ]
    raise ValueError(f"no block-IR lowering for ISA opcode {opcode!r}")


def _rewrite_block(
    state: AutomatonState,
    observable: Sequence[int],
    result: OptimizationResult,
    search_isa: InstructionSet,
    width: int,
) -> AutomatonState:
    mask = (1 << width) - 1
    input_count = state.num_params
    local_values: dict[int, Operand] = {
        register: Register(register) for register in range(input_count)
    }
    actions: list[IRInstruction] = []
    next_local_register = input_count

    for index, instruction in enumerate(result.best_program.instructions):
        op = search_isa.opcode(instruction.opcode)
        output_reference = input_count + index
        if op.arity == 0:
            local_values[output_reference] = Immediate(op.exact() & mask)
            continue

        operands = tuple(
            _program_value_to_ir_operand(reference, state, local_values)
            for reference in instruction.operands[: op.arity]
        )
        dst = next_local_register
        next_local_register += 1
        actions.extend(_lower_op_to_ir(op.name, dst, operands, op, mask))
        local_values[output_reference] = Register(dst)

    observable_values = {
        old_register: _program_value_to_ir_operand(reference, state, local_values)
        for old_register, reference in zip(observable, result.best_program.outputs)
    }

    def rewrite_operand(operand: Operand) -> Operand:
        if isinstance(operand, Immediate):
            return operand
        return observable_values[operand.index]

    transitions: list[Transition] = []
    for edge in state.transitions:
        condition = edge.condition
        if condition is not None:
            condition = Condition(
                condition.opcode,
                rewrite_operand(condition.lhs),
                rewrite_operand(condition.rhs),
            )
        transitions.append(
            Transition(
                edge.target,
                condition,
                tuple(rewrite_operand(arg) for arg in edge.arguments),
            )
        )

    return replace(
        state,
        num_registers=next_local_register,
        instructions=tuple(actions),
        transitions=tuple(transitions),
    )


def optimize_automaton_blocks(
    ir: AutomatonIR,
    isa: InstructionSet,
    *,
    extra_slots: int = 0,
    iterations: int = 500,
    gradient_steps: int = 20,
    temperature: float = 0.25,
    global_proposal_probability: float = 0.35,
    learning_rate: float = 0.15,
    cost_weight: float = 0.02,
    max_exhaustive_bits: int = 16,
    formal_checker: FormalChecker | None = None,
    cost_model: CostModel | None = None,
    seed: int = 0,
) -> AutomatonOptimizationResult:
    """Optimize each block independently while preserving its edge contract.

    Guards and transition targets are unchanged. Registers referenced by a
    guard or edge payload are observable block outputs; their values are
    preserved exactly, while dead local computations can disappear.
    """
    ir.validate()
    if isa.width != ir.width:
        raise ValueError(f"ISA width {isa.width} does not match IR width {ir.width}")
    lowerable = {
        "MOV", "NOT", "ADD", "SUB", "AND", "OR", "XOR", "NAND", "NOR", "XNOR"
    }
    unsupported = [
        op.name
        for op in isa.opcodes
        if op.name != InstructionSet.NOP_NAME and op.arity > 0 and op.name not in lowerable
    ]
    if unsupported:
        raise ValueError(f"no automaton-IR lowering registered for opcodes: {unsupported}")
    if extra_slots < 0:
        raise ValueError("extra_slots must be non-negative")

    optimized_states: list[AutomatonState] = []
    block_results: list[BlockOptimizationResult] = []
    for block_index, state in enumerate(ir.states):
        observable = _observable_registers(state)
        if not observable:
            optimized = replace(
                state,
                num_registers=state.num_params,
                instructions=(),
            )
            optimized_states.append(optimized)
            block_results.append(
                BlockOptimizationResult(state.name, (), None, bool(state.instructions))
            )
            continue

        search_isa, constant_names = _augment_with_constants(isa, state, ir.width)
        seed_program = _seed_block_program(
            state,
            search_isa,
            constant_names,
            ir.width,
            observable,
        )
        spec = FunctionSpec(
            num_inputs=state.num_params,
            num_outputs=len(observable),
            oracle=_block_oracle(state, observable, ir.width),
            symbolic_oracle=_block_symbolic_oracle(state, observable, ir.width),
        )
        search_result = optimize(
            seed_program,
            search_isa,
            spec,
            max_slots=len(seed_program.instructions) + extra_slots,
            iterations=iterations,
            temperature=temperature,
            global_proposal_probability=global_proposal_probability,
            gradient_steps=gradient_steps,
            learning_rate=learning_rate,
            cost_weight=cost_weight,
            max_exhaustive_bits=max_exhaustive_bits,
            formal_checker=formal_checker,
            cost_model=cost_model,
            seed=seed + block_index,
        )
        optimized = _rewrite_block(
            state,
            observable,
            search_result,
            search_isa,
            ir.width,
        )
        optimized_states.append(optimized)
        block_results.append(
            BlockOptimizationResult(
                state.name,
                observable,
                search_result,
                optimized != state,
            )
        )

    optimized_ir = replace(ir, states=tuple(optimized_states))
    optimized_ir.validate()
    return AutomatonOptimizationResult(optimized_ir, tuple(block_results))
