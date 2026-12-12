"""A tiny executable ISA and a deliberately naive IR-to-ISA lowerer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .automata import (
    AutomatonIR,
    AutomatonState,
    EntryOperand,
    Immediate,
    InputValue,
    IRInstruction,
    Operand,
    Register,
    _read_operand,
    _run_automaton,
    _validate_condition,
    _validate_control_graph,
    _validate_operand,
)


@dataclass(frozen=True, slots=True)
class MiniInstruction:
    opcode: str
    dst: int
    operands: tuple[Operand, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "opcode", self.opcode.upper())
        object.__setattr__(self, "operands", tuple(self.operands))
        if self.dst < 0:
            raise ValueError("destination register must be non-negative")


MiniState = AutomatonState[MiniInstruction]


@dataclass(frozen=True, slots=True)
class MiniProgram:
    """State-machine program with block-local registers and explicit edges."""

    width: int
    num_inputs: int
    num_outputs: int
    states: tuple[MiniState, ...]
    initial_state: str
    entry_arguments: tuple[EntryOperand, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "states", tuple(self.states))
        object.__setattr__(self, "entry_arguments", tuple(self.entry_arguments))
        self.validate()

    def validate(self) -> None:
        if self.width < 1:
            raise ValueError("mini-ISA bit width must be at least 1")
        if self.num_inputs < 0 or self.num_outputs < 1:
            raise ValueError("invalid mini-ISA input/output count")
        by_name = _validate_control_graph(self.states, self.initial_state, self.num_outputs)
        initial = by_name[self.initial_state]
        if len(self.entry_arguments) != initial.num_params:
            raise ValueError("entry argument count does not match initial block parameters")
        for source in self.entry_arguments:
            if isinstance(source, Immediate):
                continue
            if not isinstance(source, InputValue):
                raise TypeError(f"unsupported entry operand: {source!r}")
            if source.index >= self.num_inputs:
                raise ValueError(f"entry input {source.index} is out of range")

        for state in self.states:
            defined = set(range(state.num_params))
            for instruction in state.instructions:
                arity = {
                    "MOV": 1,
                    "MOVI": 1,
                    "NOT": 1,
                    "ADD": 2,
                    "SUB": 2,
                    "AND": 2,
                    "OR": 2,
                    "XOR": 2,
                }.get(instruction.opcode)
                if arity is None:
                    raise ValueError(f"unsupported mini-ISA opcode {instruction.opcode!r}")
                if len(instruction.operands) != arity:
                    raise ValueError(
                        f"{instruction.opcode} expects {arity} operands, got {len(instruction.operands)}"
                    )
                if instruction.dst >= state.num_registers:
                    raise ValueError(f"{state.name}: destination r{instruction.dst} is out of range")
                for operand in instruction.operands:
                    if instruction.opcode == "MOVI":
                        if not isinstance(operand, Immediate):
                            raise TypeError("MOVI expects one immediate")
                    elif not isinstance(operand, Register):
                        raise TypeError(f"{instruction.opcode} expects register operands")
                    if isinstance(operand, Register):
                        _validate_operand(operand, state, defined)
                defined.add(instruction.dst)

            for edge in state.transitions:
                if edge.condition is not None:
                    _validate_condition(edge.condition, state, defined)
                for operand in edge.arguments:
                    _validate_operand(operand, state, defined)

    def execute(
        self,
        inputs: Sequence[int],
        *,
        max_steps: int = 10_000,
    ) -> tuple[int, ...]:
        self.validate()

        def execute_instruction(
            instruction: MiniInstruction,
            registers: list[int | None],
            mask: int,
        ) -> None:
            if instruction.opcode == "MOVI":
                result = _read_operand(instruction.operands[0], registers, mask)
            elif instruction.opcode == "MOV":
                source = instruction.operands[0]
                result = _read_operand(source, registers, mask)
            elif instruction.opcode == "NOT":
                source = instruction.operands[0]
                result = ~_read_operand(source, registers, mask)
            else:
                left = _read_operand(instruction.operands[0], registers, mask)
                right = _read_operand(instruction.operands[1], registers, mask)
                if instruction.opcode == "ADD":
                    result = left + right
                elif instruction.opcode == "SUB":
                    result = left - right
                elif instruction.opcode == "AND":
                    result = left & right
                elif instruction.opcode == "OR":
                    result = left | right
                else:  # XOR
                    result = left ^ right
            registers[instruction.dst] = result & mask

        return _run_automaton(
            width=self.width,
            num_inputs=self.num_inputs,
            num_outputs=self.num_outputs,
            states=self.states,
            initial_state=self.initial_state,
            entry_arguments=self.entry_arguments,
            inputs=inputs,
            execute_instruction=execute_instruction,
            max_steps=max_steps,
        )


class MiniISA:
    """Small target ISA: moves, a tiny register-only ALU, and explicit edges."""

    def __init__(self, width: int = 64):
        if width < 1:
            raise ValueError("mini-ISA bit width must be at least 1")
        self.width = width
        self.mask = (1 << width) - 1
        self.opcodes = ("MOV", "MOVI", "NOT", "ADD", "SUB", "AND", "OR", "XOR")

    def lower_naive(self, ir: AutomatonIR) -> MiniProgram:
        """Hand-lower each IR operation while preserving edge argument maps.

        Arithmetic opcodes are register-only. An IR immediate is loaded into a
        reusable block-local scratch register before the arithmetic operation.
        Each edge's argument tuple is copied unchanged: it is the explicit ABI
        between automaton blocks.
        """
        ir.validate()
        if ir.width != self.width:
            raise ValueError(f"IR width {ir.width} does not match target width {self.width}")
        lowered_states: list[MiniState] = []

        for state in ir.states:
            scratch0 = state.num_registers
            scratch1 = state.num_registers + 1
            lowered_instructions: list[MiniInstruction] = []
            for instruction in state.instructions:
                if instruction.opcode == "MOV":
                    source = instruction.operands[0]
                    target_opcode = "MOVI" if isinstance(source, Immediate) else "MOV"
                    lowered_instructions.append(
                        MiniInstruction(target_opcode, instruction.dst, (source,))
                    )
                    continue

                lowered_operands: list[Register] = []
                for argument_index, operand in enumerate(instruction.operands):
                    if isinstance(operand, Register):
                        lowered_operands.append(operand)
                    else:
                        scratch = scratch0 if argument_index == 0 else scratch1
                        lowered_instructions.append(
                            MiniInstruction("MOVI", scratch, (operand,))
                        )
                        lowered_operands.append(Register(scratch))
                lowered_instructions.append(
                    MiniInstruction(
                        instruction.opcode,
                        instruction.dst,
                        tuple(lowered_operands),
                    )
                )
            lowered_states.append(
                AutomatonState(
                    state.name,
                    state.num_params,
                    state.num_registers + 2,
                    tuple(lowered_instructions),
                    state.transitions,
                )
            )

        result = MiniProgram(
            width=ir.width,
            num_inputs=ir.num_inputs,
            num_outputs=ir.num_outputs,
            states=tuple(lowered_states),
            initial_state=ir.initial_state,
            entry_arguments=ir.entry_arguments or (),
        )
        result.validate()
        return result


def lower_naive(ir: AutomatonIR, isa: MiniISA | None = None) -> MiniProgram:
    target = isa or MiniISA(ir.width)
    return target.lower_naive(ir)
