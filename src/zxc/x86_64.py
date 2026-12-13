"""Naive AT&T-syntax emitter for a small x86-64 subset.

Each automaton block has its own stack-backed virtual-register frame. A
transition stages its explicit argument tuple, writes the target block's
parameters, then jumps directly to that block's label. This is the naive
lowering of the IR's block-to-block calling convention; it does not use calls
between blocks or an implicit global register file.
"""

from __future__ import annotations

import re

from .automata import (
    AutomatonIR,
    AutomatonState,
    Condition,
    Immediate,
    InputValue,
    IRInstruction,
    Operand,
    Register,
    Transition,
)
from .ir import Program
from .isa import InstructionSet, mini_bitvector_isa


def x86_64_alu_isa(latencies: dict[str, float] | None = None) -> InstructionSet:
    """Return the pure ALU subset modeled by the generic optimizer.

    The default latencies are placeholders, not measured microarchitecture data.
    Supply a per-op latency table for the CPU being targeted.
    """
    supported = {"ADD", "SUB", "AND", "OR", "XOR", "NOT"}
    full = mini_bitvector_isa(64, latencies)
    return InstructionSet(
        64,
        (op for op in full.opcodes if op.name in supported),
        cacheable_exact_semantics=full.cacheable_exact_semantics,
    )


class X86_64Subset:
    """Emit executable GNU assembler for a subset of SysV x86-64."""

    _ARGUMENT_REGISTERS = ("%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9")
    _CONDITION_CODES = {
        "EQ": "e",
        "NE": "ne",
        "ULT": "b",
        "ULE": "be",
        "UGT": "a",
        "UGE": "ae",
    }

    def emit(self, program: AutomatonIR, symbol: str = "zxc_fn") -> str:
        program.validate()
        if not 1 <= program.width <= 64:
            raise ValueError("x86-64 subset supports IR widths from 1 through 64 bits")
        if program.num_inputs > len(self._ARGUMENT_REGISTERS):
            raise ValueError("x86-64 baseline currently supports at most 6 input arguments")
        if program.num_outputs != 1:
            raise ValueError("x86-64 baseline currently returns exactly one value")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
            raise ValueError("symbol must be a plain assembler identifier")

        slot_map: dict[tuple[str, int], str] = {}
        slot_index = 0
        for state in program.states:
            for register in range(state.num_registers):
                slot_map[(state.name, register)] = self._stack_slot(slot_index)
                slot_index += 1
        max_transfer = max(
            [len(program.entry_arguments or ())]
            + [len(edge.arguments) for state in program.states for edge in state.transitions]
        )
        transfer_slots = [self._stack_slot(slot_index + i) for i in range(max_transfer)]
        frame_size = ((8 * (slot_index + max_transfer) + 15) // 16) * 16

        label_prefix = f".L{symbol}"
        state_labels = {
            state.name: f"{label_prefix}_state_{index}"
            for index, state in enumerate(program.states)
        }
        edge_labels = {
            (state.name, edge_index): f"{label_prefix}_edge_{state_index}_{edge_index}"
            for state_index, state in enumerate(program.states)
            for edge_index, _ in enumerate(state.transitions)
        }
        return_label = f"{label_prefix}_return"

        lines = [
            ".text",
            ".globl " + symbol,
            ".type " + symbol + ", @function",
            symbol + ":",
            "    pushq %rbp",
            "    movq %rsp, %rbp",
        ]
        if frame_size:
            lines.append(f"    subq ${frame_size}, %rsp")

        # Evaluate the explicit entry map into staging slots, then populate the
        # initial block parameters. Staging makes duplicate/reordered inputs safe.
        for index, source in enumerate(program.entry_arguments or ()):
            if isinstance(source, InputValue):
                lines.append(f"    movq {self._ARGUMENT_REGISTERS[source.index]}, %r10")
                self._emit_mask(lines, "%r10", program.width)
            else:
                self._emit_immediate(lines, source.value, "%r10", program.width)
            lines.append(f"    movq %r10, {transfer_slots[index]}")
        initial_state = next(
            state for state in program.states if state.name == program.initial_state
        )
        for index in range(initial_state.num_params):
            lines.append(f"    movq {transfer_slots[index]}, %r10")
            lines.append(f"    movq %r10, {slot_map[(initial_state.name, index)]}")
        lines.append(f"    jmp {state_labels[program.initial_state]}")

        # Compute blocks: local instructions followed by ordered guard tests.
        for state in program.states:
            lines.extend(("", state_labels[state.name] + ":"))
            for instruction in state.instructions:
                self._emit_instruction(lines, instruction, program.width, state.name, slot_map)
            for edge_index, edge in enumerate(state.transitions):
                label = edge_labels[(state.name, edge_index)]
                if edge.condition is None:
                    lines.append(f"    jmp {label}")
                    break
                self._emit_branch(
                    lines,
                    edge.condition,
                    label,
                    program.width,
                    state.name,
                    slot_map,
                )
            else:  # Validation requires a final default edge.
                lines.append("    ud2")

        # Transition-table rows: stage all values before touching destination
        # parameters so even a self-edge can safely permute its arguments.
        for state in program.states:
            for edge_index, edge in enumerate(state.transitions):
                lines.extend(("", edge_labels[(state.name, edge_index)] + ":"))
                for index, operand in enumerate(edge.arguments):
                    self._emit_load_operand(
                        lines, operand, "%r10", program.width, state.name, slot_map
                    )
                    lines.append(f"    movq %r10, {transfer_slots[index]}")
                if edge.target is None:
                    lines.append(f"    movq {transfer_slots[0]}, %rax")
                    lines.append(f"    jmp {return_label}")
                else:
                    target = next(state for state in program.states if state.name == edge.target)
                    for index in range(target.num_params):
                        lines.append(f"    movq {transfer_slots[index]}, %r10")
                        lines.append(f"    movq %r10, {slot_map[(target.name, index)]}")
                    lines.append(f"    jmp {state_labels[target.name]}")

        lines.extend(
            (
                "",
                return_label + ":",
                "    leave",
                "    ret",
                ".size " + symbol + ", .-" + symbol,
                '.section .note.GNU-stack,"",@progbits',
                "",
            )
        )
        return "\n".join(lines)

    def emit_program(
        self,
        program: Program,
        isa: InstructionSet,
        num_inputs: int,
        symbol: str = "zxc_fn",
    ) -> str:
        """Emit a straight-line superoptimizer result as x86-64 assembly.

        The mini bit-vector pseudo-ops NAND/NOR/XNOR and constants are expanded
        into instructions supported by :meth:`emit`; native ALU ops are kept.
        """
        if isa.width > 64:
            raise ValueError("x86-64 backend only supports widths up to 64 bits")
        program.validate(isa, num_inputs)
        canonical = program.canonicalize(isa, num_inputs)
        register_map = {register: register for register in range(num_inputs)}
        actions: list[IRInstruction] = []
        next_register = num_inputs

        for slot, instruction in enumerate(canonical.instructions):
            op = isa.opcode(instruction.opcode)
            sources = tuple(
                Register(register_map[reference])
                for reference in instruction.operands[: op.arity]
            )
            target_register = next_register
            next_register += 1

            if op.arity == 0:
                # Any zero-arity opcode is a compile-time constant. Evaluate it
                # with its exact semantics and materialize the masked value:
                # CONST1 is all ones, not the integer 1, for widths above one.
                value = op.exact()
                if not isinstance(value, int):
                    raise TypeError(f"{op.name}.exact must return int")
                actions.append(
                    IRInstruction(
                        "MOV",
                        target_register,
                        (Immediate(value & ((1 << isa.width) - 1)),),
                    )
                )
            elif op.name in {"ADD", "SUB", "AND", "OR", "XOR", "NOT"}:
                actions.append(IRInstruction(op.name, target_register, sources))
            elif op.name in {"NAND", "NOR", "XNOR"}:
                base_op = {"NAND": "AND", "NOR": "OR", "XNOR": "XOR"}[op.name]
                actions.append(IRInstruction(base_op, target_register, sources))
                actions.append(
                    IRInstruction("NOT", target_register, (Register(target_register),))
                )
            else:
                raise ValueError(f"no x86-64 naive lowering for opcode {op.name!r}")

            register_map[num_inputs + slot] = target_register

        outputs = tuple(register_map[reference] for reference in canonical.outputs)
        block = AutomatonState(
            name="entry",
            num_params=num_inputs,
            num_registers=next_register,
            instructions=tuple(actions),
            transitions=(Transition(None, arguments=tuple(Register(r) for r in outputs)),),
        )
        automaton = AutomatonIR(
            width=isa.width,
            num_inputs=num_inputs,
            num_outputs=len(outputs),
            states=(block,),
            initial_state="entry",
        )
        return self.emit(automaton, symbol)

    @staticmethod
    def _stack_slot(index: int) -> str:
        return f"{-8 * (index + 1)}(%rbp)"

    @staticmethod
    def _normalize_immediate(value: int, width: int) -> int:
        return value & ((1 << width) - 1)

    def _emit_immediate(self, lines: list[str], value: int, register: str, width: int) -> None:
        normalized = self._normalize_immediate(value, width)
        if normalized <= 0x7FFFFFFF:
            lines.append(f"    movq ${normalized}, {register}")
            return
        if width == 64 and normalized >= (1 << 64) - (1 << 31):
            signed = normalized - (1 << 64)
            lines.append(f"    movq ${signed}, {register}")
            return
        lines.append(f"    movabsq ${normalized}, {register}")

    def _emit_load_operand(
        self,
        lines: list[str],
        operand: Operand,
        register: str,
        width: int,
        state: str,
        slot_map: dict[tuple[str, int], str],
    ) -> None:
        if isinstance(operand, Register):
            lines.append(f"    movq {slot_map[(state, operand.index)]}, {register}")
        elif isinstance(operand, Immediate):
            self._emit_immediate(lines, operand.value, register, width)
        else:
            raise TypeError(f"unsupported operand {operand!r}")

    def _emit_mask(self, lines: list[str], register: str, width: int) -> None:
        if width == 64:
            return
        mask = (1 << width) - 1
        if mask <= 0x7FFFFFFF:
            lines.append(f"    andq ${mask}, {register}")
            return
        scratch = "%r11" if register != "%r11" else "%r10"
        self._emit_immediate(lines, mask, scratch, 64)
        lines.append(f"    andq {scratch}, {register}")

    def _emit_instruction(
        self,
        lines: list[str],
        instruction: IRInstruction,
        width: int,
        state: str,
        slot_map: dict[tuple[str, int], str],
    ) -> None:
        if instruction.opcode == "MOV":
            self._emit_load_operand(
                lines, instruction.operands[0], "%r10", width, state, slot_map
            )
            self._emit_mask(lines, "%r10", width)
            lines.append(f"    movq %r10, {slot_map[(state, instruction.dst)]}")
            return

        if instruction.opcode == "NOT":
            self._emit_load_operand(
                lines, instruction.operands[0], "%r10", width, state, slot_map
            )
            lines.append("    notq %r10")
            self._emit_mask(lines, "%r10", width)
            lines.append(f"    movq %r10, {slot_map[(state, instruction.dst)]}")
            return

        left, right = instruction.operands
        self._emit_load_operand(lines, left, "%r10", width, state, slot_map)
        self._emit_load_operand(lines, right, "%r11", width, state, slot_map)
        mnemonics = {
            "ADD": "addq",
            "SUB": "subq",
            "AND": "andq",
            "OR": "orq",
            "XOR": "xorq",
        }
        lines.append(f"    {mnemonics[instruction.opcode]} %r11, %r10")
        self._emit_mask(lines, "%r10", width)
        lines.append(f"    movq %r10, {slot_map[(state, instruction.dst)]}")

    def _emit_branch(
        self,
        lines: list[str],
        condition: Condition,
        target_label: str,
        width: int,
        state: str,
        slot_map: dict[tuple[str, int], str],
    ) -> None:
        self._emit_load_operand(
            lines, condition.lhs, "%r10", width, state, slot_map
        )
        self._emit_load_operand(
            lines, condition.rhs, "%r11", width, state, slot_map
        )
        lines.append("    cmpq %r11, %r10")
        condition_code = self._CONDITION_CODES[condition.opcode]
        lines.append(f"    j{condition_code} {target_label}")
