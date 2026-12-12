"""SSA-like candidate programs and canonicalization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .isa import Instruction, InstructionSet


@dataclass(frozen=True, slots=True)
class Program:
    """A straight-line program over an :class:`InstructionSet`.

    Input registers are numbered ``0 .. num_inputs - 1``.  Instruction ``i``
    writes register ``num_inputs + i``.  Every operand must refer to an input
    or an earlier instruction; this gives an acyclic data-flow graph.
    """

    instructions: tuple[Instruction, ...]
    outputs: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", tuple(self.instructions))
        if isinstance(self.outputs, int):
            object.__setattr__(self, "outputs", (self.outputs,))
        else:
            object.__setattr__(self, "outputs", tuple(self.outputs))
        if not self.outputs:
            raise ValueError("a program must have at least one output")

    def validate(self, isa: InstructionSet, num_inputs: int) -> None:
        if num_inputs < 0:
            raise ValueError("num_inputs must be non-negative")
        if len(self.outputs) == 0:
            raise ValueError("a program must have at least one output")
        for index, instruction in enumerate(self.instructions):
            op = isa.opcode(instruction.opcode)
            if len(instruction.operands) != isa.max_arity:
                raise ValueError(
                    f"instruction {index} ({op.name}) stores {len(instruction.operands)} "
                    f"operands; ISA representation requires {isa.max_arity}"
                )
            register_count = num_inputs + index
            # Only the selected opcode's arity denotes actual reads. Remaining
            # slots are representation padding (notably needed for constants).
            for operand in instruction.operands[: op.arity]:
                if operand < 0 or operand >= register_count:
                    raise ValueError(
                        f"instruction {index} ({op.name}) reads invalid register {operand}; "
                        f"available registers are 0..{register_count - 1}"
                    )
        register_count = num_inputs + len(self.instructions)
        for output in self.outputs:
            if output < 0 or output >= register_count:
                raise ValueError(
                    f"invalid output register {output}; available registers are "
                    f"0..{register_count - 1}"
                )

    def padded(self, isa: InstructionSet, num_inputs: int, slots: int) -> "Program":
        """Pad with optimizer NOPs so the search can vary program shape."""
        self.validate(isa, num_inputs)
        if slots < len(self.instructions):
            raise ValueError(f"cannot fit {len(self.instructions)} instructions in {slots} slots")
        instructions = list(self.instructions)
        nop_args = (0,) * isa.max_arity
        while len(instructions) < slots:
            # Register 0 exists only when there is an input. For a zero-input
            # target, a NOP can only be added after a value-producing op.
            slot = len(instructions)
            if num_inputs + slot == 0:
                raise ValueError("cannot pad a zero-input, zero-instruction program")
            instructions.append(Instruction(isa.NOP_NAME, nop_args))
        padded = Program(tuple(instructions), self.outputs)
        padded.validate(isa, num_inputs)
        return padded

    def canonicalize(self, isa: InstructionSet, num_inputs: int) -> "Program":
        """Erase NOPs and dead instructions, preserving exact semantics."""
        self.validate(isa, num_inputs)

        def resolve(reference: int) -> int:
            while reference >= num_inputs:
                slot = reference - num_inputs
                instruction = self.instructions[slot]
                if instruction.opcode != isa.NOP_NAME:
                    break
                reference = instruction.operands[0]
            return reference

        live: set[int] = set()
        pending = [resolve(output) for output in self.outputs]
        while pending:
            reference = pending.pop()
            if reference < num_inputs:
                continue
            slot = reference - num_inputs
            if slot in live:
                continue
            live.add(slot)
            instruction = self.instructions[slot]
            op = isa.opcode(instruction.opcode)
            for operand in instruction.operands[: op.arity]:
                pending.append(resolve(operand))

        new_instructions: list[Instruction] = []
        remap = {register: register for register in range(num_inputs)}
        for slot, instruction in enumerate(self.instructions):
            if slot not in live or instruction.opcode == isa.NOP_NAME:
                continue
            op = isa.opcode(instruction.opcode)
            new_operands = [0] * isa.max_arity
            for argument_index, operand in enumerate(instruction.operands[: op.arity]):
                source = resolve(operand)
                # All live dependencies precede this slot in the SSA order.
                new_operands[argument_index] = remap[source]
            old_register = num_inputs + slot
            remap[old_register] = num_inputs + len(new_instructions)
            new_instructions.append(Instruction(instruction.opcode, tuple(new_operands)))

        new_outputs = tuple(remap[resolve(output)] for output in self.outputs)
        result = Program(tuple(new_instructions), new_outputs)
        result.validate(isa, num_inputs)
        return result

    def format(self, isa: InstructionSet, num_inputs: int, input_names: Sequence[str] | None = None) -> str:
        """Render a compact human-readable listing (not a binary encoding)."""
        self.validate(isa, num_inputs)
        names = list(input_names or (f"arg{i}" for i in range(num_inputs)))
        if len(names) != num_inputs:
            raise ValueError(f"expected {num_inputs} input names, got {len(names)}")
        register_names = list(names)
        lines: list[str] = []
        for index, instruction in enumerate(self.instructions):
            op = isa.opcode(instruction.opcode)
            result_name = f"r{index}"
            rendered_args = ", ".join(
                register_names[ref] for ref in instruction.operands[: op.arity]
            )
            suffix = f" {rendered_args}" if rendered_args else ""
            lines.append(f"{result_name} = {op.name}{suffix}")
            register_names.append(result_name)
        rendered_outputs = ", ".join(register_names[ref] for ref in self.outputs)
        lines.append(f"return {rendered_outputs}")
        return "\n".join(lines)
