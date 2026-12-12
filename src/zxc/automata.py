"""Finite-state IR with explicit data transfer on every control-flow edge.

A block receives parameters, executes local fixed-width actions, evaluates its
ordered guards, then selects a transition-table row. That row names the next
block and maps values into its parameters (or returns values on a terminal
edge). There is no implicit global register file shared between blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Generic, Sequence, TypeVar

if TYPE_CHECKING:
    from .verify import FunctionSpec


@dataclass(frozen=True, slots=True)
class Register:
    """A register local to the currently executing block."""

    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("register index must be non-negative")


@dataclass(frozen=True, slots=True)
class Immediate:
    value: int


@dataclass(frozen=True, slots=True)
class InputValue:
    """One value from the external entry input tuple."""

    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("input index must be non-negative")


Operand = Register | Immediate
EntryOperand = InputValue | Immediate


@dataclass(frozen=True, slots=True)
class IRInstruction:
    """Three-address IR operation: MOV and a compact integer/bitwise ALU."""

    opcode: str
    dst: int
    operands: tuple[Operand, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "opcode", self.opcode.upper())
        object.__setattr__(self, "operands", tuple(self.operands))
        if self.dst < 0:
            raise ValueError("destination register must be non-negative")


@dataclass(frozen=True, slots=True)
class Condition:
    """Unsigned fixed-width comparison over the current block's registers."""

    opcode: str
    lhs: Operand
    rhs: Operand

    def __post_init__(self) -> None:
        object.__setattr__(self, "opcode", self.opcode.upper())


@dataclass(frozen=True, slots=True)
class Transition:
    """One ordered transition-table row.

    ``target=None`` denotes a terminal edge; its arguments are the function's
    explicit result values. Otherwise, arguments are copied to the target
    block's parameters in order. ``condition=None`` is the default row and
    must be last.
    """

    target: str | None
    condition: Condition | None = None
    arguments: tuple[Operand, ...] = ()

    def __post_init__(self) -> None:
        if self.target is not None and not self.target:
            raise ValueError("transition target cannot be empty")
        object.__setattr__(self, "arguments", tuple(self.arguments))


Action = TypeVar("Action")


@dataclass(frozen=True, slots=True)
class AutomatonState(Generic[Action]):
    """One block, with ``r0..r(num_params-1)`` as its incoming parameters."""

    name: str
    num_params: int
    num_registers: int
    instructions: tuple[Action, ...] = ()
    transitions: tuple[Transition, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("state name cannot be empty")
        object.__setattr__(self, "instructions", tuple(self.instructions))
        object.__setattr__(self, "transitions", tuple(self.transitions))


IRState = AutomatonState[IRInstruction]


class ExecutionLimitError(RuntimeError):
    """Raised when an automaton does not halt within the configured step limit."""


def _read_operand(operand: Operand, registers: Sequence[int | None], mask: int) -> int:
    if isinstance(operand, Register):
        value = registers[operand.index]
        if value is None:
            raise RuntimeError(f"read of undefined local register r{operand.index}")
        return value
    if isinstance(operand, Immediate):
        return operand.value & mask
    raise TypeError(f"unsupported operand: {operand!r}")


def _validate_operand(operand: Operand, state: AutomatonState, defined: set[int]) -> None:
    if isinstance(operand, Immediate):
        return
    if not isinstance(operand, Register):
        raise TypeError(f"unsupported operand: {operand!r}")
    if operand.index >= state.num_registers:
        raise ValueError(
            f"{state.name}: register r{operand.index} exceeds local register count "
            f"{state.num_registers}"
        )
    if operand.index not in defined:
        raise ValueError(
            f"{state.name}: local register r{operand.index} is read before definition"
        )


def _validate_condition(condition: Condition, state: AutomatonState, defined: set[int]) -> None:
    if condition.opcode not in {"EQ", "NE", "ULT", "ULE", "UGT", "UGE"}:
        raise ValueError(f"unsupported condition {condition.opcode!r}")
    _validate_operand(condition.lhs, state, defined)
    _validate_operand(condition.rhs, state, defined)


def _condition_holds(condition: Condition, registers: Sequence[int | None], mask: int) -> bool:
    lhs = _read_operand(condition.lhs, registers, mask)
    rhs = _read_operand(condition.rhs, registers, mask)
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


def _validate_control_graph(
    states: Sequence[AutomatonState], initial_state: str, num_outputs: int
) -> dict[str, AutomatonState]:
    if not states:
        raise ValueError("automaton must contain at least one state")
    by_name = {state.name: state for state in states}
    if len(by_name) != len(states):
        raise ValueError("state names must be unique")
    if initial_state not in by_name:
        raise ValueError(f"initial state {initial_state!r} does not exist")

    for state in states:
        if state.num_params < 0 or state.num_registers < state.num_params:
            raise ValueError(
                f"{state.name}: num_registers must be at least num_params"
            )
        if not state.transitions:
            raise ValueError(f"{state.name}: transition table needs a default row")
        defaults = [i for i, edge in enumerate(state.transitions) if edge.condition is None]
        if defaults != [len(state.transitions) - 1]:
            raise ValueError(
                f"{state.name}: exactly one unconditional transition is required, last"
            )
        for edge in state.transitions:
            if edge.target is None:
                if len(edge.arguments) != num_outputs:
                    raise ValueError(
                        f"{state.name}: return edge supplies {len(edge.arguments)} values; "
                        f"expected {num_outputs}"
                    )
            else:
                if edge.target not in by_name:
                    raise ValueError(f"{state.name}: unknown target state {edge.target!r}")
                expected = by_name[edge.target].num_params
                if len(edge.arguments) != expected:
                    raise ValueError(
                        f"{state.name} -> {edge.target}: edge supplies {len(edge.arguments)} "
                        f"values; target expects {expected} parameters"
                    )
    return by_name


def _run_automaton(
    *,
    width: int,
    num_inputs: int,
    num_outputs: int,
    states: Sequence[AutomatonState[Action]],
    initial_state: str,
    entry_arguments: Sequence[EntryOperand],
    inputs: Sequence[int],
    execute_instruction: Callable[[Action, list[int | None], int], None],
    max_steps: int,
) -> tuple[int, ...]:
    if len(inputs) != num_inputs:
        raise ValueError(f"expected {num_inputs} inputs, got {len(inputs)}")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    mask = (1 << width) - 1
    external_inputs = tuple(int(value) & mask for value in inputs)
    by_name = {state.name: state for state in states}
    current_state = by_name[initial_state]
    current_registers: list[int | None] = [None] * current_state.num_registers
    for index, source in enumerate(entry_arguments):
        value = external_inputs[source.index] if isinstance(source, InputValue) else source.value
        current_registers[index] = value & mask

    for _ in range(max_steps):
        for instruction in current_state.instructions:
            execute_instruction(instruction, current_registers, mask)

        selected: Transition | None = None
        for edge in current_state.transitions:
            if edge.condition is None or _condition_holds(
                edge.condition, current_registers, mask
            ):
                selected = edge
                break
        if selected is None:  # Validation guarantees a default row.
            raise RuntimeError(f"{current_state.name}: transition table had no matching row")

        payload = tuple(
            _read_operand(operand, current_registers, mask)
            for operand in selected.arguments
        )
        if selected.target is None:
            return payload

        current_state = by_name[selected.target]
        current_registers = [None] * current_state.num_registers
        for index, value in enumerate(payload):
            current_registers[index] = value

    raise ExecutionLimitError(
        f"automaton did not halt within {max_steps} block executions "
        f"(last state: {current_state.name!r})"
    )


@dataclass(frozen=True, slots=True)
class AutomatonIR:
    """FSM control plus block-local registers and explicit edge arguments."""

    width: int
    num_inputs: int
    num_outputs: int
    states: tuple[AutomatonState[IRInstruction], ...]
    initial_state: str
    entry_arguments: tuple[EntryOperand, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "states", tuple(self.states))
        if self.entry_arguments is None:
            object.__setattr__(
                self,
                "entry_arguments",
                tuple(InputValue(index) for index in range(self.num_inputs)),
            )
        else:
            object.__setattr__(self, "entry_arguments", tuple(self.entry_arguments))
        self.validate()

    def validate(self) -> None:
        if self.width < 1:
            raise ValueError("IR bit width must be at least 1")
        if self.num_inputs < 0 or self.num_outputs < 1:
            raise ValueError("num_inputs must be non-negative and num_outputs at least 1")
        by_name = _validate_control_graph(self.states, self.initial_state, self.num_outputs)
        initial = by_name[self.initial_state]
        if len(self.entry_arguments or ()) != initial.num_params:
            raise ValueError(
                f"entry supplies {len(self.entry_arguments or ())} values; initial state "
                f"expects {initial.num_params} parameters"
            )
        for source in self.entry_arguments or ():
            if isinstance(source, InputValue):
                if source.index >= self.num_inputs:
                    raise ValueError(f"entry input {source.index} is out of range")
            elif not isinstance(source, Immediate):
                raise TypeError(f"unsupported entry operand: {source!r}")

        for state in self.states:
            defined = set(range(state.num_params))
            for instruction in state.instructions:
                arity = {
                    "MOV": 1,
                    "NOT": 1,
                    "ADD": 2,
                    "SUB": 2,
                    "AND": 2,
                    "OR": 2,
                    "XOR": 2,
                }.get(instruction.opcode)
                if arity is None:
                    raise ValueError(f"unsupported IR instruction {instruction.opcode!r}")
                if len(instruction.operands) != arity:
                    raise ValueError(
                        f"{instruction.opcode} expects {arity} operands, got {len(instruction.operands)}"
                    )
                if instruction.dst >= state.num_registers:
                    raise ValueError(f"{state.name}: destination r{instruction.dst} is out of range")
                for operand in instruction.operands:
                    _validate_operand(operand, state, defined)
                defined.add(instruction.dst)

            for edge in state.transitions:
                if edge.condition is not None:
                    _validate_condition(edge.condition, state, defined)
                for operand in edge.arguments:
                    _validate_operand(operand, state, defined)

    def as_spec(self, *, max_steps: int = 10_000):
        """Expose the automaton interpreter as a ``FunctionSpec`` oracle."""
        from .verify import FunctionSpec

        return FunctionSpec(
            self.num_inputs,
            self.num_outputs,
            lambda *inputs: self.execute(inputs, max_steps=max_steps),
        )

    def execute(
        self,
        inputs: Sequence[int],
        *,
        max_steps: int = 10_000,
    ) -> tuple[int, ...]:
        self.validate()

        def execute_instruction(
            instruction: IRInstruction,
            registers: list[int | None],
            mask: int,
        ) -> None:
            values = tuple(
                _read_operand(operand, registers, mask)
                for operand in instruction.operands
            )
            if instruction.opcode == "MOV":
                result = values[0]
            elif instruction.opcode == "NOT":
                result = ~values[0]
            elif instruction.opcode == "ADD":
                result = values[0] + values[1]
            elif instruction.opcode == "SUB":
                result = values[0] - values[1]
            elif instruction.opcode == "AND":
                result = values[0] & values[1]
            elif instruction.opcode == "OR":
                result = values[0] | values[1]
            else:  # XOR
                result = values[0] ^ values[1]
            registers[instruction.dst] = result & mask

        return _run_automaton(
            width=self.width,
            num_inputs=self.num_inputs,
            num_outputs=self.num_outputs,
            states=self.states,
            initial_state=self.initial_state,
            entry_arguments=self.entry_arguments or (),
            inputs=inputs,
            execute_instruction=execute_instruction,
            max_steps=max_steps,
        )
