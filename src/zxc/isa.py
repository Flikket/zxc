"""Instruction-set descriptions and a tiny fixed-width bit-vector runtime.

An ISA plug-in supplies exact semantics, an optional symbolic bit-vector
semantics for formal checkers, an optional smooth surrogate, and a latency for
every opcode. The optimizer itself does not assume particular opcode names or
instruction encodings.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence

BitProbabilities = tuple[float, ...]
ExactEvaluator = Callable[..., int]
SmoothEvaluator = Callable[[tuple[BitProbabilities, ...]], Sequence[float]]
SymbolicEvaluator = Callable[[tuple[object, ...], int], object]


def _z3_bitvec_constant(value: int, width: int) -> object:
    """Create a Z3 bit-vector constant without importing the optional package early."""
    try:
        import z3
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise RuntimeError("z3-solver is required for symbolic bit-vector checking") from exc
    return z3.BitVecVal(value & ((1 << width) - 1), width)


@dataclass(frozen=True, slots=True)
class Opcode:
    """One pure, fixed-width instruction.

    ``exact`` receives ``arity`` Python integers and returns one integer.  The
    result is truncated to the ISA's width by :class:`InstructionSet`.

    ``symbolic``, when provided, maps symbolic operands and the width to an
    expression in a formal-checker backend such as Z3. It must represent the
    same exact operation as ``exact``. ``smooth`` is only a search surrogate;
    it is never used to decide whether code is correct.
    """

    name: str
    arity: int
    exact: ExactEvaluator
    smooth: SmoothEvaluator | None
    latency: float = 1.0
    symbolic: SymbolicEvaluator | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("opcode name cannot be empty")
        if self.arity < 0:
            raise ValueError(f"{self.name}: arity must be non-negative")
        if not math.isfinite(self.latency) or self.latency < 0:
            raise ValueError(f"{self.name}: latency must be finite and non-negative")
        if not callable(self.exact):
            raise TypeError(f"{self.name}: exact semantics must be callable")
        if self.smooth is not None and not callable(self.smooth):
            raise TypeError(f"{self.name}: smooth semantics must be callable or None")
        if self.symbolic is not None and not callable(self.symbolic):
            raise TypeError(f"{self.name}: symbolic semantics must be callable or None")


@dataclass(frozen=True, slots=True)
class Instruction:
    """An SSA-like instruction; operands are register numbers.

    Every instruction stores ``InstructionSet.max_arity`` operand slots.  Slots
    beyond the selected opcode's arity are ignored.  A fixed representation is
    useful for reversible mutations in the MCMC search.
    """

    opcode: str
    operands: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "operands", tuple(self.operands))


class InstructionSet:
    """A fixed-width ISA with unlimited SSA registers and issue width.

    Set ``cacheable_exact_semantics=True`` only when every exact evaluator is
    referentially transparent: for the lifetime of this ISA, equal integer
    arguments always produce equal results and callbacks have no observable
    side effects. The default is conservative because Python callables cannot
    be inspected reliably; verification caches stay disabled otherwise.
    """

    NOP_NAME = "__nop__"

    def __init__(
        self,
        width: int,
        opcodes: Iterable[Opcode],
        *,
        cacheable_exact_semantics: bool = False,
    ):
        if width < 1:
            raise ValueError("bit width must be at least 1")
        if not isinstance(cacheable_exact_semantics, bool):
            raise TypeError("cacheable_exact_semantics must be a bool")
        user_ops = tuple(opcodes)
        names = [op.name for op in user_ops]
        if len(names) != len(set(names)):
            raise ValueError("opcode names must be unique")
        if self.NOP_NAME in names:
            raise ValueError(f"{self.NOP_NAME!r} is reserved for the optimizer")

        # NOP is an optimizer-only padding instruction. It is erased before
        # cost calculation or emission, and therefore is not part of target ISA.
        nop = Opcode(
            self.NOP_NAME,
            1,
            lambda value: value,
            lambda args: args[0],
            latency=0.0,
            symbolic=lambda args, _width: args[0],
        )
        self.width = width
        self.mask = (1 << width) - 1
        # False is the conservative default: arbitrary Python callbacks may be
        # stateful or nondeterministic, which makes memoized exact results unsound.
        self.cacheable_exact_semantics = cacheable_exact_semantics
        self.opcodes = user_ops + (nop,)
        self._by_name = {op.name: op for op in self.opcodes}
        self.opcode_names = tuple(op.name for op in self.opcodes)
        self.max_arity = max(1, *(op.arity for op in self.opcodes))

    def opcode(self, name: str) -> Opcode:
        try:
            return self._by_name[name]
        except KeyError as exc:
            raise ValueError(f"unknown opcode {name!r}") from exc

    def make_instruction(self, opcode: str, *operands: int) -> Instruction:
        """Build an instruction and pad unused operand slots with register 0."""
        op = self.opcode(opcode)
        if len(operands) > self.max_arity:
            raise ValueError(
                f"{opcode} has {self.max_arity} stored operand slots, got {len(operands)}"
            )
        padded = tuple(operands) + (0,) * (self.max_arity - len(operands))
        return Instruction(opcode, padded)

    def execute(self, program: "Program", num_inputs: int, inputs: Sequence[int]) -> tuple[int, ...]:
        """Run a program with exact integer semantics."""
        from .ir import Program

        if len(inputs) != num_inputs:
            raise ValueError(f"expected {num_inputs} inputs, got {len(inputs)}")
        program.validate(self, num_inputs)
        registers = [int(value) & self.mask for value in inputs]
        for instruction in program.instructions:
            op = self.opcode(instruction.opcode)
            args = tuple(registers[ref] for ref in instruction.operands[: op.arity])
            value = op.exact(*args)
            if not isinstance(value, int):
                raise TypeError(f"{op.name}.exact must return int, got {type(value).__name__}")
            registers.append(value & self.mask)
        return tuple(registers[ref] for ref in program.outputs)

    def critical_path(self, program: "Program", num_inputs: int) -> float:
        """Latency with infinite registers and unlimited parallel issue width.

        This is the target model used by the prototype: independent operations
        overlap, so program time is the longest dependency path to any output.
        Use a custom cost model in the optimizer for a real machine.
        """
        program.validate(self, num_inputs)
        ready_at = [0.0] * num_inputs
        for instruction in program.instructions:
            op = self.opcode(instruction.opcode)
            dependencies = instruction.operands[: op.arity]
            start = max((ready_at[ref] for ref in dependencies), default=0.0)
            ready_at.append(start + op.latency)
        return max((ready_at[ref] for ref in program.outputs), default=0.0)

    def smooth_apply(
        self, name: str, args: tuple[BitProbabilities, ...]
    ) -> BitProbabilities:
        op = self.opcode(name)
        if op.smooth is None:
            raise ValueError(f"opcode {name!r} has no smooth surrogate")
        if len(args) != op.arity:
            raise ValueError(f"{name}: expected {op.arity} smooth arguments, got {len(args)}")
        value = tuple(float(bit) for bit in op.smooth(args))
        if len(value) != self.width:
            raise ValueError(
                f"{name}.smooth returned {len(value)} bits; expected width {self.width}"
            )
        if any(not math.isfinite(bit) for bit in value):
            raise ValueError(f"{name}.smooth returned a non-finite probability")
        # Small numerical excursions are harmless in a relaxation. Clamping also
        # keeps subsequent gate surrogates inside their intended [0, 1] domain.
        return tuple(min(1.0, max(0.0, bit)) for bit in value)


def mini_bitvector_isa(width: int, latencies: dict[str, float] | None = None) -> InstructionSet:
    """A small ALU ISA for optimizer experiments: arithmetic plus bitwise ops."""
    costs = latencies or {}
    bitwise = bitwise_isa(width, costs)
    opcodes = [op for op in bitwise.opcodes if op.name != InstructionSet.NOP_NAME]

    def add_smooth(args: tuple[BitProbabilities, ...]) -> tuple[float, ...]:
        carry = 0.0
        output: list[float] = []
        for left, right in zip(args[0], args[1]):
            xor = left + right - 2.0 * left * right
            output.append(xor + carry - 2.0 * xor * carry)
            carry = (
                left * right
                + left * carry
                + right * carry
                - 2.0 * left * right * carry
            )
        return tuple(output)

    def sub_smooth(args: tuple[BitProbabilities, ...]) -> tuple[float, ...]:
        carry = 1.0
        output: list[float] = []
        for left, right in zip(args[0], args[1]):
            not_right = 1.0 - right
            xor = left + not_right - 2.0 * left * not_right
            output.append(xor + carry - 2.0 * xor * carry)
            carry = (
                left * not_right
                + left * carry
                + not_right * carry
                - 2.0 * left * not_right * carry
            )
        return tuple(output)

    opcodes.extend(
        (
            Opcode(
                "ADD", 2, lambda a, b: a + b, add_smooth, costs.get("ADD", 1.0),
                symbolic=lambda args, _width: args[0] + args[1],
            ),
            Opcode(
                "SUB", 2, lambda a, b: a - b, sub_smooth, costs.get("SUB", 1.0),
                symbolic=lambda args, _width: args[0] - args[1],
            ),
        )
    )
    return InstructionSet(width, opcodes, cacheable_exact_semantics=True)


def bitwise_isa(width: int, latencies: dict[str, float] | None = None) -> InstructionSet:
    """Return a small, overridable bitwise ISA useful for experiments/tests."""
    mask = (1 << width) - 1
    costs = latencies or {}

    def cost(name: str) -> float:
        return costs.get(name, 1.0)

    def unary(fn: Callable[[float], float]) -> SmoothEvaluator:
        return lambda args: tuple(fn(bit) for bit in args[0])

    def binary(fn: Callable[[float, float], float]) -> SmoothEvaluator:
        return lambda args: tuple(fn(a, b) for a, b in zip(args[0], args[1]))

    xor_prob = lambda a, b: a + b - 2.0 * a * b
    opcodes = (
        Opcode(
            "AND", 2, lambda a, b: a & b, binary(lambda a, b: a * b), cost("AND"),
            symbolic=lambda args, _width: args[0] & args[1],
        ),
        Opcode(
            "OR", 2, lambda a, b: a | b, binary(lambda a, b: a + b - a * b), cost("OR"),
            symbolic=lambda args, _width: args[0] | args[1],
        ),
        Opcode(
            "XOR", 2, lambda a, b: a ^ b, binary(xor_prob), cost("XOR"),
            symbolic=lambda args, _width: args[0] ^ args[1],
        ),
        Opcode(
            "NAND", 2, lambda a, b: ~(a & b), binary(lambda a, b: 1.0 - a * b), cost("NAND"),
            symbolic=lambda args, _width: ~(args[0] & args[1]),
        ),
        Opcode(
            "NOR", 2, lambda a, b: ~(a | b), binary(lambda a, b: (1.0 - a) * (1.0 - b)), cost("NOR"),
            symbolic=lambda args, _width: ~(args[0] | args[1]),
        ),
        Opcode(
            "XNOR", 2, lambda a, b: ~(a ^ b), binary(lambda a, b: 1.0 - xor_prob(a, b)), cost("XNOR"),
            symbolic=lambda args, _width: ~(args[0] ^ args[1]),
        ),
        Opcode(
            "NOT", 1, lambda a: ~a, unary(lambda a: 1.0 - a), cost("NOT"),
            symbolic=lambda args, _width: ~args[0],
        ),
        Opcode(
            "CONST0", 0, lambda: 0, lambda _args: (0.0,) * width, cost("CONST0"),
            symbolic=lambda _args, result_width: _z3_bitvec_constant(0, result_width),
        ),
        Opcode(
            "CONST1", 0, lambda: mask, lambda _args: (1.0,) * width, cost("CONST1"),
            symbolic=lambda _args, result_width: _z3_bitvec_constant(mask, result_width),
        ),
    )
    return InstructionSet(width, opcodes, cacheable_exact_semantics=True)


# Imported only for type checking; the runtime import in execute avoids a cycle.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ir import Program
