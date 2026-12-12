"""Exact semantic checks for candidate programs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import itertools
import random
from typing import Callable, Sequence

from .ir import Program
from .isa import InstructionSet


Oracle = Callable[..., int | Sequence[int]]
SymbolicOracle = Callable[[Sequence[object], int], int | Sequence[object]]


@dataclass(frozen=True, slots=True)
class FunctionSpec:
    """Observable behavior of a source IR fragment.

    ``oracle`` is the source/IR interpreter, called with one integer per input.
    A scalar result is normalized to a one-element tuple. Optional symbolic
    reference data lets a formal checker encode the source, rather than infer it
    from arbitrary Python code. ``symbolic_oracle``, when present, receives one
    symbolic input per argument and the bit width, then returns a scalar or a
    sequence of symbolic outputs.
    """

    num_inputs: int
    num_outputs: int
    oracle: Oracle
    reference_program: Program | None = None
    reference_isa: InstructionSet | None = None
    symbolic_oracle: SymbolicOracle | None = None

    def __post_init__(self) -> None:
        if self.num_inputs < 0:
            raise ValueError("num_inputs must be non-negative")
        if self.num_outputs < 1:
            raise ValueError("num_outputs must be at least 1")
        if not callable(self.oracle):
            raise TypeError("oracle must be callable")
        if (self.reference_program is None) != (self.reference_isa is None):
            raise ValueError("reference_program and reference_isa must be supplied together")
        if self.symbolic_oracle is not None and not callable(self.symbolic_oracle):
            raise TypeError("symbolic_oracle must be callable or None")
        if self.symbolic_oracle is not None and self.reference_program is not None:
            raise ValueError("choose either symbolic_oracle or a reference program")

    def expected(self, inputs: Sequence[int], width: int) -> tuple[int, ...]:
        if len(inputs) != self.num_inputs:
            raise ValueError(f"expected {self.num_inputs} inputs, got {len(inputs)}")
        raw = self.oracle(*inputs)
        if isinstance(raw, int):
            result = (raw,)
        else:
            result = tuple(int(value) for value in raw)
        if len(result) != self.num_outputs:
            raise ValueError(
                f"source returned {len(result)} outputs; expected {self.num_outputs}"
            )
        mask = (1 << width) - 1
        return tuple(value & mask for value in result)

    @classmethod
    def from_program(
        cls, reference: Program, isa: InstructionSet, num_inputs: int
    ) -> "FunctionSpec":
        """Build a spec from a known-correct lowered reference program."""
        reference.validate(isa, num_inputs)

        def oracle(*inputs: int) -> tuple[int, ...]:
            return isa.execute(reference, num_inputs, inputs)

        return cls(
            num_inputs,
            len(reference.outputs),
            oracle,
            reference_program=reference,
            reference_isa=isa,
        )


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    REFUTED = "refuted"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class VerificationResult:
    status: VerificationStatus
    checked_inputs: int
    counterexample: tuple[int, ...] | None = None
    detail: str = ""

    @property
    def equivalent(self) -> bool:
        return self.status is VerificationStatus.VERIFIED


FormalChecker = Callable[
    [Program, InstructionSet, FunctionSpec], bool | VerificationResult | None
]


def all_inputs(num_inputs: int, width: int):
    """Yield every input tuple in lexicographic order, for small domains."""
    values = range(1 << width)
    yield from itertools.product(values, repeat=num_inputs)


def verify(
    program: Program,
    isa: InstructionSet,
    spec: FunctionSpec,
    *,
    max_exhaustive_bits: int = 16,
    random_trials: int = 512,
    seed: int = 0,
    formal_checker: FormalChecker | None = None,
) -> VerificationResult:
    """Check a candidate against the reference semantics.

    Small finite domains are checked exhaustively and yield ``VERIFIED``. For
    larger domains, deterministic random testing can refute a candidate but
    never proves it; an optional formal checker can supply a proof result.
    Unknown candidates are deliberately not accepted by the optimizer.
    """
    program.validate(isa, spec.num_inputs)
    domain_bits = spec.num_inputs * isa.width
    exhaustive = domain_bits <= max_exhaustive_bits
    cases = (
        all_inputs(spec.num_inputs, isa.width)
        if exhaustive
        else _random_inputs(spec.num_inputs, isa.width, random_trials, seed)
    )
    checked = 0
    for inputs in cases:
        actual = isa.execute(program, spec.num_inputs, inputs)
        expected = spec.expected(inputs, isa.width)
        checked += 1
        if actual != expected:
            return VerificationResult(
                VerificationStatus.REFUTED,
                checked,
                tuple(inputs),
                f"candidate returned {actual}, source returned {expected}",
            )

    if exhaustive:
        return VerificationResult(
            VerificationStatus.VERIFIED, checked, detail="exhaustive finite-domain check"
        )
    if formal_checker is not None:
        proof_result = formal_checker(program, isa, spec)
        if isinstance(proof_result, VerificationResult):
            return VerificationResult(
                proof_result.status,
                checked + proof_result.checked_inputs,
                proof_result.counterexample,
                proof_result.detail or "formal checker returned a result",
            )
        if proof_result is True:
            return VerificationResult(
                VerificationStatus.VERIFIED,
                checked,
                detail="random checks plus formal checker",
            )
        if proof_result is False:
            return VerificationResult(
                VerificationStatus.REFUTED,
                checked,
                detail="formal checker found inequivalence (witness unavailable)",
            )
    return VerificationResult(
        VerificationStatus.UNKNOWN,
        checked,
        detail="random tests passed, but no proof was obtained",
    )


def _random_inputs(num_inputs: int, width: int, count: int, seed: int):
    rng = random.Random(seed)
    mask = (1 << width) - 1
    for _ in range(max(0, count)):
        yield tuple(rng.getrandbits(width) & mask for _ in range(num_inputs))
