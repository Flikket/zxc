"""Target-aware cost profiles for the stack-slot x86-64 backend.

The profile combines the existing ISA latency model with an optional static
assembly-instruction proxy. Native bytes and execution time are measured by the
benchmark runner; neither is guessed from these proxies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from .global_machine import MachineAutomaton, machine_to_automaton_ir
from .global_search import GlobalCostModel, _candidate_cost
from .isa import InstructionSet, mini_bitvector_isa
from .x86_64 import X86_64Subset


_X86_MINI_OPCODES = frozenset(
    {"ADD", "SUB", "AND", "OR", "XOR", "NOT", "NAND", "NOR", "XNOR", "CONST0", "CONST1"}
)
_DEFAULT_X86_LATENCIES = {
    "ADD": 1.0,
    "SUB": 1.0,
    "AND": 1.0,
    "OR": 1.0,
    "XOR": 1.0,
    "NOT": 1.0,
    # The backend expands these pseudo-ops to an ALU op followed by NOT.
    "NAND": 2.0,
    "NOR": 2.0,
    "XNOR": 2.0,
    # Constants lower to immediates and emit no standalone ALU instruction.
    "CONST0": 0.0,
    "CONST1": 0.0,
}


@dataclass(frozen=True, slots=True)
class X86_64CostProfile:
    """A cost objective for :class:`X86_64Subset`, not a universal CPU model.

    ``opcode_latencies`` are relative target costs consumed by the critical-path
    latency model. Branches and live edge transfers have separate configurable
    costs. ``assembly_instruction_weight`` optionally adds the count of static
    instructions emitted by this backend; it is a size proxy, not a byte count.
    Set ``latency_weight`` to zero for a size-only search, or use both weights
    for a tunable compromise. Exact object bytes and native timings are reported
    separately by ``examples/native_benchmark_report.py``.
    """

    name: str = "x86-64-stack-slot-unprofiled"
    opcode_latencies: Mapping[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_X86_LATENCIES)
    )
    branch_latency: float = 0.25
    branch_mispredict_latency: float = 0.0
    edge_argument_latency: float = 0.25
    return_value_latency: float = 0.0
    aggregation: str = "mean"
    latency_weight: float = 1.0
    assembly_instruction_weight: float = 0.0
    calibration: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("cost profile name cannot be empty")
        latencies: dict[str, float] = {}
        for name, raw_value in self.opcode_latencies.items():
            if name not in _X86_MINI_OPCODES:
                raise ValueError(f"unsupported x86-64 profile opcode {name!r}")
            value = float(raw_value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} latency must be finite and non-negative")
            latencies[name] = value
        for field_name in (
            "branch_latency",
            "branch_mispredict_latency",
            "edge_argument_latency",
            "return_value_latency",
            "latency_weight",
            "assembly_instruction_weight",
        ):
            value = float(getattr(self, field_name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be finite and non-negative")
        if self.latency_weight == 0 and self.assembly_instruction_weight == 0:
            raise ValueError("at least one objective weight must be positive")
        if self.aggregation not in {"mean", "worst"}:
            raise ValueError("aggregation must be 'mean' or 'worst'")
        object.__setattr__(self, "opcode_latencies", MappingProxyType(latencies))

        if self.calibration is not None:
            calibration = dict(self.calibration)
            for key in ("intercept_ns", "ns_per_model_unit"):
                if key in calibration:
                    value = float(calibration[key])
                    if not math.isfinite(value):
                        raise ValueError(f"calibration {key} must be finite")
                    calibration[key] = value
            if "ns_per_model_unit" in calibration and calibration["ns_per_model_unit"] < 0:
                raise ValueError("calibration slope must be non-negative")
            object.__setattr__(self, "calibration", MappingProxyType(calibration))

    def make_isa(self, width: int) -> InstructionSet:
        """Build the matching mini-ISA with this profile's opcode latencies."""
        return mini_bitvector_isa(width, dict(self.opcode_latencies))

    def make_cost_model(self) -> "_ProfileCostModel":
        """Return a callable suitable for ``optimize_automaton_global``."""
        return _ProfileCostModel(self)

    def calibration_matches_environment(
        self,
        *,
        cpu_model: str | None = None,
        compiler: str | None = None,
    ) -> bool | None:
        """Return false when calibration metadata rules out this host/toolchain."""
        if self.calibration is None:
            return None
        target = self.calibration.get("target_environment")
        if not isinstance(target, Mapping):
            return None
        cpu_models = target.get("cpu_models", ())
        compilers = target.get("compilers", ())
        if cpu_models and (cpu_model is None or cpu_model not in cpu_models):
            return False
        if compilers and (compiler is None or compiler not in compilers):
            return False
        return True

    def predict_native_ns(
        self,
        model_score: float,
        *,
        cpu_model: str | None = None,
        compiler: str | None = None,
    ) -> float | None:
        """Map an abstract score to calibrated nanoseconds when data is attached.

        If CPU/compiler metadata is provided and conflicts with the calibration
        target, no prediction is returned instead of silently extrapolating.
        """
        if self.calibration is None:
            return None
        if self.calibration_matches_environment(
            cpu_model=cpu_model, compiler=compiler
        ) is False:
            return None
        if "intercept_ns" not in self.calibration or "ns_per_model_unit" not in self.calibration:
            return None
        prediction = float(self.calibration["intercept_ns"]) + float(
            self.calibration["ns_per_model_unit"]
        ) * float(model_score)
        return max(0.0, prediction)

    def to_record(self) -> dict[str, object]:
        """Return the stable JSON representation used by benchmark reports."""
        return {
            "schema_version": 1,
            "name": self.name,
            "backend": "zxc.X86_64Subset",
            "opcode_latencies": dict(self.opcode_latencies),
            "branch_latency": self.branch_latency,
            "branch_mispredict_latency": self.branch_mispredict_latency,
            "edge_argument_latency": self.edge_argument_latency,
            "return_value_latency": self.return_value_latency,
            "aggregation": self.aggregation,
            "objective": {
                "latency_weight": self.latency_weight,
                "assembly_instruction_weight": self.assembly_instruction_weight,
            },
            "calibration": (
                None if self.calibration is None else dict(self.calibration)
            ),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "X86_64CostProfile":
        """Parse a profile or a wrapper from the native-cost analyzer."""
        nested = record.get("profile", record.get("cost_profile"))
        if isinstance(nested, Mapping):
            record = nested
        version = record.get("schema_version", 1)
        if version != 1:
            raise ValueError(f"unsupported x86-64 profile schema version {version!r}")
        backend = record.get("backend", "zxc.X86_64Subset")
        if backend != "zxc.X86_64Subset":
            raise ValueError(f"profile backend must be 'zxc.X86_64Subset', got {backend!r}")
        objective = record.get("objective", {})
        if not isinstance(objective, Mapping):
            raise ValueError("profile objective must be a JSON object")
        latencies = record.get("opcode_latencies", {})
        if not isinstance(latencies, Mapping):
            raise ValueError("profile opcode_latencies must be a JSON object")
        calibration = record.get("calibration")
        if calibration is not None and not isinstance(calibration, Mapping):
            raise ValueError("profile calibration must be a JSON object or null")
        return cls(
            name=str(record.get("name", "x86-64-custom")),
            opcode_latencies={str(key): float(value) for key, value in latencies.items()},
            branch_latency=float(record.get("branch_latency", 0.25)),
            branch_mispredict_latency=float(
                record.get("branch_mispredict_latency", 0.0)
            ),
            edge_argument_latency=float(record.get("edge_argument_latency", 0.25)),
            return_value_latency=float(record.get("return_value_latency", 0.0)),
            aggregation=str(record.get("aggregation", "mean")),
            latency_weight=float(objective.get("latency_weight", 1.0)),
            assembly_instruction_weight=float(
                objective.get("assembly_instruction_weight", 0.0)
            ),
            calibration=calibration,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "X86_64CostProfile":
        """Load a profile emitted by the native-cost analyzer."""
        try:
            record = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not load x86-64 cost profile {path}: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError("x86-64 cost profile must be a JSON object")
        return cls.from_record(record)


def count_x86_64_assembly_instructions(assembly: str) -> int:
    """Count emitted instruction lines, excluding labels and assembler directives."""
    return sum(1 for line in assembly.splitlines() if line.startswith("    ") and line.strip())


class _ProfileCostModel:
    def __init__(self, profile: X86_64CostProfile):
        self.profile = profile
        self.backend = X86_64Subset()
        self.latency_model = GlobalCostModel(
            edge_argument_latency=profile.edge_argument_latency,
            branch_latency=profile.branch_latency,
            branch_mispredict_latency=profile.branch_mispredict_latency,
            return_value_latency=profile.return_value_latency,
            aggregation=profile.aggregation,
        )

    def __call__(
        self,
        machine: MachineAutomaton,
        isa: InstructionSet,
        inputs: Sequence[Sequence[int]],
    ) -> float:
        latency_score = 0.0
        if self.profile.latency_weight:
            for opcode, expected_latency in self.profile.opcode_latencies.items():
                actual_latency = isa.opcode(opcode).latency
                if actual_latency != expected_latency:
                    raise ValueError(
                        "cost profile and ISA latency differ for "
                        f"{opcode}: {expected_latency} != {actual_latency}; "
                        "construct the ISA with profile.make_isa(width)"
                    )
            latency_score = _candidate_cost(machine, isa, inputs, self.latency_model)

        size_score = 0
        if self.profile.assembly_instruction_weight:
            lowered = machine_to_automaton_ir(machine, isa)
            assembly = self.backend.emit(lowered, symbol="zxc_profile")
            size_score = count_x86_64_assembly_instructions(assembly)

        return (
            self.profile.latency_weight * latency_score
            + self.profile.assembly_instruction_weight * size_score
        )
