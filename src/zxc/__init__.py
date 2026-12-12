"""zxc: experimental gradient-guided superoptimization primitives."""

from .automata import (
    AutomatonIR,
    AutomatonState,
    Condition,
    ExecutionLimitError,
    Immediate,
    IRInstruction,
    IRState,
    InputValue,
    Register,
    Transition,
)
from .ir import Program
from .isa import Instruction, InstructionSet, Opcode, bitwise_isa, mini_bitvector_isa
from .mini_isa import MiniISA, MiniInstruction, MiniProgram, lower_naive
from .x86_64 import X86_64Subset, x86_64_alu_isa
from .x86_64_profile import X86_64CostProfile, count_x86_64_assembly_instructions
from .optimizer import OptimizationResult, SoftGuide, fit_guide, initialize_guide, optimize
from .verify import (
    FunctionSpec,
    VerificationResult,
    VerificationStatus,
    verify,
)
from .formal import Z3BitVectorChecker
from .block_optimizer import (
    AutomatonOptimizationResult,
    BlockOptimizationResult,
    optimize_automaton_blocks,
)
from .global_machine import (
    GlobalFormalChecker,
    MachineAutomaton,
    MachineState,
    machine_to_automaton_ir,
    verify_automaton_candidate,
)
from .global_search import (
    AutomatonCostFunction,
    GlobalCostModel,
    GlobalSearchBestCallback,
    GlobalSearchResult,
    GlobalSearchStep,
    GlobalSearchStepCallback,
    optimize_automaton_global,
)

__all__ = [
    "AutomatonCostFunction",
    "AutomatonIR",
    "AutomatonOptimizationResult",
    "AutomatonState",
    "BlockOptimizationResult",
    "Condition",
    "ExecutionLimitError",
    "FunctionSpec",
    "GlobalCostModel",
    "GlobalFormalChecker",
    "GlobalSearchBestCallback",
    "GlobalSearchResult",
    "GlobalSearchStep",
    "GlobalSearchStepCallback",
    "IRInstruction",
    "IRState",
    "Immediate",
    "InputValue",
    "Instruction",
    "InstructionSet",
    "MachineAutomaton",
    "MachineState",
    "MiniISA",
    "MiniInstruction",
    "MiniProgram",
    "Opcode",
    "OptimizationResult",
    "Program",
    "Register",
    "SoftGuide",
    "Transition",
    "VerificationResult",
    "VerificationStatus",
    "X86_64CostProfile",
    "X86_64Subset",
    "Z3BitVectorChecker",
    "bitwise_isa",
    "count_x86_64_assembly_instructions",
    "fit_guide",
    "initialize_guide",
    "lower_naive",
    "machine_to_automaton_ir",
    "mini_bitvector_isa",
    "optimize",
    "optimize_automaton_blocks",
    "optimize_automaton_global",
    "verify",
    "verify_automaton_candidate",
    "x86_64_alu_isa",
]
