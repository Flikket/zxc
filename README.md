# zxc

Experimental compiler workbench. It now has two pieces:

1. A dependency-free **straight-line superoptimizer** with a smooth proposal
guide, exact equivalence gate, and MCMC search over an opcode plug-in ISA.
2. A tiny **finite-state IR** with block-local registers, explicit edge arguments,
a reference interpreter, and naive lowerers to a toy machine and x86-64 subset.

The control representation is an extended finite-state machine: each block
computes, evaluates its ordered conditions, then selects a transition-table
row. A row explicitly maps values to the target block's parameters, or returns
values on a terminal edge. Blocks do not share an implicit global register
file. Each row is `(condition, target, argument tuple)`; target parameters are
positional. Entry and edge argument tuples can select, reorder, duplicate, or
inject immediate values. The entry map defaults to identity; internal edges
must provide their full payload. Cycles are allowed, with an interpreter step
limit.

## Run tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

On x86-64 with `gcc`, tests assemble and execute the generated assembly.

## Finite-state IR and naive lowering

```python
from zxc import (
    AutomatonIR, AutomatonState, IRInstruction, MiniISA, Register, Transition,
    X86_64Subset,
)

ir = AutomatonIR(
    width=64,
    num_inputs=2,
    num_outputs=1,
    states=(AutomatonState(
        "entry",
        num_params=2,
        num_registers=3,
        instructions=(IRInstruction("ADD", 2, (Register(0), Register(1))),),
        transitions=(Transition(None, arguments=(Register(2),)),),
    ),),
    initial_state="entry",
)

mini_code = MiniISA(64).lower_naive(ir)
assert mini_code.execute((7, 11)) == (18,)
assembly = X86_64Subset().emit(ir, "sum_fn")
```

The toy target has `MOV`, `MOVI`, a small register-only ALU, and explicit
parameter transfers on every control-flow edge. The x86-64 backend uses
stack-backed block-local registers and staging slots for edge arguments; it
emits GNU AT&T assembly for `MOV`, `ADD`, `SUB`, `AND`, `OR`, `XOR`, `NOT`, and
unsigned conditional branches. It is intentionally naive, not a register
allocator or full ABI implementation.

## Block-local optimization

The block optimizer treats each block as a function from its parameters to the
register values observed by conditions and transition payloads. It leaves the
transition table intact, removes dead local work, and rewrites those observed
registers to equivalent results:

```python
from zxc import (
    AutomatonIR, AutomatonState, IRInstruction, Register, Transition,
    mini_bitvector_isa, optimize_automaton_blocks,
)

ir = AutomatonIR(
    width=1,
    num_inputs=2,
    num_outputs=1,
    states=(AutomatonState(
        "entry", 2, 3,
        (IRInstruction("XOR", 2, (Register(0), Register(1))),),
        (Transition(None, arguments=(Register(2),)),),
    ),),
    initial_state="entry",
)
result = optimize_automaton_blocks(ir, mini_bitvector_isa(1), iterations=200)
```

Each block's immediates become temporary zero-latency constants while searching,
then are folded back into the IR. This wrapper runs the straight-line MCMC
optimizer independently per block; it keeps each block's parameter list and
edge payloads fixed.

## Whole-automaton ISA search

`AutomatonIR` remains the immutable source specification and oracle. The global
optimizer builds a separate ISA-level candidate for every block and searches
the whole FSM as one MCMC state. Local programs, output maps, guards, entry
mapping, and explicit edge payloads are verified together against the original
IR; a block is never accepted on an isolated proof:

```python
from zxc import (
    AutomatonIR, AutomatonState, IRInstruction, Register, Transition,
    mini_bitvector_isa, optimize_automaton_global,
)

ir = AutomatonIR(
    width=4, num_inputs=2, num_outputs=1,
    states=(
        AutomatonState(
            "producer", 2, 3,
            (IRInstruction("ADD", 2, (Register(0), Register(1))),),
            (Transition("consumer", arguments=(Register(0), Register(1))),),
        ),
        AutomatonState(
            "consumer", 2, 3,
            (IRInstruction("ADD", 2, (Register(0), Register(1))),),
            (Transition(None, arguments=(Register(2),)),),
        ),
    ),
    initial_state="producer",
)
result = optimize_automaton_global(
    ir,
    mini_bitvector_isa(ir.width),
    extra_params=1,              # search-only per-block data channels
    extra_instruction_slots=1,   # fixed capacity added to each block
    iterations=500,
    seed=7,
)
optimized_machine = result.best_machine
optimized_ir = result.to_automaton_ir()  # separate IR candidate for existing backends
```

Every block keeps its own registers. Potential cross-block values travel only
through explicit target parameters and edge payloads; the default seed reserves
one extra parameter per block, initialized to zero, and the MCMC can change the
payloads. `extra_params` and `extra_instruction_slots` bound the fixed candidate
shape for a run; they are search capacity, not hardware register limits. The
default global cost uses ISA critical paths, ordered guard latency, live edge
transfers, and the mean over a small exhaustive or sampled input set. These
latencies are placeholders; pass `GlobalCostModel` or a custom callable to model
a target more carefully.

The smooth guide is fitted per block from the mechanically lowered seed, while
MCMC proposals and hard equivalence checks operate on the whole FSM. Small
finite input domains are checked exhaustively. On larger domains, random tests
can refute candidates but cannot prove them: mutations are accepted only when a
`formal_checker` returns a proof. The initial candidate is a direct lowering of
the source and is trusted by construction if exhaustive proof is unavailable;
`result.best_verification` exposes the checker status for the returned best
candidate.

This first global-search slice holds state names, transition targets, row order,
and the guard-table shape fixed. Existing guard predicates and their operands,
block instructions, output maps, entry values, and edge payloads can change.
It does not yet split/merge states or alter the set/order of transition rows.
`to_automaton_ir()` lowers the built-in mini-ISA operations and boolean gates;
other ISA plugins can execute/search `MachineAutomaton` directly and need a
backend-specific lowering for their opcodes.

To run a small deterministic suite covering redundant arithmetic, inter-block
sum forwarding, and a branchy two-bit absolute-value FSM, use:

```sh
PYTHONPATH=src python examples/global_benchmarks.py
```

It prints the source FSM, best ISA candidate, abstract latency scores, proof
counts, and guide losses. These are model scores, not measured runtimes. To see
all proposals for one case—including rejected/invalid moves and exact field
diffs—use, for example:

```sh
PYTHONPATH=src python examples/global_benchmarks.py \
  --trace inter-block-sum-forwarding --trace-limit 250
```

The Python API offers the same stream through `optimize_automaton_global(...,
on_step=callback)`; each callback receives a `GlobalSearchStep`.

## Straight-line optimizer

```python
from zxc import FunctionSpec, Program, X86_64Subset, mini_bitvector_isa, optimize

isa = mini_bitvector_isa(1)
seed = Program((isa.make_instruction("XOR", 0, 1),), (2,))
spec = FunctionSpec(2, 1, lambda a, b: a ^ b)

result = optimize(seed, isa, spec, max_slots=4, iterations=500, seed=7)
print(result.best_program.format(isa, 2, ["a", "b"]))
assembly = X86_64Subset().emit_program(result.best_program, isa, 2, "xor_fn")
```

Every opcode provides exact semantics and may provide a smooth surrogate. The
surrogate only guides proposals; accepted MCMC states must pass the hard
verifier. The default search objective is critical-path latency with unlimited
registers and issue width. A finite `max_slots` bounds search size; this is not a
modeled register limit.

The verifier exhaustively checks small input domains. Passing random tests on a
larger domain is reported as `unknown` unless a formal checker proves
equivalence. This is a heuristic optimizer: correctness of returned code is
guarded, but near-optimality is not guaranteed.

See [the design note](docs/optimizer-design.md) for assumptions and current
limits. Memory and side effects, plus transformations that split, merge, or
otherwise change the finite-state control graph, are future work.
