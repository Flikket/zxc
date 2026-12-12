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
a target more carefully. For the x86-64 stack-slot backend,
`X86_64CostProfile` combines opcode/branch/edge latency terms with an optional
static assembly-instruction proxy (not encoded bytes). A profile can optimize
latency, the size proxy, or a weighted sum; the native runner separately reports
actual object bytes and timings. Example:

```python
from zxc import X86_64CostProfile, optimize_automaton_global

profile = X86_64CostProfile(
    name="x86-64-stack-slot-latency-v1",
    branch_mispredict_latency=0.5,
)
result = optimize_automaton_global(
    ir,
    profile.make_isa(ir.width),
    cost_model=profile.make_cost_model(),
    extra_params=0,
)
```

The sampled branch-misprediction term uses the less frequent outcome at each
guard site as a static-majority heuristic; it is configurable and does not model
a particular processor's dynamic predictor.

The smooth guide is fitted per block from the mechanically lowered seed, while
MCMC proposals and hard equivalence checks operate on the whole FSM. Small
finite input domains are checked exhaustively. On larger domains, random tests
can refute candidates but cannot prove them: mutations are accepted only when a
`formal_checker` returns a proof. The initial candidate is a direct lowering of
the source and is trusted by construction if exhaustive proof is unavailable;
`result.best_verification` exposes the checker status for the returned best
candidate.

Incremental whole-FSM verification is opt-in through
`cache_finite_verification_steps=True` and/or
`cache_finite_verification_traces=True` on `optimize_automaton_global`. The
bounded, run-local step cache reuses exact per-block evaluations. The separate
trace cache stores only successful exact product traces for exhaustive finite
inputs; it reuses one only when the same initial product configuration is
reached and every candidate state touched by that trace is still the identical
immutable object. A changed dependency invalidates that summary and runs the
ordinary product verifier. The verifier still enumerates the complete external
input domain, while an unchanged input may skip its already-proved trace.
`REFUTED` and `UNKNOWN` traces are never cached as successes, and random-only
large-domain checks and formal-checker obligations bypass both caches.

Exact-result caching is disabled for custom `InstructionSet` instances by
default: Python callbacks may be stateful or nondeterministic. Set
`cacheable_exact_semantics=True` only if every exact evaluator is deterministic,
side-effect-free, and stable for the cache's lifetime. Built-in bit-vector ISAs
make this declaration; uncertified ISAs always use the full verifier path even
when a cache option is requested. Both options are off by default, and
`GlobalSearchResult` reports their hits, misses, invalidations, evictions, and
current entries. To compare full verification with trace reuse over the same
candidate sequence, run the standalone microbenchmark:

```sh
PYTHONPATH=src python examples/global_verification_cache_benchmark.py \
  --repetitions 20 --chain-length 24
```

It checks that both paths return identical whole-FSM results before reporting
timings and cache counters; the measured speedup is workload- and machine-
dependent.

### Optional Z3 bit-vector proof checker

Install the optional dependency with `python -m pip install -e '.[smt]'`, then
pass one `Z3BitVectorChecker` instance through the existing `formal_checker`
callback. It works with both straight-line `verify`/`optimize` and whole-FSM
`verify_automaton_candidate`/`optimize_automaton_global` calls:

```python
from zxc import (
    FunctionSpec, Program, Z3BitVectorChecker, mini_bitvector_isa, verify,
)

isa = mini_bitvector_isa(64)
reference = Program((isa.make_instruction("ADD", 0, 1),), (2,))
candidate = Program((isa.make_instruction("ADD", 1, 0),), (2,))
spec = FunctionSpec.from_program(reference, isa, num_inputs=2)
checker = Z3BitVectorChecker(timeout_ms=5_000, resource_limit=1_000_000)
result = verify(
    candidate, isa, spec, max_exhaustive_bits=0,
    formal_checker=checker,
)
```

For large-domain straight-line SMT proofs, the reference must have a symbolic
representation; `FunctionSpec.from_program` records it, or callers can supply a
matching `symbolic_oracle` callback. An arbitrary Python oracle alone cannot be
translated and therefore yields `UNKNOWN` (small domains can still be checked
exhaustively). For a custom ISA, every used
`Opcode` must supply `symbolic` semantics consistent with its exact evaluator.
The global checker encodes the complete product automaton and asks Z3 Spacer
whether a mismatch can be reached, so branch ordering, explicit edge arguments,
and cycles are included.

The result is `VERIFIED` only when Z3 proves the mismatch unreachable/unsatisfiable,
`REFUTED` when it finds a reachable mismatch, and `UNKNOWN` on timeout, resource
exhaustion, missing symbolic semantics, configured encoding limits, or a
reachable one-sided return in a cyclic CFG whose termination equivalence is not
proved. A
`REFUTED` whole-FSM result currently reports that a counterexample exists but
does not extract its input tuple. Random tests remain counterexample-finders,
never proofs. Time and Z3 resource limits are configurable; `max_instructions`,
`max_state_pairs`, and `max_transition_pairs` cap the Python-side encoding
before solving.

During the MCMC chain, state names/count, transition-row count/order, and the
guard-table shape stay fixed; proposals can retarget existing rows and mutate
guards, programs, output maps, entry values, and edge payloads. By default,
after the chain a separate whole-FSM proof-gated pass removes unreachable
states and folds guards proved constant from entry/edge values and exact ISA
semantics. `simplify_cfg=False` disables that folding/pruning pass; if its
candidate is `UNKNOWN` or `REFUTED`, the pre-pass best is kept.

A bounded post-search neighborhood can also change transition-table shape via
`transition_table_proposal_budget` (default `0`): it tries guarded-row
insertion, deletion, and pairwise reordering while keeping the unconditional
default row last. Insertions reuse a valid payload and route to a compatible
existing state or `return`. Every candidate is checked against the original
IR; only `VERIFIED` candidates with a strict cost improvement are adopted.
`UNKNOWN`/`REFUTED` candidates are rejected. A separate optional
`state_transform_proposal_budget` (default `0`) explores small-block inlining,
merging states with identical machine programs/interfaces/transitions, and
cloning a multiply-reached state for one incoming edge. Each is whole-FSM
proof-gated; only `VERIFIED` candidates with a strict cost improvement are
adopted. Equal-cost merges/inlines are rejected even when they reduce machine
shape; a split likewise needs a cost model that rewards its specialization.
These are bounded experimental neighborhoods, not unrestricted graph
synthesis. The first bounded synthesis family is opt-in through
`state_synthesis_proposal_budget=N`: it factors a terminal row whose payload is
all immediates into a newly built zero-parameter constant-return state. Its
return tuple is generated from the row's unique constants; this is not a copied
state. The second family, enabled separately through
`state_specialization_proposal_budget=N`, specializes one incoming edge with an
all-immediate payload by creating a zero-parameter clone of its parameterized
target. The clone prepends one constant instruction per target parameter and
reuses the target's body, output map, and transitions; other incoming edges
continue to use the original state. Both families add at most one state per
proposal and share `max_candidate_states` (default 64),
`max_synthesized_state_instructions` (default 8),
`max_synthesized_state_output_slots` (default 8), and
`max_synthesized_state_transition_rows` (default 8) as hard caps. A candidate is
adopted only after the full whole-FSM verifier returns `VERIFIED` and the cost
strictly improves. Results expose proposal, proof, improvement, and applied-move
metrics separately for each family. These are narrow bounded synthesis moves,
not arbitrary CFG synthesis. Cyclic CFGs with a reachable one-sided return
remain `UNKNOWN` unless finite-input checking finds a counterexample; acyclic
CFGs can prove equivalent returns reached after different numbers of internal
blocks.
`to_automaton_ir()` lowers the built-in mini-ISA operations and boolean gates;
other ISA plugins can execute/search `MachineAutomaton` directly and need a
backend-specific lowering for their opcodes.

To run a small deterministic suite covering redundant arithmetic, inter-block
sum forwarding, a branchy two-bit absolute-value FSM, a six-operation identity
chain, a 20-operation four-stage pipeline, and a separate proof-gated
retargeting demo, use:

```sh
PYTHONPATH=src python examples/global_benchmarks.py
```

It prints the source FSM, best ISA candidate, and lowered candidate IR (with
NOPs and dead code removed), plus abstract latency scores, proof counts, and
guide losses. These are model scores, not measured runtimes. To trace only
strictly improving candidates that passed the proof gate, use:

```sh
PYTHONPATH=src python examples/global_benchmarks.py \
  --trace-best four-stage-identity-pipeline --trace-limit 2000
```

For the full per-proposal stream—including rejected/invalid moves and exact
field diffs—use `--trace` instead. The Python API preserves this stream through
`optimize_automaton_global(..., on_step=callback)`; the compact API is
`on_best=callback`. Both receive a `GlobalSearchStep`, and both streams can be
requested together. With a nonzero Python API
`transition_table_proposal_budget`, `state_transform_proposal_budget`,
`state_synthesis_proposal_budget`, or `state_specialization_proposal_budget`,
`on_step` also appends the corresponding post-search proposals. Those events
have no temperature and are counted separately from MCMC proposals. Search
results also report proposal counts and separate search/proof wall times.

A reproducible comparison runner tests local-only, guide-only, mixed, linear
and geometric temperature schedules, multi-start at the same total proposal
budget, and the earlier blockwise optimizer against direct lowering. It writes
raw seed results, aggregate seed spread, proof fractions, and timing breakdowns
to JSON. Add a fixed-budget 20/100/1,000-instruction local-search stress ladder
with `--scaling`; the 1,000-instruction case is informational, not an
optimization-gain gate:

```sh
PYTHONPATH=src python examples/global_search_experiments.py \
  --benchmark four-stage-identity-pipeline --seeds 0,1,2 --budget 80 \
  --multi-starts 4 --scaling --scaling-budget 2 \
  --output /tmp/zxc-stage5.json
```

Set `--trace-mode best` for a compact new-best trace or `--trace-mode full` for
every proposal in the JSON report. Search scores remain abstract model scores,
not measured native runtimes.

To compile the baseline and lowered candidate with GCC, exhaustively compare
native outputs, and write a JSON report containing source/lowered IR, search
settings, the x86 cost profile, exact function bytes, and repeated timings
(`gcc` and `nm` required), run:

```sh
PYTHONPATH=src python examples/native_benchmark_report.py \
  --benchmark four-stage-identity-pipeline --iterations 10000000 --repeats 9 \
  --pin-cpu 0 --output /tmp/zxc-native-report.json
```

Replace CPU `0` with a CPU in the process's allowed affinity mask. Each report
records the CPU model, affinity, compiler, objective profile, static
assembly-instruction proxy, and exact object bytes. To produce three independent
pinned runs and fit a host-specific affine calibration, use:

```sh
for run in 1 2 3; do
  PYTHONPATH=src python examples/native_benchmark_report.py \
    --pin-cpu 0 --extra-params 0 --iterations 5000000 --repeats 7 \
    --cost-profile profiles/x86_64_stack_slot_latency.json \
    --output "/tmp/x86-run-${run}.json"
done
PYTHONPATH=src python examples/analyze_native_cost.py \
  --metric thread_cpu --output /tmp/x86-analysis.json \
  --profile-output /tmp/x86-calibrated-profile.json \
  /tmp/x86-run-1.json /tmp/x86-run-2.json /tmp/x86-run-3.json
```

The analyzer reports Pearson/Spearman correlation, leave-one-benchmark-out
error, paired model/native improvement agreement, regressions across independent
runs, and how well assembly instruction count tracks encoded object bytes. Its
affine fit predicts absolute nanoseconds; it does not fix ranking mistakes and
must not be extrapolated beyond the measured backend/CPU without validation.
Timing reports include per-sample durations plus median/p25/p75/MAD summaries
for wall time and thread CPU time (which excludes descheduling when available).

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

Every opcode provides exact semantics and may provide smooth and/or symbolic
semantics. The smooth surrogate only guides proposals; accepted MCMC states
must pass the hard verifier. The default search objective is critical-path
latency with unlimited registers and issue width. A finite `max_slots` bounds
search size; this is not a
modeled register limit.

The verifier exhaustively checks small input domains. Passing random tests on a
larger domain is reported as `unknown` unless a formal checker proves
equivalence. This is a heuristic optimizer: correctness of returned code is
guarded, but near-optimality is not guaranteed.

See [the design note](docs/optimizer-design.md) for assumptions and current
limits, and the [development roadmap (in Russian)](docs/roadmap.md) for proposed
milestones. Memory and side effects remain future work. Control-flow changes
are currently limited to bounded, proof-gated row edits, inline/merge/split
moves, and the synthesis families described above; unrestricted graph rewriting
is not supported.
