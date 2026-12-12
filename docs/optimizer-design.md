# Optimizer design: smooth-guided, exactly checked superoptimization

## Decision

Start with a **hybrid superoptimizer**, not a compiler that differentiates a hard
instruction stream end-to-end:

1. Represent a candidate as a fixed-slot SSA/data-flow graph. Each slot chooses
   an opcode and earlier registers; unused slots are optimizer-only NOPs.
2. Give every target opcode two semantics: exact bit-vector execution and an
   optional smooth, per-bit probability surrogate.
3. Fit a distribution over opcodes, operands, and outputs by taking numerical
   gradients through the relaxed program. This is a proposal guide, not a
   correctness criterion.
4. Sample hard programs from that guide and explore local mutations with
   Metropolis-Hastings. A proposal is eligible for the chain only after the hard
   verifier proves equivalence.
5. Keep the best verified program under the configured cost model.

This preserves the useful part of the proposed gradient idea while preventing
fractional `xor`/`nand` behavior from ever being mistaken for machine behavior.
It is a heuristic search: exact verification guarantees correctness of returned
code, but finite MCMC time does **not** guarantee a globally or near-globally
optimal program.

## Whole-automaton search boundary

Keep `AutomatonIR` as the stable source specification and correctness oracle.
The global optimizer now lifts every state to a separate fixed-slot ISA program
and searches one `MachineAutomaton` containing all local programs and explicit
entry/edge value maps. Each proposal is verified against the unchanged source
IR by a whole-automaton product-trace checker; independent per-block equivalence
is not sufficient because blocks communicate through the transition table.

The initial search reserves a fixed number of extra parameters and instruction
slots per block. This lets MCMC alter inter-block dataflow without changing the
candidate dimensions during a chain. State names, targets, row order, and the
presence/order of guard rows stay fixed; current guard predicates/operands,
programs, output maps, entry arguments, and edge payloads are mutable. State
splitting/merging and changes to the control-table shape remain future work.

## Why this shape

A straight discrete MCMC over variable-length instruction strings has an
awkward search space and tends to spend proposals on malformed programs. The
fixed-slot representation gives a finite, acyclic search space and makes
opcode/operand choices categorical. NOPs let the search vary effective program
length without changing the proposal state shape. `max_slots` is a search bound,
not a modeled register limit; increasing it expands the search space sharply.

A relaxation is not semantics-preserving. For example, the smooth XOR
surrogate `p + q - 2pq` treats bits as independent probabilities; correlations
between intermediate values are lost. It can point toward useful regions, but
it can also point toward a fractional solution that no hard program implements.
Therefore the guide is frozen before the MCMC phase, exact candidates are
verified, and only the exact objective determines acceptance.

## Search objective

For a frozen guide distribution `q`, the chain targets

```text
pi(P) ∝ 1[P exactly equivalent to the source] * exp(-cost(P) / T)
```

The straight-line optimizer mixes a symmetric one-coordinate mutation
(opcode, operand, or output) with an independence proposal sampled from `q`.
The global automaton optimizer extends local mutations to output maps, guard
operands, entry values, and edge payloads. Its smooth independence proposal
samples every block program while holding the current transition data fixed.
The global proposal therefore uses the Hastings correction based on the product
of the block-guide probabilities:

```text
min(1, exp(-(C(M')-C(M))/T) * q_programs(M)/q_programs(M'))
```

The guide is not updated during either chain. Updating it in the middle would
make this an adaptive MCMC process and would require additional convergence
machinery. It can be refit between independent optimization runs.

## Current cost model

With unlimited registers and unlimited parallel issue width, independent
instructions overlap. The default modeled runtime is thus the **critical path**:

```text
ready(result_i) = max(ready(used operands)) + opcode_latency
program_time    = max(ready(outputs))
```

Opcode latencies come from the ISA description. The global default adds
ordered guard checks and a per-live-parameter cost for explicit edge transfers;
it aggregates the resulting deterministic traces over exhaustive or sampled
external inputs. For a repeated machine configuration it scores the prefix plus
one cycle, not the unknown number of runtime loop iterations. A custom global
`cost_model` can replace this prototype with a profile- or hardware-calibrated
objective. The ISA alone does not define wall-clock speed: issue width,
pipelining, memory latency, cache behavior, frequency, and instruction encoding
can all change the ranking.

## Correctness boundary

`verify()` exhaustively checks finite domains up to a configurable number of
input bits (16 by default). A mismatch gives a counterexample. On larger domains
it runs deterministic random tests but reports `unknown`, never `verified`,
unless a caller supplies a formal checker. Candidate mutations are rejected on both refutation and unknown. The global
search starts from a direct lowering of the source IR; when the external domain
is too large to prove exhaustively, that one seed is trusted by construction,
while mutated candidates still require the optional checker to prove them. This
makes small Boolean experiments safe and leaves a clean hook for an SMT/SAT
bit-vector proof engine.

## Scope of this first slice

Implemented now:

- A deterministic finite-state IR with block-local registers. Each block runs
  `MOV` plus `ADD`, `SUB`, `AND`, `OR`, `XOR`, or `NOT`, evaluates ordered
  conditions, then selects a transition-table row. Every edge explicitly maps
  source values to destination parameters (or to terminal outputs); each map
  can reorder, duplicate, or inject immediate values. Entry arguments default
  to an identity input map but can be overridden. Blocks do not share a global
  register file. Guards
  support equality and unsigned comparisons, cycles represent loops, and the
  interpreter has a step cap.
- A naive tiny-machine lowerer (`MOV`, `MOVI`, a small register-only ALU) and a
  GNU AT&T x86-64 baseline. The x86 emitter uses separate stack slots per
  block, stages edge payloads, copies them to target parameters, then jumps
  directly—there are no calls between IR blocks. It uses `r10`/`r11` as scratch,
  at most six SysV entry arguments, one external return value, and supports
  widths 1–64 by masking narrower values. Straight-line optimizer results can
  be emitted too; mini-ISA NAND/NOR/XNOR and constants expand into native x86
  subset operations.
- An x86 ALU descriptor for the generic optimizer (`ADD`, `SUB`, `AND`, `OR`,
  `XOR`, `NOT`). Its default latency values are placeholders, not CPU
  measurements.
- Pure fixed-width bit-vector instruction sets with exact and smooth semantics,
  fixed-slot SSA programs, dead-code/NOP removal, and an unlimited-issue
  critical-path model.
- The probability relaxation, finite-difference gradient fitting, and
  gradient-guided Metropolis search for straight-line programs.
- A block-level wrapper that optimizes each state's actions as a pure function
  from block parameters to values read by guards/edge payloads, then rewrites
  those local references. Transition targets and table order are preserved;
  dead unobservable actions are removed.
- A whole-automaton ISA candidate and MCMC search. Every block has a fixed-slot
  SSA program and output map; entry values and explicit edge payloads are part
  of the same candidate. Configurable extra block parameters let proposals
  forward values across blocks without a shared register file. One product-trace
  checker compares the candidate FSM with the unchanged source IR.
- A per-block smooth guide trained from the naive whole-FSM lowering, with
  global MCMC proposals and whole-automaton hard verification. Large-domain
  mutations remain rejected unless a formal checker proves them.
- A default global latency model that combines local ISA critical paths,
  ordered guard checks, and live edge transfers. It aggregates exhaustive or
  sampled input traces; costs are placeholders, not hardware measurements.
- Exhaustive finite-domain equivalence checking and an optional formal-checker
  hook. Tests assemble and execute both lowered global candidates and the
  baseline x86 subset when `gcc` is available on x86-64.

Not implemented yet:

- Control-table shape changes: no state splitting/merging, target changes, or
  insertion/removal/reordering of guard rows. Existing guard predicates and
  operands can change, but the row structure stays fixed.
- Profile-guided path probabilities, dynamic loop trip-count modeling,
  hardware-calibrated edge/branch costs, or instruction-encoding costs. The
  default loop score charges a prefix plus one repeated cycle, not a full
  wall-clock runtime model.
- Memory, aliasing, side effects, binary encoding, full ABI support, instruction
  scheduling, a parser/source-language frontend, or a bit-vector SMT backend.

The automaton IR is a deliberately tiny first contract, not a claim that every
program has been described. “Arbitrary ISA” is an opcode plug-in interface for
the straight-line engine and the global candidate executor. The current IR
seed lowering expects matching ALU opcodes; emission of other ISA operations
requires a target-specific backend. The built-in x86-64 backend consumes the
separate lowered `AutomatonIR` candidate.

## Next decisions to make

1. Decide how memory and side effects enter block parameters and explicit edge
   payloads; the current IR is pure register computation.
2. Improve global cost modeling with path profiles, loop trip counts, real edge
   transfer/branch costs, and hardware measurements.
3. Add CFG-shape proposals such as state splitting/merging, guarded by
   whole-automaton equivalence checking.
4. Choose a proof backend for larger bit-vector domains and looping automata.
   The current stack-slot lowering is for correctness, not performance.
