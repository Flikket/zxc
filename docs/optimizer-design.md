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
candidate dimensions during a chain. State names/count, transition-row
count/order, and guard presence stay fixed during MCMC; a row may retarget to an
existing state with compatible arity or to `return`. Current guard
predicates/operands, programs, output maps, entry arguments, and edge payloads
are also mutable.

After search, `simplify_cfg=True` (the default) proposes a smaller best
candidate by propagating exact constants through reachable machine parameters,
removing provably false ordered rows, turning a provably true row into the
unconditional tail, and pruning newly unreachable states. The transformed
candidate is checked against the original `AutomatonIR` by the same whole-FSM
proof gate. Only `VERIFIED` simplifications whose score does not increase are
returned; `UNKNOWN`/`REFUTED` candidates leave the pre-pass best unchanged.

A separate bounded transition-table neighborhood is enabled with
`transition_table_proposal_budget=N` (default `0` to make proof cost explicit).
It proposes one guarded-row insertion before the default row, guarded-row
deletions, and pairwise guard-row swaps. Inserted bodies reuse a valid payload
and a compatible existing target or `return`. Each proposal is checked against
the original IR; only `VERIFIED` candidates with a strict score improvement are
adopted. `UNKNOWN` is not evidence, and failed proofs never enter the returned
best. The shape budget and its proof counts are reported separately from MCMC
proposals. `simplify_cfg=False` disables constant folding/pruning but does not
disable the independently budgeted row neighborhood.

`state_transform_proposal_budget=N` (default `0`) explores three bounded
rewrites after the row neighborhood: inline a successor with at most four ISA
instructions when its predecessor has a single unconditional edge; merge two
states only when their interfaces, machine programs, and normalized ordered
transitions are identical; or clone a multiply-reached state and retarget one
incoming row. The inliner composes SSA/program-output maps and may then prune
the now-unreachable successor. Every result is checked against the original
IR. A state transform is accepted only when `VERIFIED` and strictly cheaper;
equal-cost rewrites are rejected even if their `(state count, row count,
instruction count)` tuple is smaller. Consequently, merge/inline candidates
need a strict cost improvement to be applied, and the clone/split experiment
needs an explicit cost model that rewards its specialization. These are
conservative experiments, not arbitrary state synthesis.

The first bounded-synthesis family is enabled with
`state_synthesis_proposal_budget=N`. It factors an existing terminal row with
an all-immediate return payload into one newly synthesized state with zero
parameters, one unconditional return row, and one constant instruction/output
slot per unique returned value. The second family is enabled independently with
`state_specialization_proposal_budget=N`: for a non-self edge into a
parameterized state, it synthesizes a zero-parameter clone when the entire edge
payload is immediate. One zero-arity constant instruction per target parameter
is prepended to the copied body; the target's output map and transitions remain
unchanged, and other edges still reach the original state. Both families share
hard caps through `max_candidate_states` (default 64),
`max_synthesized_state_instructions` (default 8),
`max_synthesized_state_output_slots` (default 8), and
`max_synthesized_state_transition_rows` (default 8). Each proposal goes through
the original whole-FSM verifier and is adopted only after `VERIFIED` plus a
strict cost improvement; `UNKNOWN` is rejected. These are intentionally narrow
stage-8 slices; arbitrary program growth, new guards/payloads, and more general
clone interfaces remain future work.

Incremental whole-FSM verification is opt-in through
`cache_finite_verification_steps=True` and/or
`cache_finite_verification_traces=True`. The bounded run-local step cache
memoizes exact one-block transition results by immutable local-state identity
and incoming params. The trace cache stores only successful exact product traces
for inputs in an exhaustively checked finite domain. A summary is reusable only
for the same initial product configuration and while every candidate state
visited by that trace is still the identical immutable object; a mismatch
invalidates the entry and runs the ordinary product walk. The enclosing verifier
still enumerates every external input, but may skip an unchanged per-input trace.
`REFUTED`, `UNKNOWN`, random-only large-domain checks, and formal-checker
obligations are not cached as successful traces.

Both caches require stable pure exact semantics. `InstructionSet` defaults to
`cacheable_exact_semantics=False` because arbitrary Python callbacks cannot be
verified as deterministic or side-effect-free. An ISA author may explicitly set
it to `True` only when every exact evaluator is referentially transparent and
stable for the cache lifetime; built-in bit-vector ISAs opt in. If that
condition is absent or uncertain, requested caches are disabled and the normal
verifier runs. Both options are off by default, and `GlobalSearchResult` exposes
step and trace cache hits, misses, invalidations, evictions, and entry counts.
`examples/global_verification_cache_benchmark.py` compares the full and cached
verifiers on the same exhaustive candidate sequence and refuses to report a
benchmark if their verification results differ. Its timings include both cache
lookup/invalidation overhead and the product walks that still have to run.

## Search tracing, schedules, and comparative budgets

`optimize_automaton_global` keeps two independent optional trace callbacks.
`on_step` preserves the MCMC per-proposal stream and, when enabled, appends the
post-search transition-table and state-transform proposals (including rejected
and unproved ones).
CFG-shape events have `temperature=None`; `on_best` emits only strict cost
improvements that already passed the unchanged whole-FSM proof gate. Best-only
mode computes a field diff only for emitted improvements. The result keeps MCMC
proposal/proof fractions separate from CFG-shape counts.

The default temperature schedule remains constant for backward compatibility.
Linear and geometric interpolation to `final_temperature` are optional
simulated-annealing heuristics; once temperature varies, the chain is not a
stationary MCMC sampler. Returned result timings split total wall time into
search/setup/cost work and time inside proof calls. The proof fraction counts
verified candidates over structurally valid proposals sent to the verifier;
no-ops and malformed candidates are reported in the proposal budget but not in
that denominator.

`examples/global_search_experiments.py` writes seed-level JSON plus aggregate
quality spread, proposal/proof counts, and timings. It compares local-only,
guide-only, mixed and temperature-scheduled global search, a multi-start with
the same total proposal budget, direct lowering, and the previous per-block
optimizer. Its optional 20/100/1,000-action ladder holds the proposal budget
fixed and treats the largest case as a stress test, not a minimum-improvement
target. Per-block output is independently rechecked against the original FSM;
UNKNOWN is never promoted to a proof.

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

Opcode latencies come from the ISA description. The generic global model adds
ordered guard checks and a per-live-parameter cost for explicit edge transfers;
it aggregates deterministic traces over exhaustive or sampled external inputs.
For a repeated machine configuration it scores the prefix plus one cycle, not
the unknown number of runtime loop iterations.

`X86_64CostProfile` is the first backend-specific profile. It supplies separate
opcode, branch, branch-outcome, edge-transfer, and return costs; its optional
static x86 assembly-instruction count can be weighted with the latency score or
used alone. The branch-outcome term approximates a static majority predictor
from the configured input samples; it is not a dynamic branch-predictor model.
The size term is explicitly a proxy, while the runner measures encoded object
bytes. Profile JSON is included in every native report and can be calibrated
from independent pinned runs with `examples/analyze_native_cost.py`.

On the current virtualized Intel Xeon/GCC 12.2 x86-64 host, three independent
CPU-0-pinned runs over five small control programs (15 paired run measurements)
using profile `x86-64-stack-slot-latency-v1` and `extra_params=0` produced a
Pearson correlation of 0.932 and Spearman correlation of 0.578 between model
score and median thread-CPU ns/call. The affine fit's leave-one-program-out
RMSE was 1.67 ns/call, so absolute prediction remains weak across different
program shapes. Model/native improvement direction agreed in all five pairs and
there were no median regressions across the 15 independent report pairs; speedup
ranged from about 1.06x to 5.49x. Static emitted instruction count tracked exact
object bytes closely in this small sample (Pearson 0.998), but it is not an
encoding model. Earlier unprofiled runs showed that a lower abstract score can
still regress native latency when extra search parameters or unpredictable
branches are involved. These are host- and suite-specific observations, not a
portable performance claim.

The ISA alone does not define wall-clock speed: issue width, pipelining, memory
latency, register pressure, cache behavior, frequency, branch-predictor state,
and instruction encoding can all change the ranking. Use the calibrated profile
as a target-specific proposal objective, then validate native output on the
control suite.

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
- An x86 ALU descriptor plus `X86_64CostProfile` (`ADD`, `SUB`, bitwise
  pseudo-ops, and constants). Profiles can tune opcode/branch/edge latency,
  include a sampled branch-outcome penalty, and optionally optimize static
  emitted instruction count or a weighted combination. Defaults are explicit
  profile assumptions, not universal CPU timings.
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
- A global latency model that combines local ISA critical paths, ordered guard
  checks, sampled branch-outcome estimates, and live edge transfers. The
  x86-specific profile can optionally add a static assembly-instruction proxy;
  measured time and exact object bytes remain a separate benchmark result.
- Exhaustive finite-domain equivalence checking and an optional formal-checker
  hook. Tests assemble and execute both lowered global candidates and the
  baseline x86 subset when `gcc` is available on x86-64.

Not implemented yet:

- General CFG synthesis: current row edits and inline/merge/split rewrites are
  bounded post-search neighborhoods, disabled by default, and do not provide
  arbitrary state specialization or graph construction. Roadmap stage 8 plans
  variable-size state/program synthesis under explicit hard caps, after stage 7.
- Dependency-aware incremental proof reuse: every candidate is still checked
  end-to-end by the whole-FSM verifier. The opt-in finite step cache only reuses
  exact local execution results; it skips no proof obligations. Roadmap stage 7
  plans compositional `VERIFIED` summaries, dependency invalidation, differential
  tests against the full verifier, and a conservative full-check fallback.
- Dynamic loop trip-count modeling, register-pressure/issue-width models,
  dynamic branch-predictor state, and exact instruction-encoding costs. The
  loop score charges a prefix plus one repeated cycle, not a full wall-clock
  runtime model; the x86 assembly-size proxy is only a static instruction count.
- Memory, aliasing, side effects, binary encoding, full ABI support, instruction
  scheduling, or a parser/source-language frontend. Optional SMT proofs cover
  the current pure bit-vector IR, not these missing effects.

The automaton IR is a deliberately tiny first contract, not a claim that every
program has been described. “Arbitrary ISA” is an opcode plug-in interface for
the straight-line engine and the global candidate executor. The current IR
seed lowering expects matching ALU opcodes; emission of other ISA operations
requires a target-specific backend. The built-in x86-64 backend consumes the
separate lowered `AutomatonIR` candidate.

## Next decisions to make

1. Expand the x86 control set with loops and more branch distributions, then
   cross-validate profiles across independent CPU/compiler configurations.
2. Improve the target model with register-pressure/issue-width and dynamic loop
   behavior; the current stack-slot emitter is a correctness-first backend.
3. Implement incremental verification only after proof dependencies are explicit:
   reuse `VERIFIED` summaries with sound semantic keys, invalidate their dependent
   obligations on mutation, and fall back to the full whole-FSM verifier whenever
   composition or invalidation is uncertain.
4. Expand synthesis freedom with variable-size state/program candidates under
   explicit budgets and canonicalization; see roadmap stage 8.
5. Decide how memory and side effects enter block parameters and explicit edge
   payloads; the current IR is pure register computation.
