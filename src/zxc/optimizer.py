"""Gradient-guided Metropolis search over equivalent ISA programs.

The smooth interpreter is deliberately only a proposal guide. Every state that
can be accepted by the MCMC chain passes the hard verifier first.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Callable, Sequence

from .ir import Program
from .isa import BitProbabilities, Instruction, InstructionSet
from .verify import (
    FormalChecker,
    FunctionSpec,
    VerificationStatus,
    all_inputs,
    verify,
)

CostModel = Callable[[Program, InstructionSet, int], float]


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if any(not math.isfinite(value) for value in logits):
        raise ValueError("softmax logits must be finite")
    maximum = max(logits)
    # Work with differences before dividing by temperature to avoid overflow.
    # Preserve full support (needed by independence-MH) with a tiny positive
    # floor even for very concentrated logits.
    weights = []
    for value in logits:
        difference = value - maximum
        if difference == 0.0:
            weights.append(1.0)
        elif not math.isfinite(difference) or difference <= -745.0 * temperature:
            weights.append(math.exp(-745.0))
        else:
            weights.append(math.exp(difference / temperature))
    total = sum(weights)
    return [weight / total for weight in weights]


def _masked_softmax(
    logits: Sequence[float], valid_indices: Sequence[int], temperature: float
) -> list[float]:
    result = [0.0] * len(logits)
    if not valid_indices:
        raise ValueError("no opcode is legal at this instruction slot")
    probabilities = _softmax([logits[index] for index in valid_indices], temperature)
    for index, probability in zip(valid_indices, probabilities):
        result[index] = probability
    return result


def _smooth_max(values: Sequence[float], tau: float = 0.05) -> float:
    """A differentiable approximation to max, equal to max at equal inputs."""
    if not values:
        return 0.0
    result = values[0]
    for value in values[1:]:
        difference = result - value
        result = 0.5 * (
            result + value + math.sqrt(difference * difference + tau * tau) - tau
        )
    return result


@dataclass(slots=True)
class SoftGuide:
    """Categorical logits for opcodes, operands, and outputs of a fixed DAG."""

    opcode_logits: list[list[float]]
    operand_logits: list[list[list[float]]]
    output_logits: list[list[float]]
    temperature: float = 1.0

    def _valid_opcode_indices(
        self, isa: InstructionSet, num_sources: int
    ) -> list[int]:
        # Operand positions may reuse the same register; only zero-source slots
        # rule out non-constant instructions.
        return [i for i, op in enumerate(isa.opcodes) if op.arity == 0 or num_sources > 0]

    def opcode_probabilities(
        self, slot: int, isa: InstructionSet, num_inputs: int
    ) -> list[float]:
        count = num_inputs + slot
        valid = self._valid_opcode_indices(isa, count)
        return _masked_softmax(self.opcode_logits[slot], valid, self.temperature)

    def log_probability(
        self, program: Program, isa: InstructionSet, num_inputs: int
    ) -> float:
        """Log probability under the frozen independent-proposal distribution."""
        program.validate(isa, num_inputs)
        if len(program.instructions) != len(self.opcode_logits):
            raise ValueError("program slot count does not match the guide")
        total = 0.0
        for slot, instruction in enumerate(program.instructions):
            op_index = isa.opcode_names.index(instruction.opcode)
            op_probs = self.opcode_probabilities(slot, isa, num_inputs)
            probability = op_probs[op_index]
            if probability <= 0.0:
                return -math.inf
            total += math.log(probability)

            source_count = num_inputs + slot
            for argument_index in range(isa.max_arity):
                if source_count == 0:
                    continue  # a placeholder for an unused operand of a constant
                probabilities = _softmax(
                    self.operand_logits[slot][argument_index], self.temperature
                )
                reference = instruction.operands[argument_index]
                if reference >= source_count:
                    raise ValueError(
                        f"instruction {slot} operand {reference} is outside the proposal domain"
                    )
                probability = probabilities[reference]
                if probability <= 0.0:
                    return -math.inf
                total += math.log(probability)

        register_count = num_inputs + len(program.instructions)
        for output_index, output in enumerate(program.outputs):
            if len(self.output_logits[output_index]) != register_count:
                raise ValueError("output guide does not match the program register count")
            probability = _softmax(
                self.output_logits[output_index], self.temperature
            )[output]
            if probability <= 0.0:
                return -math.inf
            total += math.log(probability)
        return total

    def sample(
        self,
        isa: InstructionSet,
        num_inputs: int,
        num_outputs: int,
        rng: random.Random,
    ) -> Program:
        instructions: list[Instruction] = []
        for slot in range(len(self.opcode_logits)):
            op_probs = self.opcode_probabilities(slot, isa, num_inputs)
            op_index = _draw(op_probs, rng)
            op = isa.opcodes[op_index]
            source_count = num_inputs + slot
            operands: list[int] = []
            for argument_index in range(isa.max_arity):
                if source_count == 0:
                    operands.append(0)
                    continue
                probabilities = _softmax(
                    self.operand_logits[slot][argument_index], self.temperature
                )
                operands.append(_draw(probabilities, rng))
            instructions.append(Instruction(op.name, tuple(operands)))

        register_count = num_inputs + len(instructions)
        outputs = []
        for output_index in range(num_outputs):
            probabilities = _softmax(
                self.output_logits[output_index], self.temperature
            )
            if len(probabilities) != register_count:
                raise ValueError("output guide does not match the requested slot count")
            outputs.append(_draw(probabilities, rng))
        program = Program(tuple(instructions), tuple(outputs))
        program.validate(isa, num_inputs)
        return program

    def _parameter_references(self):
        for row in self.opcode_logits:
            for index in range(len(row)):
                yield row, index
        for slot in self.operand_logits:
            for row in slot:
                for index in range(len(row)):
                    yield row, index
        for row in self.output_logits:
            for index in range(len(row)):
                yield row, index

    def _center_logits(self) -> None:
        """Remove softmax-invariant offsets and cap extreme finite-difference steps."""
        rows = list(self.opcode_logits)
        rows.extend(row for slot in self.operand_logits for row in slot)
        rows.extend(self.output_logits)
        for row in rows:
            if not row:
                continue
            mean = sum(row) / len(row)
            for index, value in enumerate(row):
                row[index] = max(-20.0, min(20.0, value - mean))


def initialize_guide(
    seed: Program,
    isa: InstructionSet,
    num_inputs: int,
    slots: int,
    num_outputs: int,
    *,
    prior_strength: float = 2.0,
    temperature: float = 1.0,
) -> tuple[SoftGuide, Program]:
    """Create a soft program distribution centered on a known-good seed."""
    if not math.isfinite(prior_strength) or prior_strength < 0:
        raise ValueError("prior_strength must be finite and non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    padded = seed.padded(isa, num_inputs, slots)
    # Normalize representation-only operands. They do not affect semantics, but
    # keeping them in range makes the global proposal distribution well-defined.
    normalized_instructions: list[Instruction] = []
    for slot, instruction in enumerate(padded.instructions):
        op = isa.opcode(instruction.opcode)
        source_count = num_inputs + slot
        operands = list(instruction.operands)
        for argument_index in range(op.arity, isa.max_arity):
            reference = operands[argument_index]
            if source_count == 0 or not 0 <= reference < source_count:
                operands[argument_index] = 0
        normalized_instructions.append(Instruction(instruction.opcode, tuple(operands)))
    padded = Program(tuple(normalized_instructions), padded.outputs)
    padded.validate(isa, num_inputs)
    if len(padded.outputs) != num_outputs:
        raise ValueError(
            f"seed has {len(padded.outputs)} outputs; expected {num_outputs}"
        )

    opcode_logits = [[0.0] * len(isa.opcodes) for _ in range(slots)]
    operand_logits: list[list[list[float]]] = []
    for slot in range(slots):
        source_count = num_inputs + slot
        operand_logits.append(
            [[0.0] * source_count for _ in range(isa.max_arity)]
        )

    for slot, instruction in enumerate(padded.instructions):
        op_index = isa.opcode_names.index(instruction.opcode)
        opcode_logits[slot][op_index] = prior_strength
        source_count = num_inputs + slot
        for argument_index, reference in enumerate(instruction.operands):
            if source_count and reference < source_count:
                operand_logits[slot][argument_index][reference] = prior_strength

    register_count = num_inputs + slots
    if register_count == 0:
        raise ValueError("at least one input or instruction result is required")
    output_logits = [[0.0] * register_count for _ in range(num_outputs)]
    for output_index, reference in enumerate(padded.outputs):
        output_logits[output_index][reference] = prior_strength

    return (
        SoftGuide(opcode_logits, operand_logits, output_logits, temperature),
        padded,
    )


def _soft_execute(
    guide: SoftGuide,
    isa: InstructionSet,
    num_inputs: int,
    inputs: Sequence[int],
) -> tuple[tuple[BitProbabilities, ...], float]:
    if len(inputs) != num_inputs:
        raise ValueError(f"expected {num_inputs} inputs, got {len(inputs)}")
    registers: list[BitProbabilities] = [
        tuple(float((int(value) >> bit) & 1) for bit in range(isa.width))
        for value in inputs
    ]
    ready_at = [0.0] * num_inputs

    for slot in range(len(guide.opcode_logits)):
        op_probs = guide.opcode_probabilities(slot, isa, num_inputs)
        source_count = num_inputs + slot
        soft_operands: list[BitProbabilities] = []
        source_probabilities: list[list[float]] = []
        for argument_index in range(isa.max_arity):
            logits = guide.operand_logits[slot][argument_index]
            if not source_count:
                soft_operands.append((0.0,) * isa.width)
                source_probabilities.append([])
                continue
            probabilities = _softmax(logits, guide.temperature)
            source_probabilities.append(probabilities)
            soft_operands.append(
                tuple(
                    sum(probabilities[register] * registers[register][bit]
                        for register in range(source_count))
                    for bit in range(isa.width)
                )
            )

        mixed = [0.0] * isa.width
        expected_latency = 0.0
        for op, probability in zip(isa.opcodes, op_probs):
            if probability == 0.0:
                continue
            relaxed_args = tuple(soft_operands[: op.arity])
            output = isa.smooth_apply(op.name, relaxed_args)
            for bit, value in enumerate(output):
                mixed[bit] += probability * value
            expected_latency += probability * op.latency
        registers.append(tuple(mixed))

        argument_path_times: list[float] = []
        for argument_index in range(isa.max_arity):
            use_probability = sum(
                probability
                for op, probability in zip(isa.opcodes, op_probs)
                if op.arity > argument_index
            )
            probabilities = source_probabilities[argument_index]
            if use_probability == 0.0 or not probabilities:
                argument_path_times.append(0.0)
            else:
                source_time = sum(
                    probabilities[register] * ready_at[register]
                    for register in range(source_count)
                )
                argument_path_times.append(use_probability * source_time)
        parent_time = _smooth_max([0.0, *argument_path_times])
        ready_at.append(parent_time + expected_latency)

    outputs: list[BitProbabilities] = []
    output_times: list[float] = []
    for logits in guide.output_logits:
        probabilities = _softmax(logits, guide.temperature)
        outputs.append(
            tuple(
                sum(probabilities[register] * registers[register][bit]
                    for register in range(len(registers)))
                for bit in range(isa.width)
            )
        )
        output_times.append(
            sum(probabilities[register] * ready_at[register]
                for register in range(len(ready_at)))
        )
    return tuple(outputs), _smooth_max(output_times)


def _training_inputs(
    spec: FunctionSpec,
    isa: InstructionSet,
    *,
    max_exhaustive_bits: int,
    random_cases: int,
    seed: int,
) -> list[tuple[int, ...]]:
    if spec.num_inputs * isa.width <= max_exhaustive_bits:
        return list(all_inputs(spec.num_inputs, isa.width))
    rng = random.Random(seed)
    mask = (1 << isa.width) - 1
    return [
        tuple(rng.getrandbits(isa.width) & mask for _ in range(spec.num_inputs))
        for _ in range(max(1, random_cases))
    ]


def _soft_objective(
    guide: SoftGuide,
    isa: InstructionSet,
    spec: FunctionSpec,
    examples: Sequence[Sequence[int]],
    cost_weight: float,
) -> float:
    squared_error = 0.0
    count = 0
    soft_cost: float | None = None
    for inputs in examples:
        predictions, soft_cost = _soft_execute(guide, isa, spec.num_inputs, inputs)
        expected = spec.expected(inputs, isa.width)
        for output_index, word_probabilities in enumerate(predictions):
            target = expected[output_index]
            for bit, probability in enumerate(word_probabilities):
                difference = probability - float((target >> bit) & 1)
                squared_error += difference * difference
                count += 1
    if count == 0:
        raise ValueError("smooth objective has no observed output bits")
    return squared_error / count + cost_weight * (soft_cost or 0.0)


def fit_guide(
    guide: SoftGuide,
    isa: InstructionSet,
    spec: FunctionSpec,
    *,
    steps: int = 30,
    learning_rate: float = 0.15,
    finite_difference_step: float = 1e-3,
    cost_weight: float = 0.02,
    max_training_bits: int = 8,
    random_cases: int = 96,
    seed: int = 0,
) -> tuple[float, float]:
    """Fit guide logits with a finite-difference gradient of the soft program.

    This dependency-free implementation is intended for small search graphs.
    Larger projects can replace it with reverse-mode autodiff without changing
    the hard verifier or MCMC stages.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if (
        not math.isfinite(learning_rate)
        or not math.isfinite(finite_difference_step)
        or learning_rate <= 0
        or finite_difference_step <= 0
    ):
        raise ValueError("learning rate and finite-difference step must be finite and positive")
    if not math.isfinite(cost_weight) or cost_weight < 0:
        raise ValueError("cost_weight must be finite and non-negative")
    missing = [op.name for op in isa.opcodes if op.smooth is None]
    if missing:
        raise ValueError(f"smooth surrogates are required for guide training: {missing}")

    examples = _training_inputs(
        spec,
        isa,
        max_exhaustive_bits=max_training_bits,
        random_cases=random_cases,
        seed=seed,
    )
    objective = lambda: _soft_objective(guide, isa, spec, examples, cost_weight)
    initial_loss = objective()
    best_loss = initial_loss
    references = list(guide._parameter_references())
    best_parameters = [row[index] for row, index in references]
    first_moment = [0.0] * len(references)
    second_moment = [0.0] * len(references)
    beta1, beta2 = 0.9, 0.999

    for step in range(1, steps + 1):
        gradient: list[float] = []
        for row, index in references:
            original = row[index]
            row[index] = original + finite_difference_step
            plus = objective()
            row[index] = original - finite_difference_step
            minus = objective()
            row[index] = original
            gradient.append((plus - minus) / (2.0 * finite_difference_step))

        norm = math.sqrt(sum(value * value for value in gradient))
        if norm > 10.0:
            scale = 10.0 / norm
            gradient = [value * scale for value in gradient]
        for index, value in enumerate(gradient):
            first_moment[index] = beta1 * first_moment[index] + (1.0 - beta1) * value
            second_moment[index] = beta2 * second_moment[index] + (1.0 - beta2) * value * value
            corrected_first = first_moment[index] / (1.0 - beta1**step)
            corrected_second = second_moment[index] / (1.0 - beta2**step)
            row, parameter_index = references[index]
            row[parameter_index] -= learning_rate * corrected_first / (
                math.sqrt(corrected_second) + 1e-8
            )
        guide._center_logits()
        current_loss = objective()
        if current_loss < best_loss:
            best_loss = current_loss
            best_parameters = [row[index] for row, index in references]

    for (row, index), value in zip(references, best_parameters):
        row[index] = value
    return initial_loss, best_loss


def _draw(probabilities: Sequence[float], rng: random.Random) -> int:
    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if threshold < cumulative:
            return index
    # Floating point rounding can make the cumulative sum just shy of 1.
    return max(index for index, probability in enumerate(probabilities) if probability > 0.0)


def _local_proposal(
    program: Program,
    isa: InstructionSet,
    num_inputs: int,
    rng: random.Random,
) -> Program:
    """One uniformly chosen symmetric single-coordinate mutation."""
    mutable: list[tuple[str, int, int, tuple[int, ...] | None]] = []
    for slot, instruction in enumerate(program.instructions):
        source_count = num_inputs + slot
        valid_opcodes = tuple(
            index
            for index, op in enumerate(isa.opcodes)
            if op.arity == 0 or source_count > 0
        )
        if len(valid_opcodes) > 1:
            mutable.append(("opcode", slot, 0, valid_opcodes))
        if source_count > 1:
            for argument_index in range(isa.max_arity):
                mutable.append(("operand", slot, argument_index, None))
    register_count = num_inputs + len(program.instructions)
    if register_count > 1:
        for output_index in range(len(program.outputs)):
            mutable.append(("output", output_index, 0, None))
    if not mutable:
        return program

    kind, first, second, options = rng.choice(mutable)
    instructions = list(program.instructions)
    outputs = list(program.outputs)
    if kind == "opcode":
        old = isa.opcode_names.index(instructions[first].opcode)
        replacements = [option for option in options or () if option != old]
        new_opcode = isa.opcode_names[rng.choice(replacements)]
        instructions[first] = Instruction(new_opcode, instructions[first].operands)
    elif kind == "operand":
        old_instruction = instructions[first]
        operands = list(old_instruction.operands)
        old = operands[second]
        replacement = rng.randrange(num_inputs + first - 1)
        if replacement >= old:
            replacement += 1
        operands[second] = replacement
        instructions[first] = Instruction(old_instruction.opcode, tuple(operands))
    else:
        old = outputs[first]
        replacement = rng.randrange(register_count - 1)
        if replacement >= old:
            replacement += 1
        outputs[first] = replacement
    return Program(tuple(instructions), tuple(outputs))


def _program_cost(
    program: Program,
    isa: InstructionSet,
    num_inputs: int,
    cost_model: CostModel | None,
) -> float:
    canonical = program.canonicalize(isa, num_inputs)
    value = (
        cost_model(canonical, isa, num_inputs)
        if cost_model is not None
        else isa.critical_path(canonical, num_inputs)
    )
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("cost model must return a finite, non-negative value")
    return value


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    best_program: Program
    best_cost: float
    final_program: Program
    final_cost: float
    initial_cost: float
    proposals: int
    verified_candidates: int
    accepted_moves: int
    guide_loss_before: float | None
    guide_loss_after: float | None
    candidate_verification_attempts: int = 0
    verification_attempts: int = 0
    search_time_seconds: float = 0.0
    verification_time_seconds: float = 0.0
    total_time_seconds: float = 0.0


def optimize(
    seed_program: Program,
    isa: InstructionSet,
    spec: FunctionSpec,
    *,
    max_slots: int | None = None,
    iterations: int = 500,
    temperature: float = 0.25,
    global_proposal_probability: float = 0.35,
    gradient_steps: int = 20,
    learning_rate: float = 0.15,
    cost_weight: float = 0.02,
    max_exhaustive_bits: int = 16,
    formal_checker: FormalChecker | None = None,
    cost_model: CostModel | None = None,
    seed: int = 0,
) -> OptimizationResult:
    """Optimize a fixed-width straight-line program.

    The target distribution for the MCMC phase is proportional to
    ``exp(-cost / temperature)`` over exactly equivalent programs.  It mixes a
    symmetric local mutation kernel with an independence kernel sampled from a
    *frozen* gradient-fitted guide; the latter uses the full Metropolis-Hastings
    proposal correction.
    """
    started_at = time.perf_counter()
    if iterations < 0 or gradient_steps < 0:
        raise ValueError("iteration counts must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("MCMC temperature must be finite and positive")
    if not math.isfinite(global_proposal_probability) or not 0.0 <= global_proposal_probability <= 1.0:
        raise ValueError("global_proposal_probability must be between 0 and 1")
    if max_slots is None:
        max_slots = len(seed_program.instructions)
    if max_slots < len(seed_program.instructions):
        raise ValueError("max_slots cannot be smaller than the seed program")

    guide, initial = initialize_guide(
        seed_program,
        isa,
        spec.num_inputs,
        max_slots,
        spec.num_outputs,
    )
    verification_started_at = time.perf_counter()
    initial_verification = verify(
        initial,
        isa,
        spec,
        max_exhaustive_bits=max_exhaustive_bits,
        formal_checker=formal_checker,
    )
    verification_time_seconds = time.perf_counter() - verification_started_at
    verification_attempts = 1
    candidate_verification_attempts = 0
    if initial_verification.status is not VerificationStatus.VERIFIED:
        raise ValueError(
            "seed program must be proven equivalent before optimization; "
            f"verification status: {initial_verification.status.value} "
            f"({initial_verification.detail})"
        )
    if gradient_steps:
        guide_loss_before, guide_loss_after = fit_guide(
            guide,
            isa,
            spec,
            steps=gradient_steps,
            learning_rate=learning_rate,
            cost_weight=cost_weight,
            seed=seed,
        )
    elif all(op.smooth is not None for op in isa.opcodes):
        examples = _training_inputs(
            spec,
            isa,
            max_exhaustive_bits=8,
            random_cases=96,
            seed=seed,
        )
        guide_loss_before = guide_loss_after = _soft_objective(
            guide, isa, spec, examples, cost_weight
        )
    else:
        guide_loss_before = guide_loss_after = None

    initial_cost = _program_cost(initial, isa, spec.num_inputs, cost_model)
    current = initial
    current_cost = initial_cost
    best = initial.canonicalize(isa, spec.num_inputs)
    best_cost = initial_cost
    rng = random.Random(seed)
    accepted_moves = 0
    verified_candidates = 0
    proposals = 0

    for _ in range(iterations):
        use_global = rng.random() < global_proposal_probability
        if use_global:
            candidate = guide.sample(isa, spec.num_inputs, spec.num_outputs, rng)
        else:
            candidate = _local_proposal(current, isa, spec.num_inputs, rng)
        proposals += 1
        if candidate == current:
            continue

        verification_started_at = time.perf_counter()
        result = verify(
            candidate,
            isa,
            spec,
            max_exhaustive_bits=max_exhaustive_bits,
            formal_checker=formal_checker,
            seed=seed,
        )
        verification_time_seconds += time.perf_counter() - verification_started_at
        verification_attempts += 1
        candidate_verification_attempts += 1
        if result.status is not VerificationStatus.VERIFIED:
            continue
        verified_candidates += 1
        candidate_cost = _program_cost(candidate, isa, spec.num_inputs, cost_model)
        canonical = candidate.canonicalize(isa, spec.num_inputs)
        if candidate_cost < best_cost:
            best = canonical
            best_cost = candidate_cost

        log_acceptance = -(candidate_cost - current_cost) / temperature
        if use_global:
            # Independence Metropolis-Hastings correction: q(current)/q(candidate).
            log_acceptance += guide.log_probability(current, isa, spec.num_inputs)
            log_acceptance -= guide.log_probability(candidate, isa, spec.num_inputs)
        if log_acceptance >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_acceptance:
            current = candidate
            current_cost = candidate_cost
            accepted_moves += 1

    total_time_seconds = time.perf_counter() - started_at
    return OptimizationResult(
        best_program=best,
        best_cost=best_cost,
        final_program=current.canonicalize(isa, spec.num_inputs),
        final_cost=current_cost,
        initial_cost=initial_cost,
        proposals=proposals,
        verified_candidates=verified_candidates,
        accepted_moves=accepted_moves,
        guide_loss_before=guide_loss_before,
        guide_loss_after=guide_loss_after,
        candidate_verification_attempts=candidate_verification_attempts,
        verification_attempts=verification_attempts,
        search_time_seconds=max(0.0, total_time_seconds - verification_time_seconds),
        verification_time_seconds=verification_time_seconds,
        total_time_seconds=total_time_seconds,
    )
