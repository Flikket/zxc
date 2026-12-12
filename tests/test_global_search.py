import ctypes
from dataclasses import replace
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from zxc import (
    AutomatonIR,
    AutomatonState,
    Condition,
    ExecutionLimitError,
    GlobalCostModel,
    GlobalSearchResult,
    GlobalSearchStep,
    Immediate,
    InputValue,
    IRInstruction,
    InstructionSet,
    MachineAutomaton,
    MachineState,
    MiniISA,
    Opcode,
    Register,
    Transition,
    X86_64Subset,
    machine_to_automaton_ir,
    mini_bitvector_isa,
    optimize_automaton_global,
    verify_automaton_candidate,
)
from zxc.global_machine import _ProductTraceCache
from zxc.global_search import (
    _apply_coordinate,
    _candidate_cost,
    _mutation_coordinates,
)
from zxc.ir import Program
from zxc.verify import VerificationStatus, all_inputs


def _guarded_identity_ir() -> AutomatonIR:
    return AutomatonIR(
        width=2,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "entry",
                1,
                1,
                (),
                (
                    Transition(
                        None,
                        Condition("EQ", Register(0), Immediate(0)),
                        (Register(0),),
                    ),
                    Transition(
                        None,
                        Condition("EQ", Register(0), Immediate(1)),
                        (Register(0),),
                    ),
                    Transition(None, arguments=(Register(0),)),
                ),
            ),
        ),
        initial_state="entry",
    )


def _two_state_identity_fsm():
    isa = mini_bitvector_isa(1)
    ir = AutomatonIR(
        width=1,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "entry", 1, 1, (), (Transition("worker", arguments=(Register(0),)),)
            ),
            AutomatonState("worker", 1, 1, (), (Transition(None, arguments=(Register(0),)),)),
        ),
        initial_state="entry",
    )
    entry = MachineState(
        "entry",
        1,
        1,
        Program((), (0,)),
        (Transition("worker", arguments=(Register(0),)),),
    )
    worker = MachineState(
        "worker",
        1,
        1,
        Program((), (0,)),
        (Transition(None, arguments=(Register(0),)),),
    )
    candidate = MachineAutomaton(
        width=1,
        num_inputs=1,
        num_outputs=1,
        states=(entry, worker),
        initial_state="entry",
        entry_arguments=(InputValue(0),),
    )
    return ir, isa, candidate, entry, worker


def _branching_identity_fsm():
    isa = mini_bitvector_isa(1)
    entry_ir = AutomatonState(
        "entry",
        1,
        1,
        (),
        (
            Transition(
                "left",
                Condition("EQ", Register(0), Immediate(0)),
                (Register(0),),
            ),
            Transition("right", arguments=(Register(0),)),
        ),
    )
    ir = AutomatonIR(
        width=1,
        num_inputs=1,
        num_outputs=1,
        states=(
            entry_ir,
            AutomatonState("left", 1, 1, (), (Transition(None, arguments=(Register(0),)),)),
            AutomatonState("right", 1, 1, (), (Transition(None, arguments=(Register(0),)),)),
        ),
        initial_state="entry",
    )
    entry = MachineState(
        "entry",
        1,
        1,
        Program((), (0,)),
        (
            Transition(
                "left",
                Condition("EQ", Register(0), Immediate(0)),
                (Register(0),),
            ),
            Transition("right", arguments=(Register(0),)),
        ),
    )
    left = MachineState(
        "left", 1, 1, Program((), (0,)), (Transition(None, arguments=(Register(0),)),)
    )
    right = MachineState(
        "right", 1, 1, Program((), (0,)), (Transition(None, arguments=(Register(0),)),)
    )
    candidate = MachineAutomaton(
        width=1,
        num_inputs=1,
        num_outputs=1,
        states=(entry, left, right),
        initial_state="entry",
        entry_arguments=(InputValue(0),),
    )
    return ir, isa, candidate, entry, left, right


def _conditional_constant_return_ir(width: int = 2, num_outputs: int = 1) -> AutomatonIR:
    constant_payload = tuple(Immediate(index) for index in range(num_outputs))
    default_payload = (Register(0),) + (Immediate(0),) * (num_outputs - 1)
    return AutomatonIR(
        width=width,
        num_inputs=1,
        num_outputs=num_outputs,
        states=(
            AutomatonState(
                "entry",
                1,
                1,
                (),
                (
                    Transition(
                        None,
                        Condition("EQ", Register(0), Immediate(0)),
                        constant_payload,
                    ),
                    Transition(None, arguments=default_payload),
                ),
            ),
        ),
        initial_state="entry",
    )


def _constant_argument_shared_state_ir(width: int = 2) -> AutomatonIR:
    return AutomatonIR(
        width=width,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "entry",
                1,
                1,
                (),
                (
                    Transition(
                        "worker",
                        Condition("EQ", Register(0), Immediate(0)),
                        (Immediate(1), Immediate(2)),
                    ),
                    Transition(
                        "worker",
                        arguments=(Register(0), Immediate(0)),
                    ),
                ),
            ),
            AutomatonState(
                "worker",
                2,
                3,
                (IRInstruction("ADD", 2, (Register(0), Register(1))),),
                (
                    Transition(
                        None,
                        Condition("EQ", Register(0), Immediate(0)),
                        (Register(2),),
                    ),
                    Transition(None, arguments=(Register(2),)),
                ),
            ),
        ),
        initial_state="entry",
    )


def _inter_block_sum_ir() -> AutomatonIR:
    return AutomatonIR(
        width=4,
        num_inputs=2,
        num_outputs=1,
        states=(
            AutomatonState(
                "producer",
                2,
                3,
                (IRInstruction("ADD", 2, (Register(0), Register(1))),),
                (Transition("consumer", arguments=(Register(0), Register(1))),),
            ),
            AutomatonState(
                "consumer",
                2,
                3,
                (IRInstruction("ADD", 2, (Register(0), Register(1))),),
                (Transition(None, arguments=(Register(2),)),),
            ),
        ),
        initial_state="producer",
    )


def _forward_producer_sum(result):
    producer, consumer = result.best_machine.states

    # Each transition operand indexes the block's output vector. The identity
    # output map in this seed places the ADD result at slot num_params.
    sum_output = producer.program.outputs.index(producer.num_params)
    producer_arguments = list(producer.transitions[0].arguments)
    producer_arguments[2] = Register(sum_output)
    producer = replace(
        producer,
        transitions=(
            Transition("consumer", arguments=tuple(producer_arguments)),
        ),
    )

    # The consumer's first search-only parameter is immediately after its two
    # source parameters. Return that incoming value instead of recomputing ADD.
    forwarded_parameter_output = consumer.program.outputs.index(
        consumer.base_num_params
    )
    consumer = replace(
        consumer,
        transitions=(
            Transition(None, arguments=(Register(forwarded_parameter_output),)),
        ),
    )
    return replace(result.best_machine, states=(producer, consumer))


class GlobalMachineSearchTests(unittest.TestCase):
    def test_successful_input_trace_cache_reuses_and_invalidates_dependencies(self):
        ir, isa, candidate, entry, worker = _two_state_identity_fsm()
        cache = _ProductTraceCache(
            ir,
            isa,
            cache_steps=False,
            cache_traces=True,
        )

        first = verify_automaton_candidate(
            ir,
            candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        self.assertIs(first.status, VerificationStatus.VERIFIED)
        self.assertEqual(first.checked_inputs, 2)
        self.assertEqual(cache.trace_entries, 2)
        self.assertEqual(cache.trace_hits, 0)

        reused = verify_automaton_candidate(
            ir,
            candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        self.assertIs(reused.status, VerificationStatus.VERIFIED)
        self.assertEqual(reused.checked_inputs, 2)
        self.assertEqual(cache.trace_hits, 2)

        replacement_worker = replace(worker)
        changed_identity = replace(candidate, states=(entry, replacement_worker))
        invalidated = verify_automaton_candidate(
            ir,
            changed_identity,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        self.assertIs(invalidated.status, VerificationStatus.VERIFIED)
        self.assertEqual(invalidated.checked_inputs, 2)
        self.assertEqual(cache.trace_invalidations, 2)
        self.assertEqual(cache.trace_entries, 2)
        full = verify_automaton_candidate(
            ir,
            changed_identity,
            isa,
            max_exhaustive_bits=1,
        )
        self.assertEqual(invalidated.status, full.status)
        self.assertEqual(invalidated.checked_inputs, full.checked_inputs)

        bad_worker = replace(
            worker,
            transitions=(Transition(None, arguments=(Immediate(1),)),),
        )
        refuted_candidate = replace(candidate, states=(entry, bad_worker))
        before_entries = cache.trace_entries
        refuted = verify_automaton_candidate(
            ir,
            refuted_candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        uncached_refutation = verify_automaton_candidate(
            ir,
            refuted_candidate,
            isa,
            max_exhaustive_bits=1,
        )
        self.assertIs(refuted.status, VerificationStatus.REFUTED)
        self.assertEqual(refuted.status, uncached_refutation.status)
        self.assertEqual(refuted.counterexample, uncached_refutation.counterexample)
        self.assertEqual(cache.trace_invalidations, 3)
        self.assertEqual(cache.trace_entries, before_entries - 1)

        misses_before_repeat = cache.trace_misses
        repeated_refutation = verify_automaton_candidate(
            ir,
            refuted_candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        self.assertIs(repeated_refutation.status, VerificationStatus.REFUTED)
        self.assertEqual(cache.trace_entries, before_entries - 1)
        self.assertEqual(cache.trace_misses, misses_before_repeat + 1)

    def test_trace_cache_reuses_inputs_independent_of_changed_state(self):
        ir, isa, candidate, entry, left, right = _branching_identity_fsm()
        cache = _ProductTraceCache(
            ir,
            isa,
            cache_steps=False,
            cache_traces=True,
        )
        first = verify_automaton_candidate(
            ir,
            candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        self.assertIs(first.status, VerificationStatus.VERIFIED)
        self.assertEqual(cache.trace_entries, 2)

        changed_left = replace(left)
        changed_candidate = replace(candidate, states=(entry, changed_left, right))
        second = verify_automaton_candidate(
            ir,
            changed_candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        self.assertIs(second.status, VerificationStatus.VERIFIED)
        self.assertEqual(second.checked_inputs, 2)
        self.assertEqual(cache.trace_invalidations, 1)
        self.assertEqual(cache.trace_hits, 1)
        self.assertEqual(cache.trace_entries, 2)
        full = verify_automaton_candidate(
            ir,
            changed_candidate,
            isa,
            max_exhaustive_bits=1,
        )
        self.assertEqual(second.status, full.status)
        self.assertEqual(second.checked_inputs, full.checked_inputs)

    def test_trace_cache_binding_mismatch_falls_back_to_full_verifier(self):
        ir, isa, candidate, _entry, _worker = _two_state_identity_fsm()
        cache = _ProductTraceCache(
            ir,
            isa,
            cache_steps=False,
            cache_traces=True,
        )
        detached_reference = replace(ir)
        result = verify_automaton_candidate(
            detached_reference,
            candidate,
            isa,
            max_exhaustive_bits=1,
            _step_cache=cache,
        )
        full = verify_automaton_candidate(
            detached_reference,
            candidate,
            isa,
            max_exhaustive_bits=1,
        )
        self.assertIs(result.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.status, full.status)
        self.assertEqual(result.checked_inputs, full.checked_inputs)
        self.assertEqual(cache.trace_entries, 0)
        self.assertEqual(cache.trace_misses, 0)

    def test_unknown_input_traces_are_never_cached_as_success(self):
        ir, isa, candidate, _entry, _worker = _two_state_identity_fsm()
        cache = _ProductTraceCache(
            ir,
            isa,
            cache_steps=False,
            cache_traces=True,
        )
        unknown = verify_automaton_candidate(
            ir,
            candidate,
            isa,
            max_exhaustive_bits=1,
            max_product_states=1,
            _step_cache=cache,
        )
        self.assertIs(unknown.status, VerificationStatus.UNKNOWN)
        self.assertEqual(cache.trace_entries, 0)
        self.assertEqual(cache.trace_hits, 0)

        verified = verify_automaton_candidate(
            ir,
            candidate,
            isa,
            max_exhaustive_bits=1,
            max_product_states=10,
            _step_cache=cache,
        )
        self.assertIs(verified.status, VerificationStatus.VERIFIED)
        self.assertEqual(verified.checked_inputs, 2)
        self.assertEqual(cache.trace_entries, 2)

    def test_seed_lowering_preserves_entry_map_guards_edges_and_outputs(self):
        ir = AutomatonIR(
            width=3,
            num_inputs=2,
            num_outputs=2,
            states=(
                AutomatonState(
                    "entry",
                    2,
                    4,
                    (
                        IRInstruction("ADD", 2, (Register(0), Immediate(3))),
                        IRInstruction("XOR", 3, (Register(1), Register(2))),
                    ),
                    (
                        Transition(
                            "copy",
                            Condition("EQ", Register(2), Immediate(3)),
                            (Register(3), Register(2)),
                        ),
                        Transition("combine", arguments=(Register(0), Register(3))),
                    ),
                ),
                AutomatonState(
                    "copy",
                    2,
                    2,
                    (),
                    (Transition(None, arguments=(Register(0), Register(1))),),
                ),
                AutomatonState(
                    "combine",
                    2,
                    3,
                    (IRInstruction("ADD", 2, (Register(0), Register(1))),),
                    (Transition(None, arguments=(Register(2), Register(1))),),
                ),
            ),
            initial_state="entry",
            entry_arguments=(InputValue(1), Immediate(2)),
        )
        original = ir

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(3),
            iterations=0,
            gradient_steps=0,
        )
        self.assertIsInstance(result, GlobalSearchResult)
        lowered_ir = result.to_automaton_ir()
        mini_code = MiniISA(3).lower_naive(lowered_ir)

        self.assertIs(ir, original)
        self.assertEqual(result.proposals, 0)
        self.assertEqual(result.best_machine.num_inputs, ir.num_inputs)
        self.assertEqual(result.best_machine.num_outputs, ir.num_outputs)
        self.assertEqual(result.best_machine.states[0].base_num_params, 2)
        self.assertEqual(result.best_machine.states[0].num_params, 3)
        self.assertEqual(lowered_ir.entry_arguments[-1], Immediate(0))

        for left in range(8):
            for right in range(8):
                inputs = (left, right)
                expected = ir.execute(inputs)
                self.assertEqual(result.best_machine.execute(result.isa, inputs), expected)
                self.assertEqual(lowered_ir.execute(inputs), expected)
                self.assertEqual(mini_code.execute(inputs), expected)

    def test_edge_payload_mutation_reuses_another_blocks_isa_value(self):
        ir = _inter_block_sum_ir()
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(4),
            iterations=0,
            gradient_steps=0,
        )
        candidate = _forward_producer_sum(result)
        candidate.validate(result.isa)

        proof = verify_automaton_candidate(
            ir,
            candidate,
            result.isa,
            max_exhaustive_bits=8,
        )
        self.assertIs(proof.status, VerificationStatus.VERIFIED)
        self.assertEqual(proof.checked_inputs, 256)

        producer, consumer = result.best_machine.states
        wrong_arguments = list(producer.transitions[0].arguments)
        wrong_arguments[0] = Immediate(0)
        wrong_producer = replace(
            producer,
            transitions=(
                Transition("consumer", arguments=tuple(wrong_arguments)),
            ),
        )
        wrong_candidate = replace(
            result.best_machine,
            states=(wrong_producer, consumer),
        )
        counterexample = verify_automaton_candidate(
            ir,
            wrong_candidate,
            result.isa,
            max_exhaustive_bits=8,
        )
        self.assertIs(counterexample.status, VerificationStatus.REFUTED)
        self.assertIsNotNone(counterexample.counterexample)

        examples = tuple(all_inputs(ir.num_inputs, ir.width))
        reused_cost = _candidate_cost(
            candidate, result.isa, examples, GlobalCostModel()
        )
        self.assertLess(reused_cost, result.initial_cost)

        candidate_ir = machine_to_automaton_ir(candidate, result.isa)
        mini_code = MiniISA(4).lower_naive(candidate_ir)
        for left in range(16):
            for right in range(16):
                expected = ir.execute((left, right))
                self.assertEqual(candidate.execute(result.isa, (left, right)), expected)
                self.assertEqual(candidate_ir.execute((left, right)), expected)
                self.assertEqual(mini_code.execute((left, right)), expected)

    def test_mcmc_uses_smooth_block_guides_and_returns_verified_machine(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    2,
                    3,
                    (IRInstruction("XOR", 2, (Register(0), Register(1))),),
                    (Transition(None, arguments=(Register(2),)),),
                ),
            ),
            initial_state="entry",
        )

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(2),
            iterations=8,
            gradient_steps=1,
            seed=3,
        )

        self.assertEqual(result.proposals, 8)
        self.assertIsNotNone(result.guide_loss_before)
        self.assertIsNotNone(result.guide_loss_after)
        self.assertLessEqual(result.guide_loss_after, result.guide_loss_before)
        self.assertLessEqual(result.best_cost, result.initial_cost)
        for left in range(4):
            for right in range(4):
                inputs = (left, right)
                self.assertEqual(
                    result.best_machine.execute(result.isa, inputs),
                    ir.execute(inputs),
                )
                self.assertEqual(
                    result.final_machine.execute(result.isa, inputs),
                    ir.execute(inputs),
                )

    def test_step_callback_reports_each_proposal_and_its_field_diff(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    2,
                    3,
                    (IRInstruction("XOR", 2, (Register(0), Register(1))),),
                    (Transition(None, arguments=(Register(2),)),),
                ),
            ),
            initial_state="entry",
        )
        events: list[GlobalSearchStep] = []
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(2),
            iterations=24,
            gradient_steps=0,
            global_proposal_probability=0.0,
            seed=5,
            on_step=events.append,
        )

        self.assertEqual(len(events), 24)
        self.assertEqual([event.iteration for event in events], list(range(1, 25)))
        self.assertTrue(all(event.proposal_kind == "local" for event in events))
        self.assertTrue(any(event.changes for event in events))
        self.assertTrue(all(event.candidate_machine.states for event in events))
        self.assertTrue(
            all(
                event.outcome in {
                    "no-op",
                    "invalid",
                    "refuted",
                    "unknown",
                    "over-budget",
                    "accepted",
                    "rejected",
                }
                for event in events
            )
        )
        self.assertEqual(result.proposals, len(events))

    def test_temperature_schedules_are_reported_per_proposal(self):
        ir = _inter_block_sum_ir()
        events: list[GlobalSearchStep] = []
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=4,
            gradient_steps=0,
            temperature=0.4,
            temperature_schedule="geometric",
            final_temperature=0.1,
            global_proposal_probability=0.0,
            max_exhaustive_bits=8,
            max_cost_exhaustive_bits=8,
            seed=11,
            on_step=events.append,
        )
        self.assertEqual(result.proposals, 4)
        self.assertEqual(len(events), 4)
        self.assertAlmostEqual(events[0].temperature or 0.0, 0.4)
        self.assertAlmostEqual(events[1].temperature or 0.0, 0.4 ** (2 / 3) * 0.1 ** (1 / 3))
        self.assertAlmostEqual(events[2].temperature or 0.0, 0.4 ** (1 / 3) * 0.1 ** (2 / 3))
        self.assertAlmostEqual(events[3].temperature or 0.0, 0.1)

        constant_events: list[GlobalSearchStep] = []
        optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=2,
            gradient_steps=0,
            temperature=0.3,
            temperature_schedule="constant",
            max_exhaustive_bits=8,
            max_cost_exhaustive_bits=8,
            seed=11,
            on_step=constant_events.append,
        )
        self.assertEqual([event.temperature for event in constant_events], [0.3, 0.3])

        linear_events: list[GlobalSearchStep] = []
        optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=3,
            gradient_steps=0,
            temperature=0.4,
            temperature_schedule="linear",
            final_temperature=0.1,
            max_exhaustive_bits=8,
            max_cost_exhaustive_bits=8,
            seed=11,
            on_step=linear_events.append,
        )
        self.assertEqual(
            [event.temperature for event in linear_events], [0.4, 0.25, 0.1]
        )

    def test_invalid_temperature_schedule_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "temperature_schedule"):
            optimize_automaton_global(
                _inter_block_sum_ir(),
                mini_bitvector_isa(4),
                iterations=0,
                gradient_steps=0,
                temperature_schedule="cyclic",
            )

    def test_mcmc_can_improve_whole_fsm_with_mutable_edge_values(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "producer",
                    1,
                    2,
                    (IRInstruction("ADD", 1, (Register(0), Immediate(0))),),
                    (
                        Transition(
                            "consumer",
                            Condition("EQ", Register(1), Register(1)),
                            (Register(0),),
                        ),
                        Transition("consumer", arguments=(Register(0),)),
                    ),
                ),
                AutomatonState(
                    "consumer",
                    1,
                    2,
                    (IRInstruction("ADD", 1, (Register(0), Immediate(0))),),
                    (Transition(None, arguments=(Register(1),)),),
                ),
            ),
            initial_state="producer",
        )

        best_events: list[GlobalSearchStep] = []
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(2),
            extra_params=1,
            iterations=100,
            gradient_steps=0,
            global_proposal_probability=0.0,
            max_exhaustive_bits=2,
            seed=0,
            on_best=best_events.append,
        )

        self.assertLess(result.best_cost, result.initial_cost)
        self.assertTrue(best_events)
        self.assertTrue(all(event.is_new_best for event in best_events))
        self.assertTrue(
            all(event.verification.status is VerificationStatus.VERIFIED for event in best_events)
        )
        self.assertGreater(result.candidate_verification_attempts, 0)
        self.assertAlmostEqual(
            result.candidate_proof_fraction,
            result.verified_candidates / result.candidate_verification_attempts,
        )
        self.assertEqual(
            result.verification_attempts,
            result.candidate_verification_attempts
            + 1
            + int(result.simplification_verification is not None)
            + result.cfg_shape_verification_attempts
            + result.state_transform_verification_attempts,
        )
        self.assertGreaterEqual(result.search_time_seconds, 0.0)
        self.assertGreaterEqual(result.verification_time_seconds, 0.0)
        self.assertGreaterEqual(
            result.total_time_seconds,
            result.search_time_seconds + result.verification_time_seconds,
        )
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertNotEqual(
            result.best_machine.states[0].transitions[0].arguments,
            (Register(0), Immediate(0)),
        )
        for value in range(4):
            self.assertEqual(
                result.best_machine.execute(result.isa, (value,)),
                ir.execute((value,)),
            )

    def test_custom_isa_can_search_without_smooth_surrogates(self):
        isa = InstructionSet(
            2,
            (Opcode("XOR", 2, lambda left, right: left ^ right, None, latency=0.5),),
        )
        ir = AutomatonIR(
            width=2,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    2,
                    3,
                    (IRInstruction("XOR", 2, (Register(0), Register(1))),),
                    (Transition(None, arguments=(Register(2),)),),
                ),
            ),
            initial_state="entry",
        )

        result = optimize_automaton_global(
            ir,
            isa,
            iterations=0,
            gradient_steps=0,
            cache_finite_verification_steps=True,
            cache_finite_verification_traces=True,
        )
        self.assertFalse(result.verification_step_cache_enabled)
        self.assertFalse(result.verification_trace_cache_enabled)
        self.assertEqual(result.verification_step_cache_hits, 0)
        self.assertEqual(result.verification_trace_cache_hits, 0)
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertIsNone(result.guide_loss_before)
        self.assertEqual(result.best_cost, 0.5)
        for left in range(4):
            for right in range(4):
                self.assertEqual(
                    result.best_machine.execute(result.isa, (left, right)),
                    ir.execute((left, right)),
                )

        trusted_isa = InstructionSet(
            2,
            (Opcode("XOR", 2, lambda left, right: left ^ right, None, latency=0.5),),
            cacheable_exact_semantics=True,
        )
        trusted = optimize_automaton_global(
            ir,
            trusted_isa,
            iterations=0,
            gradient_steps=0,
            cache_finite_verification_traces=True,
        )
        self.assertTrue(trusted.verification_trace_cache_enabled)
        self.assertIs(trusted.best_verification.status, VerificationStatus.VERIFIED)

    def test_default_cost_uses_external_values_through_entry_mapping(self):
        isa = mini_bitvector_isa(2)
        entry = MachineState(
            "entry",
            base_num_params=1,
            num_params=1,
            program=Program((), (0,)),
            transitions=(
                Transition(
                    "fast",
                    Condition("EQ", Register(0), Immediate(0)),
                    (Immediate(0),),
                ),
                Transition("slow", arguments=(Immediate(0),)),
            ),
        )
        fast = MachineState(
            "fast",
            base_num_params=1,
            num_params=1,
            program=Program((), (0,)),
            transitions=(Transition(None, arguments=(Immediate(0),)),),
        )
        slow = MachineState(
            "slow",
            base_num_params=1,
            num_params=1,
            program=Program((isa.make_instruction("ADD", 0, 0),), (1,)),
            transitions=(Transition(None, arguments=(Register(0),)),),
        )
        machine = MachineAutomaton(
            width=2,
            num_inputs=2,
            num_outputs=1,
            states=(entry, fast, slow),
            initial_state="entry",
            entry_arguments=(InputValue(1),),
        )
        machine.validate(isa)

        cost = _candidate_cost(
            machine,
            isa,
            tuple(all_inputs(2, 2)),
            GlobalCostModel(
                edge_argument_latency=0.0,
                branch_latency=0.25,
                return_value_latency=0.0,
            ),
        )
        # The mapped second input selects the fast route only when its two-bit
        # value is zero; using the InputValue index itself would always take the
        # slow route and produce 1.25 instead.
        self.assertAlmostEqual(cost, 1.0)

    def test_target_retarget_can_skip_work_or_return_early_under_proof_gate(self):
        width = 4
        slow_instructions = []
        current = Register(0)
        for _ in range(8):
            add_dst = 1 + len(slow_instructions)
            slow_instructions.append(
                IRInstruction("ADD", add_dst, (current, Immediate(3)))
            )
            sub_dst = add_dst + 1
            slow_instructions.append(
                IRInstruction("SUB", sub_dst, (Register(add_dst), Immediate(3)))
            )
            current = Register(sub_dst)

        ir = AutomatonIR(
            width=width,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (Transition("slow", arguments=(Register(0),)),),
                ),
                AutomatonState(
                    "slow",
                    1,
                    1 + len(slow_instructions),
                    tuple(slow_instructions),
                    (Transition(None, arguments=(current,)),),
                ),
                AutomatonState(
                    "fast",
                    1,
                    1,
                    (),
                    (Transition(None, arguments=(Register(0),)),),
                ),
            ),
            initial_state="entry",
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            max_exhaustive_bits=4,
            max_cost_exhaustive_bits=4,
        )
        initial = result.best_machine
        coordinates = _mutation_coordinates(initial, result.isa, ())
        target_coordinate = next(
            coordinate
            for coordinate in coordinates
            if coordinate.kind == "edge_target"
            and coordinate.state_index == 0
            and coordinate.edge_index == 0
        )
        self.assertIn("fast", target_coordinate.domain)
        self.assertIn(None, target_coordinate.domain)

        retargeted = _apply_coordinate(initial, target_coordinate, "fast")
        early_return = _apply_coordinate(initial, target_coordinate, None)
        isa = result.isa
        original_state_count = len(initial.states)
        original_row_counts = tuple(len(state.transitions) for state in initial.states)
        examples = tuple(all_inputs(1, width))

        for candidate in (retargeted, early_return):
            candidate.validate(isa)
            proof = verify_automaton_candidate(
                ir,
                candidate,
                isa,
                max_exhaustive_bits=4,
            )
            self.assertIs(proof.status, VerificationStatus.VERIFIED)
            self.assertEqual(len(candidate.states), original_state_count)
            self.assertEqual(
                tuple(len(state.transitions) for state in candidate.states),
                original_row_counts,
            )
            for values in examples:
                self.assertEqual(candidate.execute(isa, values), ir.execute(values))

        retargeted_cost = _candidate_cost(
            retargeted, isa, examples, GlobalCostModel()
        )
        early_return_cost = _candidate_cost(
            early_return, isa, examples, GlobalCostModel()
        )
        self.assertLess(retargeted_cost, result.initial_cost)
        self.assertLess(early_return_cost, retargeted_cost)

    def test_cfg_simplification_proves_and_removes_impossible_branch_and_state(self):
        ir = AutomatonIR(
            width=4,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    2,
                    (IRInstruction("ADD", 1, (Register(0), Immediate(0))),),
                    (Transition("dispatch", arguments=(Register(1),)),),
                ),
                AutomatonState(
                    "dispatch",
                    1,
                    1,
                    (),
                    (
                        Transition(
                            "dead",
                            Condition("EQ", Register(0), Immediate(1)),
                            (Register(0),),
                        ),
                        Transition("live", arguments=(Register(0),)),
                    ),
                ),
                AutomatonState(
                    "dead", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
                AutomatonState(
                    "live", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
            ),
            initial_state="entry",
            entry_arguments=(Immediate(0),),
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            max_exhaustive_bits=4,
            max_cost_exhaustive_bits=4,
            cache_finite_verification_steps=True,
            cache_finite_verification_traces=True,
        )

        self.assertTrue(result.cfg_simplification_applied)
        self.assertTrue(result.verification_step_cache_enabled)
        self.assertGreater(result.verification_step_cache_hits, 0)
        self.assertGreater(result.verification_step_cache_misses, 0)
        self.assertGreater(result.verification_step_cache_entries, 0)
        self.assertTrue(result.verification_trace_cache_enabled)
        self.assertGreater(result.verification_trace_cache_invalidations, 0)
        self.assertEqual(result.states_removed, 1)
        self.assertEqual(result.transition_rows_removed, 2)
        self.assertEqual(result.guards_removed, 1)
        self.assertIs(
            result.simplification_verification.status,
            VerificationStatus.VERIFIED,
        )
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        full_verification = verify_automaton_candidate(
            ir,
            result.best_machine,
            result.isa,
            max_exhaustive_bits=4,
        )
        self.assertEqual(full_verification.status, result.best_verification.status)
        self.assertEqual(
            full_verification.checked_inputs,
            result.best_verification.checked_inputs,
        )
        self.assertEqual(
            tuple(state.name for state in result.best_machine.states),
            ("entry", "dispatch", "live"),
        )
        self.assertEqual(
            tuple(len(state.transitions) for state in result.best_machine.states),
            (1, 1, 1),
        )
        self.assertEqual(result.verification_attempts, 2)
        for input_value in range(1 << ir.width):
            self.assertEqual(result.best_machine.execute(result.isa, (input_value,)), (0,))
            self.assertEqual(ir.execute((input_value,)), (0,))

        unchanged = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            max_exhaustive_bits=4,
            max_cost_exhaustive_bits=4,
        )
        self.assertFalse(unchanged.cfg_simplification_applied)
        self.assertEqual(len(unchanged.best_machine.states), 4)
        self.assertIsNone(unchanged.simplification_verification)
        self.assertFalse(unchanged.verification_step_cache_enabled)
        self.assertEqual(unchanged.verification_step_cache_hits, 0)
        self.assertEqual(unchanged.verification_step_cache_misses, 0)

    def test_cfg_simplification_is_rejected_without_whole_fsm_proof(self):
        ir = AutomatonIR(
            width=64,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (
                        Transition(
                            "left",
                            Condition("EQ", Register(0), Register(0)),
                            (Register(0),),
                        ),
                        Transition("right", arguments=(Register(0),)),
                    ),
                ),
                AutomatonState(
                    "left", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
                AutomatonState(
                    "right", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
            ),
            initial_state="entry",
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            max_exhaustive_bits=0,
            random_trials=4,
        )

        self.assertIs(
            result.simplification_verification.status,
            VerificationStatus.UNKNOWN,
        )
        self.assertFalse(result.cfg_simplification_applied)
        self.assertEqual(result.states_removed, 0)
        self.assertEqual(result.transition_rows_removed, 0)
        self.assertEqual(len(result.best_machine.states), 3)
        self.assertEqual(len(result.best_machine.states[0].transitions), 2)

    def test_transition_table_search_adds_proved_fast_return_row(self):
        instructions: list[IRInstruction] = []
        current = Register(0)
        for _ in range(4):
            add_dst = len(instructions) + 1
            instructions.append(
                IRInstruction("ADD", add_dst, (current, Immediate(3)))
            )
            sub_dst = len(instructions) + 1
            instructions.append(
                IRInstruction("SUB", sub_dst, (Register(add_dst), Immediate(3)))
            )
            current = Register(sub_dst)
        ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (Transition("slow", arguments=(Register(0),)),),
                ),
                AutomatonState(
                    "slow",
                    1,
                    1 + len(instructions),
                    tuple(instructions),
                    (Transition(None, arguments=(current,)),),
                ),
            ),
            initial_state="entry",
        )

        shape_events: list[GlobalSearchStep] = []
        best_events: list[GlobalSearchStep] = []
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            transition_table_proposal_budget=12,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
            on_step=shape_events.append,
            on_best=best_events.append,
        )

        self.assertTrue(result.cfg_shape_applied)
        self.assertEqual(result.cfg_shape_move, "row-add")
        self.assertEqual(result.cfg_shape_rows_added, 1)
        self.assertGreater(result.cfg_shape_verified_candidates, 0)
        self.assertEqual(len(shape_events), result.cfg_shape_proposals)
        self.assertTrue(all(event.temperature is None for event in shape_events))
        self.assertTrue(best_events)
        self.assertTrue(
            all(event.verification.status is VerificationStatus.VERIFIED for event in best_events)
        )
        self.assertEqual(len(result.best_machine.states[0].transitions), 2)
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertLess(result.best_cost, result.initial_cost)
        for input_value in range(1 << ir.width):
            self.assertEqual(result.best_machine.execute(result.isa, (input_value,)), (input_value,))
            self.assertEqual(ir.execute((input_value,)), (input_value,))

    def test_transition_table_search_deletes_only_verified_row(self):
        ir = _guarded_identity_ir()

        def prefer_a_short_table(machine, _isa, _inputs):
            return 0.0 if len(machine.states[0].transitions) == 2 else 10.0

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            transition_table_proposal_budget=3,
            max_exhaustive_bits=2,
            cost_model=prefer_a_short_table,
        )

        self.assertTrue(result.cfg_shape_applied)
        self.assertEqual(result.cfg_shape_move, "row-delete")
        self.assertEqual(result.cfg_shape_rows_removed, 1)
        self.assertEqual(len(result.best_machine.states[0].transitions), 2)
        self.assertGreaterEqual(result.cfg_shape_verified_candidates, 1)
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        for input_value in range(1 << ir.width):
            self.assertEqual(result.best_machine.execute(result.isa, (input_value,)), (input_value,))

    def test_transition_table_search_reorders_only_after_proof(self):
        ir = _guarded_identity_ir()

        def prefer_second_guard_first(machine, _isa, _inputs):
            transitions = machine.states[0].transitions
            return (
                0.0
                if len(transitions) == 3
                and transitions[0].condition.rhs == Immediate(1)
                else 10.0
            )

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            transition_table_proposal_budget=3,
            max_exhaustive_bits=2,
            cost_model=prefer_second_guard_first,
        )

        self.assertTrue(result.cfg_shape_applied)
        self.assertEqual(result.cfg_shape_move, "row-reorder")
        self.assertEqual(result.cfg_shape_rows_reordered, 1)
        self.assertEqual(len(result.best_machine.states[0].transitions), 3)
        self.assertEqual(
            result.best_machine.states[0].transitions[0].condition.rhs,
            Immediate(1),
        )
        self.assertGreaterEqual(result.cfg_shape_verified_candidates, 1)
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        for input_value in range(1 << ir.width):
            self.assertEqual(result.best_machine.execute(result.isa, (input_value,)), (input_value,))

    def test_transition_table_shape_unknown_is_not_accepted(self):
        ir = AutomatonIR(
            width=64,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (Transition(None, arguments=(Register(0),)),),
                ),
            ),
            initial_state="entry",
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            transition_table_proposal_budget=1,
            max_exhaustive_bits=0,
            max_cost_exhaustive_bits=0,
            random_trials=0,
        )

        self.assertEqual(result.cfg_shape_proposals, 1)
        self.assertEqual(result.cfg_shape_verification_attempts, 1)
        self.assertEqual(result.cfg_shape_verified_candidates, 0)
        self.assertFalse(result.cfg_shape_applied)
        self.assertIs(result.best_verification.status, VerificationStatus.UNKNOWN)
        self.assertEqual(len(result.best_machine.states[0].transitions), 1)

    def test_small_successor_block_is_inlined_and_pruned_after_whole_fsm_proof(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (Transition("small", arguments=(Register(0),)),),
                ),
                AutomatonState(
                    "small",
                    1,
                    2,
                    (IRInstruction("ADD", 1, (Register(0), Immediate(1))),),
                    (Transition(None, arguments=(Register(1),)),),
                ),
            ),
            initial_state="entry",
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            state_transform_proposal_budget=1,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
        )

        self.assertTrue(result.state_transform_applied)
        self.assertEqual(result.state_transform_move, "inline-small-block")
        self.assertEqual(result.state_transform_states_removed, 1)
        self.assertEqual(len(result.best_machine.states), 1)
        self.assertEqual(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertLess(result.best_cost, result.initial_cost)
        for input_value in range(1 << ir.width):
            expected = ir.execute((input_value,))
            self.assertEqual(result.best_machine.execute(result.isa, (input_value,)), expected)

    def test_identical_state_merge_requires_verified_strict_cost_improvement(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (
                        Transition(
                            "left",
                            Condition("EQ", Register(0), Immediate(0)),
                            (Register(0),),
                        ),
                        Transition("right", arguments=(Register(0),)),
                    ),
                ),
                AutomatonState(
                    "left", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
                AutomatonState(
                    "right", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
            ),
            initial_state="entry",
        )
        merge_events: list[GlobalSearchStep] = []
        equal_cost_result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            state_transform_proposal_budget=1,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
            on_step=merge_events.append,
        )

        self.assertEqual(equal_cost_result.state_transform_verified_candidates, 1)
        self.assertEqual(equal_cost_result.state_transform_improvements, 0)
        self.assertFalse(equal_cost_result.state_transform_applied)
        self.assertIsNone(equal_cost_result.state_transform_move)
        self.assertEqual(len(equal_cost_result.best_machine.states), 3)
        self.assertEqual(equal_cost_result.best_cost, equal_cost_result.initial_cost)
        self.assertEqual(len(merge_events), 1)
        self.assertEqual(merge_events[0].proposal_kind, "state-merge")
        self.assertEqual(merge_events[0].outcome, "rejected")
        self.assertEqual(merge_events[0].verification.status, VerificationStatus.VERIFIED)
        self.assertIn("strictly improve", merge_events[0].detail)

        def prefer_compact_machine(machine, _isa, _inputs):
            return float(len(machine.states))

        cheaper_result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            state_transform_proposal_budget=1,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
            cost_model=prefer_compact_machine,
        )

        self.assertTrue(cheaper_result.state_transform_applied)
        self.assertEqual(cheaper_result.state_transform_move, "state-merge")
        self.assertEqual(cheaper_result.state_transform_states_removed, 1)
        self.assertEqual(len(cheaper_result.best_machine.states), 2)
        self.assertLess(cheaper_result.best_cost, cheaper_result.initial_cost)
        self.assertEqual(cheaper_result.best_verification.status, VerificationStatus.VERIFIED)
        for input_value in range(1 << ir.width):
            self.assertEqual(
                cheaper_result.best_machine.execute(cheaper_result.isa, (input_value,)),
                (input_value,),
            )

    def test_state_split_clone_is_whole_fsm_verified(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (
                        Transition(
                            "shared",
                            Condition("EQ", Register(0), Immediate(0)),
                            (Register(0),),
                        ),
                        Transition("shared", arguments=(Register(0),)),
                    ),
                ),
                AutomatonState(
                    "shared", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
            ),
            initial_state="entry",
        )

        def prefer_split(machine, _isa, _inputs):
            return 0.0 if any(state.name.endswith("__split") for state in machine.states) else 1.0

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            state_transform_proposal_budget=1,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
            cost_model=prefer_split,
        )

        self.assertTrue(result.state_transform_applied)
        self.assertEqual(result.state_transform_move, "state-split")
        self.assertEqual(result.state_transform_states_added, 1)
        self.assertEqual(len(result.best_machine.states), 3)
        self.assertEqual(result.best_verification.status, VerificationStatus.VERIFIED)
        for input_value in range(1 << ir.width):
            self.assertEqual(result.best_machine.execute(result.isa, (input_value,)), (input_value,))

    def test_state_transform_unknown_is_never_returned(self):
        ir = AutomatonIR(
            width=64,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (Transition("small", arguments=(Register(0),)),),
                ),
                AutomatonState(
                    "small",
                    1,
                    2,
                    (IRInstruction("ADD", 1, (Register(0), Immediate(1))),),
                    (Transition(None, arguments=(Register(1),)),),
                ),
            ),
            initial_state="entry",
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            state_transform_proposal_budget=1,
            max_exhaustive_bits=0,
            max_cost_exhaustive_bits=0,
            random_trials=4,
            cache_finite_verification_steps=True,
            cache_finite_verification_traces=True,
        )

        self.assertEqual(result.state_transform_proposals, 1)
        self.assertEqual(result.state_transform_verification_attempts, 1)
        self.assertEqual(result.state_transform_verified_candidates, 0)
        self.assertFalse(result.state_transform_applied)
        self.assertEqual(result.best_verification.status, VerificationStatus.UNKNOWN)
        self.assertEqual(len(result.best_machine.states), 2)
        self.assertTrue(result.verification_step_cache_enabled)
        self.assertEqual(result.verification_step_cache_hits, 0)
        self.assertEqual(result.verification_step_cache_misses, 0)
        self.assertEqual(result.verification_step_cache_entries, 0)
        self.assertTrue(result.verification_trace_cache_enabled)
        self.assertEqual(result.verification_trace_cache_hits, 0)
        self.assertEqual(result.verification_trace_cache_misses, 0)
        self.assertEqual(result.verification_trace_cache_entries, 0)

    def test_state_synthesis_builds_constant_return_state_under_full_proof(self):
        # This one-state terminal FSM has no inline/merge/split transform that
        # can create the new state; synthesis must introduce it from constants.
        ir = _conditional_constant_return_ir(num_outputs=2)
        events: list[GlobalSearchStep] = []

        def prefer_synthesized_state(machine, _isa, _inputs):
            return (
                0.0
                if any(state.name.startswith("__zxc_synth_return_") for state in machine.states)
                else 1.0
            )

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_transform_proposal_budget=4,
            state_synthesis_proposal_budget=1,
            max_candidate_states=2,
            max_synthesized_state_instructions=2,
            max_synthesized_state_output_slots=2,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
            cost_model=prefer_synthesized_state,
            on_step=events.append,
        )

        self.assertEqual(result.state_transform_proposals, 0)
        self.assertEqual(result.state_synthesis_proposals, 1)
        self.assertEqual(result.state_synthesis_verification_attempts, 1)
        self.assertEqual(result.state_synthesis_verified_candidates, 1)
        self.assertEqual(result.state_synthesis_improvements, 1)
        self.assertTrue(result.state_synthesis_applied)
        self.assertEqual(result.state_synthesis_move, "synthesize-constant-return")
        self.assertEqual(result.state_synthesis_states_added, 1)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].proposal_kind, "synthesize-constant-return")
        self.assertEqual(events[0].outcome, "accepted")
        self.assertTrue(events[0].is_new_best)
        self.assertIs(events[0].verification.status, VerificationStatus.VERIFIED)
        self.assertEqual(len(result.best_machine.states), 2)
        synthesized = result.best_machine.states[-1]
        self.assertEqual(synthesized.num_params, 0)
        self.assertEqual(len(synthesized.program.instructions), 2)
        self.assertEqual(len(synthesized.program.outputs), 2)
        self.assertEqual(len(synthesized.transitions), 1)
        self.assertEqual(result.best_machine.num_inputs, ir.num_inputs)
        self.assertEqual(result.best_machine.num_outputs, ir.num_outputs)
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.best_verification.checked_inputs, 1 << ir.width)
        self.assertLess(result.best_cost, result.initial_cost)
        lowered = result.to_automaton_ir()
        for value in range(1 << ir.width):
            self.assertEqual(
                result.best_machine.execute(result.isa, (value,)),
                ir.execute((value,)),
            )
            self.assertEqual(lowered.execute((value,)), ir.execute((value,)))

    def test_state_synthesis_hard_caps_bound_growth(self):
        ir = _conditional_constant_return_ir()
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_synthesis_proposal_budget=4,
            max_candidate_states=1,
            max_synthesized_state_instructions=1,
            max_synthesized_state_output_slots=1,
            max_exhaustive_bits=2,
        )
        self.assertEqual(result.state_synthesis_proposals, 0)
        self.assertEqual(result.state_synthesis_verification_attempts, 0)
        self.assertFalse(result.state_synthesis_applied)
        self.assertEqual(len(result.best_machine.states), 1)

        equal_cost = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_synthesis_proposal_budget=1,
            max_candidate_states=2,
            max_synthesized_state_instructions=1,
            max_synthesized_state_output_slots=1,
            max_exhaustive_bits=2,
            cost_model=lambda _machine, _isa, _inputs: 1.0,
        )
        self.assertEqual(equal_cost.state_synthesis_verified_candidates, 1)
        self.assertEqual(equal_cost.state_synthesis_improvements, 0)
        self.assertFalse(equal_cost.state_synthesis_applied)
        self.assertEqual(len(equal_cost.best_machine.states), 1)

        multi_output_ir = _conditional_constant_return_ir(num_outputs=2)
        for instruction_cap, output_cap in ((1, 2), (2, 1)):
            capped = optimize_automaton_global(
                multi_output_ir,
                mini_bitvector_isa(multi_output_ir.width),
                extra_params=0,
                extra_instruction_slots=0,
                iterations=0,
                gradient_steps=0,
                simplify_cfg=False,
                state_synthesis_proposal_budget=2,
                max_candidate_states=2,
                max_synthesized_state_instructions=instruction_cap,
                max_synthesized_state_output_slots=output_cap,
                max_exhaustive_bits=2,
            )
            self.assertEqual(capped.state_synthesis_proposals, 0)
            self.assertEqual(capped.state_synthesis_verification_attempts, 0)
            self.assertEqual(len(capped.best_machine.states), 1)

        with self.assertRaisesRegex(ValueError, "max_candidate_states"):
            optimize_automaton_global(
                ir,
                mini_bitvector_isa(ir.width),
                state_synthesis_proposal_budget=1,
                max_candidate_states=0,
            )

        split_ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    1,
                    (),
                    (
                        Transition(
                            "shared",
                            Condition("EQ", Register(0), Immediate(0)),
                            (Register(0),),
                        ),
                        Transition("shared", arguments=(Register(0),)),
                    ),
                ),
                AutomatonState(
                    "shared", 1, 1, (), (Transition(None, arguments=(Register(0),)),)
                ),
            ),
            initial_state="entry",
        )
        with self.assertRaisesRegex(ValueError, "initial automaton exceeds"):
            optimize_automaton_global(
                split_ir,
                mini_bitvector_isa(split_ir.width),
                state_synthesis_proposal_budget=1,
                max_candidate_states=1,
            )

        capped_transform_events: list[GlobalSearchStep] = []
        capped_transform = optimize_automaton_global(
            split_ir,
            mini_bitvector_isa(split_ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_transform_proposal_budget=1,
            state_synthesis_proposal_budget=1,
            max_candidate_states=2,
            max_exhaustive_bits=2,
            on_step=capped_transform_events.append,
        )
        self.assertEqual(capped_transform.state_transform_proposals, 1)
        self.assertEqual(capped_transform.state_transform_verification_attempts, 0)
        self.assertFalse(capped_transform.state_transform_applied)
        self.assertEqual(len(capped_transform.best_machine.states), 2)
        self.assertEqual(capped_transform_events[0].proposal_kind, "state-split")
        self.assertEqual(capped_transform_events[0].outcome, "over-budget")

    def test_state_synthesis_unknown_is_never_accepted(self):
        ir = _conditional_constant_return_ir(width=64)

        def prefer_synthesized_state(machine, _isa, _inputs):
            return 0.0 if len(machine.states) > 1 else 1.0

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_synthesis_proposal_budget=1,
            max_candidate_states=2,
            max_synthesized_state_instructions=1,
            max_synthesized_state_output_slots=1,
            max_exhaustive_bits=0,
            max_cost_exhaustive_bits=0,
            random_trials=0,
            cost_model=prefer_synthesized_state,
        )
        self.assertEqual(result.state_synthesis_proposals, 1)
        self.assertEqual(result.state_synthesis_verification_attempts, 1)
        self.assertEqual(result.state_synthesis_verified_candidates, 0)
        self.assertEqual(result.state_synthesis_improvements, 0)
        self.assertFalse(result.state_synthesis_applied)
        self.assertEqual(len(result.best_machine.states), 1)
        self.assertIs(result.best_verification.status, VerificationStatus.UNKNOWN)

    def test_state_specialization_synthesizes_proof_gated_parameterless_clone(self):
        ir = _constant_argument_shared_state_ir()
        events: list[GlobalSearchStep] = []

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_transform_proposal_budget=4,
            state_specialization_proposal_budget=1,
            max_candidate_states=3,
            max_synthesized_state_instructions=3,
            max_synthesized_state_output_slots=3,
            max_synthesized_state_transition_rows=2,
            max_exhaustive_bits=2,
            max_cost_exhaustive_bits=2,
            cost_model=GlobalCostModel(edge_argument_latency=1.0),
            on_step=events.append,
        )

        # Existing split transforms can clone the shared state's interface, but
        # cannot remove its now-constant parameter. They remain equal-cost and
        # are rejected; the independently budgeted synthesis move improves the
        # configured edge-transfer model instead.
        self.assertEqual(result.state_transform_proposals, 2)
        self.assertEqual(result.state_transform_verification_attempts, 2)
        self.assertEqual(result.state_transform_verified_candidates, 2)
        self.assertEqual(result.state_transform_improvements, 0)
        self.assertFalse(result.state_transform_applied)
        self.assertEqual(result.state_specialization_proposals, 1)
        self.assertEqual(result.state_specialization_verification_attempts, 1)
        self.assertEqual(result.state_specialization_verified_candidates, 1)
        self.assertEqual(result.state_specialization_improvements, 1)
        self.assertTrue(result.state_specialization_applied)
        self.assertEqual(
            result.state_specialization_move,
            "synthesize-constant-parameter-clone",
        )
        self.assertEqual(result.state_specialization_states_added, 1)
        self.assertEqual(len(events), 3)
        self.assertEqual(
            [event.proposal_kind for event in events[:2]],
            ["state-split", "state-split"],
        )
        self.assertTrue(all(event.outcome == "rejected" for event in events[:2]))
        self.assertTrue(
            all(event.verification.status is VerificationStatus.VERIFIED for event in events[:2])
        )
        self.assertEqual(
            events[-1].proposal_kind,
            "synthesize-constant-parameter-clone",
        )
        self.assertEqual(events[-1].outcome, "accepted")
        self.assertIs(events[-1].verification.status, VerificationStatus.VERIFIED)

        self.assertEqual(len(result.best_machine.states), 3)
        original = next(state for state in result.best_machine.states if state.name == "worker")
        specialized = result.best_machine.states[-1]
        self.assertTrue(specialized.name.startswith("worker__specialized_"))
        self.assertEqual(original.num_params, 2)
        self.assertEqual(specialized.num_params, 0)
        self.assertEqual(len(specialized.program.instructions), 3)
        self.assertEqual(len(specialized.program.outputs), 3)
        self.assertEqual(specialized.transitions, original.transitions)
        self.assertEqual(
            result.best_machine.states[0].transitions[0].target,
            specialized.name,
        )
        self.assertEqual(result.best_machine.states[0].transitions[0].arguments, ())
        self.assertEqual(result.best_machine.num_inputs, ir.num_inputs)
        self.assertEqual(result.best_machine.num_outputs, ir.num_outputs)
        self.assertIs(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.best_verification.checked_inputs, 1 << ir.width)
        self.assertLess(result.best_cost, result.initial_cost)

        lowered = result.to_automaton_ir()
        for value in range(1 << ir.width):
            expected = ir.execute((value,))
            self.assertEqual(result.best_machine.execute(result.isa, (value,)), expected)
            self.assertEqual(lowered.execute((value,)), expected)

    def test_state_specialization_respects_caps_and_rejects_unknown(self):
        ir = _constant_argument_shared_state_ir()
        cap_cases = (
            {"max_candidate_states": 2},
            {"max_synthesized_state_instructions": 2},
            {"max_synthesized_state_output_slots": 2},
            {"max_synthesized_state_transition_rows": 1},
        )
        for cap_overrides in cap_cases:
            with self.subTest(caps=cap_overrides):
                caps = {
                    "max_candidate_states": 3,
                    "max_synthesized_state_instructions": 3,
                    "max_synthesized_state_output_slots": 3,
                    "max_synthesized_state_transition_rows": 2,
                    **cap_overrides,
                }
                result = optimize_automaton_global(
                    ir,
                    mini_bitvector_isa(ir.width),
                    extra_params=0,
                    extra_instruction_slots=0,
                    iterations=0,
                    gradient_steps=0,
                    simplify_cfg=False,
                    state_specialization_proposal_budget=2,
                    max_exhaustive_bits=2,
                    **caps,
                )
                self.assertEqual(result.state_specialization_proposals, 0)
                self.assertEqual(result.state_specialization_verification_attempts, 0)
                self.assertFalse(result.state_specialization_applied)
                self.assertEqual(len(result.best_machine.states), 2)

        bounded_transform_events: list[GlobalSearchStep] = []
        bounded_transform = optimize_automaton_global(
            ir,
            mini_bitvector_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_transform_proposal_budget=4,
            state_specialization_proposal_budget=1,
            max_candidate_states=2,
            max_exhaustive_bits=2,
            on_step=bounded_transform_events.append,
        )
        self.assertEqual(bounded_transform.state_transform_proposals, 2)
        self.assertEqual(bounded_transform.state_transform_verification_attempts, 0)
        self.assertEqual(bounded_transform.state_specialization_proposals, 0)
        self.assertTrue(
            all(event.outcome == "over-budget" for event in bounded_transform_events)
        )

        with self.assertRaisesRegex(ValueError, "initial automaton exceeds"):
            optimize_automaton_global(
                ir,
                mini_bitvector_isa(ir.width),
                state_specialization_proposal_budget=1,
                max_candidate_states=1,
            )
        with self.assertRaisesRegex(ValueError, "max_synthesized_state_transition_rows"):
            optimize_automaton_global(
                ir,
                mini_bitvector_isa(ir.width),
                state_specialization_proposal_budget=1,
                max_synthesized_state_transition_rows=0,
            )

        wide_ir = _constant_argument_shared_state_ir(width=64)

        def prefer_specialized(machine, _isa, _inputs):
            return (
                0.0
                if any(
                    state.num_params == 0 and "__specialized_" in state.name
                    for state in machine.states
                )
                else 1.0
            )

        unknown = optimize_automaton_global(
            wide_ir,
            mini_bitvector_isa(wide_ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            simplify_cfg=False,
            state_specialization_proposal_budget=1,
            max_candidate_states=3,
            max_synthesized_state_instructions=3,
            max_synthesized_state_output_slots=3,
            max_synthesized_state_transition_rows=2,
            max_exhaustive_bits=0,
            max_cost_exhaustive_bits=0,
            random_trials=0,
            cost_model=prefer_specialized,
        )
        self.assertEqual(unknown.state_specialization_proposals, 1)
        self.assertEqual(unknown.state_specialization_verification_attempts, 1)
        self.assertEqual(unknown.state_specialization_verified_candidates, 0)
        self.assertEqual(unknown.state_specialization_improvements, 0)
        self.assertFalse(unknown.state_specialization_applied)
        self.assertEqual(len(unknown.best_machine.states), 2)
        self.assertIs(unknown.best_verification.status, VerificationStatus.UNKNOWN)

    def test_large_domain_remains_unknown_without_a_formal_proof(self):
        ir = AutomatonIR(
            width=4,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    2,
                    (IRInstruction("NOT", 1, (Register(0),)),),
                    (Transition(None, arguments=(Register(1),)),),
                ),
            ),
            initial_state="entry",
        )
        best_events: list[GlobalSearchStep] = []
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(4),
            iterations=12,
            gradient_steps=0,
            global_proposal_probability=0.0,
            max_exhaustive_bits=0,
            random_trials=4,
            on_best=best_events.append,
        )

        self.assertIs(result.initial_verification.status, VerificationStatus.UNKNOWN)
        self.assertIs(result.best_verification.status, VerificationStatus.UNKNOWN)
        self.assertEqual(best_events, [])
        self.assertEqual(result.accepted_moves, 0)
        self.assertEqual(result.verified_candidates, 0)
        unknown = verify_automaton_candidate(
            ir,
            result.best_machine,
            result.isa,
            max_exhaustive_bits=0,
            random_trials=4,
        )
        self.assertIs(unknown.status, VerificationStatus.UNKNOWN)

        calls = []

        def checker(reference, candidate, candidate_isa):
            calls.append((reference, candidate, candidate_isa))
            return True

        proved = verify_automaton_candidate(
            ir,
            result.best_machine,
            result.isa,
            max_exhaustive_bits=0,
            random_trials=4,
            formal_checker=checker,
        )
        self.assertIs(proved.status, VerificationStatus.VERIFIED)
        self.assertEqual(calls, [(ir, result.best_machine, result.isa)])

    def test_product_verifier_handles_equivalent_nonterminating_loops(self):
        ir = AutomatonIR(
            width=2,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "loop",
                    1,
                    1,
                    (),
                    (
                        Transition(
                            "loop",
                            Condition("NE", Register(0), Immediate(0)),
                            (Register(0),),
                        ),
                        Transition(None, arguments=(Register(0),)),
                    ),
                ),
            ),
            initial_state="loop",
        )
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(2),
            iterations=0,
            gradient_steps=0,
        )

        cache = _ProductTraceCache(
            ir,
            result.isa,
            cache_steps=False,
            cache_traces=True,
        )
        proof = verify_automaton_candidate(
            ir,
            result.best_machine,
            result.isa,
            max_exhaustive_bits=2,
            _step_cache=cache,
        )
        self.assertIs(proof.status, VerificationStatus.VERIFIED)
        self.assertEqual(proof.checked_inputs, 4)
        self.assertEqual(cache.trace_entries, 4)
        reused = verify_automaton_candidate(
            ir,
            result.best_machine,
            result.isa,
            max_exhaustive_bits=2,
            _step_cache=cache,
        )
        self.assertIs(reused.status, VerificationStatus.VERIFIED)
        self.assertEqual(reused.checked_inputs, 4)
        self.assertEqual(cache.trace_hits, 4)
        self.assertEqual(result.best_verification.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.best_machine.execute(result.isa, (0,)), (0,))
        with self.assertRaises(ExecutionLimitError):
            result.best_machine.execute(result.isa, (1,), max_steps=10)

    @unittest.skipUnless(
        shutil.which("gcc") and platform.machine() == "x86_64",
        "needs x86-64 gcc",
    )
    def test_cross_block_machine_candidate_lowers_to_x86(self):
        ir = _inter_block_sum_ir()
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(4),
            iterations=0,
            gradient_steps=0,
        )
        candidate = _forward_producer_sum(result)
        candidate_ir = machine_to_automaton_ir(candidate, result.isa)
        assembly = X86_64Subset().emit(candidate_ir, "zxc_global_machine_fn")

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "global_machine.s"
            library = Path(directory) / "global_machine.so"
            source.write_text(assembly)
            subprocess.run(
                ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            function = ctypes.CDLL(str(library)).zxc_global_machine_fn
            function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            function.restype = ctypes.c_uint64
            for left in range(16):
                for right in range(16):
                    self.assertEqual(
                        function(left, right),
                        ir.execute((left, right))[0],
                    )


if __name__ == "__main__":
    unittest.main()
