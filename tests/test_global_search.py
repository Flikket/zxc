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
from zxc.global_search import (
    _apply_coordinate,
    _candidate_cost,
    _mutation_coordinates,
)
from zxc.ir import Program
from zxc.verify import VerificationStatus, all_inputs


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

        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(2),
            extra_params=1,
            iterations=100,
            gradient_steps=0,
            global_proposal_probability=0.0,
            max_exhaustive_bits=2,
            seed=0,
        )

        self.assertLess(result.best_cost, result.initial_cost)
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
        )
        self.assertIsNone(result.guide_loss_before)
        self.assertEqual(result.best_cost, 0.5)
        for left in range(4):
            for right in range(4):
                self.assertEqual(
                    result.best_machine.execute(result.isa, (left, right)),
                    ir.execute((left, right)),
                )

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
        result = optimize_automaton_global(
            ir,
            mini_bitvector_isa(4),
            iterations=12,
            gradient_steps=0,
            global_proposal_probability=0.0,
            max_exhaustive_bits=0,
            random_trials=4,
        )

        self.assertIs(result.initial_verification.status, VerificationStatus.UNKNOWN)
        self.assertIs(result.best_verification.status, VerificationStatus.UNKNOWN)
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

        proof = verify_automaton_candidate(
            ir,
            result.best_machine,
            result.isa,
            max_exhaustive_bits=2,
        )
        self.assertIs(proof.status, VerificationStatus.VERIFIED)
        self.assertEqual(proof.checked_inputs, 4)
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
