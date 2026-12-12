import builtins
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from zxc import (
    AutomatonIR,
    AutomatonState,
    Condition,
    FunctionSpec,
    Immediate,
    InputValue,
    IRInstruction,
    InstructionSet,
    MachineAutomaton,
    MachineState,
    Opcode,
    optimize_automaton_blocks,
    Program,
    Register,
    Transition,
    VerificationStatus,
    Z3BitVectorChecker,
    mini_bitvector_isa,
    verify,
    verify_automaton_candidate,
)


_HAS_Z3 = importlib.util.find_spec("z3") is not None


def _branching_pair(width: int = 32):
    reference = AutomatonIR(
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
                        "then",
                        Condition("EQ", Register(0), Immediate(0)),
                        (Register(0),),
                    ),
                    Transition("else", arguments=(Register(0),)),
                ),
            ),
            AutomatonState(
                "then", 1, 1, (), (Transition(None, arguments=(Immediate(7),)),)
            ),
            AutomatonState(
                "else", 1, 1, (), (Transition(None, arguments=(Immediate(9),)),)
            ),
        ),
        initial_state="entry",
    )
    entry = MachineState(
        "entry",
        base_num_params=1,
        num_params=1,
        program=Program((), (0,)),
        transitions=(
            Transition(
                "then",
                Condition("EQ", Register(0), Immediate(0)),
                (Register(0),),
            ),
            Transition("else", arguments=(Register(0),)),
        ),
    )
    then = MachineState(
        "then",
        base_num_params=1,
        num_params=1,
        program=Program((), (0,)),
        transitions=(Transition(None, arguments=(Immediate(7),)),),
    )
    otherwise = MachineState(
        "else",
        base_num_params=1,
        num_params=1,
        program=Program((), (0,)),
        transitions=(Transition(None, arguments=(Immediate(9),)),),
    )
    candidate = MachineAutomaton(
        width=width,
        num_inputs=1,
        num_outputs=1,
        states=(entry, then, otherwise),
        initial_state="entry",
        entry_arguments=(InputValue(0),),
    )
    return reference, candidate


def _countdown_pair(width: int = 32):
    reference = AutomatonIR(
        width=width,
        num_inputs=1,
        num_outputs=1,
        states=(
            AutomatonState(
                "loop",
                1,
                2,
                (IRInstruction("SUB", 1, (Register(0), Immediate(1))),),
                (
                    Transition(
                        None,
                        Condition("EQ", Register(0), Immediate(0)),
                        (Register(0),),
                    ),
                    Transition("loop", arguments=(Register(1),)),
                ),
            ),
        ),
        initial_state="loop",
    )
    isa = mini_bitvector_isa(width)
    machine_state = MachineState(
        "loop",
        base_num_params=1,
        num_params=1,
        # CONST1 is all bits set. Adding it is fixed-width subtraction by one.
        program=Program(
            (
                isa.make_instruction("CONST1"),
                isa.make_instruction("ADD", 0, 1),
            ),
            (0, 2),
        ),
        transitions=(
            Transition(
                None,
                Condition("EQ", Register(0), Immediate(0)),
                (Register(0),),
            ),
            Transition("loop", arguments=(Register(1),)),
        ),
    )
    candidate = MachineAutomaton(
        width=width,
        num_inputs=1,
        num_outputs=1,
        states=(machine_state,),
        initial_state="loop",
        entry_arguments=(InputValue(0),),
    )
    return reference, candidate, isa


class Z3FormalCheckerTests(unittest.TestCase):
    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_proves_equivalent_64_bit_programs_beyond_exhaustive_domain(self):
        isa = mini_bitvector_isa(64)
        reference = Program((isa.make_instruction("ADD", 0, 1),), (2,))
        candidate = Program((isa.make_instruction("ADD", 1, 0),), (2,))
        spec = FunctionSpec.from_program(reference, isa, num_inputs=2)

        result = verify(
            candidate,
            isa,
            spec,
            max_exhaustive_bits=0,
            random_trials=4,
            formal_checker=Z3BitVectorChecker(timeout_ms=5_000),
        )

        self.assertIs(result.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.checked_inputs, 4)
        self.assertIn("unsatisfiable", result.detail)

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_returns_counterexample_for_large_domain_program(self):
        isa = mini_bitvector_isa(64)
        reference = Program((), (0,))
        candidate = Program((isa.make_instruction("NOT", 0),), (1,))
        spec = FunctionSpec.from_program(reference, isa, num_inputs=1)

        result = verify(
            candidate,
            isa,
            spec,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=Z3BitVectorChecker(timeout_ms=5_000),
        )

        self.assertIs(result.status, VerificationStatus.REFUTED)
        self.assertIsNotNone(result.counterexample)
        self.assertEqual(len(result.counterexample or ()), 1)

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_proves_acyclic_fsm_with_early_return(self):
        width = 32
        reference = AutomatonIR(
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
                    1,
                    (),
                    (Transition(None, arguments=(Register(0),)),),
                ),
            ),
            initial_state="entry",
        )
        isa = mini_bitvector_isa(width)
        entry = MachineState(
            "entry",
            base_num_params=1,
            num_params=1,
            program=Program((), (0,)),
            transitions=(Transition(None, arguments=(Register(0),)),),
        )
        slow = MachineState(
            "slow",
            base_num_params=1,
            num_params=1,
            program=Program((), (0,)),
            transitions=(Transition(None, arguments=(Register(0),)),),
        )
        candidate = MachineAutomaton(
            width=width,
            num_inputs=1,
            num_outputs=1,
            states=(entry, slow),
            initial_state="entry",
            entry_arguments=(InputValue(0),),
        )
        checker = Z3BitVectorChecker(timeout_ms=5_000)

        proof = verify_automaton_candidate(
            reference,
            candidate,
            isa,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(proof.status, VerificationStatus.VERIFIED)

        wrong_entry = replace(
            entry,
            transitions=(Transition(None, arguments=(Immediate(1),)),),
        )
        wrong = replace(candidate, states=(wrong_entry, slow))
        refuted = verify_automaton_candidate(
            reference,
            wrong,
            isa,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(refuted.status, VerificationStatus.REFUTED)

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_proves_branching_fsm_and_refutes_a_rare_guard_mismatch(self):
        reference, candidate = _branching_pair()
        checker = Z3BitVectorChecker(timeout_ms=5_000)

        proof = verify_automaton_candidate(
            reference,
            candidate,
            mini_bitvector_isa(reference.width),
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(proof.status, VerificationStatus.VERIFIED)
        self.assertIn("product-state reachability", proof.detail)

        entry = candidate.states[0]
        changed_guard = replace(
            entry,
            transitions=(
                Transition(
                    "then",
                    Condition("EQ", Register(0), Immediate(1)),
                    (Register(0),),
                ),
                Transition("else", arguments=(Register(0),)),
            ),
        )
        inequivalent = replace(
            candidate,
            states=(changed_guard, *candidate.states[1:]),
        )
        counterexample = verify_automaton_candidate(
            reference,
            inequivalent,
            mini_bitvector_isa(reference.width),
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(counterexample.status, VerificationStatus.REFUTED)
        self.assertIn("counterexample exists", counterexample.detail)

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_proves_countdown_loop_and_detects_one_sided_nontermination(self):
        reference, candidate, isa = _countdown_pair()
        checker = Z3BitVectorChecker(timeout_ms=5_000)

        proof = verify_automaton_candidate(
            reference,
            candidate,
            isa,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(proof.status, VerificationStatus.VERIFIED)

        state = candidate.states[0]
        stuck_loop = replace(
            state,
            transitions=(state.transitions[0], Transition("loop", arguments=(Register(0),))),
        )
        inequivalent = replace(candidate, states=(stuck_loop,))
        result = verify_automaton_candidate(
            reference,
            inequivalent,
            isa,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(result.status, VerificationStatus.UNKNOWN)
        self.assertIn("termination equivalence was not proved", result.detail)

        wrong_return = replace(
            state,
            transitions=(
                Transition(
                    None,
                    Condition("EQ", Register(0), Immediate(0)),
                    (Immediate(1),),
                ),
                state.transitions[1],
            ),
        )
        wrong_output = verify_automaton_candidate(
            reference,
            replace(candidate, states=(wrong_return,)),
            isa,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=checker,
        )
        self.assertIs(wrong_output.status, VerificationStatus.REFUTED)

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_encoding_limit_is_unknown_not_a_proof(self):
        reference, candidate = _branching_pair()
        result = verify_automaton_candidate(
            reference,
            candidate,
            mini_bitvector_isa(reference.width),
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=Z3BitVectorChecker(max_state_pairs=1),
        )
        self.assertIs(result.status, VerificationStatus.UNKNOWN)
        self.assertIn("limit is 1", result.detail)

    def test_missing_optional_dependency_fails_closed_to_unknown(self):
        isa = mini_bitvector_isa(64)
        reference = Program((), (0,))
        spec = FunctionSpec.from_program(reference, isa, num_inputs=1)
        checker = Z3BitVectorChecker()
        original_import = builtins.__import__

        def without_z3(name, *args, **kwargs):
            if name == "z3":
                raise ImportError("simulated missing optional dependency")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_z3):
            result = checker.check_program(reference, isa, spec)

        self.assertIs(result.status, VerificationStatus.UNKNOWN)
        self.assertIn("install zxc[smt]", result.detail)

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_block_optimizer_can_prove_against_symbolic_source_ir(self):
        width = 32
        ir = AutomatonIR(
            width=width,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    1,
                    2,
                    (IRInstruction("ADD", 1, (Register(0), Immediate(1))),),
                    (Transition(None, arguments=(Register(1),)),),
                ),
            ),
            initial_state="entry",
        )

        optimized = optimize_automaton_blocks(
            ir,
            mini_bitvector_isa(width),
            iterations=0,
            gradient_steps=0,
            max_exhaustive_bits=0,
            formal_checker=Z3BitVectorChecker(timeout_ms=5_000),
        )

        self.assertEqual(optimized.ir.execute((0,)), (1,))
        self.assertEqual(optimized.ir.execute((0xFFFFFFFF,)), (0,))

    @unittest.skipUnless(_HAS_Z3, "install the optional zxc[smt] dependency")
    def test_custom_opcode_without_symbolic_semantics_is_unknown(self):
        isa = InstructionSet(
            32,
            (Opcode("CUSTOM", 1, lambda value: value ^ 1, None),),
        )
        reference = Program((), (0,))
        candidate = Program((isa.make_instruction("CUSTOM", 0),), (1,))
        spec = FunctionSpec.from_program(reference, isa, num_inputs=1)

        result = verify(
            candidate,
            isa,
            spec,
            max_exhaustive_bits=0,
            random_trials=0,
            formal_checker=Z3BitVectorChecker(),
        )
        self.assertIs(result.status, VerificationStatus.UNKNOWN)
        self.assertIn("no symbolic semantics", result.detail)


if __name__ == "__main__":
    unittest.main()
