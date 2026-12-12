import unittest

from zxc import (
    FunctionSpec,
    Instruction,
    Program,
    Opcode,
    InstructionSet,
    VerificationStatus,
    bitwise_isa,
    fit_guide,
    initialize_guide,
    optimize,
    mini_bitvector_isa,
    x86_64_alu_isa,
    verify,
)


class SuperoptimizerTests(unittest.TestCase):
    def setUp(self):
        self.isa = bitwise_isa(1)
        self.xor = Program(
            (self.isa.make_instruction("XOR", 0, 1),),
            (2,),
        )
        self.spec = FunctionSpec(2, 1, lambda a, b: a ^ b)

    def test_mini_and_x86_alu_instruction_sets_have_expected_ops(self):
        mini = mini_bitvector_isa(4)
        x86 = x86_64_alu_isa()
        self.assertIn("ADD", mini.opcode_names)
        self.assertIn("SUB", mini.opcode_names)
        self.assertIn("NAND", mini.opcode_names)
        self.assertIn("ADD", x86.opcode_names)
        self.assertIn("XOR", x86.opcode_names)
        self.assertNotIn("NAND", x86.opcode_names)

    def test_mini_alu_addition_matches_fixed_width_semantics(self):
        isa = mini_bitvector_isa(4)
        program = Program((isa.make_instruction("ADD", 0, 1),), (2,))
        spec = FunctionSpec(2, 1, lambda a, b: a + b)
        result = verify(program, isa, spec, max_exhaustive_bits=8)
        self.assertIs(result.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.checked_inputs, 256)
        for left in range(16):
            for right in range(16):
                soft = isa.smooth_apply(
                    "ADD",
                    (
                        tuple(float((left >> bit) & 1) for bit in range(4)),
                        tuple(float((right >> bit) & 1) for bit in range(4)),
                    ),
                )
                expected = (left + right) & 15
                self.assertEqual(
                    tuple(round(bit) for bit in soft),
                    tuple((expected >> bit) & 1 for bit in range(4)),
                )

    def test_exhaustive_verifier_proves_small_bitvector_function(self):
        result = verify(self.xor, self.isa, self.spec)
        self.assertIs(result.status, VerificationStatus.VERIFIED)
        self.assertEqual(result.checked_inputs, 4)

    def test_verifier_returns_counterexample_for_wrong_program(self):
        wrong = Program((self.isa.make_instruction("AND", 0, 1),), (2,))
        result = verify(wrong, self.isa, self.spec)
        self.assertIs(result.status, VerificationStatus.REFUTED)
        self.assertIsNotNone(result.counterexample)

    def test_canonicalize_removes_dead_code_and_nops(self):
        program = Program(
            (
                self.isa.make_instruction("XOR", 0, 1),  # r2, live
                self.isa.make_instruction("NOT", 0),     # r3, dead
                Instruction(self.isa.NOP_NAME, (2, 0)),   # r4 aliases r2
            ),
            (4,),
        )
        canonical = program.canonicalize(self.isa, 2)
        self.assertEqual(len(canonical.instructions), 1)
        self.assertEqual(canonical.outputs, (2,))
        self.assertEqual(self.isa.execute(canonical, 2, (1, 0)), (1,))

    def test_cost_is_critical_path_not_instruction_count(self):
        isa = bitwise_isa(1, {"XOR": 2.0, "AND": 1.0, "OR": 1.0})
        parallel = Program(
            (
                isa.make_instruction("XOR", 0, 1),
                isa.make_instruction("AND", 0, 1),
            ),
            (2, 3),
        )
        self.assertEqual(isa.critical_path(parallel, 2), 2.0)

    def test_seeded_smooth_guide_has_finite_gradient_objective(self):
        guide, padded = initialize_guide(self.xor, self.isa, 2, 2, 1)
        self.assertEqual(len(padded.instructions), 2)
        before, after = fit_guide(
            guide,
            self.isa,
            self.spec,
            steps=2,
            learning_rate=0.05,
            seed=7,
        )
        self.assertTrue(before >= 0.0)
        self.assertTrue(after >= 0.0)

    def test_optimizer_never_returns_an_unverified_candidate(self):
        result = optimize(
            self.xor,
            self.isa,
            self.spec,
            max_slots=2,
            iterations=8,
            gradient_steps=1,
            seed=11,
        )
        checked = verify(result.best_program, self.isa, self.spec)
        self.assertIs(checked.status, VerificationStatus.VERIFIED)
        self.assertLessEqual(result.best_cost, result.initial_cost)
        self.assertEqual(result.proposals, 8)

    def test_mcmc_selects_a_faster_equivalent_opcode(self):
        smooth_xor = lambda args: tuple(
            a + b - 2.0 * a * b for a, b in zip(args[0], args[1])
        )
        isa = InstructionSet(
            1,
            (
                Opcode("SLOW_XOR", 2, lambda a, b: a ^ b, smooth_xor, 5.0),
                Opcode("FAST_XOR", 2, lambda a, b: a ^ b, smooth_xor, 1.0),
            ),
        )
        seed = Program((isa.make_instruction("SLOW_XOR", 0, 1),), (2,))
        result = optimize(
            seed,
            isa,
            self.spec,
            max_slots=1,
            iterations=100,
            gradient_steps=5,
            seed=13,
        )
        self.assertEqual(result.best_cost, 1.0)
        self.assertEqual(result.best_program.instructions[0].opcode, "FAST_XOR")

    def test_mcmc_can_run_without_a_smooth_surrogate_when_gradient_is_disabled(self):
        isa = InstructionSet(
            1,
            (Opcode("XOR", 2, lambda a, b: a ^ b, None, 1.0),),
        )
        seed = Program((isa.make_instruction("XOR", 0, 1),), (2,))
        result = optimize(
            seed,
            isa,
            self.spec,
            iterations=0,
            gradient_steps=0,
            seed=3,
        )
        self.assertIsNone(result.guide_loss_before)
        self.assertIsNone(result.guide_loss_after)
        self.assertEqual(result.verification_attempts, 1)
        self.assertEqual(result.candidate_verification_attempts, 0)
        self.assertGreaterEqual(result.search_time_seconds, 0.0)
        self.assertGreaterEqual(result.verification_time_seconds, 0.0)
        self.assertAlmostEqual(
            result.total_time_seconds,
            result.search_time_seconds + result.verification_time_seconds,
        )

    def test_large_random_test_pass_is_not_misreported_as_proof(self):
        isa = bitwise_isa(8)
        program = Program((isa.make_instruction("XOR", 0, 1),), (2,))
        spec = FunctionSpec(2, 1, lambda a, b: a ^ b)
        result = verify(
            program,
            isa,
            spec,
            max_exhaustive_bits=8,
            random_trials=10,
        )
        self.assertIs(result.status, VerificationStatus.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
