from __future__ import annotations

import unittest
from pathlib import Path

from zxc import (
    AutomatonIR,
    AutomatonState,
    Condition,
    GlobalCostModel,
    Immediate,
    IRInstruction,
    Register,
    Transition,
    X86_64CostProfile,
    X86_64Subset,
    count_x86_64_assembly_instructions,
    optimize_automaton_global,
)
from zxc.global_search import _candidate_cost
from zxc.verify import all_inputs


class X86_64CostProfileTests(unittest.TestCase):
    def _ir(self) -> AutomatonIR:
        return AutomatonIR(
            width=4,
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

    def _initial_machine(self, profile: X86_64CostProfile):
        ir = self._ir()
        return optimize_automaton_global(
            ir,
            profile.make_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            max_exhaustive_bits=4,
            max_cost_exhaustive_bits=4,
            cost_model=profile.make_cost_model(),
        )

    def test_checked_in_control_profile_is_loadable(self):
        profile_path = (
            Path(__file__).resolve().parents[1]
            / "profiles"
            / "x86_64_stack_slot_latency.json"
        )
        profile = X86_64CostProfile.from_json_file(profile_path)
        self.assertEqual(profile.name, "x86-64-stack-slot-latency-v1")
        self.assertEqual(profile.branch_mispredict_latency, 0.5)
        self.assertEqual(profile.assembly_instruction_weight, 0.0)

    def test_global_cost_model_preserves_legacy_positional_arguments(self):
        model = GlobalCostModel(0.1, 0.2, 0.3, "worst", 99)
        self.assertEqual(model.edge_argument_latency, 0.1)
        self.assertEqual(model.branch_latency, 0.2)
        self.assertEqual(model.return_value_latency, 0.3)
        self.assertEqual(model.aggregation, "worst")
        self.assertEqual(model.max_trace_steps, 99)
        self.assertEqual(model.branch_mispredict_latency, 0.0)

    def test_default_profile_builds_backend_adjusted_opcode_costs(self):
        profile = X86_64CostProfile()
        isa = profile.make_isa(8)
        self.assertEqual(isa.opcode("ADD").latency, 1.0)
        self.assertEqual(isa.opcode("NAND").latency, 2.0)
        self.assertEqual(isa.opcode("CONST0").latency, 0.0)

    def test_latency_profile_matches_global_critical_path_model(self):
        profile = X86_64CostProfile(
            opcode_latencies={"ADD": 1.75},
            branch_latency=0.4,
            edge_argument_latency=0.6,
        )
        result = self._initial_machine(profile)
        inputs = tuple(all_inputs(1, 4))
        expected = _candidate_cost(
            result.best_machine,
            result.isa,
            inputs,
            GlobalCostModel(
                branch_latency=profile.branch_latency,
                edge_argument_latency=profile.edge_argument_latency,
                return_value_latency=profile.return_value_latency,
                aggregation=profile.aggregation,
            ),
        )
        actual = profile.make_cost_model()(result.best_machine, result.isa, inputs)
        self.assertEqual(actual, expected)
        self.assertAlmostEqual(result.initial_cost, expected)

    def test_assembly_size_objective_uses_backend_instruction_proxy(self):
        profile = X86_64CostProfile(
            latency_weight=0.0,
            assembly_instruction_weight=1.0,
        )
        result = self._initial_machine(profile)
        assembly = X86_64Subset().emit(result.to_automaton_ir())
        expected = count_x86_64_assembly_instructions(assembly)
        actual = profile.make_cost_model()(
            result.best_machine,
            result.isa,
            tuple(all_inputs(1, 4)),
        )
        self.assertEqual(actual, expected)
        self.assertGreater(expected, 0)

    def test_weighted_objective_adds_latency_and_static_size_proxy(self):
        profile = X86_64CostProfile(
            opcode_latencies={"ADD": 1.5},
            latency_weight=2.0,
            assembly_instruction_weight=0.25,
        )
        result = self._initial_machine(profile)
        inputs = tuple(all_inputs(1, 4))
        latency = _candidate_cost(
            result.best_machine,
            result.isa,
            inputs,
            GlobalCostModel(
                branch_latency=profile.branch_latency,
                edge_argument_latency=profile.edge_argument_latency,
                return_value_latency=profile.return_value_latency,
                aggregation=profile.aggregation,
            ),
        )
        assembly = X86_64Subset().emit(result.to_automaton_ir())
        size_proxy = count_x86_64_assembly_instructions(assembly)
        expected = 2.0 * latency + 0.25 * size_proxy
        self.assertEqual(
            profile.make_cost_model()(result.best_machine, result.isa, inputs),
            expected,
        )

    def test_branch_mispredict_cost_uses_sampled_guard_outcomes(self):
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
                            None,
                            Condition("EQ", Register(0), Immediate(0)),
                            (Register(0),),
                        ),
                        Transition(None, arguments=(Register(0),)),
                    ),
                ),
            ),
            initial_state="entry",
        )
        no_penalty = X86_64CostProfile()
        penalized = X86_64CostProfile(branch_mispredict_latency=8.0)
        machine_result = optimize_automaton_global(
            ir,
            no_penalty.make_isa(ir.width),
            extra_params=0,
            extra_instruction_slots=0,
            iterations=0,
            gradient_steps=0,
            max_exhaustive_bits=4,
            max_cost_exhaustive_bits=4,
            cost_model=no_penalty.make_cost_model(),
        )
        inputs = tuple(all_inputs(1, ir.width))
        plain_score = no_penalty.make_cost_model()(
            machine_result.best_machine, machine_result.isa, inputs
        )
        penalized_score = penalized.make_cost_model()(
            machine_result.best_machine, machine_result.isa, inputs
        )
        # EQ(x, 0) is true for one of four inputs; a static-majority profile
        # charges one estimated miss per four invocations.
        self.assertAlmostEqual(penalized_score - plain_score, 2.0)

    def test_profile_json_round_trip_and_affine_native_prediction(self):
        profile = X86_64CostProfile(
            name="test-host-profile",
            opcode_latencies={"ADD": 1.25},
            branch_mispredict_latency=0.5,
            calibration={
                "metric": "thread_cpu_ns_per_call",
                "intercept_ns": 1.5,
                "ns_per_model_unit": 0.75,
                "pearson_r": 0.9,
                "target_environment": {
                    "cpu_models": ["Test CPU"],
                    "compilers": ["GCC test"],
                },
            },
        )
        restored = X86_64CostProfile.from_record(profile.to_record())
        wrapped = X86_64CostProfile.from_record({"cost_profile": profile.to_record()})
        self.assertEqual(wrapped.name, profile.name)
        self.assertEqual(restored.name, profile.name)
        self.assertEqual(dict(restored.opcode_latencies), dict(profile.opcode_latencies))
        self.assertEqual(restored.branch_mispredict_latency, 0.5)
        self.assertIsNone(restored.predict_native_ns(4.0))
        self.assertAlmostEqual(
            restored.predict_native_ns(4.0, cpu_model="Test CPU", compiler="GCC test")
            or 0.0,
            4.5,
        )
        self.assertIsNone(
            restored.predict_native_ns(4.0, cpu_model="Other CPU", compiler="GCC test")
        )
        self.assertIsNone(X86_64CostProfile().predict_native_ns(4.0))

    def test_profile_rejects_mismatched_isa_latencies(self):
        profile = X86_64CostProfile(opcode_latencies={"ADD": 1.75})
        result = self._initial_machine(profile)
        default_isa = X86_64CostProfile().make_isa(4)
        with self.assertRaisesRegex(ValueError, "profile and ISA latency differ"):
            profile.make_cost_model()(result.best_machine, default_isa, ((0,),))

    def test_profile_validates_objective_weights(self):
        with self.assertRaisesRegex(ValueError, "at least one objective weight"):
            X86_64CostProfile(latency_weight=0.0, assembly_instruction_weight=0.0)
        with self.assertRaisesRegex(ValueError, "unsupported x86-64 profile opcode"):
            X86_64CostProfile(opcode_latencies={"FOO": 1.0})


if __name__ == "__main__":
    unittest.main()
