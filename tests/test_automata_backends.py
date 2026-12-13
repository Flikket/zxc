import ctypes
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
    Immediate,
    InputValue,
    IRInstruction,
    MiniISA,
    Program,
    Register,
    Transition,
    X86_64Subset,
    lower_naive,
    mini_bitvector_isa,
    optimize_automaton_blocks,
)


def branching_ir(width=64):
    return AutomatonIR(
        width=width,
        num_inputs=2,
        num_outputs=1,
        states=(
            AutomatonState(
                "entry",
                num_params=2,
                num_registers=3,
                instructions=(IRInstruction("ADD", 2, (Register(0), Register(1))),),
                transitions=(
                    Transition(
                        "equal_five",
                        condition=Condition("EQ", Register(2), Immediate(5)),
                        arguments=(Register(2),),
                    ),
                    Transition("otherwise", arguments=(Register(2),)),
                ),
            ),
            AutomatonState(
                "equal_five",
                num_params=1,
                num_registers=1,
                instructions=(IRInstruction("XOR", 0, (Register(0), Immediate(15))),),
                transitions=(Transition(None, arguments=(Register(0),)),),
            ),
            AutomatonState(
                "otherwise",
                num_params=1,
                num_registers=1,
                instructions=(IRInstruction("ADD", 0, (Register(0), Immediate(1))),),
                transitions=(Transition(None, arguments=(Register(0),)),),
            ),
        ),
        initial_state="entry",
    )


class AutomataBackendTests(unittest.TestCase):
    def test_explicit_edge_arguments_are_the_inter_block_abi(self):
        ir = branching_ir()
        target = MiniISA(64)
        machine_code = target.lower_naive(ir)
        self.assertEqual(ir.execute((2, 3)), (10,))
        self.assertEqual(ir.execute((1, 1)), (3,))
        self.assertEqual(ir.as_spec().expected((2, 3), 64), (10,))
        self.assertEqual(machine_code.execute((2, 3)), ir.execute((2, 3)))
        self.assertEqual(machine_code.execute((1, 1)), ir.execute((1, 1)))
        self.assertTrue(
            any(
                instruction.opcode == "MOVI"
                for state in machine_code.states
                for instruction in state.instructions
            )
        )
        self.assertEqual(lower_naive(ir).execute((2, 3)), (10,))

    def test_block_optimizer_removes_dead_computations(self):
        ir = AutomatonIR(
            width=1,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    num_params=2,
                    num_registers=4,
                    instructions=(
                        IRInstruction("ADD", 2, (Register(0), Register(1))),
                        IRInstruction("XOR", 3, (Register(0), Register(1))),
                        IRInstruction("NOT", 2, (Register(2),)),
                    ),
                    transitions=(Transition(None, arguments=(Register(3),)),),
                ),
            ),
            initial_state="entry",
        )
        result = optimize_automaton_blocks(
            ir,
            mini_bitvector_isa(1),
            iterations=0,
            gradient_steps=0,
            seed=5,
        )
        optimized = result.ir
        self.assertEqual(len(optimized.states[0].instructions), 1)
        self.assertEqual(optimized.states[0].instructions[0].opcode, "XOR")
        for left in range(2):
            for right in range(2):
                self.assertEqual(optimized.execute((left, right)), ir.execute((left, right)))

    def test_block_optimizer_preserves_guards_and_edge_payloads(self):
        ir = branching_ir(width=1)
        result = optimize_automaton_blocks(
            ir,
            mini_bitvector_isa(1),
            iterations=0,
            gradient_steps=1,
            seed=17,
        )
        for left in range(2):
            for right in range(2):
                self.assertEqual(result.ir.execute((left, right)), ir.execute((left, right)))
        self.assertEqual(
            tuple(block.state_name for block in result.blocks),
            tuple(state.name for state in ir.states),
        )

    def test_edges_can_reorder_duplicate_and_create_target_parameters(self):
        ir = AutomatonIR(
            width=8,
            num_inputs=2,
            num_outputs=2,
            states=(
                AutomatonState(
                    "entry",
                    num_params=2,
                    num_registers=2,
                    transitions=(
                        Transition(
                            "swap",
                            arguments=(Register(1), Register(0)),
                        ),
                    ),
                ),
                AutomatonState(
                    "swap",
                    num_params=2,
                    num_registers=2,
                    transitions=(
                        Transition(
                            None,
                            arguments=(Register(0), Register(0)),
                        ),
                    ),
                ),
            ),
            initial_state="entry",
        )
        self.assertEqual(ir.execute((7, 9)), (9, 9))
        self.assertEqual(lower_naive(ir).execute((7, 9)), (9, 9))

    @unittest.skipUnless(shutil.which("gcc") and platform.machine() == "x86_64", "needs x86-64 gcc")
    def test_x86_self_edge_stages_permuted_arguments_before_writing_parameters(self):
        ir = AutomatonIR(
            width=64,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "rotate",
                    num_params=3,
                    num_registers=3,
                    instructions=(IRInstruction("SUB", 2, (Register(2), Immediate(1))),),
                    transitions=(
                        Transition(
                            None,
                            condition=Condition("EQ", Register(2), Immediate(0)),
                            arguments=(Register(0),),
                        ),
                        Transition(
                            "rotate",
                            arguments=(Register(1), Register(0), Register(2)),
                        ),
                    ),
                ),
            ),
            initial_state="rotate",
            entry_arguments=(InputValue(0), InputValue(1), Immediate(2)),
        )
        self.assertEqual(ir.execute((7, 9)), (9,))
        assembly = X86_64Subset().emit(ir, "zxc_rotate_fn")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "rotate.s"
            library = Path(directory) / "rotate.so"
            source.write_text(assembly)
            subprocess.run(
                ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            function = ctypes.CDLL(str(library)).zxc_rotate_fn
            function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            function.restype = ctypes.c_uint64
            self.assertEqual(function(7, 9), 9)

    def test_automaton_can_loop_and_step_limit_stops_nontermination(self):
        loop = AutomatonIR(
            width=8,
            num_inputs=1,
            num_outputs=1,
            states=(
                AutomatonState(
                    "count_down",
                    num_params=2,
                    num_registers=2,
                    instructions=(
                        IRInstruction("ADD", 1, (Register(1), Immediate(1))),
                        IRInstruction("SUB", 0, (Register(0), Immediate(1))),
                    ),
                    transitions=(
                        Transition(
                            "count_down",
                            condition=Condition("NE", Register(0), Immediate(0)),
                            arguments=(Register(0), Register(1)),
                        ),
                        Transition(None, arguments=(Register(1),)),
                    ),
                ),
            ),
            initial_state="count_down",
            entry_arguments=(InputValue(0), Immediate(0)),
        )
        self.assertEqual(loop.execute((3,), max_steps=4), (3,))
        self.assertEqual(lower_naive(loop).execute((3,), max_steps=4), (3,))
        with self.assertRaises(ExecutionLimitError):
            loop.execute((3,), max_steps=2)

    def test_full_toy_alu_and_x86_subset_match_ir(self):
        ir = AutomatonIR(
            width=64,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    num_params=2,
                    num_registers=3,
                    instructions=(
                        IRInstruction("ADD", 2, (Register(0), Register(1))),
                        IRInstruction("SUB", 2, (Register(2), Immediate(3))),
                        IRInstruction("AND", 2, (Register(2), Immediate(255))),
                        IRInstruction("OR", 2, (Register(2), Immediate(16))),
                        IRInstruction("XOR", 2, (Register(2), Immediate(5))),
                        IRInstruction("NOT", 2, (Register(2),)),
                    ),
                    transitions=(Transition(None, arguments=(Register(2),)),),
                ),
            ),
            initial_state="entry",
        )
        mini = lower_naive(ir)
        for inputs in ((0x42, 0x12), (0, 0), (0xFFFF, 0x100)):
            self.assertEqual(mini.execute(inputs), ir.execute(inputs))

        if not (shutil.which("gcc") and platform.machine() == "x86_64"):
            self.skipTest("needs x86-64 gcc")
        assembly = X86_64Subset().emit(ir, "zxc_alu_fn")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "alu.s"
            library = Path(directory) / "alu.so"
            source.write_text(assembly)
            subprocess.run(
                ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            function = ctypes.CDLL(str(library)).zxc_alu_fn
            function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            function.restype = ctypes.c_uint64
            for inputs in ((0x42, 0x12), (0, 0), (0xFFFF, 0x100)):
                self.assertEqual(function(*inputs), ir.execute(inputs)[0])

    @unittest.skipUnless(shutil.which("gcc") and platform.machine() == "x86_64", "needs x86-64 gcc")
    def test_x86_64_emission_assembles_and_matches_ir(self):
        ir = branching_ir()
        assembly = X86_64Subset().emit(ir, "zxc_test_fn")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "test.s"
            library = Path(directory) / "test.so"
            source.write_text(assembly)
            subprocess.run(
                ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            function = ctypes.CDLL(str(library)).zxc_test_fn
            function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            function.restype = ctypes.c_uint64
            for inputs in ((2, 3), (1, 1), (0, 5), (100, 200)):
                self.assertEqual(function(*inputs), ir.execute(inputs)[0])

    @unittest.skipUnless(shutil.which("gcc") and platform.machine() == "x86_64", "needs x86-64 gcc")
    def test_optimized_mini_isa_program_emits_to_x86(self):
        isa = mini_bitvector_isa(64)
        program = Program((isa.make_instruction("NAND", 0, 1),), (2,))
        assembly = X86_64Subset().emit_program(program, isa, 2, "zxc_nand_fn")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "nand.s"
            library = Path(directory) / "nand.so"
            source.write_text(assembly)
            subprocess.run(
                ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            function = ctypes.CDLL(str(library)).zxc_nand_fn
            function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            function.restype = ctypes.c_uint64
            for left, right in ((0, 0), (0, 1), (1, 1), (0xFF, 0xF0)):
                self.assertEqual(function(left, right), (~(left & right)) & ((1 << 64) - 1))

    @unittest.skipUnless(shutil.which("gcc") and platform.machine() == "x86_64", "needs x86-64 gcc")
    def test_straight_line_constants_emit_their_exact_masked_values(self):
        width = 8
        isa = mini_bitvector_isa(width)
        mask = (1 << width) - 1
        programs = {
            "zxc_const0_fn": Program((isa.make_instruction("CONST0"),), (2,)),
            "zxc_const1_fn": Program((isa.make_instruction("CONST1"),), (2,)),
            "zxc_const1_xor_fn": Program(
                (isa.make_instruction("CONST1"), isa.make_instruction("XOR", 2, 0)),
                (3,),
            ),
        }
        # CONST1 is all ones, not the integer one, for any width above one bit.
        self.assertEqual(isa.execute(programs["zxc_const1_fn"], 2, (5, 9)), (mask,))
        self.assertEqual(
            isa.execute(programs["zxc_const1_xor_fn"], 2, (5, 9)), (mask ^ 5,)
        )
        for symbol, program in programs.items():
            expected = isa.execute(program, 2, (5, 9))
            assembly = X86_64Subset().emit_program(program, isa, 2, symbol)
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "const.s"
                library = Path(directory) / "const.so"
                source.write_text(assembly)
                subprocess.run(
                    ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                function = getattr(ctypes.CDLL(str(library)), symbol)
                function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
                function.restype = ctypes.c_uint64
                self.assertEqual(function(5, 9), expected[0])

    @unittest.skipUnless(shutil.which("gcc") and platform.machine() == "x86_64", "needs x86-64 gcc")
    def test_x86_64_masks_narrow_bitvector_results(self):
        ir = AutomatonIR(
            width=8,
            num_inputs=2,
            num_outputs=1,
            states=(
                AutomatonState(
                    "entry",
                    num_params=2,
                    num_registers=3,
                    instructions=(IRInstruction("ADD", 2, (Register(0), Register(1))),),
                    transitions=(Transition(None, arguments=(Register(2),)),),
                ),
            ),
            initial_state="entry",
        )
        assembly = X86_64Subset().emit(ir, "zxc_narrow_fn")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "narrow.s"
            library = Path(directory) / "narrow.so"
            source.write_text(assembly)
            subprocess.run(
                ["gcc", "-shared", "-fPIC", str(source), "-o", str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            function = ctypes.CDLL(str(library)).zxc_narrow_fn
            function.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
            function.restype = ctypes.c_uint64
            self.assertEqual(function(250, 20), 14)


if __name__ == "__main__":
    unittest.main()
