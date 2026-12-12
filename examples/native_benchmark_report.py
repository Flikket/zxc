"""Compile, verify, and measure baseline versus optimized FSM candidates.

Run from the repository root with:

    PYTHONPATH=src python examples/native_benchmark_report.py --pin-cpu 0

The runner uses the x86-64 subset backend and GNU GCC/binutils. An optional
``--cost-profile`` JSON selects a target objective; ``--pin-cpu`` records and
pins the process affinity. Timings are host-specific microbenchmarks, not
portable performance claims.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from global_benchmarks import Benchmark, all_benchmarks
from zxc import (
    AutomatonIR,
    Immediate,
    InputValue,
    Register,
    VerificationStatus,
    X86_64CostProfile,
    X86_64Subset,
    count_x86_64_assembly_instructions,
    optimize_automaton_global,
)
from zxc.verify import all_inputs


MAX_EXHAUSTIVE_NATIVE_INPUT_BITS = 16


def _run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"required tool not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip() or str(exc)
        raise RuntimeError(f"command failed: {' '.join(command)}\n{detail}") from exc


def _count_instructions(ir: AutomatonIR) -> int:
    return sum(len(state.instructions) for state in ir.states)


def _operand_record(operand: Register | Immediate | InputValue) -> dict[str, int | str]:
    if isinstance(operand, Register):
        return {"kind": "register", "index": operand.index}
    if isinstance(operand, Immediate):
        return {"kind": "immediate", "value": operand.value}
    if isinstance(operand, InputValue):
        return {"kind": "input", "index": operand.index}
    raise TypeError(f"unsupported IR operand: {operand!r}")


def _ir_record(ir: AutomatonIR) -> dict[str, object]:
    states: list[dict[str, object]] = []
    for state in ir.states:
        instructions = [
            {
                "opcode": instruction.opcode,
                "dst": instruction.dst,
                "operands": [_operand_record(operand) for operand in instruction.operands],
            }
            for instruction in state.instructions
        ]
        transitions: list[dict[str, object]] = []
        for edge in state.transitions:
            condition: dict[str, object] | None = None
            if edge.condition is not None:
                condition = {
                    "opcode": edge.condition.opcode,
                    "lhs": _operand_record(edge.condition.lhs),
                    "rhs": _operand_record(edge.condition.rhs),
                }
            transitions.append(
                {
                    "target": edge.target,
                    "condition": condition,
                    "arguments": [_operand_record(value) for value in edge.arguments],
                }
            )
        states.append(
            {
                "name": state.name,
                "num_params": state.num_params,
                "num_registers": state.num_registers,
                "instructions": instructions,
                "transitions": transitions,
            }
        )
    return {
        "width_bits": ir.width,
        "num_inputs": ir.num_inputs,
        "num_outputs": ir.num_outputs,
        "initial_state": ir.initial_state,
        "entry_arguments": [
            _operand_record(value) for value in ir.entry_arguments or ()
        ],
        "states": states,
    }


def _c_parameters(num_inputs: int) -> str:
    if num_inputs == 0:
        return "void"
    return ", ".join(f"uint64_t arg{index}" for index in range(num_inputs))


def _c_call(symbol: str, code_name: str, width: int, num_inputs: int) -> str:
    mask = (1 << width) - 1
    arguments = [
        f"(({code_name} >> {index * width}) & UINT64_C(0x{mask:x}))"
        for index in range(num_inputs)
    ]
    return f"{symbol}({', '.join(arguments)})" if arguments else f"{symbol}()"


def _c_driver(ir: AutomatonIR, expected: Sequence[int]) -> str:
    parameters = _c_parameters(ir.num_inputs)
    domain_size = len(expected)
    baseline_code = _c_call("zxc_baseline", "code", ir.width, ir.num_inputs)
    optimized_code = _c_call("zxc_optimized", "code", ir.width, ir.num_inputs)
    baseline_sample = _c_call("zxc_baseline", "i", ir.width, ir.num_inputs)
    optimized_sample = _c_call("zxc_optimized", "i", ir.width, ir.num_inputs)
    expected_values = ",\n    ".join(f"UINT64_C(0x{value:x})" for value in expected)

    return f'''#define _GNU_SOURCE
#define _POSIX_C_SOURCE 199309L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if defined(CLOCK_MONOTONIC_RAW)
#define ZXC_BENCH_CLOCK CLOCK_MONOTONIC_RAW
#else
#define ZXC_BENCH_CLOCK CLOCK_MONOTONIC
#endif

extern uint64_t zxc_baseline({parameters});
extern uint64_t zxc_optimized({parameters});

static const uint64_t expected[{domain_size}] = {{
    {expected_values}
}};
static volatile uint64_t benchmark_sink;

static int check_all_inputs(void) {{
    for (uint64_t code = 0; code < UINT64_C({domain_size}); ++code) {{
        uint64_t want = expected[code];
        uint64_t baseline = {baseline_code};
        uint64_t optimized = {optimized_code};
        if (baseline != want || optimized != want) {{
            fprintf(stderr,
                    "native mismatch at encoded input %" PRIu64
                    ": expected %" PRIu64 ", baseline %" PRIu64
                    ", optimized %" PRIu64 "\\n",
                    code, want, baseline, optimized);
            return 1;
        }}
    }}
    return 0;
}}

#if defined(CLOCK_THREAD_CPUTIME_ID)
#define ZXC_HAS_THREAD_CLOCK 1
#else
#define ZXC_HAS_THREAD_CLOCK 0
#endif

struct zxc_sample {{
    double wall_ns;
    double thread_cpu_ns;
}};

static double elapsed_ns(struct timespec start, struct timespec end) {{
    return (double)(end.tv_sec - start.tv_sec) * 1e9
         + (double)(end.tv_nsec - start.tv_nsec);
}}

static struct zxc_sample measure_baseline(uint64_t iterations) {{
    struct timespec wall_start, wall_end, cpu_start, cpu_end;
    uint64_t sum = 0;
    if (clock_gettime(ZXC_BENCH_CLOCK, &wall_start) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#if ZXC_HAS_THREAD_CLOCK
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_start) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#else
    cpu_start = wall_start;
#endif
    for (uint64_t i = 0; i < iterations; ++i) sum += {baseline_sample};
    if (clock_gettime(ZXC_BENCH_CLOCK, &wall_end) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#if ZXC_HAS_THREAD_CLOCK
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_end) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#else
    cpu_end = wall_end;
#endif
    benchmark_sink = sum;
    return (struct zxc_sample){{elapsed_ns(wall_start, wall_end), elapsed_ns(cpu_start, cpu_end)}};
}}

static struct zxc_sample measure_optimized(uint64_t iterations) {{
    struct timespec wall_start, wall_end, cpu_start, cpu_end;
    uint64_t sum = 0;
    if (clock_gettime(ZXC_BENCH_CLOCK, &wall_start) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#if ZXC_HAS_THREAD_CLOCK
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_start) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#else
    cpu_start = wall_start;
#endif
    for (uint64_t i = 0; i < iterations; ++i) sum += {optimized_sample};
    if (clock_gettime(ZXC_BENCH_CLOCK, &wall_end) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#if ZXC_HAS_THREAD_CLOCK
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_end) != 0) return (struct zxc_sample){{-1.0, -1.0}};
#else
    cpu_end = wall_end;
#endif
    benchmark_sink = sum;
    return (struct zxc_sample){{elapsed_ns(wall_start, wall_end), elapsed_ns(cpu_start, cpu_end)}};
}}

int main(int argc, char **argv) {{
    if (argc != 3) return 2;
    uint64_t iterations = strtoull(argv[1], NULL, 10);
    uint64_t repeats = strtoull(argv[2], NULL, 10);
    if (iterations == 0 || repeats == 0 || check_all_inputs() != 0) return 3;

    uint64_t warmup = iterations / 10;
    if (warmup < UINT64_C(10000)) warmup = UINT64_C(10000);
    (void)measure_baseline(warmup);
    (void)measure_optimized(warmup);

    for (uint64_t repeat = 0; repeat < repeats; ++repeat) {{
        struct zxc_sample baseline, optimized;
        if ((repeat & 1U) == 0) {{
            baseline = measure_baseline(iterations);
            optimized = measure_optimized(iterations);
        }} else {{
            optimized = measure_optimized(iterations);
            baseline = measure_baseline(iterations);
        }}
        if (baseline.wall_ns < 0.0 || optimized.wall_ns < 0.0
            || baseline.thread_cpu_ns < 0.0 || optimized.thread_cpu_ns < 0.0) return 4;
        printf("%" PRIu64 ",%.6f,%.6f,%.6f,%.6f\\n",
               repeat, baseline.wall_ns, optimized.wall_ns,
               baseline.thread_cpu_ns, optimized.thread_cpu_ns);
    }}
    return 0;
}}
'''


def _symbol_size(nm: str, object_file: Path, symbol: str) -> int:
    output = _run((nm, "-S", "--defined-only", str(object_file))).stdout
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[-1] == symbol:
            return int(fields[-3], 16)
    raise RuntimeError(f"symbol {symbol!r} not found in {object_file.name}")


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    rank = (len(ordered) - 1) * fraction
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution_summary(values: Sequence[float]) -> dict[str, float]:
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    return {
        "median": median,
        "p25": _percentile(values, 0.25),
        "p75": _percentile(values, 0.75),
        "mad": statistics.median(deviations),
    }


def _native_expected(ir: AutomatonIR) -> list[int]:
    domain_bits = ir.width * ir.num_inputs
    if domain_bits > MAX_EXHAUSTIVE_NATIVE_INPUT_BITS:
        raise ValueError(
            f"{ir.width}-bit IR with {ir.num_inputs} inputs has {domain_bits} domain bits; "
            f"native exhaustive checking is capped at {MAX_EXHAUSTIVE_NATIVE_INPUT_BITS}"
        )
    mask = (1 << ir.width) - 1
    expected: list[int] = []
    for encoded in range(1 << domain_bits):
        inputs = tuple(
            (encoded >> (index * ir.width)) & mask
            for index in range(ir.num_inputs)
        )
        outputs = ir.execute(inputs)
        if len(outputs) != 1:
            raise ValueError("native benchmark runner currently requires one output")
        expected.append(outputs[0])
    return expected


def _verify_ir_candidate(benchmark: Benchmark, result, candidate: AutomatonIR) -> None:
    if result.best_verification.status is not VerificationStatus.VERIFIED:
        raise RuntimeError(
            f"{benchmark.name}: optimizer did not prove its best candidate: "
            f"{result.best_verification.detail}"
        )
    for inputs in all_inputs(benchmark.ir.num_inputs, benchmark.ir.width):
        expected = benchmark.ir.execute(inputs)
        machine_result = result.best_machine.execute(result.isa, inputs)
        lowered_result = candidate.execute(inputs)
        if expected != machine_result or expected != lowered_result:
            raise RuntimeError(
                f"{benchmark.name}: IR mismatch for {inputs}: "
                f"source={expected}, machine={machine_result}, lowered={lowered_result}"
            )


def _measure_one(
    benchmark: Benchmark,
    *,
    compiler: str,
    nm: str,
    iterations: int,
    repeats: int,
    cost_profile: X86_64CostProfile,
    cpu_model: str | None,
    compiler_version: str,
) -> dict[str, object]:
    isa = cost_profile.make_isa(benchmark.ir.width)
    result = optimize_automaton_global(
        benchmark.ir,
        isa,
        extra_params=benchmark.extra_params,
        extra_instruction_slots=benchmark.extra_instruction_slots,
        iterations=benchmark.iterations,
        gradient_steps=benchmark.gradient_steps,
        global_proposal_probability=benchmark.global_proposal_probability,
        cost_model=cost_profile.make_cost_model(),
        max_exhaustive_bits=16,
        max_cost_exhaustive_bits=10,
        seed=benchmark.seed,
    )
    candidate = result.to_automaton_ir()
    _verify_ir_candidate(benchmark, result, candidate)
    expected = _native_expected(benchmark.ir)

    backend = X86_64Subset()
    baseline_assembly = backend.emit(benchmark.ir, symbol="zxc_baseline")
    optimized_assembly = backend.emit(candidate, symbol="zxc_optimized")

    with tempfile.TemporaryDirectory(prefix="zxc-native-bench-") as temporary:
        directory = Path(temporary)
        baseline_source = directory / "baseline.s"
        optimized_source = directory / "optimized.s"
        driver_source = directory / "driver.c"
        baseline_object = directory / "baseline.o"
        optimized_object = directory / "optimized.o"
        executable = directory / "benchmark"

        baseline_source.write_text(baseline_assembly)
        optimized_source.write_text(optimized_assembly)
        driver_source.write_text(_c_driver(benchmark.ir, expected))
        _run((compiler, "-c", str(baseline_source), "-o", str(baseline_object)))
        _run((compiler, "-c", str(optimized_source), "-o", str(optimized_object)))
        _run(
            (
                compiler,
                "-O2",
                "-std=c11",
                str(driver_source),
                str(baseline_object),
                str(optimized_object),
                "-o",
                str(executable),
            )
        )

        process = _run((str(executable), str(iterations), str(repeats)))
        samples: list[dict[str, float | int]] = []
        for line in process.stdout.splitlines():
            (
                repeat_text,
                baseline_wall_text,
                optimized_wall_text,
                baseline_cpu_text,
                optimized_cpu_text,
            ) = line.split(",")
            baseline_wall_ns = float(baseline_wall_text)
            optimized_wall_ns = float(optimized_wall_text)
            baseline_cpu_ns = float(baseline_cpu_text)
            optimized_cpu_ns = float(optimized_cpu_text)
            samples.append(
                {
                    "repeat": int(repeat_text),
                    "baseline_wall_elapsed_ms": baseline_wall_ns / 1e6,
                    "optimized_wall_elapsed_ms": optimized_wall_ns / 1e6,
                    "baseline_thread_cpu_elapsed_ms": baseline_cpu_ns / 1e6,
                    "optimized_thread_cpu_elapsed_ms": optimized_cpu_ns / 1e6,
                    "baseline_wall_ns_per_call": baseline_wall_ns / iterations,
                    "optimized_wall_ns_per_call": optimized_wall_ns / iterations,
                    "baseline_thread_cpu_ns_per_call": baseline_cpu_ns / iterations,
                    "optimized_thread_cpu_ns_per_call": optimized_cpu_ns / iterations,
                }
            )
        if len(samples) != repeats:
            raise RuntimeError(
                f"{benchmark.name}: expected {repeats} timing samples, got {len(samples)}"
            )

        baseline_wall_values = [
            float(sample["baseline_wall_ns_per_call"]) for sample in samples
        ]
        optimized_wall_values = [
            float(sample["optimized_wall_ns_per_call"]) for sample in samples
        ]
        baseline_cpu_values = [
            float(sample["baseline_thread_cpu_ns_per_call"]) for sample in samples
        ]
        optimized_cpu_values = [
            float(sample["optimized_thread_cpu_ns_per_call"]) for sample in samples
        ]
        paired_wall_speedups = [
            baseline / optimized
            for baseline, optimized in zip(baseline_wall_values, optimized_wall_values)
        ]
        paired_cpu_speedups = [
            baseline / optimized
            for baseline, optimized in zip(baseline_cpu_values, optimized_cpu_values)
        ]
        baseline_wall_summary = _distribution_summary(baseline_wall_values)
        optimized_wall_summary = _distribution_summary(optimized_wall_values)
        baseline_cpu_summary = _distribution_summary(baseline_cpu_values)
        optimized_cpu_summary = _distribution_summary(optimized_cpu_values)
        median_wall_speedup = statistics.median(paired_wall_speedups)
        median_cpu_speedup = statistics.median(paired_cpu_speedups)
        baseline_size = _symbol_size(nm, baseline_object, "zxc_baseline")
        optimized_size = _symbol_size(nm, optimized_object, "zxc_optimized")

    return {
        "name": benchmark.name,
        "description": benchmark.description,
        "source_ir": _ir_record(benchmark.ir),
        "lowered_ir": _ir_record(candidate),
        "program": {
            "width_bits": benchmark.ir.width,
            "input_count": benchmark.ir.num_inputs,
            "state_count": len(benchmark.ir.states),
            "source_instruction_count": _count_instructions(benchmark.ir),
            "lowered_instruction_count": _count_instructions(candidate),
        },
        "verification": {
            "status": result.best_verification.status.value,
            "ir_inputs_checked": result.best_verification.checked_inputs,
            "native_inputs_checked": len(expected),
        },
        "search": {
            "seed": benchmark.seed,
            "iterations_requested": benchmark.iterations,
            "gradient_steps": benchmark.gradient_steps,
            "global_proposal_probability": benchmark.global_proposal_probability,
            "extra_params": benchmark.extra_params,
            "extra_instruction_slots": benchmark.extra_instruction_slots,
            "proposals": result.proposals,
            "accepted_moves": result.accepted_moves,
            "verified_candidates": result.verified_candidates,
            "model_cost_before": result.initial_cost,
            "model_cost_best": result.best_cost,
            "predicted_native_ns_before": cost_profile.predict_native_ns(
                result.initial_cost,
                cpu_model=cpu_model,
                compiler=compiler_version,
            ),
            "predicted_native_ns_best": cost_profile.predict_native_ns(
                result.best_cost,
                cpu_model=cpu_model,
                compiler=compiler_version,
            ),
        },
        "native_x86_64": {
            "assembly_instruction_proxy": {
                "baseline": count_x86_64_assembly_instructions(baseline_assembly),
                "optimized": count_x86_64_assembly_instructions(optimized_assembly),
                "description": "static emitted instruction count; not encoded byte size",
            },
            "code_bytes": {
                "baseline": baseline_size,
                "optimized": optimized_size,
            },
            "timing": {
                "iterations_per_sample": iterations,
                "repeats": repeats,
                "warmup_iterations_per_variant": max(10_000, iterations // 10),
                "wall_clock": "CLOCK_MONOTONIC_RAW when available, otherwise CLOCK_MONOTONIC",
                "thread_clock": "CLOCK_THREAD_CPUTIME_ID when available, otherwise wall clock",
                "input_pattern": "repeating exhaustive input-domain enumeration",
                "baseline_wall_ns_per_call": baseline_wall_summary,
                "optimized_wall_ns_per_call": optimized_wall_summary,
                "median_paired_wall_speedup": median_wall_speedup,
                "baseline_thread_cpu_ns_per_call": baseline_cpu_summary,
                "optimized_thread_cpu_ns_per_call": optimized_cpu_summary,
                "median_paired_thread_cpu_speedup": median_cpu_speedup,
                "samples": samples,
            },
        },
    }


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _available_cpu_affinity() -> list[int] | None:
    if not hasattr(os, "sched_getaffinity"):
        return None
    return sorted(os.sched_getaffinity(0))


def _pin_process_to_cpu(cpu: int) -> list[int]:
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise ValueError("CPU pinning is not supported on this platform")
    allowed = set(os.sched_getaffinity(0))
    if cpu not in allowed:
        raise ValueError(
            f"CPU {cpu} is outside the process affinity mask {sorted(allowed)}"
        )
    os.sched_setaffinity(0, {cpu})
    return sorted(os.sched_getaffinity(0))


def main() -> None:
    benchmarks = all_benchmarks()
    choices = tuple(benchmark.name for benchmark in benchmarks)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=choices,
        help="select one or more cases (default: run the complete suite)",
    )
    parser.add_argument("--iterations", type=int, default=10_000_000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--extra-params",
        type=int,
        help="override per-block search parameter capacity",
    )
    parser.add_argument(
        "--extra-instruction-slots",
        type=int,
        help="override per-block search instruction-slot capacity",
    )
    parser.add_argument("--compiler", default="gcc")
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--cost-profile", type=Path, help="load an x86-64 profile JSON")
    parser.add_argument(
        "--pin-cpu",
        type=int,
        help="pin the process and child benchmark to this CPU",
    )
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1:
        parser.error("--iterations and --repeats must be positive")
    if args.extra_params is not None and args.extra_params < 0:
        parser.error("--extra-params must be non-negative")
    if args.extra_instruction_slots is not None and args.extra_instruction_slots < 0:
        parser.error("--extra-instruction-slots must be non-negative")
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        parser.error("native measurements require an x86-64 host")
    try:
        affinity = (
            _pin_process_to_cpu(args.pin_cpu)
            if args.pin_cpu is not None
            else _available_cpu_affinity()
        )
        cost_profile = (
            X86_64CostProfile.from_json_file(args.cost_profile)
            if args.cost_profile is not None
            else X86_64CostProfile()
        )
    except ValueError as exc:
        parser.error(str(exc))

    compiler = shutil.which(args.compiler)
    nm = shutil.which(args.nm)
    if compiler is None:
        parser.error(f"compiler not found: {args.compiler}")
    if nm is None:
        parser.error(f"nm tool not found: {args.nm}")

    compiler_version = _run((compiler, "--version")).stdout.splitlines()[0]
    cpu_model = _cpu_model()
    selected_names = set(args.benchmark or choices)
    selected = [benchmark for benchmark in benchmarks if benchmark.name in selected_names]
    selected = [
        replace(
            benchmark,
            **(
                {"extra_params": args.extra_params}
                if args.extra_params is not None
                else {}
            ),
            **(
                {"extra_instruction_slots": args.extra_instruction_slots}
                if args.extra_instruction_slots is not None
                else {}
            ),
        )
        for benchmark in selected
    ]
    report = {
        "schema_version": 2,
        "run_id": uuid.uuid4().hex,
        "cost_profile": cost_profile.to_record(),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": cpu_model,
            "cpu_affinity": affinity,
            "pinned_cpu": args.pin_cpu,
            "compiler": compiler_version,
            "compiler_flags": ["-O2", "-std=c11"],
            "assembly_backend": "zxc.X86_64Subset",
        },
        "method": (
            "Each baseline and optimized function is compiled separately. Native outputs "
            "are checked against the source IR over the complete finite input domain. "
            "A C harness warms up, alternates timing order, and uses long repeated samples; "
            "reports include median, p25, p75, and median absolute deviation for both wall "
            "and thread CPU time. Function text size is read from the object symbol table. "
            "The search objective and its x86-64 cost profile are included verbatim; the "
            "assembly-instruction proxy is reported separately from exact object bytes."
        ),
        "benchmarks": [
            _measure_one(
                benchmark,
                compiler=compiler,
                nm=nm,
                iterations=args.iterations,
                repeats=args.repeats,
                cost_profile=cost_profile,
                cpu_model=cpu_model,
                compiler_version=compiler_version,
            )
            for benchmark in selected
        ],
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(f"Wrote benchmark report to {args.output}")


if __name__ == "__main__":
    main()
