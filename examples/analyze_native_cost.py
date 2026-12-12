"""Analyze model/native correspondence across independent benchmark reports.

Example:

    PYTHONPATH=src python examples/analyze_native_cost.py \
      --metric thread_cpu --output /tmp/x86-cost-analysis.json \
      --profile-output /tmp/x86-cost-profile.json \
      /tmp/run-1.json /tmp/run-2.json /tmp/run-3.json

The profile's affine calibration predicts an absolute time from the selected
model score. It does not repair ranking errors; correlations, paired direction
agreement, and leave-one-benchmark-out error are reported to expose those.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

from zxc import X86_64CostProfile


def _median_summary(timing: Mapping[str, object], variant: str, metric: str) -> float:
    key = f"{variant}_{metric}_ns_per_call"
    summary = timing.get(key)
    if isinstance(summary, Mapping) and "median" in summary:
        return float(summary["median"])
    legacy_key = f"{variant}_median_ns_per_call"
    if legacy_key in timing:
        return float(timing[legacy_key])
    raise ValueError(f"report is missing timing field {key!r}")


def _read_profile(report: Mapping[str, object]) -> X86_64CostProfile:
    raw = report.get("cost_profile")
    if raw is None:
        # Schema-v1 reports used mini-ISA latency 1.0 for all opcodes and no
        # branch-outcome term; retain that exact score configuration.
        return X86_64CostProfile(
            name="legacy-global-cost-model-v1",
            opcode_latencies={
                name: 1.0
                for name in (
                    "ADD",
                    "SUB",
                    "AND",
                    "OR",
                    "XOR",
                    "NOT",
                    "NAND",
                    "NOR",
                    "XNOR",
                    "CONST0",
                    "CONST1",
                )
            },
        )
    if not isinstance(raw, Mapping):
        raise ValueError("report cost_profile must be an object")
    return X86_64CostProfile.from_record(raw)


def _profile_configuration(profile: X86_64CostProfile) -> str:
    record = profile.to_record()
    record["calibration"] = None
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _rank(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + end - 1) / 2.0 + 1.0
        for index in range(start, end):
            result[order[index]] = average_rank
        start = end
    return result


def _correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    mean_left = statistics.fmean(left)
    mean_right = statistics.fmean(right)
    covariance = sum(
        (x - mean_left) * (y - mean_right) for x, y in zip(left, right)
    )
    sum_left = sum((x - mean_left) ** 2 for x in left)
    sum_right = sum((y - mean_right) ** 2 for y in right)
    if sum_left == 0 or sum_right == 0:
        return None
    return covariance / math.sqrt(sum_left * sum_right)


def _fit_affine(
    scores: Sequence[float], times_ns: Sequence[float]
) -> tuple[float, float, float | None, float | None, float, float]:
    if len(scores) != len(times_ns) or not scores:
        raise ValueError("affine calibration requires matching non-empty samples")
    mean_score = statistics.fmean(scores)
    mean_time = statistics.fmean(times_ns)
    score_variance = sum((score - mean_score) ** 2 for score in scores)
    covariance = sum(
        (score - mean_score) * (time - mean_time)
        for score, time in zip(scores, times_ns)
    )
    slope = covariance / score_variance if score_variance else 0.0
    # A negative slope would make lower model scores look slower; keep the
    # calibration fail-safe and report the rank/correlation diagnostics.
    slope = max(0.0, slope)
    intercept = mean_time - slope * mean_score
    predictions = [intercept + slope * score for score in scores]
    residual_sum = sum(
        (actual - predicted) ** 2
        for actual, predicted in zip(times_ns, predictions)
    )
    total_sum = sum((actual - mean_time) ** 2 for actual in times_ns)
    rmse = math.sqrt(residual_sum / len(times_ns))
    r_squared = None if total_sum == 0 else 1.0 - residual_sum / total_sum
    pearson = _correlation(scores, times_ns)
    spearman = _correlation(_rank(scores), _rank(times_ns))
    return intercept, slope, pearson, spearman, r_squared if r_squared is not None else 0.0, rmse


def _leave_one_benchmark_out_rmse(
    observations: Sequence[Mapping[str, object]],
) -> float | None:
    benchmark_names = sorted({str(row["benchmark"]) for row in observations})
    if len(benchmark_names) < 2:
        return None
    errors: list[float] = []
    for held_out in benchmark_names:
        training = [row for row in observations if row["benchmark"] != held_out]
        testing = [row for row in observations if row["benchmark"] == held_out]
        intercept, slope, _, _, _, _ = _fit_affine(
            [float(row["model_score"]) for row in training],
            [float(row["native_ns_per_call"]) for row in training],
        )
        errors.extend(
            (
                float(row["native_ns_per_call"])
                - (intercept + slope * float(row["model_score"]))
            )
            ** 2
            for row in testing
        )
    return math.sqrt(sum(errors) / len(errors)) if errors else None


def _load_reports(paths: Sequence[Path]) -> tuple[list[dict[str, object]], X86_64CostProfile]:
    reports: list[dict[str, object]] = []
    profiles: list[X86_64CostProfile] = []
    for path in paths:
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read report {path}: {exc}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("benchmarks"), list):
            raise ValueError(f"{path}: expected a native benchmark report object")
        reports.append(record)
        profiles.append(_read_profile(record))
    if not reports:
        raise ValueError("provide at least one native benchmark report")
    run_ids = [str(report["run_id"]) for report in reports if report.get("run_id")]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("the same native report run_id was supplied more than once")
    base = profiles[0]
    fingerprint = _profile_configuration(base)
    for index, profile in enumerate(profiles[1:], start=1):
        if _profile_configuration(profile) != fingerprint:
            raise ValueError(
                f"report {paths[index]} uses a different cost profile; "
                "analyze matching runs together"
            )

    environment_keys = (
        "machine",
        "cpu_model",
        "compiler",
        "compiler_flags",
        "assembly_backend",
        "cpu_affinity",
        "pinned_cpu",
    )
    first_environment = reports[0].get("environment", {})
    if not isinstance(first_environment, Mapping):
        first_environment = {}
    target = {key: first_environment.get(key) for key in environment_keys}
    for index, report in enumerate(reports[1:], start=1):
        environment = report.get("environment", {})
        if not isinstance(environment, Mapping):
            environment = {}
        other = {key: environment.get(key) for key in environment_keys}
        if other != target:
            raise ValueError(
                f"report {paths[index]} has a different CPU/compiler target; "
                "analyze matching environments together"
            )
    return reports, base


def _observations(
    reports: Sequence[Mapping[str, object]], metric: str
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    value_key = "thread_cpu" if metric == "thread_cpu" else "wall"
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for report_index, report in enumerate(reports):
        benchmarks = report.get("benchmarks")
        if not isinstance(benchmarks, list):
            raise ValueError("report benchmarks field must be a list")
        for benchmark in benchmarks:
            if not isinstance(benchmark, Mapping):
                raise ValueError("benchmark report entry must be an object")
            name = str(benchmark.get("name", "unknown"))
            search = benchmark.get("search")
            native = benchmark.get("native_x86_64")
            if not isinstance(search, Mapping) or not isinstance(native, Mapping):
                raise ValueError(f"{name}: missing search/native_x86_64 section")
            timing = native.get("timing")
            sizes = native.get("code_bytes")
            proxies = native.get("assembly_instruction_proxy")
            if not isinstance(timing, Mapping) or not isinstance(sizes, Mapping):
                raise ValueError(f"{name}: missing timing/code_bytes section")
            for variant in ("baseline", "optimized"):
                score_key = "model_cost_before" if variant == "baseline" else "model_cost_best"
                time_value = _median_summary(timing, variant, value_key)
                if time_value <= 0:
                    raise ValueError(f"{name}/{variant}: measured time must be positive")
                row: dict[str, object] = {
                    "benchmark": name,
                    "variant": variant,
                    "report_index": report_index,
                    "model_score": float(search[score_key]),
                    "native_ns_per_call": time_value,
                    "code_bytes": float(sizes[variant]),
                }
                if isinstance(proxies, Mapping) and variant in proxies:
                    row["assembly_instruction_proxy"] = float(proxies[variant])
                grouped.setdefault((name, variant), []).append(row)

    observations: list[dict[str, object]] = []
    pairs: list[dict[str, object]] = []
    names = sorted({name for name, _ in grouped})
    for name in names:
        variants: dict[str, dict[str, object]] = {}
        for variant in ("baseline", "optimized"):
            rows = grouped.get((name, variant))
            if not rows:
                continue
            model_scores = [float(row["model_score"]) for row in rows]
            if max(model_scores) - min(model_scores) > 1e-9:
                raise ValueError(f"{name}/{variant}: model score changed across independent runs")
            record: dict[str, object] = {
                "benchmark": name,
                "variant": variant,
                "model_score": statistics.median(model_scores),
                "native_ns_per_call": statistics.median(
                    float(row["native_ns_per_call"]) for row in rows
                ),
                "code_bytes": statistics.median(float(row["code_bytes"]) for row in rows),
                "independent_reports": len(rows),
            }
            proxy_values = [
                float(row["assembly_instruction_proxy"])
                for row in rows
                if "assembly_instruction_proxy" in row
            ]
            if proxy_values:
                record["assembly_instruction_proxy"] = statistics.median(proxy_values)
            variants[variant] = record
            observations.append(record)
        if "baseline" not in variants or "optimized" not in variants:
            continue
        baseline, optimized = variants["baseline"], variants["optimized"]
        baseline_score = float(baseline["model_score"])
        optimized_score = float(optimized["model_score"])
        baseline_time = float(baseline["native_ns_per_call"])
        optimized_time = float(optimized["native_ns_per_call"])
        baseline_runs = {
            int(row["report_index"]): float(row["native_ns_per_call"])
            for row in grouped[(name, "baseline")]
        }
        optimized_runs = {
            int(row["report_index"]): float(row["native_ns_per_call"])
            for row in grouped[(name, "optimized")]
        }
        paired_run_speedups = [
            baseline_runs[index] / optimized_runs[index]
            for index in sorted(set(baseline_runs) & set(optimized_runs))
        ]
        pairs.append(
            {
                "benchmark": name,
                "model_cost_before": baseline_score,
                "model_cost_best": optimized_score,
                "native_ns_per_call_before": baseline_time,
                "native_ns_per_call_best": optimized_time,
                "native_speedup": baseline_time / optimized_time,
                "independent_report_speedups": paired_run_speedups,
                "independent_report_regressions": sum(
                    speedup < 1.0 for speedup in paired_run_speedups
                ),
                "all_independent_reports_improve": bool(paired_run_speedups)
                and all(speedup > 1.0 for speedup in paired_run_speedups),
                "code_bytes_before": baseline["code_bytes"],
                "code_bytes_best": optimized["code_bytes"],
                "code_bytes_delta": float(optimized["code_bytes"])
                - float(baseline["code_bytes"]),
                "model_improved": optimized_score < baseline_score,
                "native_improved": optimized_time < baseline_time,
                "median_runtime_regression_despite_model_improvement": (
                    optimized_score < baseline_score and optimized_time > baseline_time
                ),
            }
        )
    if not observations:
        raise ValueError("no comparable baseline/optimized benchmark observations found")
    return observations, pairs


def analyze_reports(
    reports: Sequence[Mapping[str, object]],
    profile: X86_64CostProfile,
    *,
    metric: str = "thread_cpu",
) -> dict[str, object]:
    if metric not in {"thread_cpu", "wall"}:
        raise ValueError("metric must be 'thread_cpu' or 'wall'")
    observations, pairs = _observations(reports, metric)
    scores = [float(row["model_score"]) for row in observations]
    times = [float(row["native_ns_per_call"]) for row in observations]
    intercept, slope, pearson, spearman, r_squared, rmse = _fit_affine(scores, times)
    cv_rmse = _leave_one_benchmark_out_rmse(observations)
    agreements = [row["model_improved"] == row["native_improved"] for row in pairs]
    regressions = [
        row
        for row in pairs
        if row["median_runtime_regression_despite_model_improvement"]
    ]
    independent_run_regressions = sum(
        int(row["independent_report_regressions"]) for row in pairs
    )
    independent_run_comparisons = sum(
        len(row["independent_report_speedups"]) for row in pairs
    )

    proxy_rows = [row for row in observations if "assembly_instruction_proxy" in row]
    size_proxy_correlation = None
    if len(proxy_rows) >= 2:
        size_proxy_correlation = {
            "pearson_r_with_code_bytes": _correlation(
                [float(row["assembly_instruction_proxy"]) for row in proxy_rows],
                [float(row["code_bytes"]) for row in proxy_rows],
            ),
            "spearman_r_with_code_bytes": _correlation(
                _rank([float(row["assembly_instruction_proxy"]) for row in proxy_rows]),
                _rank([float(row["code_bytes"]) for row in proxy_rows]),
            ),
        }

    environments = [
        report.get("environment", {})
        for report in reports
        if isinstance(report.get("environment", {}), Mapping)
    ]
    cpu_models = sorted(
        {str(env["cpu_model"]) for env in environments if env.get("cpu_model")}
    )
    compilers = sorted(
        {str(env["compiler"]) for env in environments if env.get("compiler")}
    )
    affinities = sorted(
        {
            tuple(int(cpu) for cpu in env["cpu_affinity"])
            for env in environments
            if isinstance(env.get("cpu_affinity"), list)
        }
    )
    pinned_cpus = sorted(
        {
            int(env["pinned_cpu"])
            for env in environments
            if env.get("pinned_cpu") is not None
        }
    )
    target_environment = {
        "cpu_models": cpu_models,
        "compilers": compilers,
        "cpu_affinity_masks": [list(mask) for mask in affinities],
        "pinned_cpus": pinned_cpus,
        "all_runs_cpu_pinned": bool(environments)
        and all(env.get("pinned_cpu") is not None for env in environments),
    }
    calibration: dict[str, object] = {
        "metric": f"{metric}_ns_per_call",
        "method": "least_squares_affine_fit_to_independent_report_medians",
        "intercept_ns": intercept,
        "ns_per_model_unit": slope,
        "pearson_r": pearson,
        "spearman_r": spearman,
        "r_squared": r_squared,
        "rmse_ns": rmse,
        "leave_one_benchmark_out_rmse_ns": cv_rmse,
        "observations": len(observations),
        "benchmark_pairs": len(pairs),
        "independent_reports": len(reports),
        "paired_direction_agreement": (
            sum(agreements) / len(agreements) if agreements else None
        ),
        "median_runtime_regression_count": len(regressions),
        "independent_report_runtime_regressions": independent_run_regressions,
        "independent_report_comparisons": independent_run_comparisons,
        "all_independent_reports_improve": bool(pairs)
        and all(bool(row["all_independent_reports_improve"]) for row in pairs),
        "target_environment": target_environment,
    }
    calibrated_profile = replace(profile, calibration=calibration)
    return {
        "metric": metric,
        "cost_profile": calibrated_profile.to_record(),
        "calibration": calibration,
        "observations": observations,
        "paired_comparisons": pairs,
        "median_runtime_regressions": regressions,
        "assembly_size_proxy_correlation": size_proxy_correlation,
    }


def _render_summary(analysis: Mapping[str, object], paths: Sequence[Path]) -> str:
    calibration = analysis["calibration"]
    assert isinstance(calibration, Mapping)
    observations = analysis["observations"]
    pairs = analysis["paired_comparisons"]
    assert isinstance(observations, list) and isinstance(pairs, list)
    profile = analysis["cost_profile"]
    assert isinstance(profile, Mapping)
    name = profile.get("name", "x86-64 profile")
    target_environment = calibration.get("target_environment", {})
    if isinstance(target_environment, Mapping):
        target_line = (
            f"Target: CPU={target_environment.get('cpu_models')}; "
            f"compiler={target_environment.get('compilers')}; "
            f"pinned={target_environment.get('all_runs_cpu_pinned')}"
        )
    else:
        target_line = "Target environment: unavailable"
    size_correlation = analysis.get("assembly_size_proxy_correlation")
    if isinstance(size_correlation, Mapping):
        size_line = (
            "Assembly-instruction proxy vs object bytes: Pearson r="
            f"{size_correlation['pearson_r_with_code_bytes']}; Spearman r="
            f"{size_correlation['spearman_r_with_code_bytes']}"
        )
    else:
        size_line = "Assembly-instruction proxy vs object bytes: unavailable"
    lines = [
        f"Profile: {name}",
        f"Reports: {len(paths)} independent run(s); observations: {len(observations)}",
        target_line,
        (
            f"Affine fit for {calibration['metric']}: {calibration['intercept_ns']:.4f} + "
            f"{calibration['ns_per_model_unit']:.4f} * model_score ns/call"
        ),
        (
            f"Pearson r={calibration['pearson_r']!s}; Spearman r={calibration['spearman_r']!s}; "
            f"LOBO RMSE={calibration['leave_one_benchmark_out_rmse_ns']!s} ns"
        ),
        (
            f"Paired direction agreement: {calibration['paired_direction_agreement']}; "
            f"independent-report regressions: "
            f"{calibration['independent_report_runtime_regressions']}/"
            f"{calibration['independent_report_comparisons']}"
        ),
        size_line,
        "",
        "Benchmark                              model before -> best     native speedup   code bytes",
    ]
    for row in pairs:
        assert isinstance(row, Mapping)
        lines.append(
            f"{str(row['benchmark']):38.38} "
            f"{float(row['model_cost_before']):9.3f} -> {float(row['model_cost_best']):7.3f} "
            f"{float(row['native_speedup']):12.3f}x "
            f"{float(row['code_bytes_before']):6.0f} -> {float(row['code_bytes_best']):6.0f}"
        )
    if analysis.get("median_runtime_regressions"):
        lines.extend(("", "Model-improved candidates with a higher median native time:"))
        for row in analysis["median_runtime_regressions"]:
            assert isinstance(row, Mapping)
            lines.append(
                f"  {row['benchmark']}: {row['native_ns_per_call_before']:.4f} -> "
                f"{row['native_ns_per_call_best']:.4f} ns/call"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="independent runner JSON files")
    parser.add_argument(
        "--metric",
        choices=("thread_cpu", "wall"),
        default="thread_cpu",
        help="time source used for the profile (default: thread CPU time)",
    )
    parser.add_argument("--output", type=Path, help="write full analysis JSON")
    parser.add_argument("--profile-output", type=Path, help="write a calibrated profile JSON")
    args = parser.parse_args()
    try:
        reports, profile = _load_reports(args.reports)
        analysis = analyze_reports(reports, profile, metric=args.metric)
    except ValueError as exc:
        parser.error(str(exc))

    rendered = json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
        print(f"Wrote analysis to {args.output}")
    else:
        print(rendered, end="")
    if args.profile_output is not None:
        args.profile_output.parent.mkdir(parents=True, exist_ok=True)
        args.profile_output.write_text(
            json.dumps(analysis["cost_profile"], indent=2, sort_keys=True) + "\n"
        )
        print(f"Wrote calibrated profile to {args.profile_output}")
    print(_render_summary(analysis, args.reports))


if __name__ == "__main__":
    main()
