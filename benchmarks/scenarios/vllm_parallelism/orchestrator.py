"""Main orchestrator for the vLLM parallelism benchmark pipeline.

Implements the 7-stage DAG:
  Stage 1: Config space generator
  Stage 2: Workload generator
  Stage 3: Parallel benchmark runners
  Stage 4: Metrics collector
  Stage 5: SLO attainment evaluator
  Stage 6: Pareto analyser
  Stage 7: Recommendation synthesiser

Usage:
    python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
        --suite vllm_parallelism \
        --model llama-70b \
        --total-gpus 8 \
        --gpu-memory-gb 80 \
        --output-dir ./results \
        --stage all

    # Run only config generation:
    python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
        --stage generate --suite distserve --max-configs 100

    # Run analysis on existing results:
    python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
        --stage analyze --results-file ./results/benchmark_results.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

from .schema import BenchmarkConfig, BenchmarkRecord
from .configs.sweep import (
    HardwareBudget,
    ModelSpec,
    SweepSpec,
    generate_all_suites,
    generate_sweep_matrix,
    default_general_sweep,
    default_distserve_sweep,
    default_sarathi_sweep,
    default_seesaw_sweep,
)
from .runners.workload import generate_workload, WorkloadTrace
from .runners.benchmark_runner import (
    BenchmarkRunnerConfig,
    run_benchmark,
    save_results,
    load_results,
)
from .analysis.slo_evaluator import evaluate_slo_curve, sweep_slo_scale
from .analysis.pareto import run_full_analysis
from .templates.k8s_job import (
    K8sJobConfig,
    generate_all_manifests,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Predefined model specs
# ---------------------------------------------------------------------------

MODEL_SPECS = {
    "llama-7b": ModelSpec(
        name="llama-7b", param_count_b=7.0, num_layers=32,
        hidden_dim=4096, num_heads=32, num_kv_heads=32,
    ),
    "llama-13b": ModelSpec(
        name="llama-13b", param_count_b=13.0, num_layers=40,
        hidden_dim=5120, num_heads=40, num_kv_heads=40,
    ),
    "llama-70b": ModelSpec(
        name="llama-70b", param_count_b=70.0, num_layers=80,
        hidden_dim=8192, num_heads=64, num_kv_heads=8,
    ),
    "mixtral-8x7b": ModelSpec(
        name="mixtral-8x7b", param_count_b=46.7, num_layers=32,
        hidden_dim=4096, num_heads=32, num_kv_heads=8,
    ),
    "deepseek-r1": ModelSpec(
        name="deepseek-r1", param_count_b=671.0, num_layers=61,
        hidden_dim=7168, num_heads=128, num_kv_heads=128,
    ),
}


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def stage_generate(
    suites: list[str],
    budget: HardwareBudget,
    model: ModelSpec,
    max_configs: int | None,
    output_dir: str,
) -> dict[str, list[BenchmarkConfig]]:
    """Stage 1: Generate config sweep matrices."""
    logger.info("=== Stage 1: Config space generation ===")

    all_configs = generate_all_suites(budget, model, suites, max_configs)

    # Save to disk
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for suite_name, configs in all_configs.items():
        path = os.path.join(output_dir, f"sweep_{suite_name}.json")
        data = [asdict(c) for c in configs]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Suite %s: %d configs -> %s", suite_name, len(configs), path)

    total = sum(len(c) for c in all_configs.values())
    logger.info("Total feasible configs: %d", total)
    return all_configs


def stage_workload(
    configs: list[BenchmarkConfig],
    dataset_dir: str,
    output_dir: str,
) -> list[WorkloadTrace]:
    """Stage 2: Generate workload traces for each config."""
    logger.info("=== Stage 2: Workload generation ===")

    traces = []
    workload_dir = os.path.join(output_dir, "workloads")
    Path(workload_dir).mkdir(parents=True, exist_ok=True)

    # Deduplicate workloads (same dataset + arrival + rate + num_requests)
    seen = set()
    for config in configs:
        key = (config.dataset, config.arrival_process,
               config.request_rate_rps, config.num_requests)
        if key in seen:
            continue
        seen.add(key)

        trace = generate_workload(config, dataset_dir)
        trace_path = os.path.join(
            workload_dir,
            f"workload_{config.dataset}_{config.arrival_process}_"
            f"r{config.request_rate_rps}_n{config.num_requests}.json",
        )
        trace.save(trace_path)
        traces.append(trace)

    logger.info("Generated %d unique workloads", len(traces))
    return traces


async def stage_benchmark(
    configs: list[BenchmarkConfig],
    runner_config: BenchmarkRunnerConfig,
) -> list[BenchmarkRecord]:
    """Stages 3-4: Run benchmarks and collect metrics."""
    logger.info("=== Stages 3-4: Benchmark execution & metrics collection ===")

    records = []
    total = len(configs)

    for i, config in enumerate(configs):
        logger.info("Running benchmark %d/%d", i + 1, total)

        workload = generate_workload(config, runner_config.dataset_dir)
        try:
            record = await run_benchmark(config, workload, runner_config)
            records.append(record)
            logger.info(
                "  Result: throughput=%.0f tps, ttft_p99=%.1f ms, "
                "goodput=%.1f rps",
                record.metrics.throughput_tps,
                record.metrics.ttft_p99_ms,
                record.metrics.goodput_rps,
            )
        except Exception as e:
            logger.error("  Benchmark failed: %s", e)
            # Record a failed run
            record = BenchmarkRecord(config=config)
            records.append(record)

    # Save intermediate results
    save_results(records, runner_config.output_dir, "benchmark_results.jsonl")
    logger.info("Completed %d/%d benchmarks", len(records), total)
    return records


def stage_analyze(
    records: list[BenchmarkRecord],
    output_dir: str,
) -> dict:
    """Stages 5-7: SLO evaluation, Pareto analysis, recommendations."""
    logger.info("=== Stages 5-7: Analysis ===")

    results = run_full_analysis(records, output_dir)

    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK ANALYSIS SUMMARY")
    print("=" * 60)
    print(f"Total records: {results['summary']['total_records']}")
    for suite, count in results["summary"]["records_per_suite"].items():
        print(f"  {suite}: {count} records")

    if results["recommendations"]:
        print(f"\nRecommendations ({len(results['recommendations'])}):")
        for rec in results["recommendations"]:
            print(f"\n  Target: {rec['target']}")
            print(f"  Description: {rec['description']}")
            print(f"  Rationale: {rec['rationale']}")
            if rec.get("caveats"):
                for caveat in rec["caveats"]:
                    print(f"    - {caveat}")

    if results["pareto_frontiers"]:
        print(f"\nPareto frontiers:")
        for suite, frontiers in results["pareto_frontiers"].items():
            for f in frontiers:
                print(
                    f"  {suite}/{f['name']}: "
                    f"{f['num_frontier_points']}/{f['num_total_points']} "
                    f"on frontier"
                )

    print("=" * 60)
    return results


def stage_manifests(
    configs: list[BenchmarkConfig],
    k8s_config: K8sJobConfig,
    output_dir: str,
) -> list[str]:
    """Generate k8s manifests for the sweep."""
    logger.info("=== Generating k8s manifests ===")

    run_ids = [str(uuid.uuid4()) for _ in configs]
    manifest_dir = os.path.join(output_dir, "manifests")
    paths = generate_all_manifests(configs, run_ids, k8s_config, manifest_dir)
    logger.info("Generated %d manifests", len(paths))
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="vLLM Parallelism & Serving Config Research Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate configs for all suites
  %(prog)s --stage generate --model llama-70b --total-gpus 8

  # Generate + manifests for distserve only
  %(prog)s --stage generate,manifests --suite distserve --max-configs 50

  # Run full pipeline (requires live vLLM endpoint)
  %(prog)s --stage all --endpoint http://vllm:8000 --model-name llama-70b

  # Analyze existing results
  %(prog)s --stage analyze --results-file results/benchmark_results.jsonl
        """,
    )

    parser.add_argument(
        "--stage",
        type=str,
        default="generate",
        help=(
            "Pipeline stages to run. Comma-separated: "
            "generate,workload,benchmark,analyze,manifests,all"
        ),
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        help=(
            "Benchmark suite(s) to run. Comma-separated: "
            "vllm_parallelism,distserve,sarathi,seesaw,all"
        ),
    )

    # Model
    parser.add_argument("--model", type=str, default="llama-70b",
                        choices=list(MODEL_SPECS.keys()),
                        help="Model specification")

    # Hardware
    parser.add_argument("--total-gpus", type=int, default=8)
    parser.add_argument("--gpu-memory-gb", type=float, default=80.0)
    parser.add_argument("--inter-node-bw-gbps", type=float, default=25.0)
    parser.add_argument("--intra-node-bw-gbps", type=float, default=600.0)

    # Sweep
    parser.add_argument("--max-configs", type=int, default=None,
                        help="Maximum configs per suite")

    # Runner
    parser.add_argument("--endpoint", type=str, default="http://localhost:8000")
    parser.add_argument("--model-name", type=str, default="default")
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--max-concurrent", type=int, default=256)
    parser.add_argument("--timeout-s", type=float, default=300.0)

    # I/O
    parser.add_argument("--output-dir", type=str, default="./benchmark_results")
    parser.add_argument("--dataset-dir", type=str, default="./datasets")
    parser.add_argument("--results-file", type=str, default=None,
                        help="Path to existing results for analysis stage")

    # K8s
    parser.add_argument("--k8s-namespace", type=str, default="benchmark")
    parser.add_argument("--k8s-image", type=str,
                        default="vllm/vllm-openai:latest")

    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    stages = set(args.stage.split(","))
    if "all" in stages:
        stages = {"generate", "workload", "benchmark", "analyze", "manifests"}

    suites = args.suite.split(",")
    if "all" in suites:
        suites = ["vllm_parallelism", "distserve", "sarathi", "seesaw"]

    budget = HardwareBudget(
        total_gpus=args.total_gpus,
        gpu_memory_gb=args.gpu_memory_gb,
        inter_node_bandwidth_gbps=args.inter_node_bw_gbps,
        intra_node_bandwidth_gbps=args.intra_node_bw_gbps,
    )
    model = MODEL_SPECS[args.model]
    output_dir = args.output_dir

    # Stage 1: Generate
    all_configs: dict[str, list[BenchmarkConfig]] = {}
    if "generate" in stages:
        all_configs = stage_generate(
            suites, budget, model, args.max_configs, output_dir
        )

    # Flatten configs for downstream stages
    flat_configs = []
    for configs in all_configs.values():
        flat_configs.extend(configs)

    # Stage 2: Workload
    if "workload" in stages and flat_configs:
        stage_workload(flat_configs, args.dataset_dir, output_dir)

    # Stages 3-4: Benchmark
    records: list[BenchmarkRecord] = []
    if "benchmark" in stages and flat_configs:
        runner_config = BenchmarkRunnerConfig(
            endpoint=args.endpoint,
            model_name=args.model_name,
            streaming=args.streaming,
            max_concurrent=args.max_concurrent,
            timeout_s=args.timeout_s,
            output_dir=output_dir,
            dataset_dir=args.dataset_dir,
        )
        records = asyncio.run(stage_benchmark(flat_configs, runner_config))

    # Stages 5-7: Analysis
    if "analyze" in stages:
        if args.results_file:
            records = load_results(args.results_file)
        if records:
            stage_analyze(records, output_dir)
        else:
            logger.warning("No records to analyze. Run benchmark first or "
                           "provide --results-file.")

    # Generate k8s manifests
    if "manifests" in stages and flat_configs:
        k8s_config = K8sJobConfig(
            namespace=args.k8s_namespace,
            image=args.k8s_image,
            model_name=args.model_name,
        )
        stage_manifests(flat_configs, k8s_config, output_dir)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
