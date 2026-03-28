"""Pareto analyser and recommendation synthesiser (DAG Stages 6-7).

Stage 6: Identifies Pareto frontiers across multiple objectives.
Stage 7: Synthesises recommendations per optimization target.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..schema import BenchmarkConfig, BenchmarkMetrics, BenchmarkRecord
from .slo_evaluator import SLOCurve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pareto frontier computation
# ---------------------------------------------------------------------------

@dataclass
class ParetoPoint:
    """A point on a Pareto frontier."""
    record: BenchmarkRecord
    objectives: dict = field(default_factory=dict)
    dominated_by: int = 0


@dataclass
class ParetoFrontier:
    """Pareto frontier for a set of objectives."""
    name: str
    objectives: list[str]  # e.g. ["throughput_tps", "e2e_latency_p99_ms"]
    maximize: list[bool]  # True to maximize, False to minimize
    points: list[ParetoPoint] = field(default_factory=list)
    frontier_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "objectives": self.objectives,
            "maximize": self.maximize,
            "num_total_points": len(self.points),
            "num_frontier_points": len(self.frontier_indices),
            "frontier": [
                {
                    "run_id": self.points[i].record.run_id,
                    "objectives": self.points[i].objectives,
                    "config_summary": _config_summary(self.points[i].record.config),
                }
                for i in self.frontier_indices
            ],
        }


def compute_pareto_frontier(
    records: list[BenchmarkRecord],
    objectives: list[str],
    maximize: list[bool],
    name: str = "unnamed",
) -> ParetoFrontier:
    """Compute Pareto frontier across given objectives.

    Args:
        records: Benchmark records to evaluate.
        objectives: List of metric field names.
        maximize: For each objective, True = maximize, False = minimize.
        name: Name for this frontier.

    Returns:
        ParetoFrontier with identified non-dominated points.
    """
    frontier = ParetoFrontier(
        name=name, objectives=objectives, maximize=maximize
    )

    # Extract objective values
    points = []
    for record in records:
        obj_values = {}
        for obj in objectives:
            val = getattr(record.metrics, obj, None)
            if val is None:
                val = getattr(record.config, obj, 0)
            obj_values[obj] = float(val)
        points.append(ParetoPoint(record=record, objectives=obj_values))

    frontier.points = points

    if not points:
        return frontier

    # Find non-dominated points
    n = len(points)
    is_dominated = [False] * n

    for i in range(n):
        if is_dominated[i]:
            continue
        for j in range(n):
            if i == j or is_dominated[j]:
                continue
            if _dominates(points[j].objectives, points[i].objectives,
                          objectives, maximize):
                is_dominated[i] = True
                points[i].dominated_by += 1
                break

    frontier.frontier_indices = [i for i in range(n) if not is_dominated[i]]
    logger.info(
        "Pareto frontier '%s': %d/%d points on frontier",
        name, len(frontier.frontier_indices), n,
    )
    return frontier


def _dominates(
    a: dict, b: dict,
    objectives: list[str],
    maximize: list[bool],
) -> bool:
    """Check if point a dominates point b.

    a dominates b iff a is at least as good in all objectives
    and strictly better in at least one.
    """
    at_least_as_good = True
    strictly_better = False

    for obj, do_max in zip(objectives, maximize):
        va, vb = a[obj], b[obj]
        if do_max:
            if va < vb:
                at_least_as_good = False
                break
            if va > vb:
                strictly_better = True
        else:
            if va > vb:
                at_least_as_good = False
                break
            if va < vb:
                strictly_better = True

    return at_least_as_good and strictly_better


# ---------------------------------------------------------------------------
# Suite-specific Pareto analyses
# ---------------------------------------------------------------------------

def analyze_general_pareto(records: list[BenchmarkRecord]) -> list[ParetoFrontier]:
    """General suite: throughput vs latency vs memory."""
    frontiers = []

    # Throughput vs p99 latency
    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["throughput_tps", "e2e_latency_p99_ms"],
        maximize=[True, False],
        name="throughput_vs_latency",
    ))

    # Throughput vs GPU memory
    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["throughput_tps", "gpu_mem_used_gb"],
        maximize=[True, False],
        name="throughput_vs_memory",
    ))

    # Throughput vs latency vs memory (3D)
    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["throughput_tps", "e2e_latency_p99_ms", "gpu_mem_used_gb"],
        maximize=[True, False, False],
        name="throughput_vs_latency_vs_memory",
    ))

    return frontiers


def analyze_distserve_pareto(records: list[BenchmarkRecord]) -> list[ParetoFrontier]:
    """DistServe suite: goodput per GPU."""
    frontiers = []

    # Goodput vs TTFT p99
    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["goodput_rps", "ttft_p99_ms"],
        maximize=[True, False],
        name="goodput_vs_ttft",
    ))

    # Goodput vs TPOT p99
    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["goodput_rps", "tpot_p99_ms"],
        maximize=[True, False],
        name="goodput_vs_tpot",
    ))

    # Joint SLO attainment vs throughput
    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["joint_slo_attainment_pct", "throughput_tps"],
        maximize=[True, True],
        name="slo_attainment_vs_throughput",
    ))

    return frontiers


def analyze_sarathi_pareto(records: list[BenchmarkRecord]) -> list[ParetoFrontier]:
    """SARATHI suite: decode speedup vs throughput."""
    frontiers = []

    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["decode_speedup_vs_baseline", "end_to_end_throughput_rps"],
        maximize=[True, True],
        name="decode_speedup_vs_throughput",
    ))

    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["decode_time_per_token_ms", "pipeline_bubble_ratio"],
        maximize=[False, False],
        name="decode_time_vs_bubble",
    ))

    return frontiers


def analyze_seesaw_pareto(records: list[BenchmarkRecord]) -> list[ParetoFrontier]:
    """Seesaw suite: prefill vs decode time balance."""
    frontiers = []

    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["prefill_exec_time_ms", "decode_exec_time_ms"],
        maximize=[False, False],
        name="prefill_vs_decode_time",
    ))

    frontiers.append(compute_pareto_frontier(
        records,
        objectives=["throughput_tps", "resharding_overhead_ms"],
        maximize=[True, False],
        name="throughput_vs_resharding",
    ))

    return frontiers


# ---------------------------------------------------------------------------
# Recommendation synthesiser (Stage 7)
# ---------------------------------------------------------------------------

@dataclass
class Recommendation:
    """A recommended configuration for a specific optimization target."""
    target: str
    description: str
    config: BenchmarkConfig
    metrics_summary: dict
    rationale: str
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "description": self.description,
            "config_summary": _config_summary(self.config),
            "metrics_summary": self.metrics_summary,
            "rationale": self.rationale,
            "caveats": self.caveats,
        }


def synthesize_recommendations(
    records: list[BenchmarkRecord],
    slo_curves: Optional[list[SLOCurve]] = None,
) -> list[Recommendation]:
    """Generate optimization recommendations across all benchmark suites.

    Identifies the best configuration for each optimization target:
    - minimize TTFT under SLO (DistServe target)
    - maximize decode throughput (SARATHI target)
    - maximize offline throughput (Seesaw target)
    - minimize cost per query (general target)

    Args:
        records: All benchmark records across suites.
        slo_curves: Optional SLO curves for DistServe recommendations.

    Returns:
        List of Recommendation objects.
    """
    recommendations = []

    # Group by suite
    by_suite: dict[str, list[BenchmarkRecord]] = {}
    for r in records:
        suite = r.benchmark_suite
        if suite not in by_suite:
            by_suite[suite] = []
        by_suite[suite].append(r)

    # 1. Minimize TTFT under SLO (DistServe)
    distserve_records = by_suite.get("distserve", [])
    if distserve_records:
        best = _find_best(distserve_records, "goodput_rps", maximize=True,
                          filter_fn=lambda r: r.metrics.joint_slo_attainment_pct >= 90)
        if best:
            recommendations.append(Recommendation(
                target="minimize_ttft_under_slo",
                description="Best config for maximizing goodput with SLO compliance",
                config=best.config,
                metrics_summary={
                    "goodput_rps": best.metrics.goodput_rps,
                    "ttft_p99_ms": best.metrics.ttft_p99_ms,
                    "tpot_p99_ms": best.metrics.tpot_p99_ms,
                    "joint_slo_attainment_pct": best.metrics.joint_slo_attainment_pct,
                },
                rationale=(
                    f"Prefill TP={best.config.prefill_tp}, "
                    f"Decode TP={best.config.decode_tp} achieves "
                    f"{best.metrics.goodput_rps:.1f} goodput RPS with "
                    f"{best.metrics.joint_slo_attainment_pct:.1f}% SLO attainment"
                ),
                caveats=[
                    "Requires disaggregated deployment infrastructure",
                    "KV transfer bandwidth may vary with placement",
                ],
            ))

    # 2. Maximize decode throughput (SARATHI)
    sarathi_records = by_suite.get("sarathi", [])
    if sarathi_records:
        best = _find_best(sarathi_records, "decode_speedup_vs_baseline", maximize=True)
        if best:
            recommendations.append(Recommendation(
                target="maximize_decode_throughput",
                description="Best chunked-prefill config for decode throughput",
                config=best.config,
                metrics_summary={
                    "decode_speedup": best.metrics.decode_speedup_vs_baseline,
                    "decode_time_per_token_ms": best.metrics.decode_time_per_token_ms,
                    "pipeline_bubble_ratio": best.metrics.pipeline_bubble_ratio,
                    "throughput_tps": best.metrics.throughput_tps,
                },
                rationale=(
                    f"Chunk size={best.config.chunk_size}, "
                    f"scheme={best.config.batching_scheme} achieves "
                    f"{best.metrics.decode_speedup_vs_baseline:.2f}x decode speedup"
                ),
                caveats=[
                    "Chunk size optimal depends on GPU compute saturation",
                    "pd_ratio sensitivity varies with workload",
                ],
            ))

    # 3. Maximize offline throughput (Seesaw)
    seesaw_records = by_suite.get("seesaw", [])
    if seesaw_records:
        best = _find_best(seesaw_records, "throughput_tps", maximize=True)
        if best:
            recommendations.append(Recommendation(
                target="maximize_offline_throughput",
                description="Best dynamic resharding config for offline throughput",
                config=best.config,
                metrics_summary={
                    "throughput_tps": best.metrics.throughput_tps,
                    "resharding_overhead_ms": best.metrics.resharding_overhead_ms,
                    "cpu_kv_utilization_pct": best.metrics.cpu_kv_utilization_pct,
                },
                rationale=(
                    f"Resharding pair={best.config.resharding_pair}, "
                    f"KV buffer={best.config.cpu_kv_buffer_gb}GB achieves "
                    f"{best.metrics.throughput_tps:.0f} tokens/s"
                ),
                caveats=[
                    "Requires CPU KV buffer memory",
                    "Transition overhead grows with model size",
                ],
            ))

    # 4. Minimize cost per query (general)
    general_records = by_suite.get("vllm_parallelism", [])
    if general_records:
        # Cost proxy: GPU-hours per 1K queries
        for r in general_records:
            gpus = r.config.tp * r.config.pp * r.config.dp
            if r.metrics.end_to_end_throughput_rps > 0:
                hours_per_1k = (1000 / r.metrics.end_to_end_throughput_rps) / 3600 * gpus
            else:
                hours_per_1k = float("inf")
            r._cost_proxy = hours_per_1k  # type: ignore[attr-defined]

        best = min(general_records, key=lambda r: getattr(r, "_cost_proxy", float("inf")))
        if best.metrics.end_to_end_throughput_rps > 0:
            recommendations.append(Recommendation(
                target="minimize_cost_per_query",
                description="Most cost-efficient config (GPU-hours per 1K queries)",
                config=best.config,
                metrics_summary={
                    "throughput_tps": best.metrics.throughput_tps,
                    "e2e_latency_p99_ms": best.metrics.e2e_latency_p99_ms,
                    "gpu_count": best.config.tp * best.config.pp * best.config.dp,
                    "cost_proxy_gpu_hours_per_1k": getattr(best, "_cost_proxy", 0),
                },
                rationale=(
                    f"TP={best.config.tp}, PP={best.config.pp}, DP={best.config.dp} "
                    f"with {best.config.quantization} quantization minimizes GPU-hours"
                ),
                caveats=[
                    "Cost model assumes uniform GPU pricing",
                    "Does not account for network costs in multi-node",
                ],
            ))

    logger.info("Generated %d recommendations", len(recommendations))
    return recommendations


def _find_best(
    records: list[BenchmarkRecord],
    metric: str,
    maximize: bool = True,
    filter_fn=None,
) -> Optional[BenchmarkRecord]:
    """Find the record with the best value for a given metric."""
    filtered = records
    if filter_fn:
        filtered = [r for r in records if filter_fn(r)]
    if not filtered:
        return None

    key_fn = lambda r: getattr(r.metrics, metric, 0)
    if maximize:
        return max(filtered, key=key_fn)
    return min(filtered, key=key_fn)


def _config_summary(cfg: BenchmarkConfig) -> dict:
    """Create a compact summary of key config parameters."""
    summary = {
        "tp": cfg.tp, "pp": cfg.pp, "dp": cfg.dp,
        "disaggregation_mode": cfg.disaggregation_mode,
        "dtype": cfg.dtype,
        "quantization": cfg.quantization,
        "chunked_prefill": cfg.chunked_prefill,
        "chunk_size": cfg.chunk_size,
        "max_num_seqs": cfg.max_num_seqs,
        "attention_backend": cfg.attention_backend,
    }
    if cfg.prefill_tp is not None:
        summary["prefill_tp"] = cfg.prefill_tp
        summary["prefill_pp"] = cfg.prefill_pp
    if cfg.decode_tp is not None:
        summary["decode_tp"] = cfg.decode_tp
        summary["decode_pp"] = cfg.decode_pp
    if cfg.resharding_pair is not None:
        summary["resharding_pair"] = cfg.resharding_pair
        summary["cpu_kv_buffer_gb"] = cfg.cpu_kv_buffer_gb
    return summary


# ---------------------------------------------------------------------------
# Full analysis pipeline
# ---------------------------------------------------------------------------

def run_full_analysis(
    records: list[BenchmarkRecord],
    output_dir: str = "./analysis_results",
) -> dict:
    """Run complete Pareto analysis and recommendation synthesis.

    Args:
        records: All benchmark records.
        output_dir: Directory for output files.

    Returns:
        Dict containing all analysis results.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Group by suite
    by_suite: dict[str, list[BenchmarkRecord]] = {}
    for r in records:
        suite = r.benchmark_suite
        if suite not in by_suite:
            by_suite[suite] = []
        by_suite[suite].append(r)

    # Pareto frontiers per suite
    all_frontiers = {}
    suite_analyzers = {
        "vllm_parallelism": analyze_general_pareto,
        "distserve": analyze_distserve_pareto,
        "sarathi": analyze_sarathi_pareto,
        "seesaw": analyze_seesaw_pareto,
    }

    for suite_name, suite_records in by_suite.items():
        analyzer = suite_analyzers.get(suite_name)
        if analyzer:
            frontiers = analyzer(suite_records)
            all_frontiers[suite_name] = [f.to_dict() for f in frontiers]

    # SLO curves (for DistServe)
    from .slo_evaluator import evaluate_slo_curve
    slo_curves = evaluate_slo_curve(by_suite.get("distserve", []))

    # Recommendations
    recommendations = synthesize_recommendations(records, slo_curves)

    results = {
        "pareto_frontiers": all_frontiers,
        "slo_curves": [c.to_dict() for c in slo_curves],
        "recommendations": [r.to_dict() for r in recommendations],
        "summary": {
            "total_records": len(records),
            "records_per_suite": {k: len(v) for k, v in by_suite.items()},
            "num_recommendations": len(recommendations),
        },
    }

    # Save results
    output_path = Path(output_dir) / "analysis_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Saved analysis results to %s", output_path)

    return results
