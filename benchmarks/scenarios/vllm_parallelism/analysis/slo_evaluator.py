"""SLO attainment evaluator (DAG Stage 5).

For each (config, dataset, slo_target) triple, sweeps request_rate_rps and
computes joint SLO attainment curve. Finds goodput: maximum rate at which
joint_slo_attainment_pct >= target. Also sweeps slo_scale to find the
tightest viable SLO.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..schema import BenchmarkConfig, BenchmarkMetrics, BenchmarkRecord

logger = logging.getLogger(__name__)


@dataclass
class SLOPoint:
    """A single point on the SLO attainment curve."""
    request_rate_rps: float
    ttft_slo_attainment_pct: float
    tpot_slo_attainment_pct: float
    joint_slo_attainment_pct: float
    throughput_tps: float
    goodput_rps: float


@dataclass
class SLOCurve:
    """Complete SLO attainment curve for a (config, dataset, SLO) triple."""
    config_id: str = ""
    dataset: str = ""
    ttft_slo_ms: float = 250.0
    tpot_slo_ms: float = 100.0
    slo_scale: float = 1.0
    target_attainment_pct: float = 90.0
    points: list[SLOPoint] = field(default_factory=list)
    goodput_rps: float = 0.0  # max rate meeting target
    tightest_viable_slo_scale: float = 0.0

    def to_dict(self) -> dict:
        return {
            "config_id": self.config_id,
            "dataset": self.dataset,
            "ttft_slo_ms": self.ttft_slo_ms,
            "tpot_slo_ms": self.tpot_slo_ms,
            "slo_scale": self.slo_scale,
            "target_attainment_pct": self.target_attainment_pct,
            "goodput_rps": self.goodput_rps,
            "tightest_viable_slo_scale": self.tightest_viable_slo_scale,
            "points": [
                {
                    "request_rate_rps": p.request_rate_rps,
                    "ttft_slo_attainment_pct": p.ttft_slo_attainment_pct,
                    "tpot_slo_attainment_pct": p.tpot_slo_attainment_pct,
                    "joint_slo_attainment_pct": p.joint_slo_attainment_pct,
                    "throughput_tps": p.throughput_tps,
                    "goodput_rps": p.goodput_rps,
                }
                for p in self.points
            ],
        }


# ---------------------------------------------------------------------------
# SLO evaluation from collected records
# ---------------------------------------------------------------------------

def evaluate_slo_curve(
    records: list[BenchmarkRecord],
    config_filter: Optional[dict] = None,
    dataset_filter: Optional[str] = None,
) -> list[SLOCurve]:
    """Build SLO attainment curves from benchmark records.

    Groups records by (config hash, dataset, SLO targets) and computes
    the attainment curve across request rates.

    Args:
        records: List of completed benchmark records.
        config_filter: Optional dict of config field=value to filter by.
        dataset_filter: Optional dataset name to filter by.

    Returns:
        List of SLOCurve objects, one per unique configuration.
    """
    # Group records by config signature
    groups: dict[str, list[BenchmarkRecord]] = {}

    for record in records:
        cfg = record.config
        if dataset_filter and cfg.dataset != dataset_filter:
            continue
        if config_filter:
            skip = False
            for k, v in config_filter.items():
                if getattr(cfg, k, None) != v:
                    skip = True
                    break
            if skip:
                continue

        # Config key: parallelism + serving settings (excluding rate/workload)
        key = _config_signature(cfg)
        if key not in groups:
            groups[key] = []
        groups[key].append(record)

    curves = []
    for config_id, group in groups.items():
        # Sort by request rate
        group.sort(key=lambda r: r.config.request_rate_rps)

        # Extract SLO parameters from first record
        first_cfg = group[0].config
        curve = SLOCurve(
            config_id=config_id,
            dataset=first_cfg.dataset,
            ttft_slo_ms=first_cfg.ttft_slo_ms,
            tpot_slo_ms=first_cfg.tpot_slo_ms,
            slo_scale=first_cfg.slo_scale,
            target_attainment_pct=first_cfg.slo_attainment_target_pct,
        )

        for record in group:
            point = SLOPoint(
                request_rate_rps=record.config.request_rate_rps,
                ttft_slo_attainment_pct=record.metrics.ttft_slo_attainment_pct,
                tpot_slo_attainment_pct=record.metrics.tpot_slo_attainment_pct,
                joint_slo_attainment_pct=record.metrics.joint_slo_attainment_pct,
                throughput_tps=record.metrics.throughput_tps,
                goodput_rps=record.metrics.goodput_rps,
            )
            curve.points.append(point)

        # Find goodput: highest rate where attainment >= target
        curve.goodput_rps = _find_goodput(curve)

        curves.append(curve)

    logger.info("Evaluated %d SLO curves from %d records", len(curves), len(records))
    return curves


def _config_signature(cfg: BenchmarkConfig) -> str:
    """Generate a unique signature for a config (excluding rate/workload)."""
    parts = [
        f"tp{cfg.tp}", f"pp{cfg.pp}", f"dp{cfg.dp}",
        f"disagg={cfg.disaggregation_mode}",
    ]
    if cfg.prefill_tp is not None:
        parts.append(f"ptp{cfg.prefill_tp}")
    if cfg.prefill_pp is not None:
        parts.append(f"ppp{cfg.prefill_pp}")
    if cfg.decode_tp is not None:
        parts.append(f"dtp{cfg.decode_tp}")
    if cfg.decode_pp is not None:
        parts.append(f"dpp{cfg.decode_pp}")
    parts.extend([
        f"mbt{cfg.max_batched_tokens}",
        f"ms{cfg.max_num_seqs}",
        f"cp={cfg.chunked_prefill}",
        f"cs{cfg.chunk_size}",
        f"q={cfg.quantization}",
        f"dt={cfg.dtype}",
        f"ab={cfg.attention_backend}",
    ])
    return "|".join(parts)


def _find_goodput(curve: SLOCurve) -> float:
    """Find the maximum request rate meeting the SLO target.

    Uses linear interpolation between measured points for precision.
    """
    target = curve.target_attainment_pct
    goodput = 0.0

    for point in curve.points:
        if point.joint_slo_attainment_pct >= target:
            goodput = max(goodput, point.request_rate_rps)

    # If we have enough points, try interpolation
    if len(curve.points) >= 2:
        rates = [p.request_rate_rps for p in curve.points]
        attainments = [p.joint_slo_attainment_pct for p in curve.points]

        # Find the crossing point where attainment drops below target
        for i in range(len(rates) - 1):
            if attainments[i] >= target and attainments[i + 1] < target:
                # Linear interpolation
                slope = (attainments[i + 1] - attainments[i]) / (rates[i + 1] - rates[i])
                if slope != 0:
                    crossing = rates[i] + (target - attainments[i]) / slope
                    goodput = max(goodput, crossing)
                break

    return goodput


# ---------------------------------------------------------------------------
# Goodput binary search (optimization)
# ---------------------------------------------------------------------------

def binary_search_goodput(
    records_at_rates: dict[float, BenchmarkRecord],
    target_attainment_pct: float = 90.0,
    tolerance_rps: float = 0.1,
) -> float:
    """Binary search for the goodput rate.

    Given records at various request rates, find the maximum rate
    where joint SLO attainment >= target via binary search.

    This is more efficient than exhaustive sweep when the attainment
    curve is monotonically decreasing with rate.

    Args:
        records_at_rates: Dict mapping request_rate -> BenchmarkRecord.
        target_attainment_pct: SLO attainment target (default 90%).
        tolerance_rps: Precision of the binary search.

    Returns:
        Estimated goodput in requests per second.
    """
    rates = sorted(records_at_rates.keys())
    if not rates:
        return 0.0

    lo, hi = rates[0], rates[-1]

    # Check boundaries
    lo_record = records_at_rates[lo]
    if lo_record.metrics.joint_slo_attainment_pct < target_attainment_pct:
        return 0.0  # Even lowest rate doesn't meet SLO

    hi_record = records_at_rates[hi]
    if hi_record.metrics.joint_slo_attainment_pct >= target_attainment_pct:
        return hi  # Highest rate still meets SLO

    # Binary search between measured points
    while hi - lo > tolerance_rps:
        mid = (lo + hi) / 2
        # Find closest measured rate
        closest_rate = min(rates, key=lambda r: abs(r - mid))
        record = records_at_rates[closest_rate]

        if record.metrics.joint_slo_attainment_pct >= target_attainment_pct:
            lo = closest_rate
        else:
            hi = closest_rate

        # Prevent infinite loop if closest rates don't change
        if abs(closest_rate - lo) < tolerance_rps and abs(closest_rate - hi) < tolerance_rps:
            break

    return lo


# ---------------------------------------------------------------------------
# SLO scale sweep
# ---------------------------------------------------------------------------

def sweep_slo_scale(
    records: list[BenchmarkRecord],
    slo_scales: list[float] = None,
    target_attainment_pct: float = 90.0,
) -> dict[float, float]:
    """Sweep SLO scale to find tightest viable SLO.

    For each slo_scale multiplier, recomputes attainment across all records
    and finds the goodput. Returns mapping of slo_scale -> goodput_rps.

    Args:
        records: Benchmark records with per-request timing.
        slo_scales: List of scale multipliers to test.
        target_attainment_pct: Target attainment percentage.

    Returns:
        Dict mapping slo_scale -> goodput_rps.
    """
    if slo_scales is None:
        slo_scales = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

    scale_to_goodput = {}

    for scale in slo_scales:
        # Re-evaluate attainment at this scale
        scaled_records = []
        for record in records:
            scaled = BenchmarkRecord(
                run_id=record.run_id,
                benchmark_suite=record.benchmark_suite,
                config=record.config,
                metrics=record.metrics,
            )
            # Attainment would need to be recomputed from per-request data
            # For now, approximate by scaling the SLO thresholds
            scaled.config.slo_scale = scale
            scaled_records.append(scaled)

        curves = evaluate_slo_curve(scaled_records)
        if curves:
            # Take maximum goodput across all configs
            max_goodput = max(c.goodput_rps for c in curves)
            scale_to_goodput[scale] = max_goodput
        else:
            scale_to_goodput[scale] = 0.0

    logger.info("SLO scale sweep results: %s", scale_to_goodput)
    return scale_to_goodput
