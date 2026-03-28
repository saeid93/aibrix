"""Structured output schema for benchmark runs.

Each benchmark run emits one BenchmarkRecord conforming to the JSON schema
defined in the task specification (Section 2).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class PerOpBreakdown:
    preproj_ms: float = 0.0
    attn_ms: float = 0.0
    postproj_ms: float = 0.0
    ffn_ms: float = 0.0


@dataclass
class BenchmarkConfig:
    # -- parallelism --
    tp: int = 1
    pp: int = 1
    dp: int = 1
    prefill_tp: Optional[int] = None
    prefill_pp: Optional[int] = None
    decode_tp: Optional[int] = None
    decode_pp: Optional[int] = None
    disaggregation_mode: str = "none"  # none | distserve | seesaw_resharding
    resharding_pair: Optional[str] = None
    expert_parallel: bool = False
    ep_all2all_backend: str = "auto"
    distributed_backend: str = "mp"  # mp | ray | external_launcher

    # -- batching --
    max_batched_tokens: int = 2048
    max_num_seqs: int = 64
    max_num_partial_prefills: int = 1
    max_long_partial_prefills: int = 1
    long_prefill_threshold: int = 512
    chunked_prefill: bool = True
    chunk_size: int = 256
    batching_scheme: str = "decode_maximal"
    pd_ratio: Optional[float] = None

    # -- kv cache --
    kv_dtype: str = "auto"
    calculate_kv_scales: bool = False
    gpu_mem_util: float = 0.90
    kv_cache_memory_bytes: Optional[int] = None
    block_size: int = 16
    prefix_caching: bool = False
    swap_space_gb: int = 4
    cpu_offload_gb: int = 0
    cpu_kv_buffer_gb: Optional[int] = None
    kv_cache_layout: str = "HND"  # NHD | HND
    transition_policy: Optional[str] = None

    # -- compute --
    dtype: str = "bfloat16"
    quantization: str = "none"
    enforce_eager: bool = False
    max_seq_len_to_capture: int = 8192
    attention_backend: str = "flash_attn"
    flash_attn_version: int = 3

    # -- speculative decoding --
    speculative: bool = False
    num_speculative_tokens: Optional[int] = None
    draft_model: Optional[str] = None
    acceptance_rate: Optional[float] = None

    # -- workload --
    dataset: str = "sharegpt"
    arrival_process: str = "poisson"  # offline | poisson
    request_rate_rps: float = 2.0
    num_requests: int = 1000
    avg_input_tokens: int = 755
    avg_output_tokens: int = 200
    pd_ratio_actual: Optional[float] = None

    # -- SLO --
    ttft_slo_ms: float = 250.0
    tpot_slo_ms: float = 100.0
    slo_attainment_target_pct: float = 90.0
    slo_scale: float = 1.0


@dataclass
class BenchmarkMetrics:
    # -- throughput --
    throughput_tps: float = 0.0
    end_to_end_throughput_rps: float = 0.0
    goodput_rps: float = 0.0

    # -- latency breakdown --
    ttft_p50_ms: float = 0.0
    ttft_p90_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    tpot_p50_ms: float = 0.0
    tpot_p90_ms: float = 0.0
    tpot_p99_ms: float = 0.0
    e2e_latency_p50_ms: float = 0.0
    e2e_latency_p90_ms: float = 0.0
    e2e_latency_p99_ms: float = 0.0

    # -- SLO attainment --
    ttft_slo_attainment_pct: float = 0.0
    tpot_slo_attainment_pct: float = 0.0
    joint_slo_attainment_pct: float = 0.0

    # -- phase timing --
    prefill_exec_time_ms: float = 0.0
    prefill_queuing_time_ms: float = 0.0
    decode_exec_time_ms: float = 0.0
    decode_queuing_time_ms: float = 0.0
    kv_transmission_time_ms: float = 0.0

    # -- SARATHI-specific --
    decode_speedup_vs_baseline: float = 0.0
    decode_time_per_token_ms: float = 0.0
    pipeline_bubble_ratio: float = 0.0
    bubble_time_per_request_ms: float = 0.0
    per_op_breakdown_ms: Optional[PerOpBreakdown] = None

    # -- Seesaw-specific --
    resharding_overhead_ms: float = 0.0
    num_prefill_decode_transitions: int = 0
    avg_decode_batch_size: float = 0.0
    cpu_kv_utilization_pct: float = 0.0

    # -- memory --
    gpu_mem_used_gb: float = 0.0
    kv_cache_hit_rate: float = 0.0
    preemption_rate: float = 0.0
    bubble_ratio: float = 0.0

    # -- parallelism efficiency --
    prefill_phase_time_pct: float = 0.0
    decode_phase_time_pct: float = 0.0
    transmission_time_pct: float = 0.0
    allreduce_overhead_pct: float = 0.0
    weight_transfer_time_pct: float = 0.0

    # -- speculative decoding --
    speculative_acceptance_rate: Optional[float] = None


@dataclass
class BenchmarkRecord:
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    benchmark_suite: str = "vllm_parallelism"
    config: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    metrics: BenchmarkMetrics = field(default_factory=BenchmarkMetrics)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Convert PerOpBreakdown to flat dict if present
        if d["metrics"]["per_op_breakdown_ms"] is not None:
            breakdown = d["metrics"]["per_op_breakdown_ms"]
            d["metrics"]["per_op_breakdown_ms"] = {
                "preproj": breakdown["preproj_ms"],
                "attn": breakdown["attn_ms"],
                "postproj": breakdown["postproj_ms"],
                "ffn": breakdown["ffn_ms"],
            }
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> BenchmarkRecord:
        config = BenchmarkConfig(**{
            k: v for k, v in data.get("config", {}).items()
            if k in BenchmarkConfig.__dataclass_fields__
        })
        metrics_data = data.get("metrics", {})
        # Handle per_op_breakdown_ms
        breakdown_raw = metrics_data.pop("per_op_breakdown_ms", None)
        breakdown = None
        if breakdown_raw is not None:
            breakdown = PerOpBreakdown(
                preproj_ms=breakdown_raw.get("preproj", 0.0),
                attn_ms=breakdown_raw.get("attn", 0.0),
                postproj_ms=breakdown_raw.get("postproj", 0.0),
                ffn_ms=breakdown_raw.get("ffn", 0.0),
            )
        metrics = BenchmarkMetrics(**{
            k: v for k, v in metrics_data.items()
            if k in BenchmarkMetrics.__dataclass_fields__
        })
        metrics.per_op_breakdown_ms = breakdown
        return cls(
            run_id=data.get("run_id", str(uuid.uuid4())),
            benchmark_suite=data.get("benchmark_suite", "vllm_parallelism"),
            config=config,
            metrics=metrics,
        )
