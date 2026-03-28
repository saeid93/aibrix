"""Config space generator (DAG Stage 1).

Emits the full sweep matrix from Section 1 dimensions and prunes infeasible
combinations before spawning jobs.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Optional

from ..schema import BenchmarkConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sweep dimension definitions
# ---------------------------------------------------------------------------

SWEEP_DIMENSIONS = {
    # 1A: Parallelism
    "tp": [1, 2, 4, 8],
    "pp": [1, 2, 4, 8],
    "dp": [1, 2, 4],
    "expert_parallel": [True, False],
    "ep_all2all_backend": [
        "deepep_high_throughput",
        "deepep_low_latency",
        "flashinfer_nvlink_one_sided",
        "naive",
    ],
    "distributed_backend": ["mp", "ray", "external_launcher"],
    # Disaggregated (DistServe)
    "prefill_tp": [1, 2, 4, 8],
    "prefill_pp": [1, 2, 4],
    "decode_tp": [1, 2, 4, 8],
    "decode_pp": [1, 2, 4],
    "disaggregation_mode": ["none", "distserve", "seesaw_resharding"],
    # Seesaw
    "resharding_pair": [None, "PP4_TP4", "PP8_TP4PP2"],
    "cpu_kv_buffer_gb": [20, 40, 80, 160],
    "kv_cache_layout": ["NHD", "HND"],
    "transition_policy": [
        None,
        "prefill_prioritizing",
        "decode_prioritizing",
        "transition_minimizing",
    ],
    # 1B: Batching
    "max_batched_tokens": [512, 1024, 2048, 4096, 8192],
    "max_num_seqs": [16, 32, 64, 128, 256],
    "max_num_partial_prefills": [1, 2, 4],
    "max_long_partial_prefills": [1, 2],
    "long_prefill_threshold": [256, 512, 1024],
    "chunked_prefill": [True, False],
    "chunk_size": [64, 128, 192, 256, 320, 384, 448, 512],
    "batching_scheme": [
        "decode_maximal",
        "prefill_only",
        "decode_only",
        "orca_iteration_level",
    ],
    "pd_ratio": [
        1, 5, 10, 14, 20, 28, 42, 50, 84, 100, 128, 200,
    ],
    # 1C: KV Cache
    "kv_dtype": ["auto", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "int8"],
    "gpu_mem_util": [0.80, 0.85, 0.90, 0.95],
    "block_size": [8, 16, 32, 64, 128],
    "prefix_caching": [True, False],
    "calculate_kv_scales": [True, False],
    "swap_space_gb": [0, 4, 8, 16],
    "cpu_offload_gb": [0, 4, 8, 16],
    "max_model_len": [2048, 4096, 8192, 16384],
    # 1D: Compute & Precision
    "dtype": ["float16", "bfloat16", "float32"],
    "quantization": [
        "none", "awq", "gptq", "fp8", "gptq_marlin",
        "awq_marlin", "bitsandbytes", "compressed_tensors",
    ],
    "enforce_eager": [True, False],
    "max_seq_len_to_capture": [2048, 4096, 8192],
    # 1E: Attention Backend
    "attention_backend": ["flash_attn", "flashinfer", "triton", "auto"],
    "flash_attn_version": [2, 3, 4],
    # 1F: Workload
    "dataset": [
        "sharegpt", "humaneval", "longbench",
        "arxiv_summarization", "synthetic_uniform", "synthetic_zipf",
    ],
    "arrival_process": ["offline", "poisson"],
    "request_rate_rps": [0.5, 1.0, 1.6, 2.0, 3.0, 4.0, 5.6, 7.0, 10.0],
    "num_requests": [500, 1000, 2000, 10000],
    "input_length_tokens": [128, 256, 512, 1024, 2048, 3000, 4096],
    "output_length_tokens": [64, 128, 256, 512, 1024],
    # 1G: SLO targets
    "ttft_slo_ms": [125, 250, 2500, 4000, 15000],
    "tpot_slo_ms": [100, 150, 200],
    "slo_attainment_target_pct": [90, 99],
    "slo_scale": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
}


# ---------------------------------------------------------------------------
# Hardware budget spec (passed to pruning)
# ---------------------------------------------------------------------------

@dataclass
class HardwareBudget:
    """Describes the available GPU cluster for feasibility pruning."""
    total_gpus: int = 8
    gpu_memory_gb: float = 80.0  # per-GPU (e.g. A100-80G)
    inter_node_bandwidth_gbps: float = 25.0  # InfiniBand
    intra_node_bandwidth_gbps: float = 600.0  # NVLink


@dataclass
class ModelSpec:
    """Model size parameters for memory estimation."""
    name: str = "llama-70b"
    param_count_b: float = 70.0  # billions
    num_layers: int = 80
    hidden_dim: int = 8192
    num_heads: int = 64
    num_kv_heads: int = 8  # GQA
    vocab_size: int = 32000
    bytes_per_param: float = 2.0  # bf16


# ---------------------------------------------------------------------------
# Feasibility pruning
# ---------------------------------------------------------------------------

def estimate_model_memory_gb(
    spec: ModelSpec, tp: int, pp: int, quantization: str = "none"
) -> float:
    """Rough estimate of per-GPU model weight memory in GiB."""
    total_bytes = spec.param_count_b * 1e9 * spec.bytes_per_param
    quant_factor = {
        "none": 1.0, "fp8": 0.5, "awq": 0.25, "gptq": 0.25,
        "gptq_marlin": 0.25, "awq_marlin": 0.25,
        "bitsandbytes": 0.25, "compressed_tensors": 0.5,
    }.get(quantization, 1.0)
    total_bytes *= quant_factor
    per_gpu_bytes = total_bytes / (tp * pp)
    return per_gpu_bytes / (1024 ** 3)


def estimate_kv_cache_per_token_bytes(
    spec: ModelSpec, kv_dtype: str = "auto"
) -> float:
    """Bytes of KV cache per token per layer per GPU (after GQA)."""
    dtype_bytes = {"auto": 2.0, "fp16": 2.0, "fp8": 1.0,
                   "fp8_e4m3": 1.0, "fp8_e5m2": 1.0, "int8": 1.0}
    bpt = dtype_bytes.get(kv_dtype, 2.0)
    head_dim = spec.hidden_dim // spec.num_heads
    # KV for each layer: 2 (K+V) * num_kv_heads * head_dim * bpt
    return 2 * spec.num_kv_heads * head_dim * bpt


def is_feasible(
    config: dict,
    budget: HardwareBudget,
    model: ModelSpec,
) -> tuple[bool, str]:
    """Check if a config is feasible given hardware and model constraints.

    Returns (feasible, reason) where reason explains rejection.
    """
    tp = config.get("tp", 1)
    pp = config.get("pp", 1)
    dp = config.get("dp", 1)
    disagg = config.get("disaggregation_mode", "none")

    # GPU count check for unified serving
    if disagg == "none":
        gpus_needed = tp * pp * dp
        if gpus_needed > budget.total_gpus:
            return False, f"need {gpus_needed} GPUs, have {budget.total_gpus}"
    else:
        # Disaggregated: prefill + decode GPU pools
        p_tp = config.get("prefill_tp", tp)
        p_pp = config.get("prefill_pp", 1)
        d_tp = config.get("decode_tp", tp)
        d_pp = config.get("decode_pp", 1)
        gpus_needed = (p_tp * p_pp + d_tp * d_pp) * dp
        if gpus_needed > budget.total_gpus:
            return False, (
                f"disagg needs {gpus_needed} GPUs "
                f"(prefill={p_tp}x{p_pp}, decode={d_tp}x{d_pp}, dp={dp}), "
                f"have {budget.total_gpus}"
            )

    # Memory check — for disaggregated configs, use each role's parallelism
    quant = config.get("quantization", "none")
    if disagg != "none":
        p_tp = config.get("prefill_tp", tp)
        p_pp = config.get("prefill_pp", 1)
        d_tp = config.get("decode_tp", tp)
        d_pp = config.get("decode_pp", 1)
        # Each role loads the model sharded by its own TP*PP
        mem_tp = min(p_tp, d_tp)  # worst-case: smaller parallelism = more mem
        mem_pp = min(p_pp, d_pp)
    else:
        mem_tp, mem_pp = tp, pp
    model_mem = estimate_model_memory_gb(model, mem_tp, mem_pp, quant)
    gpu_mem_util = config.get("gpu_mem_util", 0.90)
    available_gb = budget.gpu_memory_gb * gpu_mem_util
    # Model weights should leave room for KV cache + activations
    if model_mem > available_gb * 0.85:
        return False, (
            f"model weights {model_mem:.1f}GB exceed "
            f"{available_gb * 0.85:.1f}GB available"
        )

    # chunk_size vs max_model_len
    chunk_size = config.get("chunk_size", 256)
    max_model_len = config.get("max_model_len", 8192)
    if chunk_size > max_model_len:
        return False, f"chunk_size {chunk_size} > max_model_len {max_model_len}"

    # pd_ratio sanity: reject extreme values for non-synthetic workloads
    pd_ratio = config.get("pd_ratio")
    dataset = config.get("dataset", "sharegpt")
    if pd_ratio is not None and pd_ratio > 100 and dataset != "synthetic_uniform":
        return False, f"pd_ratio {pd_ratio} unrealistic for {dataset}"

    # Seesaw-specific: needs resharding_pair
    if disagg == "seesaw_resharding" and config.get("resharding_pair") is None:
        return False, "seesaw_resharding requires resharding_pair"

    # Distserve-specific: needs prefill/decode TP set
    if disagg == "distserve":
        if config.get("prefill_tp") is None or config.get("decode_tp") is None:
            return False, "distserve requires prefill_tp and decode_tp"

    # expert_parallel only makes sense for MoE models
    # (we keep it but log a warning; caller can filter by model type)

    return True, "ok"


# ---------------------------------------------------------------------------
# Suite-specific sweep generators
# ---------------------------------------------------------------------------

@dataclass
class SweepSpec:
    """Specifies which dimensions to sweep and their values."""
    suite: str
    dimensions: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)

    def __post_init__(self):
        # Fill in defaults from SWEEP_DIMENSIONS for any missing keys
        for k, v in self.dimensions.items():
            if k not in SWEEP_DIMENSIONS:
                logger.warning("Unknown sweep dimension: %s", k)


def default_general_sweep() -> SweepSpec:
    """General vLLM parallelism sweep (unified serving)."""
    return SweepSpec(
        suite="vllm_parallelism",
        dimensions={
            "tp": [1, 2, 4, 8],
            "pp": [1, 2, 4],
            "dp": [1, 2],
            "max_batched_tokens": [1024, 2048, 4096],
            "max_num_seqs": [32, 64, 128],
            "chunked_prefill": [True, False],
            "gpu_mem_util": [0.85, 0.90, 0.95],
            "dtype": ["float16", "bfloat16"],
            "quantization": ["none", "fp8", "awq"],
            "attention_backend": ["flash_attn", "flashinfer"],
            "dataset": ["sharegpt", "synthetic_uniform"],
            "request_rate_rps": [1.0, 2.0, 4.0, 7.0],
            "num_requests": [1000],
        },
        fixed={
            "disaggregation_mode": "none",
            "arrival_process": "poisson",
        },
    )


def default_distserve_sweep() -> SweepSpec:
    """DistServe disaggregated prefill/decode sweep."""
    return SweepSpec(
        suite="distserve",
        dimensions={
            "prefill_tp": [1, 2, 4, 8],
            "prefill_pp": [1, 2],
            "decode_tp": [1, 2, 4, 8],
            "decode_pp": [1, 2],
            "dataset": ["sharegpt", "longbench", "arxiv_summarization"],
            "request_rate_rps": [0.5, 1.0, 2.0, 4.0, 7.0, 10.0],
            "num_requests": [1000, 2000],
            "ttft_slo_ms": [125, 250, 2500],
            "tpot_slo_ms": [100, 150],
            "slo_attainment_target_pct": [90, 99],
            "slo_scale": [0.5, 1.0, 1.5, 2.0],
        },
        fixed={
            "disaggregation_mode": "distserve",
            "arrival_process": "poisson",
            "chunked_prefill": True,
        },
    )


def default_sarathi_sweep() -> SweepSpec:
    """SARATHI chunked prefill sweep."""
    return SweepSpec(
        suite="sarathi",
        dimensions={
            "tp": [1, 2, 4],
            "pp": [1, 2, 4],
            "chunk_size": [64, 128, 256, 512],
            "batching_scheme": [
                "decode_maximal", "prefill_only",
                "decode_only", "orca_iteration_level",
            ],
            "pd_ratio": [1, 5, 10, 20, 50, 100],
            "max_num_seqs": [32, 64, 128],
            "dataset": ["sharegpt", "synthetic_uniform"],
            "request_rate_rps": [1.0, 2.0, 4.0],
            "num_requests": [1000],
        },
        fixed={
            "disaggregation_mode": "none",
            "chunked_prefill": True,
        },
    )


def default_seesaw_sweep() -> SweepSpec:
    """Seesaw dynamic resharding sweep.

    Seesaw dynamically reshards between parallelism modes (e.g. PP for prefill,
    TP for decode). The tp/pp here set the baseline parallelism for memory
    estimation; actual parallelism alternates per the resharding_pair.
    """
    return SweepSpec(
        suite="seesaw",
        dimensions={
            "tp": [4, 8],  # baseline parallelism (model must fit)
            "resharding_pair": ["PP4_TP4", "PP8_TP4PP2"],
            "cpu_kv_buffer_gb": [20, 40, 80, 160],
            "kv_cache_layout": ["NHD", "HND"],
            "transition_policy": [
                "prefill_prioritizing",
                "decode_prioritizing",
                "transition_minimizing",
            ],
            "dataset": ["sharegpt", "synthetic_uniform"],
            "request_rate_rps": [1.0, 2.0, 4.0],
            "num_requests": [1000, 2000],
        },
        fixed={
            "disaggregation_mode": "seesaw_resharding",
            "arrival_process": "offline",
        },
    )


# ---------------------------------------------------------------------------
# Matrix generation with pruning
# ---------------------------------------------------------------------------

def generate_sweep_matrix(
    sweep: SweepSpec,
    budget: HardwareBudget,
    model: ModelSpec,
    max_configs: Optional[int] = None,
) -> list[BenchmarkConfig]:
    """Generate all feasible configs from a sweep specification.

    Args:
        sweep: The sweep specification (dimensions + fixed values).
        budget: Hardware constraints for feasibility pruning.
        model: Model spec for memory estimation.
        max_configs: Optional cap on number of configs returned.

    Returns:
        List of feasible BenchmarkConfig instances.
    """
    dim_keys = sorted(sweep.dimensions.keys())
    dim_values = [sweep.dimensions[k] for k in dim_keys]

    configs = []
    pruned = 0

    for combo in itertools.product(*dim_values):
        params = dict(zip(dim_keys, combo))
        params.update(sweep.fixed)

        # Map input/output length tokens to avg tokens in config
        if "input_length_tokens" in params:
            params["avg_input_tokens"] = params.pop("input_length_tokens")
        if "output_length_tokens" in params:
            params["avg_output_tokens"] = params.pop("output_length_tokens")
        # max_model_len is not a BenchmarkConfig field; used only for pruning
        max_model_len = params.pop("max_model_len", 8192)

        feasible, reason = is_feasible(
            {**params, "max_model_len": max_model_len}, budget, model
        )
        if not feasible:
            pruned += 1
            continue

        # Build BenchmarkConfig from params (filter valid fields)
        valid_fields = set(BenchmarkConfig.__dataclass_fields__.keys())
        cfg_params = {k: v for k, v in params.items() if k in valid_fields}
        cfg = BenchmarkConfig(**cfg_params)
        configs.append(cfg)

        if max_configs and len(configs) >= max_configs:
            break

    logger.info(
        "Suite=%s: generated %d feasible configs, pruned %d infeasible",
        sweep.suite, len(configs), pruned,
    )
    return configs


def generate_all_suites(
    budget: HardwareBudget,
    model: ModelSpec,
    suites: Optional[list[str]] = None,
    max_per_suite: Optional[int] = None,
) -> dict[str, list[BenchmarkConfig]]:
    """Generate sweep matrices for all (or selected) benchmark suites.

    Args:
        budget: Hardware constraints.
        model: Model specification.
        suites: List of suite names to generate. None = all.
        max_per_suite: Optional cap per suite.

    Returns:
        Dict mapping suite name to list of BenchmarkConfig.
    """
    generators = {
        "vllm_parallelism": default_general_sweep,
        "distserve": default_distserve_sweep,
        "sarathi": default_sarathi_sweep,
        "seesaw": default_seesaw_sweep,
    }

    if suites is None:
        suites = list(generators.keys())

    results = {}
    for suite_name in suites:
        if suite_name not in generators:
            logger.warning("Unknown suite: %s", suite_name)
            continue
        sweep = generators[suite_name]()
        configs = generate_sweep_matrix(sweep, budget, model, max_per_suite)
        results[suite_name] = configs

    return results
