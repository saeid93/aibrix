"""Workload generator (DAG Stage 2).

Replays datasets with configurable arrival process. Poisson arrivals for
online serving benchmarks (DistServe, SARATHI online). Offline batched
replay for throughput benchmarks (Seesaw). Synthetic uniform and Zipf
distributions for sensitivity sweeps.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..schema import BenchmarkConfig

logger = logging.getLogger(__name__)


@dataclass
class WorkloadRequest:
    """A single request in the workload trace."""
    request_id: int
    timestamp_ms: float
    prompt: str
    prompt_length: int
    expected_output_length: Optional[int]
    session_id: int = 0

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp_ms,
            "prompt": self.prompt,
            "prompt_length": self.prompt_length,
            "output_length": self.expected_output_length,
            "session_id": self.session_id,
        }


@dataclass
class WorkloadTrace:
    """Complete workload trace for a benchmark run."""
    requests: list[WorkloadRequest] = field(default_factory=list)
    config: Optional[BenchmarkConfig] = None
    actual_avg_input_tokens: float = 0.0
    actual_avg_output_tokens: float = 0.0
    actual_pd_ratio: float = 0.0

    def to_dict(self) -> dict:
        return {
            "num_requests": len(self.requests),
            "actual_avg_input_tokens": self.actual_avg_input_tokens,
            "actual_avg_output_tokens": self.actual_avg_output_tokens,
            "actual_pd_ratio": self.actual_pd_ratio,
            "requests": [r.to_dict() for r in self.requests],
        }

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Saved workload trace (%d requests) to %s",
                     len(self.requests), path)


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def _load_sharegpt(dataset_dir: str, num_samples: int) -> list[dict]:
    """Load ShareGPT-format dataset."""
    path = os.path.join(dataset_dir, "sharegpt.jsonl")
    if not os.path.exists(path):
        logger.warning("ShareGPT dataset not found at %s, using synthetic", path)
        return _generate_synthetic_prompts(num_samples, "uniform")

    samples = []
    with open(path) as f:
        for line in f:
            if len(samples) >= num_samples:
                break
            samples.append(json.loads(line))
    return samples


def _generate_synthetic_prompts(
    num_samples: int,
    distribution: str = "uniform",
    avg_input: int = 512,
    avg_output: int = 128,
) -> list[dict]:
    """Generate synthetic prompt data with controlled length distribution."""
    rng = np.random.default_rng(42)
    samples = []

    for i in range(num_samples):
        if distribution == "uniform":
            input_len = int(rng.uniform(avg_input * 0.5, avg_input * 1.5))
            output_len = int(rng.uniform(avg_output * 0.5, avg_output * 1.5))
        elif distribution == "zipf":
            # Zipf-like: many short, few long
            input_len = int(rng.zipf(1.5) * avg_input / 3)
            input_len = min(input_len, avg_input * 4)
            output_len = int(rng.zipf(1.5) * avg_output / 3)
            output_len = min(output_len, avg_output * 4)
        else:
            input_len = avg_input
            output_len = avg_output

        # Generate placeholder prompt (actual content from dataset in production)
        prompt = f"<synthetic_prompt id={i} tokens={input_len}>"
        samples.append({
            "prompt": prompt,
            "prompt_length": max(1, input_len),
            "output_length": max(1, output_len),
        })

    return samples


# ---------------------------------------------------------------------------
# Arrival process generators
# ---------------------------------------------------------------------------

def _generate_poisson_arrivals(
    num_requests: int,
    rate_rps: float,
) -> list[float]:
    """Generate Poisson-process inter-arrival times.

    Returns list of absolute timestamps in milliseconds.
    """
    rng = np.random.default_rng(42)
    if rate_rps <= 0:
        # Offline: all requests at time 0
        return [0.0] * num_requests

    inter_arrival_ms = 1000.0 / rate_rps
    intervals = rng.exponential(inter_arrival_ms, size=num_requests)
    timestamps = np.cumsum(intervals)
    return timestamps.tolist()


def _generate_offline_arrivals(num_requests: int) -> list[float]:
    """All requests arrive at time 0 (offline/throughput benchmark)."""
    return [0.0] * num_requests


# ---------------------------------------------------------------------------
# Main workload generation
# ---------------------------------------------------------------------------

DATASET_LOADERS = {
    "sharegpt": _load_sharegpt,
    "humaneval": lambda d, n: _generate_synthetic_prompts(n, "uniform", 256, 512),
    "longbench": lambda d, n: _generate_synthetic_prompts(n, "uniform", 2048, 256),
    "arxiv_summarization": lambda d, n: _generate_synthetic_prompts(n, "uniform", 3000, 512),
    "synthetic_uniform": lambda d, n: _generate_synthetic_prompts(n, "uniform"),
    "synthetic_zipf": lambda d, n: _generate_synthetic_prompts(n, "zipf"),
}


def generate_workload(
    config: BenchmarkConfig,
    dataset_dir: str = "./datasets",
) -> WorkloadTrace:
    """Generate a complete workload trace for a benchmark config.

    Args:
        config: Benchmark configuration specifying dataset, arrival process, etc.
        dataset_dir: Directory containing dataset files.

    Returns:
        WorkloadTrace ready for benchmark execution.
    """
    num_requests = config.num_requests
    dataset = config.dataset

    # Load or generate prompts
    loader = DATASET_LOADERS.get(dataset)
    if loader is None:
        logger.warning("Unknown dataset %s, falling back to synthetic_uniform", dataset)
        loader = DATASET_LOADERS["synthetic_uniform"]
    samples = loader(dataset_dir, num_requests)

    # Pad if needed
    while len(samples) < num_requests:
        samples.append(samples[random.randint(0, len(samples) - 1)])
    samples = samples[:num_requests]

    # Generate arrival timestamps
    if config.arrival_process == "poisson":
        timestamps = _generate_poisson_arrivals(num_requests, config.request_rate_rps)
    else:
        timestamps = _generate_offline_arrivals(num_requests)

    # Build requests
    requests = []
    for i, (sample, ts) in enumerate(zip(samples, timestamps)):
        req = WorkloadRequest(
            request_id=i,
            timestamp_ms=ts,
            prompt=sample.get("prompt", f"<prompt {i}>"),
            prompt_length=sample.get("prompt_length", config.avg_input_tokens),
            expected_output_length=sample.get("output_length", config.avg_output_tokens),
        )
        requests.append(req)

    # Compute actual statistics
    input_lengths = [r.prompt_length for r in requests]
    output_lengths = [r.expected_output_length or 0 for r in requests]
    avg_in = sum(input_lengths) / len(input_lengths) if input_lengths else 0
    avg_out = sum(output_lengths) / len(output_lengths) if output_lengths else 0

    trace = WorkloadTrace(
        requests=requests,
        config=config,
        actual_avg_input_tokens=avg_in,
        actual_avg_output_tokens=avg_out,
        actual_pd_ratio=avg_in / avg_out if avg_out > 0 else 0,
    )

    logger.info(
        "Generated workload: %d requests, avg_in=%.0f, avg_out=%.0f, "
        "pd_ratio=%.1f, arrival=%s, rate=%.1f rps",
        len(requests), avg_in, avg_out, trace.actual_pd_ratio,
        config.arrival_process, config.request_rate_rps,
    )
    return trace
