"""Benchmark runner and metrics collector (DAG Stages 3-4).

Stage 3: Spawns one vLLM instance per config (or prefill+decode for disagg).
Stage 4: Scrapes /metrics endpoint and stats API, records per-request timing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import aiohttp
import numpy as np

from ..schema import (
    BenchmarkConfig,
    BenchmarkMetrics,
    BenchmarkRecord,
    PerOpBreakdown,
)
from .workload import WorkloadTrace, WorkloadRequest

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-request result
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    request_id: int
    status: str = "pending"  # pending | success | error | timeout
    start_time_ms: float = 0.0
    end_time_ms: float = 0.0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2e_latency_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None

    # Phase-level timing (when instrumented)
    prefill_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    queue_time_ms: float = 0.0
    kv_transfer_time_ms: float = 0.0

    def meets_slo(self, ttft_slo_ms: float, tpot_slo_ms: float) -> bool:
        return self.ttft_ms <= ttft_slo_ms and self.tpot_ms <= tpot_slo_ms


# ---------------------------------------------------------------------------
# vLLM client for benchmark requests
# ---------------------------------------------------------------------------

class VLLMBenchmarkClient:
    """Async client that sends requests to a vLLM endpoint and collects metrics."""

    def __init__(
        self,
        endpoint: str,
        model_name: str,
        timeout_s: float = 300.0,
        max_concurrent: int = 256,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name
        self.timeout = aiohttp.ClientTimeout(total=timeout_s)
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def send_request(
        self,
        request: WorkloadRequest,
        streaming: bool = True,
    ) -> RequestResult:
        """Send a single completion request and collect timing metrics."""
        result = RequestResult(request_id=request.request_id)

        payload = {
            "model": self.model_name,
            "prompt": request.prompt,
            "max_tokens": request.expected_output_length or 256,
            "stream": streaming,
        }
        url = f"{self.endpoint}/v1/completions"

        async with self.semaphore:
            result.start_time_ms = time.monotonic() * 1000

            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.post(url, json=payload) as resp:
                        if resp.status != 200:
                            result.status = "error"
                            result.error = f"HTTP {resp.status}"
                            result.end_time_ms = time.monotonic() * 1000
                            return result

                        if streaming:
                            result = await self._process_stream(
                                resp, result
                            )
                        else:
                            body = await resp.json()
                            result.end_time_ms = time.monotonic() * 1000
                            result.e2e_latency_ms = (
                                result.end_time_ms - result.start_time_ms
                            )
                            usage = body.get("usage", {})
                            result.prompt_tokens = usage.get(
                                "prompt_tokens", request.prompt_length
                            )
                            result.output_tokens = usage.get(
                                "completion_tokens", 0
                            )
                            if result.output_tokens > 0:
                                result.tpot_ms = (
                                    result.e2e_latency_ms / result.output_tokens
                                )
                            result.status = "success"

            except asyncio.TimeoutError:
                result.status = "timeout"
                result.error = "request timed out"
                result.end_time_ms = time.monotonic() * 1000
            except Exception as e:
                result.status = "error"
                result.error = str(e)
                result.end_time_ms = time.monotonic() * 1000

        return result

    async def _process_stream(
        self,
        resp: aiohttp.ClientResponse,
        result: RequestResult,
    ) -> RequestResult:
        """Process a streaming response, capturing TTFT and per-token timing."""
        first_token = True
        token_count = 0
        token_times = []

        async for line in resp.content:
            line = line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break

            now_ms = time.monotonic() * 1000

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if first_token:
                result.ttft_ms = now_ms - result.start_time_ms
                first_token = False

            token_times.append(now_ms)
            choices = data.get("choices", [])
            if choices:
                text = choices[0].get("text", "")
                # Approximate token count from text chunks
                token_count += max(1, len(text.split()))

        result.end_time_ms = time.monotonic() * 1000
        result.e2e_latency_ms = result.end_time_ms - result.start_time_ms
        result.output_tokens = token_count
        result.status = "success"

        # Compute TPOT from inter-token times
        if len(token_times) > 1:
            inter_token = [
                token_times[i] - token_times[i - 1]
                for i in range(1, len(token_times))
            ]
            result.tpot_ms = np.mean(inter_token)

        return result

    async def scrape_metrics(self) -> dict:
        """Scrape the vLLM Prometheus /metrics endpoint."""
        url = f"{self.endpoint}/metrics"
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10)
            ) as session:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        return self._parse_prometheus(text)
        except Exception as e:
            logger.warning("Failed to scrape metrics: %s", e)
        return {}

    @staticmethod
    def _parse_prometheus(text: str) -> dict:
        """Parse Prometheus text format into a dict of metric values."""
        metrics = {}
        for line in text.split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                name = parts[0].split("{")[0]
                try:
                    metrics[name] = float(parts[-1])
                except ValueError:
                    pass
        return metrics


# ---------------------------------------------------------------------------
# Benchmark executor
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkRunnerConfig:
    """Runtime configuration for the benchmark runner."""
    endpoint: str = "http://localhost:8000"
    model_name: str = "default"
    streaming: bool = True
    max_concurrent: int = 256
    timeout_s: float = 300.0
    output_dir: str = "./results"
    dataset_dir: str = "./datasets"
    warmup_requests: int = 10
    warmup_rate_rps: float = 1.0


async def run_benchmark(
    config: BenchmarkConfig,
    workload: WorkloadTrace,
    runner_config: BenchmarkRunnerConfig,
) -> BenchmarkRecord:
    """Execute a single benchmark run.

    Dispatches all requests according to the workload trace timing,
    collects per-request metrics, and aggregates into a BenchmarkRecord.

    Args:
        config: The vLLM serving configuration being tested.
        workload: The workload trace to replay.
        runner_config: Runtime settings (endpoint, output, etc.).

    Returns:
        BenchmarkRecord with aggregated metrics.
    """
    client = VLLMBenchmarkClient(
        endpoint=runner_config.endpoint,
        model_name=runner_config.model_name,
        timeout_s=runner_config.timeout_s,
        max_concurrent=runner_config.max_concurrent,
    )

    # Warmup phase
    if runner_config.warmup_requests > 0 and workload.requests:
        logger.info("Running %d warmup requests...", runner_config.warmup_requests)
        warmup_tasks = []
        for i in range(min(runner_config.warmup_requests, len(workload.requests))):
            warmup_tasks.append(
                client.send_request(workload.requests[i], runner_config.streaming)
            )
        await asyncio.gather(*warmup_tasks, return_exceptions=True)
        logger.info("Warmup complete.")

    # Main benchmark
    logger.info("Starting benchmark: %d requests", len(workload.requests))
    benchmark_start = time.monotonic() * 1000
    results: list[RequestResult] = []

    # Schedule requests according to timestamps
    tasks = []
    for req in workload.requests:
        delay_ms = req.timestamp_ms
        tasks.append(
            _delayed_request(client, req, delay_ms, benchmark_start, runner_config.streaming)
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out exceptions
    valid_results = []
    for r in results:
        if isinstance(r, RequestResult):
            valid_results.append(r)
        else:
            logger.warning("Request failed with exception: %s", r)

    benchmark_end = time.monotonic() * 1000
    total_time_s = (benchmark_end - benchmark_start) / 1000.0

    # Scrape server-side metrics
    server_metrics = await client.scrape_metrics()

    # Aggregate into BenchmarkRecord
    record = _aggregate_results(
        config, workload, valid_results, total_time_s, server_metrics
    )
    return record


async def _delayed_request(
    client: VLLMBenchmarkClient,
    request: WorkloadRequest,
    delay_ms: float,
    start_ms: float,
    streaming: bool,
) -> RequestResult:
    """Wait until the scheduled time, then send request."""
    now = time.monotonic() * 1000
    elapsed = now - start_ms
    wait_ms = delay_ms - elapsed
    if wait_ms > 0:
        await asyncio.sleep(wait_ms / 1000.0)
    return await client.send_request(request, streaming)


def _aggregate_results(
    config: BenchmarkConfig,
    workload: WorkloadTrace,
    results: list[RequestResult],
    total_time_s: float,
    server_metrics: dict,
) -> BenchmarkRecord:
    """Aggregate per-request results into a BenchmarkRecord."""
    successful = [r for r in results if r.status == "success"]

    if not successful:
        logger.warning("No successful requests in benchmark run")
        return BenchmarkRecord(
            benchmark_suite=_infer_suite(config),
            config=config,
        )

    # Extract arrays for percentile computation
    ttfts = np.array([r.ttft_ms for r in successful if r.ttft_ms > 0])
    tpots = np.array([r.tpot_ms for r in successful if r.tpot_ms > 0])
    e2e_lats = np.array([r.e2e_latency_ms for r in successful])
    output_tokens = sum(r.output_tokens for r in successful)
    total_tokens = sum(r.prompt_tokens + r.output_tokens for r in successful)

    # SLO attainment
    slo_met = [
        r for r in successful
        if r.meets_slo(config.ttft_slo_ms * config.slo_scale,
                       config.tpot_slo_ms * config.slo_scale)
    ]
    ttft_met = [r for r in successful if r.ttft_ms <= config.ttft_slo_ms * config.slo_scale]
    tpot_met = [r for r in successful if r.tpot_ms <= config.tpot_slo_ms * config.slo_scale]

    n = len(successful)

    # Phase timing aggregation
    prefill_times = [r.prefill_time_ms for r in successful if r.prefill_time_ms > 0]
    decode_times = [r.decode_time_ms for r in successful if r.decode_time_ms > 0]
    kv_times = [r.kv_transfer_time_ms for r in successful if r.kv_transfer_time_ms > 0]

    metrics = BenchmarkMetrics(
        # Throughput
        throughput_tps=total_tokens / total_time_s if total_time_s > 0 else 0,
        end_to_end_throughput_rps=n / total_time_s if total_time_s > 0 else 0,
        goodput_rps=len(slo_met) / total_time_s if total_time_s > 0 else 0,

        # Latency percentiles
        ttft_p50_ms=float(np.percentile(ttfts, 50)) if len(ttfts) > 0 else 0,
        ttft_p90_ms=float(np.percentile(ttfts, 90)) if len(ttfts) > 0 else 0,
        ttft_p99_ms=float(np.percentile(ttfts, 99)) if len(ttfts) > 0 else 0,
        tpot_p50_ms=float(np.percentile(tpots, 50)) if len(tpots) > 0 else 0,
        tpot_p90_ms=float(np.percentile(tpots, 90)) if len(tpots) > 0 else 0,
        tpot_p99_ms=float(np.percentile(tpots, 99)) if len(tpots) > 0 else 0,
        e2e_latency_p50_ms=float(np.percentile(e2e_lats, 50)) if len(e2e_lats) > 0 else 0,
        e2e_latency_p90_ms=float(np.percentile(e2e_lats, 90)) if len(e2e_lats) > 0 else 0,
        e2e_latency_p99_ms=float(np.percentile(e2e_lats, 99)) if len(e2e_lats) > 0 else 0,

        # SLO attainment
        ttft_slo_attainment_pct=100.0 * len(ttft_met) / n if n > 0 else 0,
        tpot_slo_attainment_pct=100.0 * len(tpot_met) / n if n > 0 else 0,
        joint_slo_attainment_pct=100.0 * len(slo_met) / n if n > 0 else 0,

        # Phase timing
        prefill_exec_time_ms=float(np.mean(prefill_times)) if prefill_times else 0,
        decode_exec_time_ms=float(np.mean(decode_times)) if decode_times else 0,
        kv_transmission_time_ms=float(np.mean(kv_times)) if kv_times else 0,

        # Server-side metrics from Prometheus
        gpu_mem_used_gb=server_metrics.get(
            "vllm:gpu_cache_usage_perc", 0
        ) * server_metrics.get("vllm:gpu_memory_total_bytes", 0) / (1024**3),
        kv_cache_hit_rate=server_metrics.get("vllm:prefix_cache_hit_rate", 0),
        preemption_rate=server_metrics.get("vllm:num_preemptions_total", 0) / n if n > 0 else 0,
    )

    # Compute phase time percentages
    total_phase = (
        metrics.prefill_exec_time_ms
        + metrics.decode_exec_time_ms
        + metrics.kv_transmission_time_ms
    )
    if total_phase > 0:
        metrics.prefill_phase_time_pct = 100 * metrics.prefill_exec_time_ms / total_phase
        metrics.decode_phase_time_pct = 100 * metrics.decode_exec_time_ms / total_phase
        metrics.transmission_time_pct = 100 * metrics.kv_transmission_time_ms / total_phase

    # Update config with actual workload stats
    config.avg_input_tokens = int(workload.actual_avg_input_tokens)
    config.avg_output_tokens = int(workload.actual_avg_output_tokens)
    config.pd_ratio_actual = workload.actual_pd_ratio

    record = BenchmarkRecord(
        benchmark_suite=_infer_suite(config),
        config=config,
        metrics=metrics,
    )
    return record


def _infer_suite(config: BenchmarkConfig) -> str:
    """Infer the benchmark suite from config settings."""
    if config.disaggregation_mode == "distserve":
        return "distserve"
    elif config.disaggregation_mode == "seesaw_resharding":
        return "seesaw"
    elif config.pd_ratio is not None and config.chunked_prefill:
        return "sarathi"
    return "vllm_parallelism"


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

def save_results(
    records: list[BenchmarkRecord],
    output_dir: str,
    filename: str = "benchmark_results.jsonl",
) -> str:
    """Save benchmark records to JSONL file."""
    path = os.path.join(output_dir, filename)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(record.to_json(indent=None) + "\n")
    logger.info("Saved %d records to %s", len(records), path)
    return path


def load_results(path: str) -> list[BenchmarkRecord]:
    """Load benchmark records from JSONL file."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                records.append(BenchmarkRecord.from_dict(data))
    logger.info("Loaded %d records from %s", len(records), path)
    return records
