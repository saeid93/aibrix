"""Kubernetes job template generator for benchmark runs.

Generates k8s Job manifests for each benchmark config. Supports:
- Unified serving (single pod with TP*PP GPUs)
- Disaggregated serving (prefill + decode pods)
- Ray cluster for distributed executor backend
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from ..schema import BenchmarkConfig

logger = logging.getLogger(__name__)


@dataclass
class K8sJobConfig:
    """Runtime K8s configuration."""
    namespace: str = "benchmark"
    image: str = "vllm/vllm-openai:latest"
    model_path: str = "/models"
    model_name: str = "default"
    storage_class: str = "standard"
    results_pvc: str = "benchmark-results"
    node_selector: Optional[dict] = None
    tolerations: Optional[list] = None
    gpu_resource_key: str = "nvidia.com/gpu"
    shared_memory_size: str = "16Gi"
    metrics_port: int = 8000
    ray_image: str = "rayproject/ray:2.40.0"


def generate_vllm_args(config: BenchmarkConfig, model_name: str) -> list[str]:
    """Generate vLLM serve command-line arguments from config."""
    args = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_name,
        "--port", "8000",
        "--tensor-parallel-size", str(config.tp),
        "--pipeline-parallel-size", str(config.pp),
        "--max-num-batched-tokens", str(config.max_batched_tokens),
        "--max-num-seqs", str(config.max_num_seqs),
        "--dtype", config.dtype,
        "--gpu-memory-utilization", str(config.gpu_mem_util),
        "--block-size", str(config.block_size),
        "--swap-space", str(config.swap_space_gb),
        "--max-seq-len-to-capture", str(config.max_seq_len_to_capture),
    ]

    if config.chunked_prefill:
        args.append("--enable-chunked-prefill")
    else:
        args.append("--no-enable-chunked-prefill")

    if config.prefix_caching:
        args.append("--enable-prefix-caching")

    if config.enforce_eager:
        args.append("--enforce-eager")

    if config.quantization != "none":
        args.extend(["--quantization", config.quantization])

    if config.distributed_backend == "ray":
        args.extend(["--distributed-executor-backend", "ray"])

    if config.kv_dtype != "auto":
        args.extend(["--kv-cache-dtype", config.kv_dtype])

    return args


def generate_unified_job(
    config: BenchmarkConfig,
    run_id: str,
    k8s_config: K8sJobConfig,
) -> dict:
    """Generate a k8s Job manifest for unified (non-disaggregated) serving."""
    gpu_count = config.tp * config.pp
    vllm_args = generate_vllm_args(config, k8s_config.model_name)

    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": f"bench-{run_id[:8]}",
            "namespace": k8s_config.namespace,
            "labels": {
                "app": "vllm-benchmark",
                "benchmark-suite": "vllm_parallelism",
                "run-id": run_id,
            },
        },
        "spec": {
            "backoffLimit": 0,
            "template": {
                "metadata": {
                    "labels": {
                        "app": "vllm-benchmark",
                        "run-id": run_id,
                    },
                    "annotations": {
                        "prometheus.io/scrape": "true",
                        "prometheus.io/port": str(k8s_config.metrics_port),
                    },
                },
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "vllm",
                            "image": k8s_config.image,
                            "command": vllm_args[:2],
                            "args": vllm_args[2:],
                            "ports": [
                                {"containerPort": 8000, "name": "http"},
                            ],
                            "resources": {
                                "limits": {
                                    k8s_config.gpu_resource_key: gpu_count,
                                },
                                "requests": {
                                    k8s_config.gpu_resource_key: gpu_count,
                                },
                            },
                            "volumeMounts": [
                                {"name": "model-store", "mountPath": "/models"},
                                {"name": "results", "mountPath": "/results"},
                                {"name": "shm", "mountPath": "/dev/shm"},
                            ],
                            "env": [
                                {"name": "VLLM_RPC_TIMEOUT", "value": "1000000"},
                            ],
                        },
                    ],
                    "volumes": [
                        {
                            "name": "model-store",
                            "persistentVolumeClaim": {"claimName": "model-store"},
                        },
                        {
                            "name": "results",
                            "persistentVolumeClaim": {"claimName": k8s_config.results_pvc},
                        },
                        {
                            "name": "shm",
                            "emptyDir": {
                                "medium": "Memory",
                                "sizeLimit": k8s_config.shared_memory_size,
                            },
                        },
                    ],
                },
            },
        },
    }

    if k8s_config.node_selector:
        job["spec"]["template"]["spec"]["nodeSelector"] = k8s_config.node_selector
    if k8s_config.tolerations:
        job["spec"]["template"]["spec"]["tolerations"] = k8s_config.tolerations

    return job


def generate_disaggregated_jobs(
    config: BenchmarkConfig,
    run_id: str,
    k8s_config: K8sJobConfig,
) -> list[dict]:
    """Generate k8s Job manifests for disaggregated prefill/decode serving.

    Returns two Jobs: one for the prefill instance, one for decode.
    """
    prefill_tp = config.prefill_tp or config.tp
    prefill_pp = config.prefill_pp or 1
    decode_tp = config.decode_tp or config.tp
    decode_pp = config.decode_pp or 1

    prefill_gpus = prefill_tp * prefill_pp
    decode_gpus = decode_tp * decode_pp

    base_vllm_args = generate_vllm_args(config, k8s_config.model_name)

    # Prefill instance
    prefill_args = list(base_vllm_args)
    prefill_args.extend([
        "--tensor-parallel-size", str(prefill_tp),
        "--pipeline-parallel-size", str(prefill_pp),
    ])

    # Decode instance
    decode_args = list(base_vllm_args)
    decode_args.extend([
        "--tensor-parallel-size", str(decode_tp),
        "--pipeline-parallel-size", str(decode_pp),
    ])

    def _make_job(role: str, args: list[str], gpu_count: int) -> dict:
        return {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": f"bench-{run_id[:8]}-{role}",
                "namespace": k8s_config.namespace,
                "labels": {
                    "app": "vllm-benchmark",
                    "benchmark-suite": config.disaggregation_mode,
                    "run-id": run_id,
                    "role": role,
                },
            },
            "spec": {
                "backoffLimit": 0,
                "template": {
                    "metadata": {
                        "labels": {
                            "app": "vllm-benchmark",
                            "run-id": run_id,
                            "role": role,
                        },
                    },
                    "spec": {
                        "restartPolicy": "Never",
                        "containers": [
                            {
                                "name": f"vllm-{role}",
                                "image": k8s_config.image,
                                "command": args[:2],
                                "args": args[2:],
                                "ports": [{"containerPort": 8000}],
                                "resources": {
                                    "limits": {
                                        k8s_config.gpu_resource_key: gpu_count,
                                    },
                                    "requests": {
                                        k8s_config.gpu_resource_key: gpu_count,
                                    },
                                },
                                "volumeMounts": [
                                    {"name": "model-store", "mountPath": "/models"},
                                    {"name": "results", "mountPath": "/results"},
                                    {"name": "shm", "mountPath": "/dev/shm"},
                                ],
                                "env": [
                                    {"name": "VLLM_RPC_TIMEOUT", "value": "1000000"},
                                ],
                            },
                        ],
                        "volumes": [
                            {
                                "name": "model-store",
                                "persistentVolumeClaim": {"claimName": "model-store"},
                            },
                            {
                                "name": "results",
                                "persistentVolumeClaim": {
                                    "claimName": k8s_config.results_pvc,
                                },
                            },
                            {
                                "name": "shm",
                                "emptyDir": {
                                    "medium": "Memory",
                                    "sizeLimit": k8s_config.shared_memory_size,
                                },
                            },
                        ],
                    },
                },
            },
        }

    return [
        _make_job("prefill", prefill_args, prefill_gpus),
        _make_job("decode", decode_args, decode_gpus),
    ]


def generate_configmap(
    configs: list[BenchmarkConfig],
    sweep_name: str,
    k8s_config: K8sJobConfig,
) -> dict:
    """Generate a ConfigMap containing the sweep matrix for reproducibility."""
    config_data = []
    for i, cfg in enumerate(configs):
        from dataclasses import asdict
        config_data.append(asdict(cfg))

    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": f"sweep-{sweep_name}",
            "namespace": k8s_config.namespace,
            "labels": {
                "app": "vllm-benchmark",
                "sweep": sweep_name,
            },
        },
        "data": {
            "sweep_matrix.json": json.dumps(config_data, indent=2),
            "num_configs": str(len(configs)),
        },
    }


# ---------------------------------------------------------------------------
# Manifest generation and output
# ---------------------------------------------------------------------------

def generate_all_manifests(
    configs: list[BenchmarkConfig],
    run_ids: list[str],
    k8s_config: K8sJobConfig,
    output_dir: str = "./manifests",
) -> list[str]:
    """Generate all k8s manifests for a sweep and write to output directory.

    Args:
        configs: List of benchmark configurations.
        run_ids: Corresponding run IDs.
        k8s_config: K8s runtime configuration.
        output_dir: Directory to write YAML manifests.

    Returns:
        List of output file paths.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_files = []

    for config, run_id in zip(configs, run_ids):
        if config.disaggregation_mode == "none":
            job = generate_unified_job(config, run_id, k8s_config)
            filename = f"job-{run_id[:8]}.yaml"
            path = os.path.join(output_dir, filename)
            with open(path, "w") as f:
                yaml.dump(job, f, default_flow_style=False)
            output_files.append(path)
        else:
            jobs = generate_disaggregated_jobs(config, run_id, k8s_config)
            for job in jobs:
                role = job["metadata"]["labels"]["role"]
                filename = f"job-{run_id[:8]}-{role}.yaml"
                path = os.path.join(output_dir, filename)
                with open(path, "w") as f:
                    yaml.dump(job, f, default_flow_style=False)
                output_files.append(path)

    # ConfigMap
    cm = generate_configmap(configs, "parallelism-sweep", k8s_config)
    cm_path = os.path.join(output_dir, "configmap-sweep.yaml")
    with open(cm_path, "w") as f:
        yaml.dump(cm, f, default_flow_style=False)
    output_files.append(cm_path)

    logger.info("Generated %d manifests in %s", len(output_files), output_dir)
    return output_files
