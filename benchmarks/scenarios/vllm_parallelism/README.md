# vLLM Parallelism & Serving Config Research Benchmark

Research benchmark framework for systematically evaluating vLLM parallelism
strategies and serving configurations across four benchmark suites.

## Benchmark Suites

| Suite | Focus | Key Metrics |
|-------|-------|-------------|
| `vllm_parallelism` | TP/PP/DP sweep for unified serving | throughput, latency, memory |
| `distserve` | Disaggregated prefill/decode | goodput, SLO attainment |
| `sarathi` | Chunked prefill scheduling | decode speedup, pipeline bubbles |
| `seesaw` | Dynamic resharding | resharding overhead, throughput |

## Pipeline Stages (DAG)

```
Stage 1: Config space generator    -> sweep matrices per suite
Stage 2: Workload generator        -> request traces (Poisson/offline)
Stage 3: Parallel benchmark runners -> k8s Jobs dispatching requests
Stage 4: Metrics collector         -> per-request timing + Prometheus scrape
Stage 5: SLO attainment evaluator  -> goodput curves + SLO scale sweep
Stage 6: Pareto analyser           -> multi-objective frontiers
Stage 7: Recommendation synthesiser -> best config per optimization target
```

## Quick Start

### 1. Generate config sweep (no GPU needed)

```bash
python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
    --stage generate \
    --model llama-70b \
    --total-gpus 8 \
    --gpu-memory-gb 80 \
    --output-dir ./results
```

### 2. Generate k8s manifests

```bash
python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
    --stage generate,manifests \
    --suite distserve \
    --max-configs 50 \
    --k8s-namespace my-benchmark \
    --output-dir ./results
```

### 3. Run full pipeline (requires live vLLM endpoint)

```bash
python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
    --stage all \
    --endpoint http://vllm-service:8000 \
    --model-name meta-llama/Llama-2-70b-hf \
    --output-dir ./results
```

### 4. Analyze existing results

```bash
python -m benchmarks.scenarios.vllm_parallelism.orchestrator \
    --stage analyze \
    --results-file ./results/benchmark_results.jsonl \
    --output-dir ./analysis
```

## Config Sweep Dimensions

### Parallelism (Section 1A)
- `tensor_parallel_size`: [1, 2, 4, 8]
- `pipeline_parallel_size`: [1, 2, 4, 8]
- `data_parallel_replicas`: [1, 2, 4]
- Disaggregated: `prefill_tp/pp` x `decode_tp/pp`
- Dynamic resharding: `resharding_pair`, `cpu_kv_buffer_gb`

### Batching (Section 1B)
- `max_num_batched_tokens`: [512, 1024, 2048, 4096, 8192]
- `chunk_size`: [64..512] (SARATHI sweep)
- `pd_ratio`: [1..200] (prefill-to-decode token ratio)
- `batching_scheme`: decode_maximal, prefill_only, decode_only, orca

### KV Cache (Section 1C)
- `kv_cache_dtype`: auto, fp16, fp8, int8
- `gpu_memory_utilization`: [0.80..0.95]
- `block_size`: [8..128]
- `prefix_caching`, `swap_space_gb`, `cpu_offload_gb`

### Workload (Section 1F)
- Datasets: sharegpt, humaneval, longbench, arxiv_summarization, synthetic
- Arrival: offline (throughput) or Poisson (online serving)
- Request rates: [0.5..10.0] rps

## Output Schema

Each benchmark run emits a JSON record with:
- **config**: All parallelism, batching, KV cache, compute, workload, SLO settings
- **metrics**: throughput, latency percentiles, SLO attainment, phase timing,
  memory usage, parallelism efficiency

See `schema.py` for the complete `BenchmarkRecord` dataclass.

## Feasibility Pruning

Infeasible configs are pruned before job scheduling:
- Model doesn't fit in GPU memory at given TP x PP
- chunk_size > max_model_len
- Total GPUs exceed cluster budget
- Disaggregated GPU pools exceed budget
- Unrealistic pd_ratio for non-synthetic workloads
- Missing required fields (e.g., resharding_pair for seesaw)

## Analysis Outputs

### Pareto Frontiers
- **General**: throughput vs latency vs memory
- **DistServe**: goodput vs TTFT/TPOT
- **SARATHI**: decode speedup vs throughput
- **Seesaw**: prefill vs decode time balance

### Recommendations
- Minimize TTFT under SLO (DistServe target)
- Maximize decode throughput (SARATHI target)
- Maximize offline throughput (Seesaw target)
- Minimize cost per query (general target)

## Dependencies

```
numpy
aiohttp
pyyaml
```

Plus the base benchmark requirements in `benchmarks/requirements.txt`.

## Project Structure

```
vllm_parallelism/
├── __init__.py
├── __main__.py
├── orchestrator.py          # Main CLI & pipeline orchestrator
├── schema.py                # BenchmarkRecord data models
├── config.yaml              # Default configuration
├── configs/
│   ├── __init__.py
│   └── sweep.py             # Config space generator (Stage 1)
├── runners/
│   ├── __init__.py
│   ├── workload.py          # Workload generator (Stage 2)
│   └── benchmark_runner.py  # Benchmark runner & metrics (Stages 3-4)
├── analysis/
│   ├── __init__.py
│   ├── slo_evaluator.py     # SLO attainment evaluator (Stage 5)
│   └── pareto.py            # Pareto analyser & recommendations (Stages 6-7)
└── templates/
    ├── __init__.py
    └── k8s_job.py           # Kubernetes job manifest generator
```
