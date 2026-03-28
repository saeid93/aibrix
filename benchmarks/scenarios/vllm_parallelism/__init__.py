# vLLM Parallelism & Serving Config Research Benchmark
#
# Benchmark suites:
#   - vllm_parallelism: General TP/PP/DP sweep
#   - distserve: Disaggregated prefill/decode with SLO evaluation
#   - sarathi: Chunked prefill with pipeline bubble analysis
#   - seesaw: Dynamic resharding with CPU KV buffer analysis
