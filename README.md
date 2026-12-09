# Latency-Constrained LLM Serving with Speculative Decoding

COMS E6998-008 Scaling LLMs, course project (Forrest Zhu).

How do chunked prefill, prefill/decode (P/D) disaggregation and speculative decoding interact on a
fixed two-GPU budget, when the objective is the number of requests that meet both a TTFT and a
TPOT target?

## Setup

- vLLM 0.32.0, Qwen3-8B (BF16), RedHatAI EAGLE-3 drafter for Qwen3-8B, pinned revisions
- 2x NVIDIA A40 48 GB on one host
- Configurations: B0 continuous batching (no chunked prefill), M1 chunked prefill,
  M2 P/D via Mooncake, M3 chunked prefill + EAGLE-3, M4 P/D + EAGLE-3

## Layout

| Path | Contents |
|---|---|
| `pilot_client/` | Open-loop streaming load generator, workload builder, metrics (TTFT, TPOT, goodput), Prometheus scraping |
| `launch/` | Launch scripts for the colocated and P/D configurations, with all flags in one env file |
| `quick/` | Load-sweep driver (`midpoint_sweep.sh`), pod setup, result aggregation |
| `analysis/` | Bootstrap CIs and tests (`stats.py`), PyTorch-profiler trace analysis (`profile_analysis.py`), figures, MLflow logging |
| `results/` | Aggregated results of every load point, MLflow run export, statistics, profile summary |
| `figures/` | Figures used in the mid-point report |
| `gates/`, `instrumentation/`, `interface/` | Correctness gates, logging patch and notes on the pinned vLLM interfaces |
| `tests/` | Unit tests (`pytest tests`) |

## Reproducing a sweep

```bash
export PILOT_COMMON_ENV=launch/runpod.env
bash quick/pod_setup.sh             # GPU check, pinned model download
bash quick/midpoint_sweep.sh M3     # B0 | M1 | M3 | M2
python3 quick/aggregate.py <results_dir> <out_dir>
```

The prompt corpus is built from `ccdv/arxiv-summarization` (validation split); see
`corpus/SOURCE.md`. Experiment tracking uses MLflow; `results/mlflow_runs.csv` exports all runs.

## Status (mid-point)

B0, M1 and M3 are measured on both workloads, including a draft-length sweep (K = 1, 3, 5) and
kernel-level profiles. The Mooncake P/D path (M2/M4) runs end to end for sequential requests but
fails under concurrent load over TCP; this is the main open item.
