# Latency-Constrained LLM Serving with Speculative Decoding

COMS E6998-008 Scaling LLMs, course project (Forrest Zhu).

How do chunked prefill, prefill/decode disaggregation and speculative decoding interact on a
fixed two-GPU budget, when the goal is the number of requests that are answered fast enough?
A request counts only if its first token arrives within a time limit (TTFT, time to first token)
and every later token arrives within a per-token limit (TPOT, time per output token).

## Setup

- Serving engine: vLLM 0.32.0
- Model: Qwen3-8B (BF16); draft model for speculative decoding: RedHatAI EAGLE-3 drafter for
  Qwen3-8B (both at pinned revisions)
- Hardware: 2x NVIDIA A40 48 GB in one machine

## Configurations compared

All configurations use the same two GPUs, model and prompts. The scripts and result files refer
to them by short names, listed in the last column.

| Configuration | What it does | Name in scripts and results |
|---|---|---|
| Baseline | vLLM default continuous batching without chunked prefill; each GPU runs a full copy of the model and receives half of the requests | `B0` |
| Chunked prefill | Long prompts are processed in 2,048-token pieces so they do not block token generation for other requests | `M1` |
| Prefill/decode disaggregation | GPU 1 only processes prompts, GPU 2 only generates answers; the attention (KV) cache is sent between them with Mooncake | `M2` |
| Chunked prefill + speculative decoding | The EAGLE-3 draft model guesses the next tokens (3 by default; 1 and 5 also tested) and the 8B model checks them in one step | `M3` |
| Disaggregation + speculative decoding | Both of the above | `M4` |

## Workloads and metrics

- Prompts are cut from real arXiv papers (`ccdv/arxiv-summarization`, validation split; see
  `corpus/SOURCE.md`).
- Two request mixes: long prompts with short answers (about 3,072 tokens in, 128 out; called
  `prefill` in result files) and short prompts with long answers (about 256 in, 512 out; called
  `decode`).
- Requests arrive at random times (Poisson process) at a fixed average rate for 60 s; all
  requests are then allowed to finish (120 s timeout per request).
- Latency targets: long-prompt mix TTFT ≤ 2 s and TPOT ≤ 100 ms; long-answer mix TTFT ≤ 1 s and
  TPOT ≤ 50 ms. Goodput is the number of requests per second that meet both targets.

## Layout

| Path | Contents |
|---|---|
| `pilot_client/` | Load generator (streaming, open loop), workload builder, metrics (TTFT, TPOT, goodput), Prometheus scraping |
| `launch/` | Launch scripts for each configuration, with all settings in one env file |
| `quick/` | Load-sweep driver (`midpoint_sweep.sh`), machine setup, result aggregation |
| `analysis/` | Confidence intervals and tests (`stats.py`), PyTorch Profiler trace analysis (`profile_analysis.py`), figures, MLflow logging |
| `results/` | Aggregated results for every load point, MLflow run export, statistics, profile summary |
| `figures/` | Figures used in the mid-point report |
| `gates/`, `instrumentation/`, `interface/` | Correctness checks, logging patch and notes on the pinned vLLM interfaces |
| `tests/` | Unit tests (`pytest tests`) |

## Reproducing a sweep

```bash
export PILOT_COMMON_ENV=launch/runpod.env
bash quick/pod_setup.sh             # GPU check, download the pinned models
bash quick/midpoint_sweep.sh M3     # configuration name from the table above
python3 quick/aggregate.py <results_dir> <out_dir>
```

Experiment tracking uses MLflow; `results/mlflow_runs.csv` exports all runs.

## Status (mid-point)

The baseline, chunked prefill, and chunked prefill + speculative decoding are measured on both
request mixes, including draft lengths of 1, 3 and 5 tokens and GPU profiles. Prefill/decode
disaggregation runs end to end for single requests, but under concurrent load the Mooncake
transfer over TCP fails; making it work is the main open item.
