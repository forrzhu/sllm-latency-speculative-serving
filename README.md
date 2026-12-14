# Latency-Constrained LLM Serving with Speculative Decoding

COMS E6998-008 Scaling LLMs (Fall 2026), final project.

![The configurations compared on one machine with two A40 GPUs](figures/final/fig_overview.png)

**Key results** (Qwen3-8B, vLLM 0.32, two A40 GPUs; details in [§4](#4-results) and [RESULTS.md](RESULTS.md))

- **Speculative decoding helps only while the decode batch is small.** EAGLE-3 is 1.98× faster per
  token with one request in flight, 1.45× at 32 and 0.97× at 96. With long answers on two replicas,
  the sustainable rate drops from about 7 to about 6 requests per second.
- **It still pays when prompts dominate.** With long prompts it stays 1.2–1.5× faster per token, and
  on a real conversation trace it raises capacity by 10–29%.
- **Prefill/decode disaggregation is capped by moving the KV cache.** Between the two GPUs it moved
  at about 350 MB/s (over TCP), so a 3k-token prompt misses the 2 s first-token target even with no
  other load.

![Per-token speed-up from speculative decoding against the decode batch](figures/final/fig_spec_speedup.png)

## Team

- **Team:** Group 8 (Team ID to be confirmed)
- **Theme:** Serving architectures, co-located vs. disaggregated (theme 5), with speculative decoding (theme 8)
- **Members:** Forrest Zhu (UNI fz2426, [@forrzhu](https://github.com/forrzhu))
- **Contribution statement:** Forrest Zhu (sole member): literature taxonomy, serving
  infrastructure, correctness checks, experiments, analysis, paper and presentation.

## Links

| | |
|---|---|
| Repository | https://github.com/forrzhu/sllm-latency-speculative-serving |
| Paper | [`deliverables/`](deliverables/) (added by Dec 18) |
| Presentation | [`deliverables/`](deliverables/) (added after the Dec 16 talk) |
| Experiment tracking | [W&B results dashboard](https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/SLLM-final-project-Latency-Constrained-LLM-Serving-with-Speculative-Decoding/reports/Latency-constrained-LLM-serving-on-two-A40-GPUs:-speculative-decoding,-chunked-prefill-and-prefill-decode-disaggregation--VmlldzoxODQ0MzMzMQ==) (one run per measured point, interactive charts, data-quality tags) |
| All findings with numbers | [RESULTS.md](RESULTS.md) |

## 1. Theme and questions

A small LLM service on a fixed GPU budget has to process new prompts (prefill) and generate tokens
for requests already running (decode) on the same hardware, under latency targets for the first
token and for every later token. Chunked prefill, prefill/decode (P/D) disaggregation and
speculative decoding each change that balance. We compare them on one machine with one model.

- **Q1.** Under fixed time-to-first-token (TTFT) and time-per-output-token (TPOT) targets, which
  configuration serves the highest request rate, and how does that depend on the workload?
- **Q2.** Why: how much of the difference comes from prefill–decode interference, KV-cache
  transfer, and the cost of speculative verification as the batch grows?

**Changes since the proposal.**

- P/D uses vLLM's NIXL connector instead of Mooncake, which failed under load in the mid-point runs.
- Two configurations were added: M3D, my own method that sets the draft length from the current
  load, and M5N, n-gram speculation without a draft model.
- Latency targets are the published MLPerf targets for Llama-3.1-8B instead of targets calibrated on
  our own data.
- The workloads are synthetic long-prompt and long-answer mixes plus the Azure conversation trace,
  with fixed output lengths so every configuration does identical work.
- Not run, for time and budget: the four-GPU split study, warm-prefix sensitivity and tuning of the
  chunk budget.

## 2. Map of the field

| Category | Problem it addresses | Core papers |
|---|---|---|
| Dynamic batching and paged KV memory | Batching requests of different lengths without wasting KV memory | vLLM / PagedAttention (Kwon et al., SOSP 2023); SGLang (Zheng et al., 2024) |
| Interference-aware scheduling | Long prefills stall token generation for running requests | Sarathi-Serve (Agrawal et al., OSDI 2024) |
| Phase separation and KV movement | Prefill and decode compete for one GPU; moving KV between GPUs costs bandwidth | DistServe (Zhong et al., OSDI 2024); Mooncake (Qin et al., FAST 2025); Strata (Xie et al., OSDI 2026) |
| Latency-target-aware scheduling | Serving to per-request latency targets with uncertain output lengths | JITServe (Zhang et al., NSDI 2026) |
| Speculative decoding | Generating several tokens per target-model step | Speculative sampling (Leviathan et al., ICML 2023); EAGLE-3 (Li et al., NeurIPS 2025); Liu et al., "Performance or Illusion?" (MLSys 2026) |

## 3. Methods and setup

| Method | Category | Why it was chosen | Implementation and version |
|---|---|---|---|
| **B0** baseline | Dynamic batching | Reference: two independent replicas, one per GPU, each receiving half of the requests; chunked prefill off | vLLM 0.32.0 |
| **M1** chunked prefill | Interference-aware scheduling | Long prompts are processed in 2,048-token pieces mixed with decoding, so they do not stall running requests | vLLM 0.32.0, `--max-num-batched-tokens 2048` |
| **M3** speculative decoding | Speculative decoding | M1 + EAGLE-3: a small draft head proposes 3 tokens and the 8B model checks them in one step; the output is unchanged | vLLM 0.32.0 with `RedHatAI/Qwen3-8B-speculator.eagle3` |
| **M3D** load-aware draft length | Speculative decoding | M3, but 3 draft tokens up to 56 running requests, 2 at 57–80, none above 80 (schedule from a closed-loop calibration) | vLLM 0.32.0, [`experiments/m3d_spec.json`](experiments/m3d_spec.json) passed through `PILOT_SPEC_JSON_OVERRIDE` |
| **M2** P/D disaggregation | Phase separation | GPU 0 only runs prefill, GPU 1 only decodes; the KV cache is sent between them | vLLM 0.32.0 NixlConnector, NIXL 1.4.1 |
| **M4** P/D + speculation | Phase separation + speculative decoding | Speculation on an isolated decode GPU | M2 + EAGLE-3 |
| **M5N** n-gram speculation | Speculative decoding | Prompt lookup, no draft model; one seed, untuned | vLLM 0.32.0 `ngram`, 3 tokens, lookup 2–4 |

**Setup** (identical for every configuration):

- **Model:** `Qwen/Qwen3-8B` bf16, revision `b968826d9c46dd6066d109eabc6255188de91218` (Apache-2.0).
  Draft: `RedHatAI/Qwen3-8B-speculator.eagle3`, revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4` (Apache-2.0).
- **Data:** *long prompts* (about 3,072 input / 128 output tokens) and *long answers* (about 256
  input / 512 output tokens), both cut from `ccdv/arxiv-summarization` articles (no license is stated
  on the dataset page; the text is not redistributed here, see [`corpus/SOURCE.md`](corpus/SOURCE.md));
  *trace*: arrival times and lengths from the Azure LLM inference conversation trace 2023
  (CC-BY-4.0) with UltraChat 200k conversations as text (MIT).
- **Software:** container `vllm/vllm-openai:v0.32.0-cu129`, NIXL 1.4.1 for P/D; client in Python
  with `aiohttp` 3.14.5 ([`requirements.txt`](requirements.txt)).
- **Hardware:** 2× NVIDIA A40 48 GB in one cloud machine (PCIe, no NVLink, GPUs on different CPU
  sockets).
- **Fixed settings:** greedy decoding (temperature 0), prefix caching off, 120 s client timeout;
  all server flags are in [`launch/final.env`](launch/final.env). Every configuration uses both GPUs.
- **Samples and seeds:** open-loop Poisson arrivals. Main grid: 60 s arrival window, 7
  configurations × 3 workloads × 4 rates × 3 seeds (185 runs). Long-window test: 240 s window on
  long answers at 5–8 req/s (34 valid runs). P/D reruns: 4 runs. Arrival-seed offsets 0 / 500 /
  2500 for seeds 0 / 1 / 2 ([`quick/final_sweep.sh`](quick/final_sweep.sh)). Within a seed, the
  co-located configurations see identical prompts and arrival times.
- **Metrics:** TTFT; mean TPOT per request (excluding the first token, as in DistServe); longest
  pause between two tokens of a request; attainment = share of scheduled requests meeting both
  targets, with failures counted as misses; capacity = highest rate with ≥90% attainment
  (DistServe's goodput).
- **Compute used:** about 25.5 machine-hours of 2× A40 = about 51 A40 GPU-hours.

## 4. Results

Every seed is reported separately and compared on identical arrivals. Differences smaller than the
A/A noise floor (two identical systems: 7% on medians, 0.07 on attainment) are treated as noise.

| # | Finding | Evidence |
|---|---|---|
| 1 | Speculation's per-token gain falls with the decode batch and reverses: 1.98× with 1 request in flight, 0.97× with 96 (closed loop); on one decode GPU 1.98× at 2 req/s, 0.63× at 6 req/s. | [`fig_spec_speedup`](figures/final/fig_spec_speedup.png), [`spec_speedup.csv`](results/final/spec_speedup.csv) |
| 2 | On two replicas the crossover lies between 6 and 7 req/s on long answers (TPOT ratio B0/M3 1.44–1.59 at 6 req/s, 0.83–0.88 at 7–8 req/s, three seeds); the sustainable rate drops from about 7 to about 6 req/s. | [`fig_e1_crossover`](figures/final/fig_e1_crossover.png), [`fig_steady_inflight`](figures/final/fig_steady_inflight.png), [`E1_paired.csv`](results/final/E1_paired.csv) |
| 3 | Which configuration has more capacity depends on the TPOT target: speculation wins by one rate step at 50 ms, the baseline by one step at 75 ms, equal at 100 ms; at 8 req/s the baseline's attainment is 0.22–0.44 higher. | [`slo_sweep.csv`](results/final/slo_sweep.csv) |
| 4 | When prompt processing dominates, speculation still gives 1.2–1.5× per token over M1, even in overload. | [`paired.csv`](results/final/paired.csv), [`points2.csv`](results/final/points2.csv) |
| 5 | Turning speculation off at large batches (M3D) keeps TTFT close to the baseline, but per-token time does not return to it; an M1 control rules out chunking as the cause; the rest was not identified. | [`E1_paired.csv`](results/final/E1_paired.csv) |
| 6 | Chunked prefill halves the longest pause between tokens (1.05 s → 0.48 s) at a cost in TTFT and about 12% overload throughput; no capacity gain. | [`points2.csv`](results/final/points2.csv), [`paired.csv`](results/final/paired.csv) |
| 7 | P/D is limited by KV-transfer bandwidth: capacity ≈ bandwidth ÷ KV bytes per request; a 3k-token prompt misses the 2 s TTFT target even with no other load. | [`fig_pd_model`](figures/final/fig_pd_model.png), [`pd_model.csv`](results/final/pd_model.csv) |
| 8 | On the real conversation trace, speculation raises Server capacity by 10% / 20% / 29% (three seeds, different trace segments). | [`capacity_perseed.csv`](results/final/capacity_perseed.csv), [`fig_attainment_main`](figures/final/fig_attainment_main.png) |

**How we measured.** A streaming open-loop client ([`pilot_client/`](pilot_client/)) records the
arrival time of every token; per-request facts are re-extracted from the raw events by
[`analysis/review/extract.py`](analysis/review/extract.py). Steady-state numbers use only requests
arriving in the middle of the window (20–50 s of 60 s, 60–210 s of 240 s) and are checked against
the growth of in-flight requests sampled once per second.

**Quality check.** Outputs of one configuration are token-identical across restarts. Where M3, M3D
or M2 differ from B0 (19–21 of 30 outputs; the two non-speculative configurations B0 and M1 also
differ on most), the chosen token is always in B0's own top 5 and the log-probability gap has a
median of 0–0.125 nats: near-ties in bf16 arithmetic, not a method effect. This is not a
task-quality evaluation ([`qc_logprobs.csv`](results/final/qc_logprobs.csv)).

**Compared with the papers** (numbers checked against the sources in
[`results/final/literature_numbers.md`](results/final/literature_numbers.md)):

| Paper | Published | Ours | Agreement |
|---|---|---|---|
| Liu et al. 2026 | EAGLE, Llama-3.1-8B, H100: 1.73× at batch 1 → 1.21× at batch 128; Qwen3-8B EAGLE-3 chain of 3: 2.25 tokens per step | 1.98× at concurrency 1 → 0.97× at 96 (A40); about 2.3 tokens per step | Same trend; the crossover comes earlier on the slower A40 |
| EAGLE-3 2025 | Up to 6.5× (tree drafting, batch 1); 1.38× throughput at batch 64 in SGLang (chain of 3) | 1.09× at concurrency 64 | Lower at large batch; their 6.5× uses tree drafting, not comparable |
| Sarathi-Serve 2024 | 2.6× capacity over vLLM (Mistral-7B, one A100); 3.5× under a strict 100 ms P99 token-gap target with a 512-token budget | No capacity gain; longest pause halved (2,048-token budget, mean-TPOT target) | Differs; we ran only their relaxed-target budget and a different metric |
| DistServe 2024 | KV transfer <0.1% of latency over NVLink; 2.0–4.6× request rate over vLLM (chatbot) | Transfer about 350 MB/s over TCP; P/D never exceeds co-located capacity | Differs, explained by the transfer path |
| vLLM blog (IBM, Sep 2026) | PCIe without P2P: 470 MB transfer about 1.3 s; P/D median TTFT 2.2 s vs 0.7 s co-located; P/D p99 token gap 25–52 ms | 450 MB about 1.3 s; unloaded P/D TTFT 1.84–1.95 s vs 0.55 s; P/D longest pause about 60 ms vs 450–1,060 ms | Agrees |

**Main finding.** Speculative decoding is a light-load optimisation for decode-bound traffic: its
benefit is set by how full the decode batch is, so it should be switched by load, and even then a
speculative deployment did not match the baseline at high load in our runs. When prefill dominates
it remains useful. P/D disaggregation pays off only when the KV transfer is fast; on this machine
the software path fell back to TCP and capped it.

## 5. Discussion

Every finding comes down to where the GPU time of one engine step goes. With few requests
decoding, a step is memory-bound and verifying three extra tokens is almost free, so speculation
nearly halves TPOT. As the batch fills, the step becomes compute-bound and rejected draft tokens
cost real time, which is the mechanism Liu et al. describe; on an A40 that point comes at a smaller
batch than on an H100. When long prompts dominate a step, the verification cost hides behind the
prefill chunk, so speculation keeps paying in overload. P/D moves the interference problem into the
interconnect: here the intra-node transfer ran over TCP at about 350 MB/s, so capacity follows
bandwidth ÷ KV bytes per request and DistServe's NVLink assumption does not hold. Limitations
(fixed output lengths, smaller KV pool with a draft model, simple routing, two machines for the
long-window seeds, one chunk budget) are listed in [RESULTS.md](RESULTS.md) §7. Open problems: why
M3D at draft length 0 stays slower than the baseline, and why NIXL did not use CUDA IPC on this host.

## 6. Repository layout

| Path | Contents |
|---|---|
| `pilot_client/` | Load generator (open-loop, streaming), workload builder, metrics, Prometheus scraping |
| `launch/` | Server launchers: `serve_colocated.sh` (B0, M1, M3, M3D, M5N), `serve_pd_nixl.sh` (M2, M4); settings in `final.env` |
| `quick/` | Experiment drivers: `final_sweep.sh` (main grid), `final_sweep2.sh` (long-window test and reruns), queue runners, calibration (`calib_k.sh`, `calib_schedule.py`), trace builder, 1 Hz server sampler, transfer diagnostics (`ucx_test.sh`, `nixl_diag*.sh`), point checks |
| `experiments/` | The exact queues that were run, the calibrated M3D schedule, the calibration table and the pod environment file |
| `analysis/final/` | Analysis: per-point tables, steady-state check, paired comparisons, SLO sweep, P/D model, quality check, figures, W&B upload |
| `analysis/review/` | Independent re-extraction of per-request facts from the raw streamed events (`extract.py`) and metric definitions (`lib.py`) |
| `results/final/` | Result tables (CSV), per-request records (`requests/`), checked literature numbers |
| `figures/final/` | Figures (PNG and PDF) |
| `deliverables/` | Paper and slides |
| `results/midpoint/`, `figures/midpoint/`, `analysis/midpoint/` | Mid-point (Dec 8) results, figures and scripts; superseded by the final runs |
| `gates/`, `instrumentation/`, `interface/`, `env/`, `vendor/`, `tools/`, `tests/` | Pre-run correctness checks, logging patch, notes on the pinned vLLM interfaces, install notes, Mooncake proxy (mid-point only), mock server, unit tests (`pytest tests`) |

## 7. How to reproduce

**Requirements.** Client and tests: `pip install -r requirements.txt` (Python ≥3.10). Figures and
W&B upload: `pip install -r analysis/requirements.txt`. The scripts that produce the tables use only
the Python standard library. Serving: a 2× A40 host with the `vllm/vllm-openai:v0.32.0-cu129`
container.

**1. Machine.** Code at `/workspace/pilot`, data at `/workspace/final` (the scripts assume these
paths). Install NIXL (`uv pip install nixl`), download the two pinned model revisions (see
`quick/pod_restart.sh`) and source [`experiments/podenv.sh`](experiments/podenv.sh), which sets
`PILOT_COMMON_ENV=launch/final.env`.

**2. Prompts.** Synthetic prompts: `python3 -m pilot_client workload` from the arXiv corpus in
[`corpus/SOURCE.md`](corpus/SOURCE.md) (source and checksums included, text not). Trace workload:
`quick/build_trace.py` from `AzureLLMInferenceTrace_conv.csv` and UltraChat 200k.

**3. Calibration** (chooses the M3D schedule): `quick/calib_k.sh`, then `quick/calib_schedule.py`;
the result used is [`experiments/m3d_spec.json`](experiments/m3d_spec.json).

**4. Main result.** Main grid: `bash quick/run_queue.sh experiments/queue_main.txt`. Long-window
test (finding 2) and P/D reruns: `bash quick/run_queue2.sh experiments/queue_supp.txt` and
`experiments/queue_e1_seeds12.txt`. Each line launches one configuration, waits until it is idle,
runs the listed points in the listed (randomised) order and stores the raw streamed events, server
metrics and, for the supplementary runs, a 1 Hz time series per point.

**5. Analysis.** Put (or symlink) the raw data directory at `analysis/pod/final`, then from
`analysis/final/`:

```bash
python3 ../review/extract.py ../pod/final/main ../review/requests.pkl   # main grid
python3 extract2.py ../pod/final/supp/E1 pkl/E1.pkl                      # long-window test
python3 extract2.py ../pod/final/supp/E2a pkl/E2a.pkl                    # P/D reruns
python3 points.py && python3 points.py main && python3 points.py E1 && python3 points.py E2a
python3 steady.py && python3 stats.py && python3 e1_paired.py
python3 spec_speedup.py && python3 slo_sweep.py && python3 pd_model.py
python3 qc_logprobs.py ../pod/final/supp/E1/B0/qclp_c1.jsonl M3=../pod/final/supp/E1/M3/qclp_c1.jsonl \
    M3D=../pod/final/supp/E1/M3D/qclp_c1.jsonl M2=../pod/final/supp/E2a/M2/qclp_c1.jsonl
python3 figs.py && python3 figs.py e1 steady
python3 fig_overview.py                                                  # concept figure (no data)
python3 export_requests.py main E1 E2a                                   # per-request CSVs
```

The tables land in `analysis/final/out/`; each matches the file of the same name in
`results/final/` byte for byte (checked on Dec 14).

**Large files.** The raw records (streamed events of every request, server logs and metrics, about
21 GB) are not in this repository; they are available from the author on request. What is here:
per-point results in `results/final/points2.csv` (also one W&B run per point with the same
numbers); per-request records in `results/final/requests/requests_{main,E1,E2a}.csv.gz` (one row
per scheduled request; columns documented in `analysis/final/export_requests.py`); 1 Hz server and
GPU time series for the long-window test and the P/D reruns, as W&B run history. Five P/D runs of
the main grid were contaminated by KV transfers left over from the previous run, and one
long-window run lost its load client; they are kept but flagged (`leftover` column, W&B tags
`excluded-leftover-kv` and `excluded-load-client-froze`) and excluded from every result.

## 8. AI tool use

I used Claude Code (Anthropic) as a coding and writing assistant. The research questions, the
experiment design and the conclusions are my own, and I reviewed everything it produced.

| Task | What it was used for |
|---|---|
| Code | Writing and debugging the load generator, launch scripts and analysis and plotting scripts |
| Experiments | Running and monitoring the experiment queues I defined on the GPU machines |
| Writing | Drafting and editing the README, the results summary, the paper and the slides |

## 9. License and citation

Code and documentation: [MIT](LICENSE). Models and data keep their own licenses: Qwen3-8B and the
EAGLE-3 draft model Apache-2.0; Azure LLM inference trace CC-BY-4.0; UltraChat 200k MIT;
`ccdv/arxiv-summarization` states no license on its dataset page (its text is not included here).

```bibtex
@misc{zhu2026latencyspec,
  author       = {Forrest Zhu},
  title        = {Latency-Constrained {LLM} Serving with Speculative Decoding},
  year         = {2026},
  howpublished = {COMS E6998-008 final project, Columbia University},
  url          = {https://github.com/forrzhu/sllm-latency-speculative-serving}
}
```
