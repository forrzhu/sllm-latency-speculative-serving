# SLLM Final Project: Latency-Constrained LLM Serving with Speculative Decoding

> **Course:** COMS E6998-008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University  
> **Semester:** Fall 2026  
> **Instructor:** Dr. Kaoutar El Maghraoui

With one request at a time, EAGLE-3 speculative decoding generated each token **1.98× faster**. With long answers at 8 requests per second it was **slower than no speculation**: 29–41% of its requests met the latency target, against 51–85% for the baseline. [See the results](#4-results) or [recompute the second one on a CPU](#71-quickstart-headline-result).

![GPU timelines of four serving methods: the baseline, chunked prefill, speculative decoding and prefill/decode disaggregation](figures/final/paper_overview.png)

## Team

**Team ID:** T08

| Member | UNI | GitHub | Theme |
| --- | --- | --- | --- |
| Forrest Zhu | fz2426 | [@forrzhu](https://github.com/forrzhu) | Serving architectures, co-located vs. disaggregated (theme 5), with speculative decoding (theme 8) |

**Contribution statement.** Forrest Zhu (UNI fz2426) is the sole member and did all of the work: the literature survey and the comparison of the core papers; the serving setup and correctness checks; the load generator and the experiment design; all experiments; the analysis, figures and W&B dashboard; and the paper and the presentation.

## Links

| Item | Link |
| --- | --- |
| GitHub repository | [forrzhu/sllm-latency-speculative-serving](https://github.com/forrzhu/sllm-latency-speculative-serving) |
| Final paper | [PDF](deliverables/T08_SLLM_Final_Paper.pdf) |
| Final presentation | [PDF](deliverables/T08_SLLM_Final_Presentation.pdf) · [PowerPoint](deliverables/T08_SLLM_Final_Presentation.pptx) |
| Experiment tracking | [W&B results dashboard][wandb] |
| All findings with numbers | [RESULTS.md](RESULTS.md) |

## 1. Theme and Questions

An LLM service processes new prompts (prefill) and generates tokens for running requests (decode) on the same GPUs, under latency targets for the first token and for every later token. Chunked prefill, prefill/decode (P/D) disaggregation and speculative decoding each change that balance. We compare them with one model on two GPUs.

- **Q1.** Under fixed targets for time to first token (TTFT) and time per output token (TPOT), which configuration serves the highest request rate, and how does that depend on the workload?
- **Q2.** How much of the difference comes from prefill–decode interference, KV-cache transfer, and the cost of checking draft tokens as the batch grows?

**Changes since the proposal**

| Change | Reason |
| --- | --- |
| P/D uses vLLM's NIXL connector instead of Mooncake | Mooncake failed under load in the mid-point runs |
| Added load-aware EAGLE-3 and n-gram speculation | To test whether a shorter draft at high load avoids the slowdown, and whether a draft model is needed |
| Latency targets are MLPerf's for Llama-3.1-8B | Published targets instead of ones calibrated on our own data |
| Synthetic long-prompt and long-answer workloads plus the Azure conversation trace, with fixed output lengths | Every configuration does identical work |
| Not run: four-GPU splits, warm-prefix sensitivity, chunk-budget tuning | Time and budget |

## 2. Map of the Field

| Category | Problem it addresses | Core papers |
| --- | --- | --- |
| Dynamic batching and paged KV memory | Batching requests of different lengths without wasting KV memory | vLLM / PagedAttention (Kwon et al., SOSP 2023); SGLang (Zheng et al., 2024) |
| Interference-aware scheduling | Long prefills stall token generation for running requests | Sarathi-Serve (Agrawal et al., OSDI 2024) |
| Phase separation and KV movement | Prefill and decode compete for one GPU; moving KV between GPUs costs bandwidth | DistServe (Zhong et al., OSDI 2024); Mooncake (Qin et al., FAST 2025); Strata (Xie et al., OSDI 2026) |
| Latency-target-aware scheduling | Serving to per-request latency targets with uncertain output lengths | JITServe (Zhang et al., NSDI 2026) |
| Speculative decoding | Generating several tokens per target-model step | Speculative sampling (Leviathan et al., ICML 2023); EAGLE-3 (Li et al., NeurIPS 2025); SmartSpec, later TurboSpec (Liu et al., arXiv 2406.14066, 2024); "Performance or Illusion?" (Liu et al., MLSys 2026) |

## 3. Methods and Setup

| Method | Category | What it does and why it was chosen | Implementation | ID in data |
| --- | --- | --- | --- | --- |
| **Baseline** | Dynamic batching | Reference: one full copy of the model per GPU, each serving half of the requests | vLLM 0.32.0, chunked prefill off | `B0` |
| **Chunked prefill** | Interference-aware scheduling | Cuts long prompts into 2,048-token pieces so they do not stall running requests | `--max-num-batched-tokens 2048` | `M1` |
| **EAGLE-3** | Speculative decoding | Chunked prefill plus a small draft model that proposes 3 tokens; the 8B model checks them in one step | `RedHatAI/Qwen3-8B-speculator.eagle3` | `M3` |
| **Load-aware EAGLE-3** | Speculative decoding | Drafts 3 tokens up to 56 running requests, 2 at 57–80 and none above, to avoid the slowdown at large batches (the idea follows SmartSpec) | vLLM's batch-size schedule with [thresholds I calibrated](experiments/m3d_spec.json) | `M3D` |
| **P/D** | Phase separation | GPU 0 only runs prefill, GPU 1 only decodes; the KV cache is sent between them | NixlConnector, NIXL 1.4.1 | `M2` |
| **P/D + EAGLE-3** | Phase separation, speculative decoding | Tests speculation on an isolated decode GPU | Both settings above | `M4` |
| **n-gram** | Speculative decoding | Drafts by prompt lookup, without a draft model; one seed, untuned | vLLM `ngram`, 3 tokens | `M5N` |

The IDs name the configurations in the CSV files and W&B runs. The text uses the names.

- **Model.** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) with BF16 weights and the [EAGLE-3 draft model](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), both Apache-2.0. Revisions are pinned in [Section 7.3](#73-models-and-data).
- **Workloads.** *Long prompts* (about 3,072 input / 128 output tokens), *long answers* (about 256 / 512) and a *conversation trace* with the arrival times and lengths of the Azure LLM inference trace.
- **Latency target.** First token within 2 s and a mean TPOT of at most 100 ms. *On target* is the share of scheduled requests that meet both; failed requests count as misses.
- **Hardware.** Two NVIDIA A40 48 GB GPUs in one cloud machine, connected by PCIe without NVLink. Every configuration uses both GPUs.
- **Runs.** 185 runs of 60 s across all configurations, 34 runs of 240 s on long answers and 4 P/D reruns, about 51 A40 GPU-hours in total.

<details>
<summary>Exact settings, seeds and metric definitions</summary>

- **Software.** Container `vllm/vllm-openai:v0.32.0-cu129`, NIXL 1.4.1 for P/D. The client is Python with `aiohttp` 3.14.5 ([`requirements.txt`](requirements.txt)).
- **Fixed settings.** Greedy decoding (temperature 0), prefix caching off, 120 s client timeout. All server flags are in [`launch/final.env`](launch/final.env).
- **Arrivals and seeds.** Requests arrive at random (Poisson) at a fixed average rate, whether or not earlier ones have finished. Arrival-seed offsets are 0 / 500 / 2500 for seeds 0 / 1 / 2 ([`quick/final_sweep.sh`](quick/final_sweep.sh)). Within a seed, the configurations that run both phases on each GPU see identical prompts and arrival times.
- **TTFT** runs from the scheduled arrival to the first token. **TPOT** is the mean time per output token of a request after its first token, as in DistServe.
- **Longest pause** is the longest gap between two consecutive outputs of a request.
- **Capacity** is the highest request rate with at least 90% of requests on target (DistServe's goodput).

</details>

## 4. Results

**Speculative decoding against the baseline.** Ranges cover three seeds. Differences below the measured noise (7% on medians, 7 points on the share on target) are not counted as effects.

| Load | Metric | Baseline | EAGLE-3 | Change | Source |
| --- | --- | ---: | ---: | ---: | --- |
| One request at a time | Median TPOT | 30.7 ms | 15.5 ms | 1.98× faster | [Batch sweep][speedup] |
| Long prompts, 2 req/s | Median TPOT | 55.8–69.1 ms | 37.5–44.7 ms | 1.48–1.54× faster | [All points][points] |
| Conversation trace, 5 req/s | Requests on target | 30–85% | 67–99% | +14 to +37 points | [All points][points] |
| Long answers, 6 req/s | Median TPOT | 52.9–53.8 ms | 33.9–36.7 ms | 1.44–1.59× faster | [240 s runs][e1] |
| Long answers, 8 req/s | Median TPOT | 92.8–99.6 ms | 104.9–119.9 ms | 13–20% slower | [240 s runs][e1] |
| Long answers, 8 req/s | Requests on target | 51–85% | 29–41% | −22 to −43 points | [240 s runs][e1] |

The first row compares one engine with speculation on and off.

**Headline result.** The gain from speculative decoding depends on how many requests are generating tokens at once: 1.98× with one, 1.45× with 32 and none from 96 on.

![Three charts of speculative decoding against the number of requests decoding on one GPU: time per token, speed-up with a fixed batch and speed-up with arriving requests. The speed-up falls from about 2 with one request to about 1 at 96 and more.](figures/final/paper_batch.png)

(a) and (b) keep a fixed number of requests on the GPU. (c) has one marker per serving run, placed at the baseline's batch; speculation finishes requests sooner and so runs a smaller batch, which puts some markers above the line. [Vector figure](figures/final/paper_batch.pdf) · [Source CSV][speedup]

![Heat map of the share of requests on target for seven configurations, three workloads and several request rates.](figures/final/paper_heatmap.png)

Requests on target (%), median over seeds. Runs last 60 s, except 8\*: 240 s runs at 8 req/s.

**Expected and measured.** The expectations were written down before the final runs, from the papers and our mid-point data.

| Technique | Expected | Measured |
| --- | --- | --- |
| EAGLE-3 | Best at light load; loses its advantage at high load | Confirmed: 1.98× faster with one request, 13–20% slower per token at 8 req/s |
| Load-aware EAGLE-3 | Keeps most of the benefit at high load | Not confirmed: the first token stays nearly as fast as the baseline's at 7 req/s, but at 8 req/s each token is still 8–27% slower |
| Chunked prefill | Shorter pauses between tokens on long prompts | Confirmed: the longest pause falls from about 1.05 s to 0.48 s under heavy load, with no gain in capacity |
| P/D | Steadier tokens, but a slower first token and lower capacity | Confirmed: the longest pause is about 60 ms, but a long prompt waits 1.84–1.95 s for its first token against 0.55 s, even with no other load |

**Which configuration to use.** What takes up a GPU step decides which configuration serves more requests on target.

| What takes up a step | When | Best choice here |
| --- | --- | --- |
| A small decode batch | Long answers up to 6 req/s | EAGLE-3: 1.4–2× faster per token |
| A full decode batch | Long answers at 7–8 req/s | Baseline |
| Prompt processing | Long prompts, conversation trace | EAGLE-3: 1.2–1.5× faster per token than chunked prefill alone |
| Moving the KV cache | P/D on this machine | Keep both phases on each GPU unless the GPU-to-GPU copy is fast |

**Measurement method.** A [streaming client](pilot_client/) sends requests on a fixed schedule and records when every token arrives. Only requests arriving in the settled middle of a run count: 20–50 s of a 60 s run, 60–210 s of a 240 s run. Each seed is reported separately.

**Compared with the papers.** Published numbers were [checked against the sources](results/final/literature_numbers.md).

| Paper | Published | Ours | Agreement |
| --- | --- | --- | --- |
| Liu et al. 2026 | EAGLE, Llama-3.1-8B, H100: 1.73× at batch 1, 1.21× at batch 128 | 1.98× with one request, about 1× at 96–128 (A40) | Same trend; the gain ends at a smaller batch on the slower GPU |
| SmartSpec 2024 | Draft length set from load: up to 3.2× lower mean latency than no speculation | Load-aware EAGLE-3 finishes all requests 0–3% later than no speculation at 8 req/s | Partly; most of the loss is avoided, not all |
| EAGLE-3 2025 | Up to 6.5× with tree drafting at batch 1; 1.38× throughput at batch 64 | 1.09× with 64 requests | Lower at a large batch; we do not use tree drafting |
| Sarathi-Serve 2024 | 2.6× capacity over vLLM (Mistral-7B, one A100) | No capacity gain; longest pause halved | Differs; we ran one chunk size and a different metric |
| DistServe 2024 | KV transfer below 0.1% of latency over NVLink; 2.0–4.6× request rate over vLLM | Transfer at about 350 MB/s over TCP; P/D never exceeds the baseline's capacity | Differs, explained by the transfer path |
| vLLM blog (IBM, Sep 2026) | PCIe without direct GPU access: 470 MB in about 1.3 s | 450 MB in about 1.3 s | Agrees |

<details>
<summary>All eight findings with evidence</summary>

| # | Finding | Evidence |
| --- | --- | --- |
| 1 | Speculation's per-token gain falls with the decode batch: 1.98× with 1 request in flight, 1.45× with 32, about 1× (0.91–0.97 for 1–3 draft tokens) with 96–128. On one decode GPU (P/D + EAGLE-3) it is 0.63× at 6 req/s, where the GPU's peak token rate is about a third lower (2.2–2.5k vs 3.3–3.4k tokens/s). | [Figure](figures/final/fig_spec_speedup.png), [CSV][speedup] |
| 2 | With long answers on two GPUs the per-token curves cross between 6 and 7 req/s (TPOT ratio baseline/EAGLE-3 1.44–1.59 at 6 req/s, 0.83–0.88 at 7–8 req/s, three seeds). At 7 req/s the backlog with speculation grows 0.14–0.41 requests per second faster, on every GPU and seed. | [Crossover](figures/final/fig_e1_crossover.png), [backlog](figures/final/fig_steady_inflight.png), [CSV][e1] |
| 3 | Which configuration has more capacity depends on the TPOT target: speculation wins by one rate step at 50 ms, the baseline by one step at 75 ms, and at 100 ms both reach about 7 req/s. | [CSV](results/final/slo_sweep.csv) |
| 4 | When prompt processing dominates, speculation still gives 1.2–1.5× per token over chunked prefill, even in overload. | [Paired comparison](results/final/paired.csv) |
| 5 | Load-aware EAGLE-3 keeps TTFT close to the baseline. At 8 req/s its token throughput is within 8% of the baseline and it finishes all requests 0–3% later (fixed draft length: 2–6%), but that small loss leaves a larger backlog, so median TPOT is 11–34% higher on five of six GPUs. A chunked prefill control rules out chunking as the cause. | [CSV][e1] |
| 6 | Chunked prefill halves the longest pause between tokens (1.05 s → 0.48 s) at a cost in TTFT and about 12% overload throughput; no capacity gain. | [All points][points], [paired comparison](results/final/paired.csv) |
| 7 | P/D has two limits. KV transfer: capacity is about the bandwidth divided by the KV size of a request. Token rate of the one decode GPU: with long answers at 8 req/s it is asked for 3.5–3.8k tokens/s but peaks at 3.3–3.4k, so its backlog grows. | [Figure](figures/final/fig_pd_model.png), [CSV](results/final/pd_model.csv) |
| 8 | On the conversation trace at 5 req/s, speculation meets the target for 37 / 14 / 15 points more of the requests (three seeds, different trace segments). | [Figure](figures/final/paper_workloads.png), [CSV](results/final/capacity_perseed.csv) |

</details>

## 5. Discussion and Trade-offs

- **Why the gain disappears.** With few requests, a GPU step mostly waits on memory, so checking three extra tokens is almost free. As the batch fills, the step is limited by compute and rejected draft tokens cost real time, the mechanism Liu et al. describe.
- **Where speculation still pays.** When long prompts dominate a step, the checking cost is small next to the prompt work, so speculation stays faster even in overload.
- **What limited P/D.** The KV cache moved at about 350 MB/s because the transfer fell back to TCP. With long answers, the single decode GPU was the tighter limit. The result applies to this software setup, not to P/D in general.
- **What did not work.** Turning speculation off at large batches did not fully recover the baseline. The n-gram variant had too few drafts accepted to pay off: with long answers it kept 90% of requests on target only up to about 4 req/s, against at least 8 for the baseline (one seed).
- **Quality check.** Where a configuration's output differs from the baseline's, the chosen token is always in the baseline's top 5 and the log-probability gap has a median of 0–0.125 nats: near-ties in BF16 arithmetic, not an effect of the method. This does not measure task quality ([data](results/final/qc_logprobs.csv)).
- **Open questions.** What costs load-aware EAGLE-3 a few percent of throughput with drafting off, and why NIXL did not copy directly between the GPUs.

Limitations (one model and GPU type, fixed output lengths, one chunk size, two machines of the same type) are listed in [RESULTS.md](RESULTS.md#8-limitations), with the measurement lessons in its Section 7.

## 6. Repository Structure

```text
.
├── README.md
├── RESULTS.md              # every finding with its numbers, lessons and limitations
├── LICENSE                 # MIT license
├── requirements.txt        # load generator and tests
├── deliverables/           # final paper and presentation
├── pilot_client/           # load generator, workload builder and metrics
├── launch/                 # server launch scripts and settings (final.env)
├── quick/                  # experiment drivers, calibration and trace builder
├── experiments/            # the exact run queues and the load-aware schedule
├── analysis/
│   ├── final/              # tables, figures, headline check and W&B upload
│   └── review/             # extraction of per-request facts from the raw events
├── results/final/          # result tables and per-request records
├── figures/final/          # figures (PNG and PDF)
├── tests/                  # unit tests and their synthetic inputs
└── corpus/                 # source and checksums of the prompt text
```

`gates/`, `instrumentation/`, `interface/`, `env/` and `tools/` hold the checks made before the runs, a logging patch, interface notes, install notes and a mock server. `vendor/`, `launch/serve_pd.sh`, `launch/runpod*.env`, `quick/midpoint_sweep.sh` and the `midpoint/` folders belong to the mid-point report and are not used for the final results.

## 7. How to Reproduce

### 7.1 Quickstart: Headline Result

This recomputes the long-answer comparison from the saved per-request records. It needs Python 3.10 or newer, no GPU and no packages, and takes less than a second.

```bash
git clone https://github.com/forrzhu/sllm-latency-speculative-serving.git
cd sllm-latency-speculative-serving
python3 analysis/final/headline.py
```

The last rows should read:

```text
req/s  seed  configuration  median TPOT  on target
    8     0  baseline           99.6 ms      50.7%
    8     0  EAGLE-3           119.9 ms      29.1%
    8     1  baseline           96.4 ms      55.6%
    8     1  EAGLE-3           114.3 ms      31.0%
    8     2  baseline           92.8 ms      84.6%
    8     2  EAGLE-3           104.9 ms      41.4%
```

### 7.2 Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt            # load generator and tests
python -m pip install -r analysis/requirements.txt   # figures and W&B upload
python -m pytest tests
```

New measurements need a machine with two A40 GPUs and the `vllm/vllm-openai:v0.32.0-cu129` container, plus `uv pip install nixl` for P/D. The scripts expect this repository at `/workspace/pilot` and write to `/workspace/final`.

### 7.3 Models and Data

```bash
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
hf download RedHatAI/Qwen3-8B-speculator.eagle3 --revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4
```

| Data | Used for | License |
| --- | --- | --- |
| [`ccdv/arxiv-summarization`](https://huggingface.co/datasets/ccdv/arxiv-summarization) | Text of the long-prompt and long-answer workloads ([source and checksums](corpus/SOURCE.md)) | Not stated on the dataset page; the text is not redistributed here |
| [Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset) (conversation) | Arrival times and lengths of the trace workload | CC-BY-4.0 |
| [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | Text of the trace workload | MIT |

Build the synthetic prompts with `python3 -m pilot_client workload` and the trace workload with `python3 quick/build_trace.py RAW_DIR OUT_DIR 3,5,7 0,1,2`.

### 7.4 Experiments

```bash
source experiments/podenv.sh                             # selects launch/final.env
bash quick/run_queue.sh  experiments/queue_main.txt       # all configurations, 60 s runs
bash quick/run_queue2.sh experiments/queue_supp.txt       # 240 s runs (seed 0) and P/D reruns
bash quick/run_queue2.sh experiments/queue_e1_seeds12.txt # 240 s runs (seeds 1 and 2)
```

Each queue line starts one configuration, waits until it is idle and runs the listed loads. The `E2b` and `E3` lines of `queue_supp.txt` (more P/D loads and other chunk sizes) are not part of the results. The load-aware thresholds come from `quick/calib_k.sh` followed by `quick/calib_schedule.py`.

### 7.5 Analysis

The data figures of the paper can be redrawn from this repository alone:

```bash
python analysis/final/paper_figs.py   # writes figures/final/paper_*.pdf and .png
```

<details>
<summary>Commands that rebuild every table and the slide figures from the raw records</summary>

Put (or symlink) the raw data directory at `analysis/pod/final`, then run from `analysis/final/`:

```bash
python3 ../review/extract.py ../pod/final/main ../review/requests.pkl   # main grid
python3 extract2.py ../pod/final/supp/E1 pkl/E1.pkl                      # 240 s runs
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

The tables land in `analysis/final/out/`. Each matches the file of the same name in `results/final/` byte for byte (checked on Dec 14).

</details>

**Records.** The raw records (about 21 GB) are too large for this repository and are available on request. The repository holds [one row per run][points] and [one row per request](results/final/requests/). Five P/D runs and one 240 s run were invalid; they are flagged and excluded from every result.

### 7.6 Experiment Tracking

The [W&B dashboard][wandb] has one run per measured point with its settings, results and interactive charts. The 240 s runs and the P/D reruns also have server and GPU time series sampled once per second. Invalid runs carry the tags `excluded-leftover-kv` and `excluded-load-client-froze`.

## 8. AI Tool Use

I used Claude Code (Anthropic) as a coding and writing assistant. The research questions, the
experiment design and the conclusions are my own.

| Tool | What I used it for | Where | How I checked it |
|---|---|---|---|
| Claude Code | Writing and debugging the load generator, launch scripts and analysis and plotting scripts | `pilot_client/`, `launch/`, `quick/`, `analysis/` | Unit tests (`pytest tests`) and the pre-run correctness checks in `gates/` |
| Claude Code | Running and monitoring the experiment queues I defined on the GPU machines | `experiments/` | Checked each run's success count and logs; flagged runs are excluded (§7) |
| Claude Code | Drafting and editing text | `README.md`, `RESULTS.md`, `deliverables/` | Every number regenerated from the raw per-request records by `analysis/final/`; I reviewed and edited all text |

## 9. License and Citation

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

**Contact:** [Open a GitHub issue](https://github.com/forrzhu/sllm-latency-speculative-serving/issues).

[wandb]: https://forge.coreweave.com/wandb/forrest-zhu-columbia-university/SLLM-final-project-Latency-Constrained-LLM-Serving-with-Speculative-Decoding/reports/Latency-constrained-LLM-serving-on-two-A40-GPUs:-speculative-decoding,-chunked-prefill-and-prefill-decode-disaggregation--VmlldzoxODQ0MzMzMQ==
[speedup]: results/final/spec_speedup.csv
[points]: results/final/points2.csv
[e1]: results/final/E1_paired.csv
