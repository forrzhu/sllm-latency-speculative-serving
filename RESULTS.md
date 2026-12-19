# Findings (final runs, December 2026)

Every number below can be recomputed from the raw records with the scripts in `analysis/final/`;
the tables are in `results/final/`. Seeds are reported separately as seed 0 / 1 / 2.

## 0. How to read the numbers

- **Configurations** (the ID used in the data files in brackets). Baseline (`B0`): no chunked
  prefill · chunked prefill (`M1`): 2,048-token budget · EAGLE-3 (`M3`): chunked prefill + EAGLE-3
  with a fixed draft length of 3 · load-aware EAGLE-3 (`M3D`): as EAGLE-3, but speculation off above
  80 running requests (draft length 2 at 57–80) · n-gram (`M5N`): chunked prefill + n-gram
  speculation · P/D (`M2`): prefill/decode disaggregation over NIXL · P/D + EAGLE-3 (`M4`).
  Co-located configurations run one replica on each of the two GPUs.
- **Latency targets** (MLPerf Llama-3.1-8B). Server: TTFT ≤ 2 s and mean TPOT ≤ 100 ms.
  Interactive: 0.5 s / 30 ms. Attainment = requests meeting both ÷ requests scheduled; failures
  and timeouts count as misses.
- **Steady state.** Only requests arriving in the middle of the window count (20–50 s of a 60 s
  window, 60–210 s of a 240 s window), and the number of in-flight requests must be stable (slope
  near 0).
- **The unit of analysis is a run**, not a request. Seeds are reported one by one with paired
  differences; no p99 and no per-request bootstrap intervals.
- **Noise floor (A/A).** On long answers the baseline and chunked prefill are the same system (a 256-token prompt is never
  chunked). Their medians differ by ≤7% and their Server attainment by ≤0.07. Smaller differences
  are treated as noise.
- **Pairing.** Co-located configurations see identical arrival times and prompts. On the synthetic
  workloads P/D used a different Poisson draw at the same rate, so P/D vs co-located is compared by
  realised rate only, not paired; on the trace it is paired.
- Ratios are written as reference ÷ tested; above 1 means the tested configuration is faster.

## 1. Speculative decoding (EAGLE-3)

### 1.1 At low load, time per token roughly halves (three seeds)
- Long answers, median TPOT ratio baseline ÷ EAGLE-3: 2 req/s 1.85; 4 req/s 1.94–2.02; 6 req/s 1.55–1.79.
- Closed-loop calibration (fixed concurrency, draft length 3 vs 0): 1.98× at concurrency 1, 1.65×
  at 16, 1.45× at 32, 1.09× at 64, and about 1× at 96–128 (0.91–0.97 for draft lengths 1–3, not
  ordered by draft length, so within measurement noise). Liu et al. report the same trend on an H100
  (1.73× → 1.21×). The A40 has less compute, so the turn comes earlier, consistent with their
  explanation that verification cost shows once the step is compute-bound.
- About 2.3 tokens are accepted per step on long answers and the trace, about 1.9 on long prompts.

### 1.2 Once the decode batch saturates, a fixed draft length of 3 becomes slower (three seeds)
- 240 s window, steady state, long answers, median TPOT ratio baseline ÷ EAGLE-3 (seed 0 / 1 / 2):
  6 req/s 1.44 / 1.59 / 1.58; **7 req/s 0.84 / 0.88 / 0.87; 8 req/s 0.83 / 0.84 / 0.88**.
  5 req/s was run for seed 0 only (1.68). The crossover lies between 6 and 7 req/s in every seed.
- Growth of in-flight requests at 7 req/s, per replica (requests per second; seed 0 / 1 / 2):
  baseline −0.03 and −0.02 / −0.21 and 0.06 / 0.14 and 0.21; EAGLE-3 0.19 and 0.24 / 0.10 and 0.20 / 0.44 and
  0.62. On identical arrivals **EAGLE-3's backlog grows 0.14–0.41 requests per second faster than the baseline's in
  all six replicas**. The baseline also grows in seed 2, so neither configuration is clearly stable at 7 req/s
  in every seed, and we do not state a sustainable rate; at the Server target both reach about
  7 req/s within the 240 s window (§1.4).
- The same effect is cleaner on a single decode GPU: TPOT of P/D ÷ P/D + EAGLE-3 is 1.98 at 2 req/s,
  1.04–1.20 at 4 req/s and **0.63–0.64 at 6 req/s** (three seeds, steady state). Once that GPU is
  full, its peak token rate is 2.2–2.5k tokens/s with EAGLE-3 against 3.3–3.4k without, about a
  third lower (peak 10 s average, from the per-request records).

### 1.3 Under prefill-dominated overload, speculation still gives 1.2–1.5× (three seeds)
- Against chunked prefill, which is chunked the same way (chunked prefill ÷ EAGLE-3): long prompts 2 req/s 1.47–1.51, 3 req/s
  1.19–1.53, 4 req/s (deep overload) 1.27–1.45. Trace at 3 / 5 / 7 req/s: 1.72–1.96 / 1.34–1.84 /
  1.05–1.94.
- Explanation: when most of a step is spent on a prefill chunk, verifying three more tokens is
  almost free. "Speculation fails at high load" applies only when the **decode batch** fills the GPU.
- Against the baseline the advantage is smaller (long prompts at 4 req/s 1.08–1.23); the difference is the
  cost of chunking itself (§3).

### 1.4 Which configuration has more capacity depends on the TPOT target (three seeds)
- Long answers, TTFT ≤ 2 s, highest rate with 90% steady-state attainment (req/s; median of three
  seeds, with seeds 0 / 1 / 2 in brackets):

  | TPOT target | Baseline | EAGLE-3 | Load-aware EAGLE-3 |
  |---|---|---|---|
  | 50 ms | <6 (5.1 / <6 / <6) | 6.1 (6.10 / 6.09 / 6.11) | 6.1 (6.20 / 6.09 / 6.10) |
  | 75 ms | 7.1 (7.12 / 6.19 / 7.10) | 6.2 (6.20 / 6.12 / 6.22) | 6.2 (6.20 / 6.10 / 6.31) |
  | 100 ms (Server) | 7.2 (7.20 / 7.23 / 7.65) | 7.1 (7.14 / 7.07 / 7.13) | 7.1 (6.26 / 7.14 / 7.18) |

  Seeds 1–2 were run at 6–8 req/s only; "<6" means below the lowest rate tested. The grid step is
  1 req/s; decimals are interpolated within a step and only say which step the capacity falls in.
- With a tight target (50 ms) speculation wins one step, with a medium target (75 ms) the baseline
  wins one step, and at the Server target (100 ms) both are near 7. But at 8 req/s the paired
  attainment difference baseline − EAGLE-3 is +0.22 / +0.25 / +0.43, the same sign in every seed and above the
  noise floor. EAGLE-3's backlog already grows faster at 7 req/s (§1.2), so a longer window would likely
  separate the two at 7 req/s as well; we did not run one.

### 1.5 Real conversation trace: same direction, size varies with the segment (three seeds)
- **Paired Server attainment at 5 req/s, EAGLE-3 − baseline: +0.37 / +0.14 / +0.15**, same sign in every seed
  (the baseline 0.30 / 0.85 / 0.85, EAGLE-3 0.67 / 0.98 / 0.99).
- The trace was run at 3, 5 and 7 req/s. EAGLE-3's capacity is in the same grid step as the baseline's in seed 0
  (both below 5 req/s) and one step higher in seeds 1–2. There the baseline misses 90% at 5 req/s by only
  0.05, less than the noise floor, so interpolated capacities (the baseline 3.29 / 4.33 / 4.03, EAGLE-3 3.61 /
  5.20 / 5.19 req/s) overstate the difference and are not used as a headline.
- Each seed uses a different segment of the trace with very different input/output loads, so the
  spread is partly a load difference, not only noise.

### 1.6 The Interactive target sits on this machine's unloaded latency
- Without speculation, a single request on this machine already takes 30.7 ms per token, against a
  30 ms target: the baseline misses by 2% with no load, so attainment against this target says
  little about the methods. We report the TPOT medians and the target sweep (§1.4) instead.
- Two other values sit on a threshold: co-located long-prompt TTFT 0.546 s (target 0.5 s) and
  unloaded P/D TTFT 1.85 s (target 2.0 s).

## 2. Load-aware draft length: TTFT is kept, per-token time does not return to the baseline (three seeds + chunked-prefill control)

- With ≤56 running requests it behaves like EAGLE-3: at 6 req/s baseline ÷ load-aware EAGLE-3 is 1.48 / 1.51 / 1.54 and
  baseline ÷ EAGLE-3 1.44 / 1.59 / 1.58, within noise, as designed.
- 60 s window at 8 req/s (three seeds): 1.28–1.63× better TTFT and 1.31–2.22× shorter longest
  pause than EAGLE-3, 2–6% worse TPOT.
- 240 s window at 8 req/s: speculation is already off (1.00 token per step), yet median TPOT is
  126 / 116 / 101 ms, against the baseline 100 / 96 / 93 and EAGLE-3 120 / 114 / 105. Server attainment: the baseline
  0.51 / 0.56 / 0.85, EAGLE-3 0.29 / 0.31 / 0.41, load-aware EAGLE-3 0.22 / 0.26 / 0.46. Load-aware EAGLE-3 is about the same as EAGLE-3;
  both are well below the baseline.
- 240 s window at 7 req/s (seeds 1 / 2): load-aware EAGLE-3 median TTFT 320 / 287 ms, close to the baseline (286 / 247),
  against EAGLE-3 558 / 468; Server attainment load-aware EAGLE-3 1.00 / 1.00, EAGLE-3 0.95 / 0.97, the baseline 1.00 / 1.00. TPOT is
  still slower than the baseline (89.0 vs 75.8 and 71.7 vs 63.8 ms).
- **The chunked prefill control (seed 1, chunked, no speculation) rules out chunking**: at 8 req/s chunked prefill has TPOT
  95.8 ms, attainment 0.56 and in-flight growth 0.42 / 0.67 per second, against the baseline 96.4 ms, 0.56,
  0.43 / 0.66, the same within noise. Load-aware EAGLE-3 ÷ chunked prefill TPOT is 1.12 at 7 req/s and 1.21 at 8 req/s.
- Throughput above the knee (8 req/s, per replica, from the per-request records): load-aware EAGLE-3 emits within
  8% as many tokens per second as the baseline and finishes all requests 0–3% later (EAGLE-3: 2–6% later). The
  small loss leaves a larger backlog (125–174 requests in flight at 120 s, against 120–157 for the baseline),
  and with a larger batch every token is slower, so median TPOT is 11–34% higher in five of six
  replicas. Above the knee the TPOT ratio therefore grows with the window length; throughput and
  completion time are the stable measures there.
- The remaining few percent come from the speculative configuration itself, even at draft length 0. One
  known difference: its KV pool is about 14% smaller (148,640 vs 172,848 tokens per replica, from the
  server start-up logs), but at 8 req/s KV use peaks at 0.85 and the mean waiting queue is ≤1.6, so
  pool size does not look like the bottleneck. CUDA graphs cover batches up to 512 tokens, so it is
  not a missing graph either. The rest of the overhead (for example, whether the draft model still
  runs at length 0) was not identified; profiling it is left as future work.
- Conclusion: switching speculation off by batch size protects TTFT, but it is not the same as not
  deploying speculation: a few percent of throughput is still lost, and near capacity that shows
  up as clearly slower tokens. Server capacity equals that of a fixed draft length of 3.
- Seed 0 at 7 req/s is invalid: the load client for one replica stopped sending requests partway
  through the run (a client failure; the server completed every request it received). The run is
  kept in the raw data but excluded from every result.

## 3. Chunked prefill: the longest pause halves, at a cost in TTFT and throughput (three seeds)

- Long prompts at 3–4 req/s: median over requests of the longest pause, baseline ÷ chunked prefill = 2.19–2.40
  (about 1.05 s → 0.48 s). Trace at 5–7 req/s: 1.82–2.76.
- Cost: at 3 req/s on long prompts TTFT is slower (ratio 0.41–0.74) and mean TPOT slower
  (0.85–0.94); in overload, finishing all long-prompt requests takes about 12% longer.
- At no target we tested does chunked prefill's capacity exceed the baseline's by more than the noise floor. What can be
  said: if the target is a longest pause on the order of 0.5 s, chunking is necessary; the
  remaining 0.33–0.48 s pause is the time of one 2,048-token chunk.
- Not run: the 512/1,024 budget controls (the queue was interrupted), so these results hold for a
  2,048-token budget only.

## 4. P/D disaggregation: the limit is set by KV transfer speed, and the transfer went over TCP

- **Transfer speed.** Intra-node GPU→GPU KV transfer ran at only 310–374 MB/s, the same in five
  settings (default, both GPUs visible to each worker, `cuda_ipc` listed explicitly, two KV
  layouts). UCX logs show the TCP lane was selected (`rma_am(tcp/eth0)`); excluding TCP made the
  NIXL backend fail at start-up. `nvidia-smi` reports P2P reads available between the two GPUs
  (topology SYS, across CPU sockets). The bottleneck is therefore the software path (vLLM 0.32
  NixlConnector with UCX 1.22, falling back to TCP in this container), not the hardware; why
  `cuda_ipc` was not used was not determined. The result applies to this software configuration.
- **Bandwidth model.** KV demand = arrival rate × KV bytes per request ÷ 350 MB/s. KV is 147,456
  bytes per token, so a long prompt (about 3k tokens) carries about 450 MB, a trace request about
  180 MB, a long answer about 38 MB. This limit decides the long-prompt and trace points. Without speculation (P/D), every point with demand ≤0.68 meets the target (≥0.99); with
  EAGLE-3 on the decode GPU (P/D + EAGLE-3) the same points reach only 0.75–0.94, because speculation is
  slower on one busy decode GPU (0.63× at 6 req/s). Every point with demand ≥1.15 fails (≤0.27). Capacity ≈ bandwidth ÷ KV bytes per request.
- **On long prompts P/D uses almost the whole first-token target even with no load**: median TTFT
  with no other requests is 1.84–1.95 s (target 2 s; co-located 0.55 s), i.e. 0.55 s prefill + about
  1.3 s transfer. At 1 req/s only 10–13% of requests are on target.
- **Long answers at 8 req/s, rerun with a restart before each run (no leftover transfers):** steady
  Server attainment 0.66 / 0.42 / 1.00. Unstable even without contamination. Two limits meet here.
  By the bandwidth model, demand is about 0.9 of the link. And the single decode GPU is asked for
  3.5–3.8k tokens/s but peaks at 3.3–3.4k; its running batch grows by 2.7–3.8 requests per second
  with 4–16 waiting. Capacity is written as "≥6 req/s, marginal at 8 req/s".
- **Decode isolation exists but was not seen in a useful regime**: under long prompts P/D's longest
  pause is about 60 ms against 450–1,060 ms co-located, but P/D completed ≤0.8 req/s there and many
  requests did not finish.
- **Operational note:** requests abandoned by the client after a timeout are still pulled to the
  decode side, which slows later requests (from metrics and logs; not checked in the source). This
  is why five P/D points of the main grid were contaminated and excluded.

## 5. n-gram speculation does not pay on chat data (footnote; seed 0, untuned)
- Only 1.06–1.26 tokens per step, so verification costs more than it saves: long-answer Server
  capacity 4.3 req/s (the baseline ≥8), trace 3.2 (the baseline 3.3). Prompt lookup suits outputs that copy the input,
  not open conversation.

## 6. Output quality check
- One configuration is token-identical across restarts. Between any two configurations, including
  the two non-speculative ones the baseline and chunked prefill, only 7–12 of 30 outputs match exactly, so exact matching
  cannot detect method effects.
- Re-check with top-5 log-probabilities (long-window test): in the 19–21 outputs where EAGLE-3, load-aware EAGLE-3 or
  P/D differ from the baseline, at every divergence the token chosen by the tested configuration is in the baseline's own
  top 5, and the baseline's log-probability gap between the two has a median of 0–0.125 nats (max 0.25). The
  divergences are near-ties in bf16 arithmetic; no extra method effect is visible. This is not a
  task-quality evaluation.

## 7. Measurement lessons

Each of these changed a conclusion during the project; they apply to any serving comparison.

1. **Short windows hide overload.** At 8 req/s a 60 s window ended while the backlog was still
   growing and made speculation look faster than the baseline; the 240 s window reverses that.
   Check that in-flight requests have stopped growing before reading a latency.
2. **Interpolate per seed, never after averaging.** Averaging three trace segments before
   interpolating gave a capacity gain of 31%; per seed the gain is within one grid step.
3. **Check a borrowed target against the unloaded latency.** MLPerf's 30 ms Interactive target is
   below this machine's 30.7 ms single-request TPOT, so passing or failing it says nothing about the
   methods.
4. **An idle server can still be busy.** Five P/D runs were slowed by KV transfers left over from
   requests the client had abandoned; restart the servers between runs.
5. **Exact output matching cannot detect method effects.** Even two non-speculative
   configurations match on only 7–12 of 30 outputs; compare log-probabilities at the divergence
   instead (§6).

## 8. Limitations
- The trace workload forces output lengths with `ignore_eos`, so the tail of an output may be
  meaningless text; synthetic prompts carry no instruction.
- Speculative and non-speculative configurations have different KV pool sizes (the draft model
  uses memory); on long prompts at 4 req/s only the non-speculative configurations were preempted
  (3–4 times per point).
- Co-located routing is round-robin (long-window test) or an independent Poisson stream per
  replica (main grid), not a production load balancer.
- Seed 0 of the long-window test ran on one 2× A40 machine; seeds 1–2 and the chunked prefill control ran on a
  second machine of the same type (same GPU model, driver and topology). Within a seed every configuration ran on the same machine, so paired comparisons hold.
  The machines differ little: the baseline median TPOT at 6 req/s 52.9 ms on the first, 53.8 / 53.5 ms on the
  second (<2%). Seed 1 at 7 req/s realised 7.32 req/s (Poisson draw), so every configuration is
  slower at that point.
- Compute: about 25.5 machine-hours of 2× A40 since Dec 8 (mid-point runs included), about 51 A40
  GPU-hours.
