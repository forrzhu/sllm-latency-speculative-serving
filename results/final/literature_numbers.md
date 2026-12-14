# Literature numbers checked against the source (2026-12-14, overnight)

These are the numbers the paper compares against. Each one was read from the paper or post itself, not from an abstract or a summary. "Not in text" means the value appears only in a figure and is not quoted.

## DistServe (OSDI 2024, arXiv 2401.09670v3)
- **SLOs (Table 1):**
  - Chatbot: OPT-13B 0.25 s / 0.1 s; OPT-66B 2.5 s / 0.15 s; OPT-175B 4.0 s / 0.2 s.
  - Code completion: OPT-66B 0.125 s / 0.2 s.
  - Summarization: OPT-66B 15 s / 0.15 s.
- **TPOT:** the average time per generated token for each request, excluding the first token (§1). This is our "mean TPOT" definition.
- **Goodput:** the maximum request rate per GPU that meets the attainment goal, "say, 90%" (§1, §6.1). This is the definition behind our capacity at 90%.
- **KV transfer:** "less than 0.1% of the total latency", measured for OPT-175B on ShareGPT (§6.3, Fig. 10a).
  - It relies on placing the prefill and decode stages so that KV moves only over intra-node NVLink, 600 GB/s between A100s (§3.3, §4.2).
  - Cross-node bandwidth on their testbed was 25 Gbps.
- **Headline gains:**
  - Chatbot vs vLLM: 2.0–4.6× request rate and 1.8–3.2× tighter SLO (§6.2).
  - The "7.4×" figure is against DeepSpeed-MII (chatbot), not vLLM.
  - The "12.6× tighter SLO" figure is summarization vs vLLM.
- **Correction to the 12/09 notes:** "up to 7.4×" must not be cited as a gain over vLLM.

## Liu et al., "Speculative Decoding: Performance or Illusion?" (MLSys 2026, arXiv 2601.11580v2)
- **Setup:** H100 80 GB, one GPU for 8B models, vLLM v0.10.1.1 unless stated otherwise (§3.1).
- **Speed-up vs batch:** Llama-3.1-8B with EAGLE on GSM8K falls from **1.73× at batch 1 to 1.21× at batch 128** (§3.2). On ShareGPT it is 1.68× at batch 1 and 1.61× at batch 32. The batch-64 value is in Fig. 1 only.
- **Qwen3-8B:** EAGLE-3 only (no EAGLE weights exist). The chain with k=3 on GSM8K has acceptance length **2.25** and acceptance rate 0.415, with 1.65× speed-up at batch 1 (§3.2).
- **Why the speed-up falls:** "increasingly compute-bound", so proposing and verifying rejected tokens costs more (§3.2).
  - Verification is 42–95% of runtime and grows with model and batch size; it is 42% for Qwen3-8B at batch 1 (§5.1).
  - Drafting with EAGLE/EAGLE-3 is 12–20% of runtime at batch 1 and 3–7% at batch 512.
- **n-gram:** weaker than EAGLE-style methods except on code editing (InstructCoder), where it wins for both 8B models. It wins once prompt–output BLEU-4 exceeds about 0.6 (§7). It rarely gets long acceptances on GSM8K (§8.2).

## vLLM blog, "Taking vLLM Apart" (IBM, 2026-09-29)
- **Setup:** 2× L40S 48 GB on PCIe, with no NVLink and **no P2P** (`nvidia-smi topo -p2p r` reports NS). Qwen2.5-7B-Instruct, about 8k input / 256 output tokens.
  - Connector: NixlConnector with `UCX_NET_DEVICES=all`; no UCX transport is named.
  - Baseline: one `vllm serve --data-parallel-size 2`.
- **KV transfer:** about 470 MB per 8k prompt (56 KiB/token) took about 1.3 s.
  - The authors attribute this mostly to overhead around the copy, including decode only noticing a finished transfer when it polls between forward steps. They say PCIe 4.0 staged through host memory "should move that in tens of milliseconds".
- **ITL:** median 21–24 ms in both setups up to 1 req/s.
  - Co-located p99: 23 ms at 0.2 req/s, 169 ms at 0.4 req/s, 263 ms at 2 req/s.
  - P/D p99: 25–52 ms throughout.
- **TTFT:** at 0.2 req/s, P/D median 2.2 s vs 0.7 s co-located; P/D missed the 2 s TTFT target at every rate.
- **Advice:** stay co-located when TTFT is the binding constraint or the transfer is slow; if decode's `Avg xfer time` is in the hundreds of ms, fix that first; check that `nvidia-smi topo -p2p r` says OK.

## Our transport finding (12/14), in relation to the above
- With `UCX_PROTO_INFO=y`, the decode worker's UCX context lists its intra-node lanes as `rma_am(tcp/eth0) ... device(cuda_ipc/cuda)`. The protocol table for "remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda/dev[0]" shows tcp/eth0 rows (short / zero-copy / multi-frag zero-copy).
  - So one-sided reads of GPU memory went over TCP on the container's network interface, not over CUDA IPC.
  - Sequential 3k-token transfers ran at 374 MB/s (4 transfers, 1.81 GB in 4.84 s). That rate fits a host-staged TCP path, not PCIe peer access (PCIe 4.0 x16 is about 25 GB/s).
- This is a more specific cause than the blog's "overhead" explanation. The blog's numbers (no P2P, about 360 MB/s implied) are consistent with the same fallback, but we have not verified their setup.

## EAGLE-3 (NeurIPS 2025, arXiv 2503.01840)
- **"Up to 6.5×":** Vicuna-13B on HumanEval at temperature 0, 6.47× with acceptance length τ 7.54 (Table 1). The batch size is not stated; the setting is effectively batch 1.
- **LLaMA-Instruct-3.1-8B, EAGLE-3, temperature 0 (Table 1):** mean τ 6.23 and mean speed-up 4.44×. On GSM8K, τ 6.23 and 4.48×. At temperature 1, mean τ 4.92.
  - These τ values come from tree drafting with long chains. Our chain is K=3, so our maximum is 4 tokens per step and our 2.3 is not comparable to them. Liu et al.'s chain k=3 value of 2.25 is the comparable number.
- **SGLang throughput at batch 64 (§4.3, Table 3):** 1.38× over no speculation, on one H100 with LLaMA-Instruct-3.1-8B, chain length 3, MT-Bench. The intro says "40%".

## Sarathi-Serve (OSDI 2024, arXiv 2403.02310)
- **TBT:** the interval between consecutive output tokens of a request; SLOs use the **P99 TBT** (§2.4, §5).
- **SLOs are anchored to the hardware:** strict = 5× and relaxed = 25× the execution time of one decode iteration (4k prefill, batch 32) without prefill interference (§5.1).
  - Mistral-7B on one A100: strict 0.1 s, relaxed 0.5 s (Table 3).
  - This supports the review's point that our SLOs should be stated relative to this host's unloaded latency.
- **Token budget:** 512 under strict SLOs and 2048 under relaxed ones (§5.1). No universal value is given; the budget should be the largest that keeps TBT within the SLO, found by profiling (§4.3).
  - Smaller chunks cost prefill efficiency: "at most ~25%" overhead at 512, negligible at 2048 (§5.4.1, Yi-34B).
  - Chunked-only raises TTFT (Table 4).
- **Capacity:** Mistral-7B on one A100, 2.6× vs vLLM (abstract). §5.2 reports 3.5× vs vLLM at the strict 100 ms SLO with a 512 budget. Yi-34B: up to 3.7× vs vLLM.
- **Implication for E3:** the 512-token budget run puts our chunking result in the regime where Sarathi reports its gains (strict TBT). The 2048 budget is their relaxed-SLO setting.
