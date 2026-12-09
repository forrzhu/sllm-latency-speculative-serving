# Pilot runbook: Gate A, then B, then C, then D

Prepared 2026-11-18 on a Mac with no GPU. Pin: vLLM `v0.32.0`, commit `5df63a7203cdb9328d824a27b682e77c7b9928be`; draft `RedHatAI/Qwen3-8B-speculator.eagle3` at revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4`.

**Nothing in this runbook has run on a GPU. No machine has been rented. No gate has been attempted.** The runbook is for a later, separately authorized session on a rented two-GPU host. It starts nothing by itself.

## Status of what is written here

Three statuses, never merged:

| Tag | Meaning in this file |
|---|---|
| **[SRC]** verified in pinned source | An interface fact (flag, field, endpoint, log line) read in the pinned checkout and cited as `path:line`. It says the text exists at the pin. It says nothing about behaviour. |
| **[LOCAL]** tested locally | Covers two things only. (1) Every `pilot_client`, `check_gate.py` and `parse_trace.py` command below parses with the real argument parser of this package, and every launch script named exists and gets the right number of arguments (`tests/test_check_gate.py::test_runbook_commands_parse_with_the_real_parsers`). (2) `check_gate.py` gives the stated verdicts on synthetic fixtures. The client side was tested against the mock (`tools/mock_server.py`); the launch scripts against stub executables; the trace parser against synthetic log lines. |
| **[GPU]** untested until GPU | Every command below as something that works on the rented machine, every expected log line, every expected value. The first paid run is the test. |

Every numbered step below is **[GPU]** unless it says otherwise.

Quotes from the project documents are marked `> "..." -- file, section` and are verbatim (markdown emphasis removed). They are checked against the documents by `tests/test_check_gate.py::test_runbook_quotes_are_verbatim`. The documents are in `../Execution-2026-10-30/` (frozen) and `../Final Project/proposal-review/runs/20261030-111818/final.md` (an **unadopted** revision; anything taken from it is labelled "provisional - needs user decision").

## How a gate is decided

1. Run the gate's steps. Each step says which files it must leave.
2. Run `gates/check_gate.py <gate>`. It writes one JSON verdict in which every criterion of `gates/thresholds.json` is `pass`, `fail` or `not_evaluable`, with the measured value and the evidence files. A criterion without evidence is `not_evaluable`, never `pass`. Gates B, C and D also read the earlier gates' verdict files (`--gate-a-verdict`, `--gate-b-verdict`, `--gate-c-verdict`): each must be a canonical `pass` of the right gate, and the reference records supplied now (M1, M3, M2, prompts) must be the files those verdicts recorded, by sha256.
3. `frozen.verdict` `pass` (exit status 0) makes the gate a **pass candidate**, nothing more. The operator, human or AI, records the candidate and a recommendation; only the user decides that a gate is passed (Gate D: that M4 is QUALIFIED). The user can accept the candidate only when all of these hold:
   - every item under `manual_evidence_required` is answered with evidence in the decision record. An item answered "not collected" is **not passed** unless the user waives it in writing, in the decision record;
   - every entry under `attention` is addressed in the decision record;
   - every id under `readings_needing_user_confirmation` (status "frozen reading - needs user confirmation" in `gates/thresholds.json`) is confirmed by the user;
   - no condition in "Stop and ask" applies.
4. `fail` (exit 1): the gate failed. Do not go on to the next gate. Keep the run directory, fill in the decision record, copy the results off, and report.
5. `not_evaluable` (exit 2): evidence is missing. Collect the missing evidence once. If it is still missing, stop and report; do not treat it as passed.
6. `non_canonical` (exit 3): the thresholds file is not the shipped `gates/thresholds.json` (its sha256 is embedded in `check_gate.py`). Such a verdict is never a pass candidate. Do not edit or swap the thresholds file; stop and ask (S12).
7. The `provisional` block of the verdict is reported to the user. It never decides a gate.

The order is fixed: ordinary P/D (Gate C, M2) is qualified before speculative P/D (Gate D, M4).

> "Establish ordinary P/D as the control before debugging M4." -- pilot-plan.md, First two development days: integration gates

> "An ordinary P/D transfer failure should be resolved before adding EAGLE." -- m4-source-audit.md, Minimal GPU qualification gate, item 3

## Before the machine is started

These are settled on the Mac, before any billing starts. Each one is a user decision or a user-supplied input; none has a default chosen here. The full list with background is in `../README.md` ("开机前必须由用户决定的事项").

| # | Needed before start | Where it goes |
|---|---|---|
| 1 | Authorization to rent, the provider, and the two-GPU quote (price per GPU-hour) | budget log |
| 2 | `TARGET_REVISION`: the 40-hex commit of `Qwen/Qwen3-8B` | `launch/common.env` |
| 3 | `RUNNER_GENERATION`: `default` or `v2`, the same for all cells. `v1` is not valid for the gates: the trace patch emits `draft_step` from the Model Runner V2 speculator only, and `CFG.frozen.model_runner_v2` fails unless every worker logs `Using V2 Model Runner` **[SRC]** (`vllm/v1/worker/gpu_worker.py:517-518`). If V2 cannot run on the rented stack: stop and ask (S17). | `launch/common.env` |
| 4 | Image route (container tag and digest, or wheel) and CUDA line, after reading the host driver | `env/install.md` step 0 |
| 5 | Mooncake protocol to try first (`rdma` or `tcp`), and `MOONCAKE_FORCE_TCP` if an RDMA device is visible | `launch/common.env`, Gate C |
| 6 | Real-text corpus files for the prompts, and the number of prompts per length class | Gate A step 9 |
| 7 | Sampling parameters for the "normal native speculative sampling" run | `sampling.json`, Gate B |
| 8 | Size of the Gate D concurrent batch and number of cancellations | Gate D |
| 9 | Whether the provisional Gate D criteria are adopted, changed or dropped | `gates/thresholds.json` |
| 10 | Whether GPU time spent on install and model download counts against the 12 GPU-hours | budget log |
| 11 | Confirm the numeric encodings: 8K = 8192, 2K = 2048, 7K = 7000 | `gates/thresholds.json` |
| 12 | Confirm (or change before any run) every criterion with status "frozen reading - needs user confirmation", among them the 120-second client timeout (`BUDGET.frozen.request_timeout_s`), the 15-minute budget-log staleness (`BUDGET.frozen.log_current`), the degenerate-output length of 8 tokens (`OUT.frozen.no_degenerate_output`) and the 1+K bound on D's first draft passes (`D.frozen.d_first_draft_passes_bounded`) | `gates/thresholds.json`; a change makes a new canonical sha256 in `check_gate.py` |
| 13 | The prepaid balance on the provider account and who stops the instance | budget log; billing message (below) |

On item 10 the plan says:

> "storage and setup are charged separately" -- pilot-plan.md, First two development days: integration gates

This runbook counts every billed GPU-hour from the moment the instance starts until that decision says otherwise.

## Frozen items

An operator, human or AI, may not change any of these. If a step seems to need a change, stop, change nothing, and report (see "Stop and ask").

| Group | Frozen item | Where it is fixed |
|---|---|---|
| Pins | vLLM `v0.32.0`, commit `5df63a7203cdb9328d824a27b682e77c7b9928be` | `launch/common.env` `VLLM_VERSION`, `VLLM_COMMIT` |
| Pins | Target `Qwen/Qwen3-8B` at `TARGET_REVISION`, once set; the same revision for the tokenizer | `launch/common.env` |
| Pins | Draft `RedHatAI/Qwen3-8B-speculator.eagle3` at `08610ffa01dd9f16731fe8f627b85905b6aa51c4` | `launch/common.env` `DRAFT_REVISION` |
| Pins | Container digest, Mooncake package and version, driver, CUDA line, attention backend, runner generation, once recorded at Gate A | Gate A manifest |
| Pins | Proxy file sha256 `c3c8c8fb96e7f805bb9c2cef36391b1b1c0dcbd296d7d3156bc4b9dd4dfe9e41`; trace patch sha256 `cbec178ea56dcda73b6c6fc610365420745ff7be6991c52f486c49fee92782ba` | `launch/common.env`; `instrumentation/README.md` section 9 |
| Metric definitions | TTFT, TPOT, qualification, G, the zero-token rule, content-gap labelling | pilot-plan.md "Measurement contract"; `pilot_client/metrics.py` |
| Metric definitions | Every criterion, comparator and number in `gates/thresholds.json`, and `gates/check_gate.py` itself | record the sha256 of both files in each decision record |
| SLO thresholds | Per-class TTFT and TPOT thresholds. None is set yet and Gates A to D do not use them. Once the user freezes them from a calibration set they are frozen for every configuration. | user decision |
| Workloads | The prompts file and its sha256, built once at Gate A and used unchanged in B, C and D | `$EV/prompts.jsonl.sha256` |
| Workloads | Length classes 512, 2K and 7K tokens after template rendering; at most 128 output tokens; 8K total context; unique prompts with no shared prefix; prefix caching off; thinking disabled | `gates/thresholds.json` `W.frozen.*`; `launch/common.env` |
| Workloads | Greedy diagnostics use temperature 0. The sampled run uses the sampling parameters the user froze. | `--greedy`; `sampling.json` |
| K | K=3 for M3 and on both workers of M4, with the same drafter on both workers. No asymmetric K in this pilot. | `launch/common.env` `NUM_SPECULATIVE_TOKENS` |
| Failure policy | `kv_load_failure_policy` is `fail` on the decode worker in every gate | `launch/common.env` `PD_KV_LOAD_FAILURE_POLICY` |
| Budget | 12 aggregate GPU-hours; $0.60 per GPU-hour ceiling | budget log |
| Order | A, B, C, D. No gate is skipped or reordered. | this file |

> "Start M4 with the same drafter on both workers and K=3 on both." -- pilot-plan.md, First two development days: integration gates

> "Qualify P K=1/D K=3 only as a later sensitivity; another connector's asymmetric-K test does not qualify Mooncake." -- pilot-plan.md, First two development days: integration gates

`launch/common.env` also holds values that are choices rather than frozen facts (chunking budget, `MAX_NUM_SEQS`, GPU memory fraction, gate logging). Once Gate A has been checked they are frozen as well:

> "Pin target/KV dtypes, cache budgets, block sizes, compilation mode, and prefix-cache policy across applicable cells." -- pilot-plan.md, Candidate environment and pinning

After the Gate A check, only the P/D setup values `PROXY_SCRIPT`, `MOONCAKE_PROTOCOLS_ACKNOWLEDGED`, `MOONCAKE_FORCE_TCP` and `PD_HOST_IP` are written, once (Gate A step 13). Any other change to `launch/common.env` after Gate A, and any change to the chunking budget, `MAX_NUM_SEQS` or the GPU memory fraction, is a stop condition (S19), not a note in the decision record. `check_gate.py` enforces this from the launch records (`CFG.frozen.common_env_frozen`, `CFG.frozen.launch_values`). A `run_id` cannot be reused after the file changed (`launch/README.md`).

## Stop and ask

Stop means, in this order:

1. Start nothing new. Stop the servers of the current run with `launch/stop_all.sh <run_id>`.
2. Take the trace out of the installed vLLM and out of the shell, and record that it is gone (the same three commands as Gate D step 10):

   ```bash
   unset VLLM_PILOT_TRACE
   python3 instrumentation/apply_patch.py revert
   python3 instrumentation/apply_patch.py status > "$EV/patch_status_after_stop.txt"
   ```

   Use a new file name if one with that name exists.
3. Keep every file, fill in the decision record, copy the results off the machine.
4. Ask the user, with the billing message of "Budget log" at the top.

Whether to keep paying for the machine while waiting is the user's decision; this runbook never stops, terminates or resizes a machine. The machine keeps billing until the user stops it.

From the audit's "Stop and fallback criteria", verbatim:

> "No two-GPU transport path on the rental topology, unresolvable CUDA/Mooncake ABI mismatch, missing draft registrations, or incompatible target/draft transfer layout: stop load sweeps and retain logs/configuration as the failed gate." -- m4-source-audit.md, Stop and fallback criteria

> "Successful-transfer claims accompanied by full-prompt target recomputation on D: mark M4 as fallback/recompute behavior, not isolated decode, until explained." -- m4-source-audit.md, Stop and fallback criteria

> "Persistent correctness mismatch, NaNs, stale state, or request-lifecycle leaks: exclude the affected path from performance comparison." -- m4-source-audit.md, Stop and fallback criteria

> "Two focused engineering days or the pilot spending cap exhausted without a reproducible pass: continue B0/M1/M2/M3, retain M4 as a documented integration outcome, and reserve remaining budget for the main controlled study." -- m4-source-audit.md, Stop and fallback criteria

From the pilot plan:

> "Stop before load sweeps on initialization or kernel failures." -- pilot-plan.md, First two development days: integration gates

> "If M4 needs substantial engine work, freeze it as unqualified and continue B0/M1/M2/M3." -- pilot-plan.md, First two development days: integration gates

> "Time-box joint-path debugging to one focused development day before deciding the experiment matrix." -- pilot-plan.md, First two development days: integration gates

How those conditions show up in this package, plus the operational ones:

| # | Condition | Where it shows |
|---|---|---|
| S1 | `frozen.verdict` is `fail` on any gate | `check_gate.py` exit 1 |
| S2 | A frozen criterion is still `not_evaluable` after collecting its evidence once | exit 2 |
| S3 | Missing draft registration, or P and D layouts differ | `D.frozen.draft_layers_registered_p`, `_d`, `PD.frozen.layout_compatible` |
| S4 | D recomputes the prompt after an import that was reported as successful | `PD.frozen.no_recompute_after_claimed_import`, `PD.frozen.boundary_resume` |
| S5 | No draft token is accepted, or M4 acceptance is lower than M3's on the same requests. Whether the difference is "systematic loss" is the user's decision, never the operator's: the verdict always carries an `attention` entry with both rates and their relative difference, overall and by length class; put it before the user | `D.frozen.drafts_accepted`; `D.frozen.acceptance_compared_with_m3`; the S5 `attention` entry |
| S6 | A greedy output differs between cells | an `attention` entry; investigate, do not classify it yourself as corruption or as harmless |
| S7 | Blocks are not released, or a request hangs | `PD.frozen.blocks_freed`, `*.kv_usage_returns_to_baseline`; a request that never ends |
| S8 | No transport works between the two GPUs, or `import mooncake.engine` fails | `serve_pd.sh` does not become ready; `A.frozen.mooncake_import_ok` |
| S9 | A server does not initialize, or a kernel or backend error appears in a worker log | `wait_ready.sh` exits 1 |
| S10 | A launch script exits with status 3 (`TODO(GATE-A)`) and the value it asks for was not decided beforehand | script output |
| S11 | `instrumentation/apply_patch.py status` reports `original-other` (the installed files are not the pinned files) | script output |
| S12 | A step would need a change to a frozen item, to vLLM beyond the logging-only trace patch, or to the proxy file | operator judgment |
| S13 | The GPU-hours left under the cap do not cover the next gate, or the quote is above the ceiling | budget log; `BUDGET.frozen.*` |
| S14 | Any download of a model revision other than the two pinned ones, or any credential prompt | script output |
| S15 | Anything not described in this runbook | operator judgment |
| S16 | NaN, infinity or degenerate output (one token id repeated) in any successful record | `OUT.frozen.no_degenerate_output` |
| S17 | A worker runs Model Runner V1 (no `Using V2 Model Runner` line, or `VLLM_USE_V2_MODEL_RUNNER=0`), or `parse_trace.py` reports `draft_class_unknown` | `CFG.frozen.model_runner_v2`; parser output |
| S18 | More than one focused development day spent debugging the joint (M4) path | `BUDGET.frozen.joint_path_debug_days` (manual, Gate D) |
| S19 | `launch/common.env`, the chunking budget, `MAX_NUM_SEQS`, the GPU memory fraction or any frozen launch flag changed after the Gate A check (other than the four P/D setup values of Gate A step 13) | `CFG.frozen.common_env_frozen`, `CFG.frozen.launch_values` |
| S20 | The budget log is not current: no open entry and the last one ended more than 15 minutes before the check, or a client run started outside every logged entry | `BUDGET.frozen.log_current` |

Do not retry a failed step with different flags to see what happens. A wrong flag costs paid GPU time; a stop costs none.

## Budget log

> "Initial compute cap: 12 aggregate GPU-hours, equivalent to $7.20 at the proposal's procurement ceiling of $0.60 per GPU-hour" -- pilot-plan.md, First two development days: integration gates

> "Recommended first paid allocation: at most 4–6 wall-clock hours on two GPUs (8–12 aggregate GPU-hours), with the complete two-GPU quote verified first." -- m4-source-audit.md, Minimal GPU qualification gate

GPU-hours = wall-clock hours x GPUs billed. With two GPUs billed the cap is reached after 6 wall-clock hours in total, idle time included.

Fill in by hand as the pilot goes. The first entry starts when billing starts. Entries are contiguous: when one gate is done, close its entry and open the next one at the same instant, because the machine keeps billing between gates. The last entry stays open until the user confirms that the instance has stopped billing; the operator never closes it on the assumption that the machine is off.

| Entry | Start (UTC) | End (UTC) | Wall-clock hours | GPUs billed | GPU-hours | Cumulative GPU-hours | Left of 12 |
|---|---|---|---|---|---|---|---|
| setup and Gate A | | | | 2 | | | |
| Gate B | | | | 2 | | | |
| Gate C | | | | 2 | | | |
| Gate D | | | | 2 | | | |
| (other, say what) | | | | 2 | | | |

Keep the same numbers in `$EV/budget_log.json`; `check_gate.py --budget-log` reads it on every gate and compares the total with the cap (`BUDGET.frozen.gpu_hours_cap`) and the quote with the ceiling (`BUDGET.frozen.price_ceiling`). Timestamps need a UTC offset or `Z`. An entry without `end_utc` is open; pass `--as-of <UTC now>` to count it up to now.

```json
{
  "currency": "USD",
  "price_per_gpu_hour_usd": 0.0,
  "quote_source": "where and when the two-GPU quote was read",
  "gpus_billed": 2,
  "entries": [
    {"label": "setup and Gate A", "start_utc": "2026-MM-DDTHH:MM:SSZ", "end_utc": "2026-MM-DDTHH:MM:SSZ", "gpus_billed": 2}
  ]
}
```

`price_per_gpu_hour_usd` is 0.0 in this template; replace it with the real quote. The checker reads a price that is not above zero as not filled in (`not_evaluable`). Engineering days on the M4 joint path are counted by hand in the decision records (`BUDGET.frozen.engineering_days` and `BUDGET.frozen.joint_path_debug_days`, manual items).

The log must be current at every check (`BUDGET.frozen.log_current`, a reading): pass `--as-of` with the UTC time of the check; the log needs an open entry, or its last entry must have ended at most 15 minutes before `--as-of`; and every client run given to the checker must have started inside a logged entry. The budget detail of each verdict states the GPU-hours and dollars so far and, with an open entry, the UTC time at which the cap is reached.

### Billing message

Every message to the user from the machine (after each gate, at every stop, at the end) begins with this block, filled in from the budget log and the verdict's budget detail. Storage, disk and setup charges are billed separately by the provider and are listed on their own line, not inside the GPU-hours.

```text
Billing: the instance is STILL BILLING / stopped by the user at <UTC> (confirmed by the user: yes / no)
Hourly cost: <GPUs billed> GPUs x $<quote> = $<per hour>
GPU time so far: <cumulative GPU-hours> of 12 GPU-hours = $<cumulative dollars>
Prepaid balance: $<balance at start, decision 13; $20 as reported before the pilot>; left after GPU time: $<balance minus cumulative dollars>
Storage and setup (separate): <what the provider shows, or "not read">
Cap reached at: <UTC time from the verdict's budget detail> if nothing is stopped
Open budget entry: <label>, started <UTC>
```

## Conventions used in the commands

Run everything on the rented host, in one shell, from the copied `Pilot-2026-11-17` folder, inside the environment of `env/install.md`. Client and servers are on the same host, so every URL is loopback.

```bash
export RUN_ROOT="$HOME/pilot-runs"
export EV="$RUN_ROOT/evidence"
mkdir -p "$EV/gateA" "$EV/gateB" "$EV/gateC" "$EV/gateD"
PC="python3 -m pilot_client"
PROMPTS="$EV/prompts.jsonl"
```

- `RUN_ROOT` must equal `RUN_ROOT` in `launch/common.env`. Each launch writes its run directory `$RUN_ROOT/<run_id>/` (command lines, environment, logs, read-backs). Client records, scrapes, traces and verdicts go to `$EV/gate<X>/`. Both are "the run directory" in the sense of the evidence lists below, and both are copied off after every gate.
- Ports **[SRC]**: colocated replicas 8001 (GPU 0) and 8002 (GPU 1); P/D prefill worker 8010, decode worker 8020, proxy 8000, bootstrap 8998 (`launch/common.env`; bootstrap default at `vllm/envs.py:242`). The proxy has only the two completion routes (`examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:356-363`), so `/tokenize` and `/metrics` always go to a worker port.
- Every client run gets its own `--run-id`. Two runs with the same id produce the same request ids and cannot be told apart in a colocated worker log.
- Every `pilot_client` request command passes `--request-timeout-s 120` (the client default is 600 seconds). The 120 is a reading needing user confirmation (`BUDGET.frozen.request_timeout_s`), an estimate and not a measurement: a 7K-token prefill of an 8B model is of the order of seconds, the KV of 7000 tokens (about 1 GB) moves in about a second on loopback TCP, 128 decode tokens take seconds, and P's abort timeout is 30 seconds. Every `smoke` also passes `--fail-fast`, so a hang costs at most one timeout, not one per request. `check_gate.py` notes any run whose manifest records a larger timeout or none.
- Before each batch on a deployment, one probe request per length class (`--prompt-class p512`, `p2k`, `p7k`, each `--n 1`). A path that breaks only at 7K then costs one request, not a batch.
- `$N_PER_CLASS` is the number of prompts per length class (decision 6) and `$N_TOTAL` is three times that. `$D_CONCURRENCY`, `$D_CONC_N` and `$D_CANCEL_N` are decision 8.
- Nothing is overwritten: `collect_manifest.sh`, the launch scripts and `check_gate.py --out` refuse an existing target. Use a new name for a repeat and say so in the decision record.

---

## Gate A: environment

> "Two matching GPUs; target and draft load; selected backend operates" -- pilot-plan.md, First two development days: integration gates

> "Complete versions/topology/configuration manifest; memory headroom" -- pilot-plan.md, First two development days: integration gates

> "Stop before load sweeps on initialization or kernel failures." -- pilot-plan.md, First two development days: integration gates

> "Record immutable model revisions, image digest, installed package versions, attention backend for target and drafter, runner generation, cache spec/group/layer mapping, GPU topology, accessible interconnect, protocol, memory budgets, and the two-GPU instance quote." -- m4-source-audit.md, Minimal GPU qualification gate, item 1

> "Start with cold unique prefixes; disable cross-request prefix reuse consistently." -- m4-source-audit.md, Minimal GPU qualification gate, item 1

Pass candidate: `check_gate.py a` frozen verdict `pass` (28 criteria: `A.frozen.*`, `CFG.frozen.*`, `OUT.frozen.*`, `BUDGET.frozen.*`); the user then decides, with the manual items answered. Fail or stop: S1, S2, S8, S9, S10, S11, S16, S17, S20.

### Steps

1. Write the first budget entry (start time, quote) in the table above and in `$EV/budget_log.json`. Check the quote against the $0.60 ceiling before going on.
2. Read the host driver and choose the CUDA line: `env/install.md` step 0. Install per `env/install.md` steps 1 to 6. This runbook does not repeat those steps.
3. First manifest, before any launch. Set the image digest first if a container is used.

   ```bash
   export PILOT_CONTAINER_IMAGE='<repo@sha256:digest from the provider console>'
   env/collect_manifest.sh --out "$EV/gateA/manifest-pre"
   ```

   Leaves: `$EV/gateA/manifest-pre/` (`summary.txt` lists the probes that failed; read it).
4. Put the decided values into `launch/common.env`: `TARGET_REVISION`, `RUNNER_GENERATION` (`default` or `v2` only). From the Gate A check on, the file is frozen except for the P/D values of step 13. Download both snapshots at their pinned revisions (`env/install.md` step 7). Do not set `ALLOW_MODEL_DOWNLOAD=1` instead.
5. Apply the logging-only trace patch and record its state. It is inert until `VLLM_PILOT_TRACE=1` is exported.

   ```bash
   sha256sum instrumentation/gate_trace.patch > "$EV/gateA/gate_trace.patch.sha256"
   python3 instrumentation/apply_patch.py status > "$EV/gateA/patch_status_before.txt"
   python3 instrumentation/apply_patch.py apply
   python3 instrumentation/apply_patch.py status > "$EV/gateA/patch_status_after.txt"
   ```

   Expected: three `original-pin` and one `missing` before, four `patched` after (`instrumentation/README.md` section 5). `original-other` is S11.
6. Compose one command without starting anything and read it.

   ```bash
   PILOT_DRY_RUN=1 launch/serve_colocated.sh M3 0 8001 dry-m3
   ```

   Leaves: `$RUN_ROOT/dry-m3/replica-gpu0.cmd.sh`, headed `NOT LAUNCHABLE` while a `TODO(GATE-A)` value is open.
7. Target only, GPU 0.

   ```bash
   launch/serve_colocated.sh M1 0 8001 gateA-m1
   launch/wait_ready.sh gateA-m1
   ```

   Leaves in `$RUN_ROOT/gateA-m1/`: `replica-gpu0.cmd.sh`, `.argv.txt`, `.env`, `.log`, `.notices.txt`, `.readback.txt`, `.server_info.json`, `ready.txt`. A `NOT SEEN` line in the read-back is information to read, not a script failure.
8. Read the read-back: runner generation, attention backend, chunked-prefill line, KV cache memory. The runner line must be `Using V2 Model Runner` **[SRC]** (`vllm/v1/worker/gpu_worker.py:517-518`); if it is `NOT SEEN`, stop (S17) before building prompts. The backend line reads `Using AttentionBackendEnum.<NAME> backend.`, because the enum member is formatted with `%s` **[SRC]** (`vllm/v1/attention/backends/registry.py:34`). Write what the log says about the drafter's backend when M3 is up (step 11); no log line for it was identified at the pin (manual item `A.manual.drafter_attention_backend`).
9. Build the prompts once, from the worker's own `/tokenize`.

   ```bash
   $PC workload --tokenize-url http://127.0.0.1:8001/tokenize --model qwen3-8b \
       --source "$CORPUS_A" --source "$CORPUS_B" \
       --spec "p512:512:$N_PER_CLASS" --spec "p2k:2048:$N_PER_CLASS" --spec "p7k:7000:$N_PER_CLASS" \
       --chat-template-kwargs '{"enable_thinking": false}' --out "$PROMPTS"
   ```

   Leaves: `$EV/prompts.jsonl`, `.sha256`, `.manifest.json`. From here on the file is frozen. The sources must be real text (decision 6).
10. One target-only request, then stop M1.

    ```bash
    $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
        --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast \
        --run-id gateA-m1 --out "$EV/gateA/m1_smoke"
    launch/stop_all.sh gateA-m1
    ```

    Leaves: `$EV/gateA/m1_smoke.jsonl`, `.manifest.json`; `$RUN_ROOT/gateA-m1/stop.log`.
11. Target and draft on both GPUs, one request on each replica.

    ```bash
    launch/serve_colocated.sh M3 0 8001 gateA-m3
    launch/serve_colocated.sh M3 1 8002 gateA-m3
    launch/wait_ready.sh gateA-m3
    $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
        --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast \
        --run-id gateA-m3-g0 --out "$EV/gateA/m3_smoke_gpu0"
    $PC smoke --base-url http://127.0.0.1:8002 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
        --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast \
        --run-id gateA-m3-g1 --out "$EV/gateA/m3_smoke_gpu1"
    launch/stop_all.sh gateA-m3
    ```

    Leaves: `$RUN_ROOT/gateA-m3/replica-gpu0.*`, `replica-gpu1.*`; `$EV/gateA/m3_smoke_gpu0.jsonl`, `m3_smoke_gpu1.jsonl` and their manifests. Each record must carry `server_metrics.speculative_decoding` **[SRC]** (`vllm/entrypoints/generate/base/protocol.py:100-118`, switched on by `--per-request-spec-decode-metrics`, `vllm/engine/arg_utils.py:1657`).
12. Final manifest with the launch records, then the check.

    ```bash
    env/collect_manifest.sh --out "$EV/gateA/manifest" --run-dir "$RUN_ROOT/gateA-m1" --run-dir "$RUN_ROOT/gateA-m3"
    python3 gates/check_gate.py a --manifest "$EV/gateA/manifest" \
        --m1-smoke "$EV/gateA/m1_smoke.jsonl" \
        --m3-smoke "$EV/gateA/m3_smoke_gpu0.jsonl" --m3-smoke "$EV/gateA/m3_smoke_gpu1.jsonl" \
        --budget-log "$EV/budget_log.json" --as-of "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --out "$EV/gateA/verdict.json"
    ```

    Leaves: `$EV/gateA/manifest/`, `$EV/gateA/verdict.json`. The verdict records the sha256 of `launch/common.env` as it was for these runs; Gates B, C and D compare against it.
13. Only after the check, and only if the user records Gate A as passed: put the decided P/D values into `launch/common.env`, once: `PROXY_SCRIPT` (its sha256 is checked by the launcher), `MOONCAKE_PROTOCOLS_ACKNOWLEDGED`, `MOONCAKE_FORCE_TCP` if the Gate A manifest shows an RDMA device (`rdma_device_present` in `manifest.txt`), and `PD_HOST_IP` if the host has no usable default route. These four are the only keys that may differ from Gate A's file at Gate B (`CFG.frozen.common_env_frozen`); from Gate B on the file is byte-identical. If a decision is missing, that is S10.
14. Close the Gate A budget entry and open the next one at the same instant. Copy the results off. Fill in the decision record. Send the billing message.

Things that only this gate can tell, to write into the decision record while the servers are up (all **[GPU]**, listed in `../README.md`): which attention backend target and drafter use; whether the read-back lines appear at all; the KV cache size with and without the draft loaded; whether the pinned draft revision loads with `K` staying 3.

### Copy results off the machine (after Gate A)

On the host, write checksums of the evidence folder:

```bash
(cd "$RUN_ROOT" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
```

On the Mac, in a new empty folder outside the course tree's submitted files, with the host and port of the rented machine:

```bash
rsync -av -e "ssh -p <PORT>" "<USER>@<HOST>:pilot-runs/" "./pilot-results/gateA/pilot-runs/"
(cd ./pilot-results/gateA/pilot-runs && shasum -a 256 -c SHA256SUMS)
```

`<name>.env` files hold a redacted process environment; redaction is best effort. Read them before sharing the folder with anyone. Model weights are not under `RUN_ROOT` and are not copied.

### Decision record: Gate A

```text
Gate: A (environment)                      Date/time (UTC):            Operator:
Run ids: gateA-m1, gateA-m3                Manifest: evidence/gateA/manifest
Verdict file: evidence/gateA/verdict.json  sha256:
thresholds.json sha256:                    check_gate.py sha256:
Frozen verdict (pass / fail / not_evaluable / non_canonical):        counts:
Pass candidate (yes only when the frozen verdict is pass):
Criteria not passed, with what was seen:
Manual items (answer each with evidence; "not collected" is not passed unless the user waives it below):
  A.manual.drafter_attention_backend:
  A.manual.mooncake_build_options:
  BUDGET.frozen.engineering_days (days used so far):
Attention entries and how each was addressed:
Readings needing user confirmation (ids from the verdict), confirmed by the user (yes / no, each):
Values fixed at this gate (digest, Mooncake version, installed vLLM commit, driver, CUDA, backend, runner):
P/D values written into launch/common.env after the check (step 13), and its new sha256:
GPU-hours: this gate          cumulative          left of 12          dollars so far
Billing message sent (UTC):
Stop conditions checked (S1 to S20), any that applied:
Operator's recommendation (pass candidate / fail / stopped):
User decision (PASSED / NOT PASSED / STOPPED), written waivers, user and date:
Next step:
```

---

## Gate B: local speculation (M1 and M3)

> "M1 and M3, identical real prompts; small greedy diagnostics and normal native speculative sampling" -- pilot-plan.md, First two development days: integration gates

> "Drafts proposed and accepted; finite outputs; cache allocation/release; no unaccounted CPU/GPU work" -- pilot-plan.md, First two development days: integration gates

> "Diagnose failures before attributing anything to P/D." -- pilot-plan.md, First two development days: integration gates

> "Cover short prompts and inputs up to 7K tokens after template rendering, with at most 128 output tokens under an 8K total context limit; use concurrency 1 then 4." -- m4-source-audit.md, Minimal GPU qualification gate, item 2

> "Save exact prompt token IDs, greedy outputs, acceptance counts per position, generation lengths, and target/draft forward token counts." -- m4-source-audit.md, Minimal GPU qualification gate, item 2

Pass candidate: `check_gate.py b` frozen verdict `pass` (34 criteria: `B.frozen.*`, `W.frozen.*`, `CFG.frozen.*`, `OUT.frozen.*`, `BUDGET.frozen.*`); the user then decides, with the manual item "no unaccounted CPU/GPU work" answered. Fail or stop: S1, S2, S5, S6, S7, S9, S16, S17, S19, S20.

Gate B runs on one replica (GPU 0). Gate A already showed that both GPUs answer. Request routing across two replicas is not provided by this package and is not needed here.

### Steps

1. The Gate B budget entry was opened when Gate A's closed. Check that `launch/common.env` differs from Gate A's only in the four P/D values of Gate A step 13 (`diff` against `$EV/gateA/manifest/runs/*/common.env.snapshot`). Turn the trace on for every server started from here on.

   ```bash
   export VLLM_PILOT_TRACE=1
   ```

   `VLLM_PILOT_TRACE` is not a vLLM variable, so each worker logs the warning `Unknown vLLM environment variable detected: VLLM_PILOT_TRACE` at start-up **[SRC]** (`vllm/platforms/interface.py:1446-1459`). It is a warning, not an error: it raises only when `fail_on_environ_validation` is set, default `False` (`vllm/engine/arg_utils.py:849`). The same warning for any other `VLLM_*` name is S15.
2. M1: one probe per length class, then every prompt once, greedy.

   ```bash
   launch/serve_colocated.sh M1 0 8001 gateB-m1
   launch/wait_ready.sh gateB-m1
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
       --n 1 --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m1-p512 --out "$EV/gateB/m1_probe_p512"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p2k \
       --n 1 --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m1-p2k --out "$EV/gateB/m1_probe_p2k"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p7k \
       --n 1 --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m1-p7k --out "$EV/gateB/m1_probe_p7k"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$N_TOTAL" --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m1 --out "$EV/gateB/m1"
   launch/stop_all.sh gateB-m1
   ```

   A probe that does not end in `success` is a stop (S7 or S9); do not start the batch. Leaves: `$RUN_ROOT/gateB-m1/`; `$EV/gateB/m1_probe_*` and `$EV/gateB/m1` (`.jsonl`, `.manifest.json`).
3. M3 on the same GPU and port. Confirm the trace variable reached the process, send the three probes, then take the baseline scrape.

   ```bash
   launch/serve_colocated.sh M3 0 8001 gateB-m3
   launch/wait_ready.sh gateB-m3
   grep VLLM_PILOT_TRACE "$RUN_ROOT/gateB-m3/replica-gpu0.env"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
       --n 1 --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m3-p512 --out "$EV/gateB/m3_probe_p512"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p2k \
       --n 1 --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m3-p2k --out "$EV/gateB/m3_probe_p2k"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p7k \
       --n 1 --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m3-p7k --out "$EV/gateB/m3_probe_p7k"
   $PC scrape --url http://127.0.0.1:8001/metrics --out "$EV/gateB/m3_prom_base.json"
   ```

   The probes are before the baseline scrape, so they are not in the counter diffs. Their trace records join no supplied client record and are ignored by the Gate B trace criteria.
4. M3 greedy at concurrency 1, then 4, on the same prompts; then the sampled run with the frozen sampling parameters.

   ```bash
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$N_TOTAL" --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m3-c1 --out "$EV/gateB/m3_c1"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$N_TOTAL" --concurrency 4 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateB-m3-c4 --out "$EV/gateB/m3_c4"
   $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$N_TOTAL" --concurrency 1 --max-tokens 128 --params "$EV/sampling.json" --request-timeout-s 120 --fail-fast --run-id gateB-m3-sampled --out "$EV/gateB/m3_sampled"
   ```

   `sampling.json` is the user's frozen choice (decision 7). The client refuses to run without an explicit temperature.

   ```json
   {"temperature": "REPLACE with the frozen number", "top_p": "REPLACE or delete this key"}
   ```

5. Scrape after the runs, wait, scrape again idle, and make the two diffs. `--all` is required: without it a counter that did not move and every gauge are dropped, and the checker then reports `not_evaluable`.

   ```bash
   $PC scrape --url http://127.0.0.1:8001/metrics --out "$EV/gateB/m3_prom_post.json"
   sleep 30
   $PC scrape --url http://127.0.0.1:8001/metrics --out "$EV/gateB/m3_prom_idle_snap.json"
   $PC scrape --before "$EV/gateB/m3_prom_base.json" --after "$EV/gateB/m3_prom_post.json" --all --out "$EV/gateB/m3_prom.json"
   $PC scrape --before "$EV/gateB/m3_prom_post.json" --after "$EV/gateB/m3_prom_idle_snap.json" --all --out "$EV/gateB/m3_prom_idle.json"
   ```

   The frozen documents give no time limit for release. The 30 seconds here is only when the idle snapshot is taken; it is the window of the provisional reclamation criterion.
6. While M3 is still up, look at the processes on both GPUs and the CPU (`nvidia-smi`, `top`) and write down anything that is not one of the two expected workers and the client. This is the manual item `B.manual.no_unaccounted_work`.
7. Parse the trace, compare greedy outputs, stop.

   ```bash
   grep -c '"ev":"trace_error"' "$RUN_ROOT/gateB-m3/replica-gpu0.log"
   python3 instrumentation/parse_trace.py --log "$RUN_ROOT/gateB-m3/replica-gpu0.log" --expect-draft --out "$EV/gateB/m3_trace.jsonl"
   $PC compare --a "$EV/gateB/m1.jsonl" --b "$EV/gateB/m3_c1.jsonl" --out "$EV/gateB/compare_m1_m3.json"
   launch/stop_all.sh gateB-m3
   ```

   The `grep -c` must print 0. `draft_step` events exist only under Model Runner V2 (`instrumentation/README.md` risk 7); Gate A already failed on any worker without the V2 line, and the same check runs here on the Gate B workers (`CFG.frozen.model_runner_v2`, S17).
8. Record the launches, then check against Gate A's verdict.

   ```bash
   env/collect_manifest.sh --out "$EV/gateB/manifest" --run-dir "$RUN_ROOT/gateB-m1" --run-dir "$RUN_ROOT/gateB-m3"
   python3 gates/check_gate.py b --manifest "$EV/gateB/manifest" --gate-a-verdict "$EV/gateA/verdict.json" --prompts "$PROMPTS" \
       --m1-records "$EV/gateB/m1.jsonl" --m3-records "$EV/gateB/m3_c1.jsonl" \
       --m3-records-c4 "$EV/gateB/m3_c4.jsonl" --m3-sampled-records "$EV/gateB/m3_sampled.jsonl" \
       --m3-trace "$EV/gateB/m3_trace.jsonl" \
       --m3-prom "$EV/gateB/m3_prom.json" --m3-prom-idle "$EV/gateB/m3_prom_idle.json" \
       --budget-log "$EV/budget_log.json" --as-of "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --out "$EV/gateB/verdict.json"
   ```

   Leaves: `$EV/gateB/` with `m1_probe_*`, `m1`, `m3_probe_*`, `m3_c1`, `m3_c4`, `m3_sampled` (`.jsonl` and `.manifest.json` each), the five scrape files, `m3_trace.jsonl`, `compare_m1_m3.json`, `manifest/`, `verdict.json`; `$RUN_ROOT/gateB-m1/`, `$RUN_ROOT/gateB-m3/`.
9. Close the Gate B budget entry and open the next one at the same instant. Copy the results off. Fill in the decision record. Send the billing message.

A greedy mismatch between M1 and M3 appears under `attention`. It is S6: investigate before Gate C.

> "Greedy outputs provide a diagnostic; floating-point/batching differences must be investigated rather than automatically classified as connector corruption." -- pilot-plan.md, First two development days: integration gates

### Copy results off the machine (after Gate B)

Same two blocks as after Gate A, with `gateB` in the local path:

```bash
(cd "$RUN_ROOT" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
```

```bash
rsync -av -e "ssh -p <PORT>" "<USER>@<HOST>:pilot-runs/" "./pilot-results/gateB/pilot-runs/"
(cd ./pilot-results/gateB/pilot-runs && shasum -a 256 -c SHA256SUMS)
```

### Decision record: Gate B

```text
Gate: B (local speculation, M1 and M3)     Date/time (UTC):            Operator:
Run ids: gateB-m1, gateB-m3                Client runs: gateB-m1, gateB-m3-c1, gateB-m3-c4, gateB-m3-sampled
Prompts file sha256:                       Sampling parameters used:
Verdict file: evidence/gateB/verdict.json  sha256:
thresholds.json sha256:                    check_gate.py sha256:
Frozen verdict (pass / fail / not_evaluable / non_canonical):        counts:
Pass candidate (yes only when the frozen verdict is pass):
Gate A verdict used (sha256):
Criteria not passed, with what was seen:
Acceptance on M3 (accepted / proposed), greedy and sampled:
Manual items (answer each with evidence; "not collected" is not passed unless the user waives it below):
  B.manual.no_unaccounted_work (what ran on each GPU and on the CPU):
  BUDGET.frozen.engineering_days (days used so far):
Attention entries and how each was addressed (greedy mismatches M1 vs M3):
Readings needing user confirmation (ids from the verdict), confirmed by the user (yes / no, each):
launch/common.env sha256 (must differ from Gate A's only in the four P/D values):
GPU-hours: this gate          cumulative          left of 12          dollars so far
Billing message sent (UTC):
Stop conditions checked (S1 to S20), any that applied:
Operator's recommendation (pass candidate / fail / stopped):
User decision (PASSED / NOT PASSED / STOPPED), written waivers, user and date:
Next step:
```

---

## Gate C: ordinary P/D transfer (M2)

> "M2 with unique 512-, 2K-, and 7K-token inputs after template rendering; at most 128 output tokens within the 8K total context cap; no shared prefix" -- pilot-plan.md, First two development days: integration gates

> "Target bytes/groups moved, receive completion, D scheduled-token counts and target-prefill kernels" -- pilot-plan.md, First two development days: integration gates

> "Establish ordinary P/D as the control before debugging M4." -- pilot-plan.md, First two development days: integration gates

> "Verify actual bytes and external cache hits, normal D boundary resumption, output correctness, and cleanup." -- m4-source-audit.md, Minimal GPU qualification gate, item 3

> "Do not infer loopback TCP, RDMA, or NVLink from the phrase “same host.”" -- pilot-plan.md, Transport sensitivity and interpretation

Pass candidate: `check_gate.py c` frozen verdict `pass` (35 criteria: `PD.frozen.*`, `C.frozen.*`, `W.frozen.*`, `CFG.frozen.*`, `OUT.frozen.*`, `BUDGET.frozen.*`); the user then decides, with the manual items (effective transport, target-prefill kernels) answered. Fail or stop: S1, S2, S3, S4, S6, S7, S8, S10, S16, S17, S19, S20.

Do not start Gate C unless the user has recorded Gate B as passed. Gate C needs Gate B's `m1.jsonl` for the output comparison and Gate B's `verdict.json`, which recorded its sha256.

### Steps

1. The Gate C budget entry was opened when Gate B's closed. `launch/common.env` must be byte-identical to the file of the Gate B runs (the P/D values were written at Gate A step 13; nothing is written here). The protocol is a required argument of the launcher and has no default; set `PROTOCOL` to the decided value (decision 5). If a decision is missing, that is S10.
2. Start P, D and the proxy. The script waits for both workers and the proxy.

   ```bash
   launch/serve_pd.sh M2 "$PROTOCOL" gateC-m2
   launch/wait_ready.sh gateC-m2
   grep VLLM_PILOT_TRACE "$RUN_ROOT/gateC-m2/prefill.env" "$RUN_ROOT/gateC-m2/decode.env"
   ```

   Leaves in `$RUN_ROOT/gateC-m2/`: `prefill.*`, `decode.*`, `proxy.*` (`cmd.sh`, `argv.txt`, `env`, `log`, `notices.txt`), `prefill.readback.txt`, `decode.readback.txt`, `prefill.bootstrap_query.json`, `ready.txt`.
3. Read the transport. vLLM logs only the configured protocol string **[SRC]** (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1208-1210`); what Mooncake itself prints is NOT FOUND AT PIN. Read the non-vLLM lines around engine start in both worker logs and write what they say in the decision record (manual item `PD.manual.effective_transport`).
4. One request first, alone, and look at it before sending the rest; then one probe each at 2K and 7K. A broken path shows up here for the price of one request; with the gate setting of 30 seconds for the abort timeout (`PD_ABORT_REQUEST_TIMEOUT_S`; the pin's default is 480, `vllm/envs.py:268`) a hang should surface in roughly 30 to 90 seconds (`interface/mooncake-pd.md` section 5.3; source reading, **[GPU]**), well inside the client's 120 seconds.

   ```bash
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
       --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast --run-id gateC-m2-first --out "$EV/gateC/m2_first"
   python3 instrumentation/parse_trace.py --prefill "$RUN_ROOT/gateC-m2/prefill.log" --decode "$RUN_ROOT/gateC-m2/decode.log" \
       --no-expect-draft --strict --out "$EV/gateC/trace_first.jsonl"
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p2k \
       --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast --run-id gateC-m2-p2k --out "$EV/gateC/m2_probe_p2k"
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p7k \
       --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast --run-id gateC-m2-p7k --out "$EV/gateC/m2_probe_p7k"
   python3 instrumentation/parse_trace.py --prefill "$RUN_ROOT/gateC-m2/prefill.log" --decode "$RUN_ROOT/gateC-m2/decode.log" \
       --no-expect-draft --strict --out "$EV/gateC/trace_probes.jsonl"
   ```

   The parser prints one summary line. Expected **[GPU]**: `resume` is `boundary_only`, `critical` is empty, exit status 0. Anything else, or a probe that does not end in `success`: stop (S3, S4, S7 or S8). These three requests appear later under `attention` as trace records that join no supplied client record; say so in the decision record. Their prompts are sent again in step 5. With prefix caching off that must change nothing; if D did reuse them, `PD.frozen.external_tokens_reported` and the block and byte criteria would show it.
5. Baseline scrapes of both workers, then the prompt set, greedy, one at a time, through the proxy.

   ```bash
   $PC scrape --url http://127.0.0.1:8010/metrics --out "$EV/gateC/prefill_base.json"
   $PC scrape --url http://127.0.0.1:8020/metrics --out "$EV/gateC/decode_base.json"
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$N_TOTAL" --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateC-m2 --out "$EV/gateC/m2"
   ```

6. Scrapes after the run and after idle, and the four diffs.

   ```bash
   $PC scrape --url http://127.0.0.1:8010/metrics --out "$EV/gateC/prefill_post.json"
   $PC scrape --url http://127.0.0.1:8020/metrics --out "$EV/gateC/decode_post.json"
   sleep 30
   $PC scrape --url http://127.0.0.1:8010/metrics --out "$EV/gateC/prefill_idle_snap.json"
   $PC scrape --url http://127.0.0.1:8020/metrics --out "$EV/gateC/decode_idle_snap.json"
   $PC scrape --before "$EV/gateC/prefill_base.json" --after "$EV/gateC/prefill_post.json" --all --out "$EV/gateC/prom_prefill.json"
   $PC scrape --before "$EV/gateC/decode_base.json" --after "$EV/gateC/decode_post.json" --all --out "$EV/gateC/prom_decode.json"
   $PC scrape --before "$EV/gateC/prefill_post.json" --after "$EV/gateC/prefill_idle_snap.json" --all --out "$EV/gateC/prom_prefill_idle.json"
   $PC scrape --before "$EV/gateC/decode_post.json" --after "$EV/gateC/decode_idle_snap.json" --all --out "$EV/gateC/prom_decode_idle.json"
   ```

7. Parse the whole trace, compare with M1, stop the deployment, record the launch.

   ```bash
   python3 instrumentation/parse_trace.py --prefill "$RUN_ROOT/gateC-m2/prefill.log" --decode "$RUN_ROOT/gateC-m2/decode.log" \
       --no-expect-draft --strict --out "$EV/gateC/trace.jsonl"
   $PC compare --a "$EV/gateB/m1.jsonl" --b "$EV/gateC/m2.jsonl" --out "$EV/gateC/compare_m1_m2.json"
   launch/stop_all.sh gateC-m2
   env/collect_manifest.sh --out "$EV/gateC/manifest" --run-dir "$RUN_ROOT/gateC-m2"
   ```

8. Check.

   ```bash
   python3 gates/check_gate.py c --manifest "$EV/gateC/manifest" --gate-b-verdict "$EV/gateB/verdict.json" --prompts "$PROMPTS" \
       --m2-records "$EV/gateC/m2.jsonl" --m1-records "$EV/gateB/m1.jsonl" --trace "$EV/gateC/trace.jsonl" \
       --prom-prefill "$EV/gateC/prom_prefill.json" --prom-decode "$EV/gateC/prom_decode.json" \
       --prom-prefill-idle "$EV/gateC/prom_prefill_idle.json" --prom-decode-idle "$EV/gateC/prom_decode_idle.json" \
       --budget-log "$EV/budget_log.json" --as-of "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --out "$EV/gateC/verdict.json"
   ```

   Leaves: `$EV/gateC/` with `m2_first`, `m2_probe_p2k`, `m2_probe_p7k`, `m2` (`.jsonl`, `.manifest.json`), eight snapshots, four diffs, `trace_first.jsonl`, `trace_probes.jsonl`, `trace.jsonl`, `compare_m1_m2.json`, `manifest/`, `verdict.json`; `$RUN_ROOT/gateC-m2/`.
9. Close the Gate C budget entry and open the next one at the same instant. Copy the results off. Fill in the decision record. Send the billing message.

What the checker reads for the Gate C evidence row, and what it cannot read:

| Evidence asked for | Read from | Status |
|---|---|---|
| Target bytes and groups moved | trace `xfer_plan`, attributed by layer and group; ledger against D's requested blocks and registered page bytes | checker |
| Receive completion | trace `src_ready`, `recv_done` | checker |
| D scheduled-token counts | trace `sched_import`, `sched_step`: the first step after import must compute one new target token **[SRC]** (`vllm/v1/core/sched/scheduler.py:3171-3172`); the parser judges the first two steps after import (audit item 4) and requires no replayed token | checker |
| External cache hits | trace `sched_admit.ext_tokens`; counter `vllm:external_prefix_cache_hits` **[SRC]** (`vllm/v1/metrics/loggers.py:698`), counted at admission | checker |
| Target-prefill kernels | not in any log | manual, needs a profiler |
| Effective transport | not logged by vLLM | manual, read the logs |

### Copy results off the machine (after Gate C)

```bash
(cd "$RUN_ROOT" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
```

```bash
rsync -av -e "ssh -p <PORT>" "<USER>@<HOST>:pilot-runs/" "./pilot-results/gateC/pilot-runs/"
(cd ./pilot-results/gateC/pilot-runs && shasum -a 256 -c SHA256SUMS)
```

### Decision record: Gate C

```text
Gate: C (ordinary P/D transfer, M2)        Date/time (UTC):            Operator:
Run id: gateC-m2                           Client runs: gateC-m2-first, gateC-m2
Protocol argument:            MOONCAKE_FORCE_TCP:            RDMA device visible (yes / no):
Verdict file: evidence/gateC/verdict.json  sha256:
thresholds.json sha256:                    check_gate.py sha256:
Frozen verdict (pass / fail / not_evaluable / non_canonical):        counts:
Pass candidate (yes only when the frozen verdict is pass):
Gate B verdict used (sha256):
Criteria not passed, with what was seen:
Bytes per request by length class (from the trace):
Manual items (answer each with evidence; "not collected" is not passed unless the user waives it below):
  PD.manual.effective_transport (what the Mooncake lines in the logs say):
  C.manual.target_prefill_kernels (profiler evidence; "not collected" needs the user's written waiver):
  BUDGET.frozen.engineering_days (days used so far):
Attention entries and how each was addressed (stray trace records, greedy mismatches M1 vs M2):
Readings needing user confirmation (ids from the verdict), confirmed by the user (yes / no, each):
launch/common.env sha256 (must equal Gate B's):
GPU-hours: this gate          cumulative          left of 12          dollars so far
Billing message sent (UTC):
Stop conditions checked (S1 to S20), any that applied:
Operator's recommendation (pass candidate / fail / stopped):
User decision (PASSED / NOT PASSED / STOPPED), written waivers, user and date:
Next step:
```

---

## Gate D: speculative P/D transfer (M4)

> "M4 on the same prompt set, then a small concurrent batch and a cancellation/reuse case" -- pilot-plan.md, First two development days: integration gates

> "Target and draft layer/group mappings, bytes, source/destination block counts, cache readiness, accepted drafts, actual D-side preparation" -- pilot-plan.md, First two development days: integration gates

> "Qualify M4 only after distinguishing transferred state, expected boundary-token work, draft preparation, and full prompt recomputation." -- pilot-plan.md, First two development days: integration gates

> "Successful generation and nonzero transfer bytes alone do not prove all state was reused." -- pilot-plan.md, First two development days: integration gates

> "Use P K=3/D K=3 with the same draft on both sides." -- m4-source-audit.md, Minimal GPU qualification gate, item 4

> "Log registered target and draft layers; record transferred region bytes by layer/group, source-ready and destination-ready events, and scheduled target/draft token counts on D." -- m4-source-audit.md, Minimal GPU qualification gate, item 4

> "With one isolated request, make transport fail in a controlled way and confirm the logs/counters identify the failure or local recomputation; a silent successful fallback must not be scored as successful state reuse." -- m4-source-audit.md, Minimal GPU qualification gate, item 5

> "Compare M4 acceptance metrics with the local M3 reference over the same real-text requests and output policy." -- m4-source-audit.md, Minimal GPU qualification gate, item 6

> "An O(1)-token target resumption plus draft update is expected. An O(prompt-length) target forward on D after a claimed successful import indicates a fallback, failed reuse, or unaccounted runtime behavior that must be diagnosed." -- m4-source-audit.md, Traced dataflow, 3. Normal decoder resumption recomputes one boundary token

Pass candidate: `check_gate.py d` frozen verdict `pass` (53 criteria: `PD.frozen.*`, `D.frozen.*`, `W.frozen.*`, `CFG.frozen.*`, `OUT.frozen.*`, `BUDGET.frozen.*`); only the user then decides whether M4 is QUALIFIED, with the manual items (effective transport, draft preparation and verification time, draft KV content, joint-path debugging days) answered and the S5 acceptance entry read. The gate **fails** when the decode side recomputes the prompt after an import that was reported as successful, when no draft token is accepted or none is rejected, when draft layers are missing from registration on either worker, when transferred target or draft bytes differ from the ledger, when a re-sent prompt after a cancellation gives a different greedy output from the sequential M4 run, or when the failure control does not fail at the client and release its blocks on D. Fail or stop: S1 to S8, S16 to S20.

Do not start Gate D unless the user has recorded Gate C as passed. Gate D needs Gate B's `m3_c1.jsonl` (acceptance and greedy reference), Gate C's `m2.jsonl` (same prompt set), and the verdict files of Gates B and C, which recorded their sha256.

Passing this gate does not qualify the asymmetric setup (P K=1, D K=3), a 16K context, or any performance claim.

### Steps

1. The Gate D budget entry was opened when Gate C's closed. Check the hours left under the cap before starting (S13). `launch/common.env` must be byte-identical to the file of the Gate B and Gate C runs.
2. Start M4 with the same protocol argument as Gate C.

   ```bash
   launch/serve_pd.sh M4 "$PROTOCOL" gateD-m4
   launch/wait_ready.sh gateD-m4
   grep VLLM_PILOT_TRACE "$RUN_ROOT/gateD-m4/prefill.env" "$RUN_ROOT/gateD-m4/decode.env"
   ```

   Leaves in `$RUN_ROOT/gateD-m4/`: the same file set as Gate C.
3. One request first, alone, and read the registration before anything else; then one probe each at 2K and 7K.

   ```bash
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
       --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast --run-id gateD-m4-first --out "$EV/gateD/m4_first"
   python3 instrumentation/parse_trace.py --prefill "$RUN_ROOT/gateD-m4/prefill.log" --decode "$RUN_ROOT/gateD-m4/decode.log" \
       --expect-draft --strict --out "$EV/gateD/trace_first.jsonl"
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p2k \
       --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast --run-id gateD-m4-p2k --out "$EV/gateD/m4_probe_p2k"
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p7k \
       --n 1 --concurrency 1 --max-tokens 16 --greedy --request-timeout-s 120 --fail-fast --run-id gateD-m4-p7k --out "$EV/gateD/m4_probe_p7k"
   python3 instrumentation/parse_trace.py --prefill "$RUN_ROOT/gateD-m4/prefill.log" --decode "$RUN_ROOT/gateD-m4/decode.log" \
       --expect-draft --strict --out "$EV/gateD/trace_probes.jsonl"
   ```

   Expected **[GPU]**: exit status 0; `registration_flags` empty; `resume` is `boundary_only`. Stop on `draft_layers_absent`, `draft_layers_missing_on_p`, `draft_layers_missing_on_d`, `recompute_after_claimed_success`, `replay_tokens_nonzero` or `draft_bytes_zero` (S3, S4), and on a probe that does not end in `success` (S7, S8). On `draft_class_unknown`: stop (S17). It means the draft layers could not be told apart, which with this patch happens under Model Runner V1; Gate A should already have failed on it. Do not work around it with `--target-layers`.

   With speculation on, D's first step after a successful import can show 1 or 1+K target tokens: the pinned scheduler pads a one-token step of a newly scheduled request with placeholder drafts **[SRC]** (`vllm/v1/core/sched/scheduler.py:1131-1153`, `:1371-1375`). The parser judges the resume on new target tokens in the first two steps after import, not on the padded count; `D.frozen.d_first_draft_passes_bounded` bounds D's first two draft passes by 1+K = 4 tokens (a reading needing user confirmation).
4. Baseline scrapes, then M4 on the same prompt set, greedy, one at a time.

   ```bash
   $PC scrape --url http://127.0.0.1:8010/metrics --out "$EV/gateD/prefill_base.json"
   $PC scrape --url http://127.0.0.1:8020/metrics --out "$EV/gateD/decode_base.json"
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$N_TOTAL" --concurrency 1 --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateD-m4 --out "$EV/gateD/m4"
   ```

5. The concurrent batch, then the cancellation/reuse case (decision 8). The frozen documents give neither a size; the checker requires concurrency of at least 2, at least one cancelled request, and that every prompt sent again after a cancellation gives the same greedy output as the sequential M4 run of step 4.

   ```bash
   $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$D_CONC_N" --concurrency "$D_CONCURRENCY" --max-tokens 128 --greedy --request-timeout-s 120 --fail-fast --run-id gateD-m4-conc --out "$EV/gateD/m4_conc"
   $PC cancel-test --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PROMPTS" \
       --n "$D_CANCEL_N" --concurrency 1 --max-tokens 128 --greedy --cancel-after-events 3 --settle-s 2 \
       --request-timeout-s 120 --run-id gateD-m4-cancel --out "$EV/gateD/m4_cancel"
   ```

   `cancel-test` aborts each request after three content events and then sends the same prompts again. It cannot cancel during the transfer itself.
6. Deliberate failure control, one isolated request, before the final scrapes so that the idle diffs of step 7 also show whether its blocks were released on D. It goes straight to the decode worker with an engine id that does not exist (method A of `interface/mooncake-pd.md` section 5.4). No message reaches P and no registered buffer is written.

   ```bash
   $PC smoke --base-url http://127.0.0.1:8020 --model qwen3-8b --prompts "$PROMPTS" --prompt-class p512 \
       --n 1 --concurrency 1 --max-tokens 16 --request-timeout-s 120 --run-id gateD-control --out "$EV/gateD/m4_control" \
       --params '{"temperature": 0, "kv_transfer_params": {"do_remote_prefill": true, "do_remote_decode": false, "remote_bootstrap_addr": "http://127.0.0.1:8998", "remote_engine_id": "does-not-exist", "transfer_id": "xfer-fail-control-1"}}'
   ```

   **[SRC]**: the body field `kv_transfer_params` is accepted (`vllm/entrypoints/openai/completion/protocol.py:238-241`, `:380-382`); an unknown engine id ends in the failed-receive path (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2539-2546`); the policy default is `fail` (`vllm/config/kv_transfer.py:88`). Expected **[GPU]**: the client command exits 1 because the request fails; the decode log has an ERROR line `pulling kv_caches for ... failed`; the parsed record has `transfer_failed` and `state_reuse_ok` false, and a `free` event on D. `check_gate.py` reads the control's client record (`--failure-control-records`): its status must be neither success nor cancelled. A control request that succeeds silently, or whose blocks are not released, is a failure of `D.frozen.failure_control_identified`. Do not make a failure by killing a process, dropping the network or leaving out a key (`interface/mooncake-pd.md` section 5.4).
7. Scrapes after the runs and the control, and after idle, and the four diffs.

   ```bash
   $PC scrape --url http://127.0.0.1:8010/metrics --out "$EV/gateD/prefill_post.json"
   $PC scrape --url http://127.0.0.1:8020/metrics --out "$EV/gateD/decode_post.json"
   sleep 30
   $PC scrape --url http://127.0.0.1:8010/metrics --out "$EV/gateD/prefill_idle_snap.json"
   $PC scrape --url http://127.0.0.1:8020/metrics --out "$EV/gateD/decode_idle_snap.json"
   $PC scrape --before "$EV/gateD/prefill_base.json" --after "$EV/gateD/prefill_post.json" --all --out "$EV/gateD/prom_prefill.json"
   $PC scrape --before "$EV/gateD/decode_base.json" --after "$EV/gateD/decode_post.json" --all --out "$EV/gateD/prom_decode.json"
   $PC scrape --before "$EV/gateD/prefill_post.json" --after "$EV/gateD/prefill_idle_snap.json" --all --out "$EV/gateD/prom_prefill_idle.json"
   $PC scrape --before "$EV/gateD/decode_post.json" --after "$EV/gateD/decode_idle_snap.json" --all --out "$EV/gateD/prom_decode_idle.json"
   ```

8. Parse the whole trace. No `--strict` here: the control request carries critical flags by design, and `check_gate.py` handles it through `--failure-control-id`.

   ```bash
   python3 instrumentation/parse_trace.py --prefill "$RUN_ROOT/gateD-m4/prefill.log" --decode "$RUN_ROOT/gateD-m4/decode.log" \
       --expect-draft --out "$EV/gateD/trace.jsonl"
   $PC compare --a "$EV/gateB/m3_c1.jsonl" --b "$EV/gateD/m4.jsonl" --out "$EV/gateD/compare_m3_m4.json"
   ```

9. Stop the deployment, record the launch, check.

   ```bash
   launch/stop_all.sh gateD-m4
   env/collect_manifest.sh --out "$EV/gateD/manifest" --run-dir "$RUN_ROOT/gateD-m4"
   python3 gates/check_gate.py d --manifest "$EV/gateD/manifest" \
       --gate-b-verdict "$EV/gateB/verdict.json" --gate-c-verdict "$EV/gateC/verdict.json" --prompts "$PROMPTS" \
       --m4-records "$EV/gateD/m4.jsonl" --m4-concurrent-records "$EV/gateD/m4_conc.jsonl" \
       --m4-cancel-records "$EV/gateD/m4_cancel.jsonl" \
       --m3-records "$EV/gateB/m3_c1.jsonl" --m2-records "$EV/gateC/m2.jsonl" --trace "$EV/gateD/trace.jsonl" \
       --prom-prefill "$EV/gateD/prom_prefill.json" --prom-decode "$EV/gateD/prom_decode.json" \
       --prom-prefill-idle "$EV/gateD/prom_prefill_idle.json" --prom-decode-idle "$EV/gateD/prom_decode_idle.json" \
       --failure-control-id xfer-fail-control-1 --failure-control-records "$EV/gateD/m4_control.jsonl" \
       --budget-log "$EV/budget_log.json" --as-of "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --out "$EV/gateD/verdict.json"
   ```

   Leaves: `$EV/gateD/` with `m4_first`, `m4_probe_p2k`, `m4_probe_p7k`, `m4`, `m4_conc`, `m4_cancel`, `m4_control` (`.jsonl`, `.manifest.json`), eight snapshots, four diffs, `trace_first.jsonl`, `trace_probes.jsonl`, `trace.jsonl`, `compare_m3_m4.json`, `manifest/`, `verdict.json`; `$RUN_ROOT/gateD-m4/`.
10. Take the trace patch out and record that it is gone. Then close the Gate D budget entry and open the next one (the machine keeps billing until the user stops it), copy the results off, fill in the decision record, send the billing message.

    ```bash
    unset VLLM_PILOT_TRACE
    python3 instrumentation/apply_patch.py revert
    python3 instrumentation/apply_patch.py status > "$EV/gateD/patch_status_reverted.txt"
    ```

Reading the acceptance comparison. The frozen documents give no tolerance:

> "Investigate systematic acceptance loss even when target outputs look correct." -- m4-source-audit.md, Minimal GPU qualification gate, item 6

`D.frozen.acceptance_compared_with_m3` therefore passes when both rates were measured on the same requests. The verdict always carries an `attention` entry (S5) with the M3 rate, the M4 rate and their relative difference, overall and per length class, however small or large the difference is. Whether a difference is "systematic loss" is the user's decision, not the operator's: put the entry before the user with the decision record, and do not record M4 as qualified on the operator's reading. Whether the placeholder drafts of a padded first step are counted in the proposed totals was not traced at the pin; compare `per_step_drafted[0]` between M3 and M4 records before reading the rates (`instrumentation/README.md` section 8). A clean trace does not show that the transferred draft KV has the right content; the acceptance comparison is the only evidence for that in this package (manual item `D.manual.draft_kv_content`).

### Provisional criteria (unadopted revision; not part of the gate)

`final.md` section 12 has numeric Gate D criteria that the frozen documents do not have. That revision is **not adopted**. The checker reports these under `provisional`, status "provisional - needs user decision", and they never change the frozen verdict.

> "At most 1 D-side target prefill token in at least 99% of requests" -- final.md, 12. Qualification gates

> "At most 16 D-side draft preparation tokens; full recomputation fails" -- final.md, 12. Qualification gates

> "Median at most 5%, p95 at most 10% of P-side prefill time" -- final.md, 12. Qualification gates

> "Target and draft bytes match ledger within one block for at least 95% of requests" -- final.md, 12. Qualification gates

> "K=3 proposed-token acceptance within 10% relative error of M3 on the same prompts, overall and in each length group" -- final.md, 12. Qualification gates

> "Free blocks return to baseline within 30 s on both workers across 3 cycles" -- final.md, 12. Qualification gates

> "Workload probes. 30 unique prompts (10 each at 512, 2K and 7K tokens), then 8 concurrent requests for 3 rounds, then 20 cancellations spread around the transfer." -- final.md, 12. Qualification gates

| Provisional criterion | Evaluated by the checker |
|---|---|
| Target reuse, draft reuse, bytes within one block, acceptance within 10% | yes, from the same evidence as the frozen criteria |
| Workload probe sizes (30 prompts, 8 x 3 concurrent, 20 cancellations) | yes, as counts; set `N_PER_CLASS=10`, `D_CONCURRENCY=8`, `D_CONC_N=24`, `D_CANCEL_N=20` to meet them. "Spread around the transfer" cannot be produced by `cancel-test`. |
| Reclamation within 30 s across 3 cycles | yes, if three post-to-idle diffs per worker are supplied (repeat `--prom-prefill-idle` and `--prom-decode-idle`), each spanning at most 30 s |
| Residual work as a share of P-side prefill time | no: this package records no duration for D's boundary step; always `not_evaluable` |
| Tier 1 exact state equivalence, Tier 2 sampled alarm, fault injection | no: they need a test build that captures distributions and injects faults; nothing in this package does that; always `not_evaluable` |

The revision's fallback trigger and instrumentation cap are also provisional and are operator-kept:

> "more than 8 engineering hours of integration, more than 100 changed non-instrumentation lines, or any scheduler or protocol semantic change" -- final.md, 12. Qualification gates

### Copy results off the machine (after Gate D)

```bash
(cd "$RUN_ROOT" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
```

```bash
rsync -av -e "ssh -p <PORT>" "<USER>@<HOST>:pilot-runs/" "./pilot-results/gateD/pilot-runs/"
(cd ./pilot-results/gateD/pilot-runs && shasum -a 256 -c SHA256SUMS)
```

After this copy verifies, the pilot's files are off the machine. The machine is still billing. What happens to it next is the user's decision: send the billing message, and keep the last budget entry open until the user confirms that the instance has stopped.

### Decision record: Gate D

```text
Gate: D (speculative P/D transfer, M4)     Date/time (UTC):            Operator:
Run id: gateD-m4                           Client runs: gateD-m4-first, gateD-m4, gateD-m4-conc, gateD-m4-cancel, gateD-control
Protocol argument:            Runner generation (must be V2 on P and D):
Verdict file: evidence/gateD/verdict.json  sha256:
thresholds.json sha256:                    check_gate.py sha256:
Frozen verdict (pass / fail / not_evaluable / non_canonical):        counts:
Pass candidate (yes only when the frozen verdict is pass):
Gate B and Gate C verdicts used (sha256 each):
Criteria not passed, with what was seen:
Registration: target layers / draft layers on P:            on D:            draft layer shares the target's group (yes / no):
Bytes per request, target and draft, by length class:
D first step after import (new target tokens; padded to 1+K or not):
Acceptance (S5 attention entry): M3 rate            M4 rate            relative difference overall            per length class:
Drafts rejected at least once (yes / no):          D's first two draft passes (largest, tokens):
Cancellation: re-sent outputs equal the sequential M4 outputs (yes / no):
Failure control: flags seen            client status            D free event (yes / no)            D healthy afterwards (yes / no):
Manual items (answer each with evidence; "not collected" is not passed unless the user waives it below):
  PD.manual.effective_transport:
  D.manual.draft_prep_and_verification_time (profiler evidence; "not collected" needs the user's written waiver):
  D.manual.draft_kv_content (evidence from the acceptance comparison, for the user to judge):
  BUDGET.frozen.engineering_days (days used so far):
  BUDGET.frozen.joint_path_debug_days (focused days on the M4 path; more than 1 is S18):
Attention entries and how each was addressed (stray trace records, greedy mismatches M3 vs M4):
Readings needing user confirmation (ids from the verdict), confirmed by the user (yes / no, each):
Provisional block (reported, not decided here): verdict            criteria failed:
launch/common.env sha256 (must equal Gate B's and Gate C's):
Trace patch reverted and VLLM_PILOT_TRACE unset (patch_status_reverted.txt):
GPU-hours: this gate          cumulative          left of 12          dollars so far
Billing message sent (UTC):            instance stopped, as confirmed by the user (UTC, or "still billing"):
Stop conditions checked (S1 to S20), any that applied:
Operator's recommendation (pass candidate / fail / stopped), with the S5 entry attached:
User decision (M4 QUALIFIED / M4 UNQUALIFIED / STOPPED), written waivers, user and date:
If unqualified: the limit the final report must state (pilot-plan.md: the subset "does not identify the placement-by-speculation interaction"):
Next step:
```

---

## Not in this runbook

- Gate E (bounded service) and any load sweep. SLO thresholds, request routing across two colocated replicas and the measured-run settings (log level, abort timeout) are not frozen.
- B0. It is not part of Gates A to D. Its strict form (`--no-enable-chunked-prefill`) carries a warning at the pin (`vllm/engine/arg_utils.py:3005-3008`) and is untested until GPU.
- Asymmetric K (P K=1, D K=3) and the 16K context. Both come after equal-K at 8K passes.
- Profiling (target-prefill kernels, draft preparation time, verification time).
- Renting, starting, stopping or paying for a machine.
