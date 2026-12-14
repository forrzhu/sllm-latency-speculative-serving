#!/usr/bin/env python3
"""Upload the final-phase results to Weights & Biases (CoreWeave-hosted W&B).

Writes ONLY to entity forrest-zhu-columbia-university, project
SLLM-final-project-Latency-Constrained-LLM-Serving-with-Speculative-Decoding. The entity also holds
other projects (HPML "tokens-are-not-time", "wandb_agent_default_project"); this script refuses to
write anywhere else.

What goes up (nothing redundant, nothing that the review showed to be wrong):
  points    one run per valid measured load point (experiments main, E1, E2a, E2b, E3).
            config  = plain-language configuration, workload, arrival design, window, seed, flags
            summary = metrics over all requests ("all/...") and over steady-state arrivals ("steady/...")
            history = 1 Hz server and GPU time series, where one was recorded (12/14 runs)
            Data-quality flags are tags (e.g. excluded-leftover-kv), so flagged points stay visible
            but can be filtered out. The quarantined first pass of 12/13 is not uploaded.
  calib     the closed-loop draft-length calibration (one run, history over concurrency)
  profile   PyTorch-profiler breakdown per (K, concurrency) + the raw traces as an artifact
  analysis  one run with the result tables and figures, plus artifacts: analysis outputs,
            per-request records (one row per request, CSV.gz), and the experiment code
Not uploaded: pooled capacities, bootstrap intervals (review M3), the contaminated first pass.

Run ids are deterministic ("pt_<exp>_<cfg>_<wl>_r<rate>_s<seed>"); runs that already exist are
skipped unless --update is given (which refreshes config/summary only, never history).

  export WANDB_BASE_URL=https://api.forge.coreweave.com   # login in ~/.netrc
  uv run --no-project --with wandb python3 wandb_log.py points [exp ...] [--update] [--limit N]
  uv run --no-project --with wandb python3 wandb_log.py calib | profile | analysis
"""
import argparse, csv, glob, gzip, json, os, re, sys, tempfile, time

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
os.environ.setdefault("WANDB_DIR", os.path.join(tempfile.gettempdir(), "wandb_cache"))
os.environ.setdefault("WANDB_SILENT", "true")
os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)
import wandb  # noqa: E402

ENTITY = "forrest-zhu-columbia-university"
PROJECT = "SLLM-final-project-Latency-Constrained-LLM-Serving-with-Speculative-Decoding"
PROTECTED = {"tokens-are-not-time", "wandb_agent_default_project"}
SETTINGS = wandb.Settings(silent=True, console="off", x_disable_stats=True, x_disable_machine_info=True,
                          disable_git=True, x_save_requirements=False)

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(HERE)
POD = os.path.join(FINAL, "pod", "final")
PILOT = os.path.join(FINAL, "..")  # repository root (launch/, quick/, pilot_client/)
ROOTS = {"main": os.path.join(POD, "main"), "E1": os.path.join(POD, "supp", "E1"), "E2a": os.path.join(POD, "supp", "E2a"),
         "E2b": os.path.join(POD, "supp", "E2b"), "E3": os.path.join(POD, "supp", "E3")}

MODEL = "Qwen/Qwen3-8B (bf16), revision b968826d9c46dd6066d109eabc6255188de91218"
DRAFTER = "RedHatAI/Qwen3-8B-speculator.eagle3, revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4"
HARDWARE = "2x NVIDIA A40 48GB, one host, PCIe (no NVLink, GPUs on different CPU sockets), RunPod EU-SE-1"
ENGINE = "vLLM 0.32.0 (image vllm/vllm-openai:v0.32.0-cu129), NIXL 1.4.1; greedy decoding (temperature 0)"

CFG = {
    "B0": dict(method="Baseline: two independent replicas (one per GPU), chunked prefill off",
               chunked_prefill=False, max_num_batched_tokens=8192, speculation="none", pd_disaggregation=False),
    "M1": dict(method="Chunked prefill with a 2,048-token step budget, two replicas",
               chunked_prefill=True, max_num_batched_tokens=2048, speculation="none", pd_disaggregation=False),
    "M1C1024": dict(method="Chunked prefill with a 1,024-token step budget, two replicas",
                    chunked_prefill=True, max_num_batched_tokens=1024, speculation="none", pd_disaggregation=False),
    "M1C512": dict(method="Chunked prefill with a 512-token step budget, two replicas",
                   chunked_prefill=True, max_num_batched_tokens=512, speculation="none", pd_disaggregation=False),
    "M3": dict(method="Chunked prefill (2,048) + EAGLE-3 speculative decoding, fixed draft length 3, two replicas",
               chunked_prefill=True, max_num_batched_tokens=2048, speculation="EAGLE-3", draft_length="3 (fixed)",
               pd_disaggregation=False),
    "M3D": dict(method="Chunked prefill (2,048) + EAGLE-3 with a load-aware draft length: 3 while the engine batch "
                       "is <=56 requests, 2 at 57-80, speculation off above 80; two replicas",
                chunked_prefill=True, max_num_batched_tokens=2048, speculation="EAGLE-3",
                draft_length="by batch size [[1,56,3],[57,80,2],[81,256,0]]", pd_disaggregation=False),
    "M5N": dict(method="Chunked prefill (2,048) + n-gram (prompt-lookup) speculation, draft length 3, two replicas",
                chunked_prefill=True, max_num_batched_tokens=2048, speculation="n-gram", draft_length="3 (fixed)",
                pd_disaggregation=False),
    "M2": dict(method="Prefill/decode disaggregation: GPU0 prefills, GPU1 decodes, KV cache moved by NixlConnector "
                      "(UCX picked TCP for GPU-to-GPU reads, about 350 MB/s)",
               chunked_prefill=True, max_num_batched_tokens=2048, speculation="none", pd_disaggregation=True),
    "M4": dict(method="Prefill/decode disaggregation (as M2) + EAGLE-3, draft length 3, on both workers",
               chunked_prefill=True, max_num_batched_tokens=2048, speculation="EAGLE-3", draft_length="3 (fixed)",
               pd_disaggregation=True),
}
WL = {"prefill": ("long-prompt", "about 3,072 input tokens, up to 128 output tokens (arXiv text, no instruction)"),
      "decode": ("long-answer", "about 256 input tokens, up to 512 output tokens (arXiv text, no instruction)"),
      "trace": ("trace", "Azure LLM conversation trace (arrival times, input/output lengths) replayed with "
                         "UltraChat conversations; output length forced with ignore_eos")}
EXP = {
    "main": dict(desc="12/13 main grid: every configuration x 3 workloads x 4 rates x 3 seeds, 60 s arrival window",
                 window_s=60, steady_range_s="[20, 50)",
                 arrivals_colocated="one Poisson stream per replica at rate/2 (trace: schedule dealt round-robin)",
                 arrivals_pd="one Poisson stream at the full rate through the P/D proxy (different draw from co-located)"),
    "E1": dict(desc="12/14 long-window test on long answers, 240 s window: B0/M3/M3D at 5-8 req/s with seed 0 "
                    "(M3D also 9-12 req/s as an overload reference), then seeds 1-2 at 6-8 req/s and M1 (seed 1) at "
                    "7-8 req/s on a second machine of the same type; finds the steady-state capacity and tests "
                    "whether the load-aware draft length protects it",
               window_s=240, steady_range_s="[60, 210)",
               arrivals_colocated="one Poisson stream at the full rate dealt round-robin to the two replicas "
                                  "(identical arrivals for every configuration)"),
    "E2a": dict(desc="12/14 rerun of the P/D points that the review found contaminated by leftover KV transfers; "
                     "servers restarted before each point", window_s=60, steady_range_s="[20, 50)",
                arrivals_pd="one Poisson stream at the full rate through the P/D proxy (same draw as the main grid)"),
    "E2b": dict(desc="12/14 low-load long prompts (0.25 and 0.5 req/s): the only regime where P/D can meet a TTFT "
                     "target; P/D restarted before each point", window_s=240, steady_range_s="[60, 210)",
                arrivals_colocated="one Poisson stream at the full rate dealt round-robin to the two replicas",
                arrivals_pd="the same Poisson stream, sent whole to the P/D proxy (identical arrivals)"),
    "E3": dict(desc="12/14 chunk-budget test: chunked prefill at 512 and 1,024 tokens (main grid used 2,048)",
               window_s=60, steady_range_s="[20, 50)",
               arrivals_colocated="one Poisson stream per replica at rate/2 (same draws as the main grid)"),
}
METRIC = {"n": "requests_scheduled", "success": "success_rate", "ttft_p50_ms": "ttft_median_ms", "ttft_p90_ms": "ttft_p90_ms",
          "tpot_p50_ms": "tpot_median_ms", "tpot_mean_ms": "tpot_mean_ms", "chunkgap_p90_ms": "interchunk_gap_p90_ms",
          "chunkgap_p99_ms": "interchunk_gap_p99_ms", "maxgap_p50_ms": "longest_stall_median_ms",
          "tokgap_p90_ms": "gap_per_token_p90_ms", "tok_per_chunk": "tokens_per_chunk",
          "srv_queue_p50_ms": "server_queue_median_ms", "att_server": "slo_attainment_server_2s_100ms",
          "att_interactive": "slo_attainment_interactive_0.5s_30ms"}
SERVER = {"8001": "replica1", "8002": "replica2", "8010": "prefill", "8020": "decode"}


def guard():
    assert PROJECT == "SLLM-final-project-Latency-Constrained-LLM-Serving-with-Speculative-Decoding"
    assert PROJECT not in PROTECTED and ENTITY == "forrest-zhu-columbia-university"


def init(run_id, name, **kw):
    guard()
    return wandb.init(entity=ENTITY, project=PROJECT, id=run_id, name=name, resume="allow", settings=SETTINGS,
                      reinit="finish_previous", **kw)


def existing_ids():
    guard()
    try:
        return {r.id for r in wandb.Api(timeout=60).runs(f"{ENTITY}/{PROJECT}", per_page=500)}
    except Exception as e:  # noqa: BLE001
        print("could not list existing runs:", e)
        return set()


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def rate_s(r):
    return f"{float(r):g}"


# Which RunPod machine a point ran on. Seeds 1-2 of E1 ran on a second 2xA40 machine after the first
# machine's GPUs were taken while it was stopped (RunPod migration, 2026-12-14 12:08 EST).
MACHINE = {"main": "RunPod pod dlw8n24fzemu2v (2xA40, EU-SE-1)", "E2a": "RunPod pod dlw8n24fzemu2v (2xA40, EU-SE-1)",
           ("E1", 0): "RunPod pod dlw8n24fzemu2v (2xA40, EU-SE-1)",
           ("E1", 1): "RunPod pod ou2s2bdcvjpbb5 (2xA40, EU-SE-1; migrated volume)",
           ("E1", 2): "RunPod pod ou2s2bdcvjpbb5 (2xA40, EU-SE-1; migrated volume)"}


def flags_for(exp, cfg, rep, wl, rate, steady):
    f = []
    if exp == "main" and (cfg, rep, wl, rate) in {("M2", 0, "decode", 8.0), ("M2", 1, "decode", 8.0), ("M2", 2, "decode", 8.0),
                                                  ("M2", 0, "trace", 3.0), ("M4", 1, "prefill", 2.0)}:
        f.append("excluded-leftover-kv")
    if exp == "E1" and rate > 8:
        f.append("overload-reference")
    if (exp, cfg, rep, wl, rate) == ("E1", "M3D", 0, "decode", 7.0):
        f.append("excluded-load-client-froze")  # replica-2 load client stopped at 171 s; server healthy
    st = steady.get((exp, cfg, rep, wl, rate))
    if st is not None:
        f.append("steady-state" if st else "not-steady-state")
    return f


TS_PREFIX = ("running", "waiting", "kv_cache_usage", "gen_tokens_per_s", "kv_transfer_MB_per_s", "preemptions_per_s",
             "spec_tokens_per_step", "in_flight", "gpu0", "gpu1")


def ts_history(run, fn, log=True):
    """Log the 1 Hz series as history (x axis: time_s). The series are kept out of the run summary
    (its default 'last value' would be the idle state after the drain); steady-state statistics are
    added to the summary separately from out/steady.csv."""
    recs = [json.loads(l) for l in open(fn) if l.strip()]
    if not recs:
        return 0, set()
    keys = set()
    if log:
        run.define_metric("time_s", summary="none")
        for pfx in TS_PREFIX:
            run.define_metric(f"{pfx}/*", step_metric="time_s", summary="none")
    t0, prev, n = recs[0]["t"], {}, 0
    for rec in recs:
        row, inflight, gen = {}, 0.0, 0.0
        for port, m in rec["ports"].items():
            if "error" in m:
                continue
            s = SERVER.get(port, port)
            run_, wait = m.get("num_requests_running"), m.get("num_requests_waiting")
            if run_ is not None:
                row[f"running/{s}"] = run_
            if wait is not None:
                row[f"waiting/{s}"] = wait
            inflight += (run_ or 0) + (wait or 0)
            if "kv_cache_usage_perc" in m:
                row[f"kv_cache_usage/{s}"] = m["kv_cache_usage_perc"]
            for key, out in (("generation_tokens_total", "gen_tokens_per_s"), ("nixl_bytes_transferred_sum", "kv_transfer_MB_per_s"),
                             ("num_preemptions_total", "preemptions_per_s")):
                if key in m:
                    pk = (port, key)
                    if pk in prev:
                        d = m[key] - prev[pk]
                        row[f"{out}/{s}"] = d / 1e6 if out.startswith("kv_") else d
                        if key == "generation_tokens_total":
                            gen += d
                    prev[pk] = m[key]
            if "spec_decode_num_drafts_total" in m:
                pd, pa = prev.get((port, "dr")), prev.get((port, "ac"))
                dr, ac = m["spec_decode_num_drafts_total"], m.get("spec_decode_num_accepted_tokens_total", 0)
                if pd is not None and dr - pd > 0:
                    row[f"spec_tokens_per_step/{s}"] = 1 + (ac - pa) / (dr - pd)
                prev[(port, "dr")], prev[(port, "ac")] = dr, ac
        row["in_flight/total"] = inflight
        if n > 0:
            row["gen_tokens_per_s/total"] = gen
        for g in rec.get("gpu") or []:
            i = int(g["idx"])
            row[f"gpu{i}/util_pct"] = g["util"]
            row[f"gpu{i}/power_w"] = g["power_w"]
        row["time_s"] = round(rec["t"] - t0, 2)
        keys.update(row)
        if log:
            run.log(row, step=n)
        n += 1
    return n, keys


def cmd_points(a):
    rows = list(csv.DictReader(open(os.path.join(HERE, "out", "points2.csv"))))
    steady = {}
    if os.path.exists(os.path.join(HERE, "out", "steady.csv")):
        for r in csv.DictReader(open(os.path.join(HERE, "out", "steady.csv"))):
            k = (r["exp"], r["cfg"], int(r["rep"]), r["wl"], float(r["rate"]))
            steady[k] = steady.get(k, True) and r["stationary"] == "1"
    sstat = {}
    if os.path.exists(os.path.join(HERE, "out", "steady.csv")):
        for r in csv.DictReader(open(os.path.join(HERE, "out", "steady.csv"))):
            k = (r["exp"], r["cfg"], int(r["rep"]), r["wl"], float(r["rate"]))
            s_ = SERVER.get(r["port"], r["port"])
            d = sstat.setdefault(k, {})
            d[f"steady/in_flight_mean/{s_}"] = round(float(r["mean_running"]) + float(r["mean_waiting"]), 1)
            d[f"steady/in_flight_slope_req_per_s/{s_}"] = float(r["slope_req_per_s"])
            d[f"steady/kv_cache_usage_max/{s_}"] = float(r["max_kv_usage"])
    pts = {}
    for r in rows:
        if a.exps and r["exp"] not in a.exps:
            continue
        pts.setdefault((r["exp"], r["cfg"], int(r["rep"]), r["wl"], float(r["rate"])), {})[r["scope"]] = r
    have = existing_ids()
    todo = sorted(pts.items())
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} points -> {ENTITY}/{PROJECT}; {len(have)} runs already in the project")
    done = skipped = 0
    for (exp, cfg, rep, wl, rate), sc in todo:
        rid = re.sub(r"[^A-Za-z0-9_-]", "p", f"pt_{exp}_{cfg}_{wl}_r{rate_s(rate)}_s{rep}")
        if rid in have and not a.update:
            skipped += 1
            continue
        al = sc["all"]
        pdir = os.path.join(ROOTS[exp], cfg, f"rep{rep}", f"{wl}_r{rate_s(rate)}")
        pd_ = CFG.get(cfg, {}).get("pd_disaggregation", False)
        e = EXP[exp]
        flags = flags_for(exp, cfg, rep, wl, rate, steady)
        machine = MACHINE.get((exp, rep), MACHINE.get(exp, "unknown"))
        done_f = os.path.join(pdir, "done")
        rid_file = os.path.join(ROOTS[exp], cfg, f"rep{rep}", "run_ids.txt")
        wshort, wdesc = WL[wl]
        config = dict(experiment=exp, experiment_desc=e["desc"], configuration=cfg, **CFG.get(cfg, {}),
                      workload=wshort, workload_desc=wdesc, nominal_rate_rps=rate, realised_rate_rps=fnum(al["realized_rate"]),
                      seed=rep, window_s=e["window_s"], steady_state_arrivals_s=e["steady_range_s"],
                      arrivals=e["arrivals_pd"] if pd_ else e.get("arrivals_colocated"),
                      request_timeout_s=120, slo_server="TTFT <= 2 s and mean TPOT <= 100 ms (MLPerf Llama-3.1-8B Server)",
                      slo_interactive="TTFT <= 0.5 s and mean TPOT <= 30 ms (MLPerf Interactive)",
                      model=MODEL, drafter=DRAFTER if CFG.get(cfg, {}).get("speculation") == "EAGLE-3" else None,
                      engine=ENGINE, hardware=HARDWARE, machine=machine, data_flags=flags,
                      measured_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(done_f))) if os.path.exists(done_f) else None,
                      engine_run_ids=open(rid_file).read().split() if os.path.exists(rid_file) else [],
                      data_dir=os.path.relpath(pdir, POD))
        name = f"{exp} | {cfg} | {wshort} {rate_s(rate)} req/s | seed {rep}"
        run = init(rid, name, group=f"{exp}/{wshort}", job_type=cfg, tags=[exp, cfg, wshort, f"seed{rep}"] + flags,
                   config=config, notes=f"{CFG.get(cfg, {}).get('method', cfg)}. Workload: {wshort} at {rate_s(rate)} req/s, seed {rep}.")
        if a.update:
            run.config.update(config, allow_val_change=True)
        summ = {}
        for scope, r in sc.items():
            for k, v in r.items():
                if k in METRIC and fnum(v) is not None:
                    summ[f"{'steady' if scope == 'ss' else 'all'}/{METRIC[k]}"] = fnum(v)
        ts = os.path.join(pdir, "ts.jsonl")
        nts = ts_history(run, ts)[0] if os.path.exists(ts) and rid not in have else 0
        summ.update(sstat.get((exp, cfg, rep, wl, rate), {}))
        if a.update and rid in have and os.path.exists(ts):
            # runs logged before define_metric(summary="none") carry the series' last values: blank them
            stale = ts_history(None, ts, log=False)[1]
        else:
            stale = set()
        run.summary.update(summ)
        for k in stale:
            try:
                del run.summary[k]
            except KeyError:
                pass
        run.finish()
        done += 1
        print(f"  [{done}] {name}{'  (+%d s time series)' % nts if nts else ''}", flush=True)
    print(f"uploaded {done}, skipped {skipped} existing")


def cmd_calib(a):
    cdir = os.path.join(POD, "calib")
    rows = [{k: fnum(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(cdir, "calib_table.csv")))]
    Ks, Cs = sorted({int(r["K"]) for r in rows}), sorted({int(r["C"]) for r in rows})
    get = {(int(r["K"]), int(r["C"])): r for r in rows}
    run = init("calib_closed_loop_draft_length", "calibration | closed loop, draft length K = 0..3 vs concurrency",
               group="calibration", job_type="calibration", tags=["calibration", "EAGLE-3"],
               config=dict(desc="One replica, closed loop at fixed concurrency C (C requests always in flight), long-answer "
                                "prompts, 256 output tokens; EAGLE-3 engine forced to a constant draft length K "
                                "(K=0 = speculation off). Used to choose the M3D schedule.",
                           concurrency=Cs, draft_lengths=Ks, model=MODEL, drafter=DRAFTER, engine=ENGINE, hardware=HARDWARE,
                           chosen_schedule="[[1,56,3],[57,80,2],[81,256,0]]"))
    for c in Cs:
        row = {"concurrency": c}
        for k in Ks:
            if (k, c) in get:
                row[f"tpot_median_ms/K{k}"] = get[(k, c)]["tpot_med_ms"]
                row[f"output_tokens_per_s/K{k}"] = get[(k, c)]["out_tok_per_s"]
        if (0, c) in get and (3, c) in get:
            row["speedup_K3_vs_K0"] = round(get[(0, c)]["tpot_med_ms"] / get[(3, c)]["tpot_med_ms"], 3)
        run.log(row)
    cols = list(rows[0])
    run.log({"calibration_table": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in rows])})
    run.finish()
    print("calibration run logged")


def cmd_profile(a):
    fn = os.path.join(HERE, "out", "profile.csv")
    rows = list(csv.DictReader(open(fn)))
    for r in rows:
        K, C = int(r["K"]), int(r["C"])
        run = init(f"prof_K{K}_C{C}", f"profile | draft length K={K} | concurrency {C}", group="profile", job_type="profile",
                   tags=["profile", f"K{K}"],
                   config=dict(desc="PyTorch profiler, 2 s capture of one replica under closed-loop load at concurrency C "
                                    "after 20 s warm-up; EAGLE-3 engine with constant draft length K (K=0 = off). "
                                    "GPU kernel time split into attention, dense matmul (GEMM) and other.",
                               K=K, concurrency=C, model=MODEL, drafter=DRAFTER, engine=ENGINE, hardware=HARDWARE))
        run.summary.update({k: fnum(v) for k, v in r.items() if k not in ("K", "C") and fnum(v) is not None})
        run.finish()
    run = init("prof_traces", "profile | raw PyTorch traces", group="profile", job_type="profile", tags=["profile"])
    art = wandb.Artifact("pytorch-profiler-traces", type="profile",
                         description="Chrome-trace JSON from vLLM's torch profiler (open in Perfetto / chrome://tracing)")
    root = os.path.join(POD, "supp", "prof")
    for f in glob.glob(os.path.join(root, "k*", "c*", "**", "*.json*"), recursive=True):
        art.add_file(f, name=os.path.relpath(f, root))
    run.log_artifact(art)
    run.log({"profile_table": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
    run.finish()
    print("profile runs logged:", len(rows))


def cmd_analysis(a):
    run = init("analysis_final", "analysis | tables, figures and data for the final report", group="analysis",
               job_type="analysis", tags=["analysis"],
               config=dict(desc="Post-review analysis (Final-2026-12-13/analysis2). Capacities are per seed; steady-state "
                                "metrics use arrivals inside the steady range; noise floor from identical-system pairs.",
                           metric_definitions=dict(
                               ttft="time from the scheduled arrival to the first streamed token (client side)",
                               tpot="per request: (last token time - first token time) / (output tokens - 1)",
                               interchunk_gap="time between consecutive streamed chunks of a request (a speculative chunk "
                                              "carries ~2.3 tokens, so gaps are not per-token)",
                               slo_attainment="share of scheduled requests that succeed AND meet both thresholds; "
                                              "failures count as misses",
                               capacity="highest tested rate with attainment >= 0.9, per seed; '<' / '>=' mark the grid edges")))
    for fn in sorted(glob.glob(os.path.join(HERE, "out", "*.csv"))):
        rows = list(csv.reader(open(fn)))
        if rows and len(rows) < 5000 and os.path.basename(fn) not in ("points2.csv",):
            run.log({f"table/{os.path.basename(fn)[:-4]}": wandb.Table(columns=rows[0], data=rows[1:])})
    for fn in sorted(glob.glob(os.path.join(HERE, "figs", "*.png"))):
        run.log({f"figure/{os.path.basename(fn)[:-4]}": wandb.Image(fn)})
    art = wandb.Artifact("final-analysis", type="analysis", description="tables (CSV), figures (PNG/PDF), verified literature numbers")
    art.add_dir(os.path.join(HERE, "out"), name="out")
    art.add_dir(os.path.join(HERE, "figs"), name="figs")
    for doc in ("lit_verified.md", "FINDINGS-v2.md"):
        if os.path.exists(os.path.join(HERE, doc)):
            art.add_file(os.path.join(HERE, doc), name=doc)
    run.log_artifact(art)
    rec = wandb.Artifact("per-request-records", type="dataset",
                         description="One row per scheduled request of every valid point (CSV.gz per experiment); "
                                     "columns documented in analysis2/export_requests.py")
    for f in sorted(glob.glob(os.path.join(HERE, "out", "requests_*.csv.gz"))):
        rec.add_file(f, name=os.path.basename(f))
    run.log_artifact(rec)
    code = wandb.Artifact("experiment-code", type="code", description="launchers, load generator, sweep/queue scripts, analysis")
    for sub in ("launch", "quick", "pilot_client"):
        for f in glob.glob(os.path.join(PILOT, sub, "*")):
            if os.path.isfile(f) and not f.endswith(".pyc"):
                code.add_file(f, name=f"{sub}/{os.path.basename(f)}")
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))) + [os.path.join(FINAL, "review", "lib.py")]:
        code.add_file(f, name=f"analysis/{os.path.basename(f)}")
    run.log_artifact(code)
    run.finish()
    print("analysis run logged")


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("points"); x.add_argument("exps", nargs="*"); x.add_argument("--update", action="store_true"); x.add_argument("--limit", type=int)
    s.add_parser("calib"); s.add_parser("profile"); s.add_parser("analysis")
    a = p.parse_args()
    {"points": cmd_points, "calib": cmd_calib, "profile": cmd_profile, "analysis": cmd_analysis}[a.cmd](a)


if __name__ == "__main__":
    main()
