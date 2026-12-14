#!/usr/bin/env python3
"""Independent extraction of per-request facts from the raw records (review, 2026-12-13).

Does NOT import the project's pilot_client; every quantity is recomputed from the raw
SSE events so the project's metric code can be cross-checked.

Usage: extract.py MAIN_ROOT OUT.pkl
"""
import glob
import json
import os
import pickle
import re
import sys

ROOT, OUT = sys.argv[1], sys.argv[2]
CHOICE = ("content", "role_only", "empty")


def metric_val(path, names):
    """Sum of the named gauges in a scraped-metrics JSON (keys contain the metric name)."""
    try:
        d = json.load(open(path))
    except Exception:
        return None
    s = d.get("samples") or d.get("counters") or {}
    tot, hit = 0.0, False
    for k, v in s.items():
        if any(k.startswith(n + "{") or k == n for n in names):
            tot += float(v)
            hit = True
    return tot if hit else None


rows = []
points = []
for pd in sorted(glob.glob(f"{ROOT}/*/rep*/*_r*")):
    m = re.search(r"/([^/]+)/(rep\d+[^/]*)/(prefill|decode|trace)_r([\d.]+)$", pd)
    if not m:
        continue
    cfg, repdir, wl, rate = m.group(1), m.group(2), m.group(3), float(m.group(4))
    contaminated = "contaminated" in repdir
    rep = int(re.match(r"rep(\d+)", repdir).group(1))
    pt = {"cfg": cfg, "rep": rep, "repdir": repdir, "wl": wl, "rate": rate, "dir": pd,
          "done": os.path.exists(f"{pd}/done"), "contaminated": contaminated}
    # schedules
    sched = {}
    for sp in sorted(glob.glob(f"{pd}/sched_[0-9]*.jsonl")):
        port = re.search(r"sched_(\d+)\.jsonl$", sp).group(1)
        with open(sp) as f:
            sched[port] = [json.loads(l) for l in f if l.strip()]
    pt["n_sched"] = sum(len(v) for v in sched.values())
    pt["sched"] = {p: [(r["arrival_s"], r["prompt_id"], r.get("max_tokens")) for r in v] for p, v in sched.items()}
    # start state
    ss = f"{pd}/start_state.txt"
    pt["start_state"] = open(ss).read().strip() if os.path.exists(ss) else None
    busy_before = {}
    for mb in sorted(glob.glob(f"{pd}/metrics_before_*.json")):
        port = re.search(r"_(\d+)\.json$", mb).group(1)
        busy_before[port] = metric_val(mb, ["vllm:num_requests_running", "vllm:num_requests_waiting"])
    pt["busy_before"] = busy_before
    # manifests
    mans = {}
    for mp in sorted(glob.glob(f"{pd}/rec_*.manifest.json")):
        port = re.search(r"rec_(\d+)\.manifest", mp).group(1)
        d = json.load(open(mp))
        mans[port] = {"status_counts": d.get("status_counts"), "max_lag_s": d.get("max_lag_s"),
                      "loop_lag": d.get("event_loop_lag"), "start_wall": d.get("start_wall_time"),
                      "api": d.get("config", {}).get("api"), "payload": d.get("config", {}).get("payload_template"),
                      "t_all_terminal": d.get("t_all_requests_terminal_s")}
    pt["manifests"] = mans
    n_rec = 0
    for rp in sorted(glob.glob(f"{pd}/rec_*.jsonl")):
        if rp.endswith(".partial.jsonl"):
            continue
        port = re.search(r"rec_(\d+)\.jsonl$", rp).group(1)
        with open(rp) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                n_rec += 1
                evs = r.get("events", [])
                # token-bearing events (server-reported count >= 1)
                tok = [(e["t"], e.get("n_tokens") or 0, e.get("read")) for e in evs
                       if e.get("kind") in CHOICE and (e.get("n_tokens") or 0) > 0]
                # every choices-bearing message (the "native" view the project analysis uses)
                nat = [e["t"] for e in evs if e.get("kind") in CHOICE]
                sm = r.get("server_metrics") or {}
                sd = sm.get("speculative_decoding") or {}
                rows.append({
                    "cfg": cfg, "rep": rep, "wl": wl, "rate": rate, "port": port, "contaminated": contaminated,
                    "request_id": r.get("request_id"), "prompt_id": r.get("prompt_id"),
                    "a": r.get("a"), "s": r.get("s"), "lag": r.get("lag"), "status": r.get("status"),
                    "n_out": r.get("n_out"), "n_out_source": r.get("n_out_source"),
                    "prompt_tokens": r.get("prompt_tokens"), "max_tokens": r.get("max_tokens_requested"),
                    "finish_reason": r.get("finish_reason"), "t_finish": r.get("t_finish"),
                    "t_done": r.get("t_done"), "t_end": r.get("t_end"), "tail_cut": r.get("tail_cut_at_drain"),
                    "tok_t": [t for t, _, _ in tok], "tok_n": [n for _, n, _ in tok],
                    "tok_read": [rd for _, _, rd in tok], "nat_t": nat,
                    "srv_ttft_ms": sm.get("time_to_first_token_ms"), "srv_queue_ms": sm.get("queue_time_ms"),
                    "srv_gen_ms": sm.get("generation_time_ms"), "srv_itl_ms": sm.get("mean_itl_ms"),
                    "sd_steps": sd.get("num_spec_steps"), "sd_acc": sd.get("num_accepted_draft_tokens"),
                    "sd_draft": sd.get("num_draft_tokens"), "sd_k": sd.get("num_spec_tokens"),
                    "sd_per_step_drafted": sd.get("per_step_drafted"),
                    "error_kind": r.get("error_kind"), "http_status": r.get("http_status"),
                    "out_head": (r.get("output_text") or "")[:160],
                    "out_len_chars": len(r.get("output_text") or ""),
                })
    pt["n_rec"] = n_rec
    points.append(pt)

with open(OUT, "wb") as f:
    pickle.dump({"points": points, "rows": rows}, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"points {len(points)} (done {sum(p['done'] for p in points)}, contaminated {sum(p['contaminated'] for p in points)}), requests {len(rows)}")
