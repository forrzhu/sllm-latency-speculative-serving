#!/usr/bin/env python3
"""Export one row per scheduled request (all valid points) to out/requests_<exp>.csv.gz.

Columns
  exp, cfg, seed, workload, nominal_rate     identify the load point (see wandb run config)
  server            client-side target: 8001/8002 = replica 1/2; 8000 = P/D proxy
  request_id, prompt_id
  arrival_s         scheduled arrival, seconds from the start of the arrival window
  dispatch_lag_ms   actual send time minus scheduled arrival
  in_steady_range   arrival inside the steady-state range used by the analysis
  status, error_kind, http_status, finish_reason
  ok                success and stream not cut at the drain deadline (failures count as SLO misses)
  prompt_tokens, output_tokens, max_tokens
  ttft_ms           first token time minus scheduled arrival (client clock)
  tpot_ms           (last token - first token) / (output_tokens - 1)
  e2e_s             last token time minus scheduled arrival
  chunks            streamed chunks after merging events delivered in the same network read
  longest_gap_ms    longest gap between consecutive chunks
  tokens_per_chunk  output tokens / chunks (about 1 without speculation)
  srv_ttft_ms, srv_queue_ms, srv_itl_ms   vLLM's own per-request timing (from server metrics)
  spec_steps, spec_accepted, spec_drafted, spec_k   speculative-decoding counters (if speculating)
  meets_server, meets_interactive   both SLO thresholds met (2 s/100 ms; 0.5 s/30 ms)
"""
import csv, gzip, os, sys
from common import load, EXPS, qualifies

COLS = ["exp", "cfg", "seed", "workload", "nominal_rate", "server", "request_id", "prompt_id", "arrival_s", "dispatch_lag_ms",
        "in_steady_range", "status", "error_kind", "http_status", "finish_reason", "ok", "prompt_tokens", "output_tokens",
        "max_tokens", "ttft_ms", "tpot_ms", "e2e_s", "chunks", "longest_gap_ms", "tokens_per_chunk", "srv_ttft_ms",
        "srv_queue_ms", "srv_itl_ms", "spec_steps", "spec_accepted", "spec_drafted", "spec_k", "meets_server", "meets_interactive"]


def r3(x, k=3):
    return None if x is None else round(x, k)


def main(exps):
    for e in exps:
        pts, rows = load([e])
        if not rows:
            continue
        lo, hi = EXPS[e][2]
        fn = os.path.join("out", f"requests_{e}.csv.gz")
        with gzip.open(fn, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            for r in rows:
                d = r["d"]
                chunks = len(d["gaps"]) + 1 if r["tok_t"] else 0
                w.writerow([e, r["cfg"], r["rep"], r["wl"], r["rate"], r["port"], r["request_id"], r["prompt_id"], r3(r["a"]),
                            r3((r["lag"] or 0) * 1000) if r.get("lag") is not None else None,
                            int(r["a"] is not None and lo <= r["a"] < hi), r["status"], r.get("error_kind"), r.get("http_status"),
                            r.get("finish_reason"), int(d["ok"]), r.get("prompt_tokens"), r["n_out"], r.get("max_tokens"),
                            r3(d["ttft"] * 1000 if d["ttft"] is not None else None, 2), r3(d["tpot"] * 1000 if d["tpot"] is not None else None, 3),
                            r3(d["e2e"]), chunks, r3(max(d["gaps"]) * 1000, 2) if d["gaps"] else None,
                            r3(r["n_out"] / chunks) if chunks and isinstance(r["n_out"], int) else None,
                            r3(r.get("srv_ttft_ms"), 2), r3(r.get("srv_queue_ms"), 3), r3(r.get("srv_itl_ms"), 3),
                            r.get("sd_steps"), r.get("sd_acc"), r.get("sd_draft"), r.get("sd_k"),
                            int(qualifies(r, "server")), int(qualifies(r, "interactive"))])
        print(fn, len(rows), "requests,", round(os.path.getsize(fn) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1:] or list(EXPS))
