#!/usr/bin/env python3
"""quick/ts_sampler.py OUT PORTS INTERVAL_S STOPFILE -- 1 Hz time series of vLLM gauges + GPU state.

Writes one JSON line per sample: {"t": unix_s, "ports": {port: {metric: value}}, "gpu": [...]}.
Metrics are summed over label sets per port. Stops when STOPFILE exists. Stdlib only.
"""
import json, re, subprocess, sys, time, urllib.request, os
out, ports, iv, stop = sys.argv[1], sys.argv[2].split(","), float(sys.argv[3]), sys.argv[4]
WANT = re.compile(r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc|"
                  r"num_preemptions_total|spec_decode_num_accepted_tokens_total|spec_decode_num_drafts_total|"
                  r"spec_decode_num_draft_tokens_total|nixl_bytes_transferred_count|nixl_bytes_transferred_sum|"
                  r"nixl_xfer_time_seconds_sum|generation_tokens_total|prompt_tokens_total)(\{[^}]*\})? ([0-9.eE+-]+|NaN)$")
def scrape(port):
    try:
        txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2).read().decode()
    except Exception as e:
        return {"error": type(e).__name__}
    d = {}
    for line in txt.splitlines():
        m = WANT.match(line)
        if m and m.group(3) != "NaN":
            d[m.group(1)] = d.get(m.group(1), 0.0) + float(m.group(3))
    return d
def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw,clocks.sm",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3).stdout
        return [dict(zip(("idx", "util", "mem_mib", "power_w", "sm_mhz"), [float(x) for x in l.split(",")]))
                for l in r.strip().splitlines()]
    except Exception:
        return None
k = 0
with open(out, "a") as f:
    while not os.path.exists(stop):
        t0 = time.time()
        rec = {"t": round(t0, 3), "ports": {p: scrape(p) for p in ports}}
        if k % 2 == 0:
            rec["gpu"] = gpu()
        f.write(json.dumps(rec) + "\n"); f.flush()
        k += 1
        time.sleep(max(0.0, iv - (time.time() - t0)))
