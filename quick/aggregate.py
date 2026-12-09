"""Aggregate quick/midpoint_sweep.sh results into one table (CSV + Markdown) and plots.

    python3 quick/aggregate.py <results_root> <out_dir>

For every <results_root>/mid-<CFG>-*/<workload>_r<rate>/ point, the records of all
client processes (one per replica) are pooled and passed to pilot_client.metrics.summarize
with n_gpu=2, so goodput G is per 2-GPU deployment. SLOs are PROVISIONAL midpoint values
(not calibrated on separate data). Spec-decode acceptance comes from the Prometheus
counter deltas of the workers (M3/M4 only).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pilot_client import metrics, promscrape  # noqa: E402

WINDOW_S, DRAIN_S, N_GPU = 60.0, 90.0, 2
SLO = {  # provisional, frozen before the first run of the midpoint sweep
    "prefill": {"ttft_s": 2.0, "tpot_s": 0.100},
    "decode": {"ttft_s": 1.0, "tpot_s": 0.050},
}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def spec_accept(point_dir):
    acc = draft = drafts = 0.0
    for before in glob.glob(os.path.join(point_dir, "metrics_before_*.json")):
        after = before.replace("metrics_before_", "metrics_after_")
        if not os.path.exists(after):
            continue
        d = promscrape.diff(json.load(open(before)), json.load(open(after)))
        for key, v in d.get("counters", {}).items():
            delta = v.get("delta") if isinstance(v, dict) else None
            if delta is None:
                continue
            if re.search(r"spec_decode_num_accepted_tokens_total(\{|$)", key):
                acc += delta
            elif re.search(r"spec_decode_num_draft_tokens_total(\{|$)", key):
                draft += delta
            elif re.search(r"spec_decode_num_drafts_total(\{|$)", key):
                drafts += delta
    if draft <= 0:
        return None, None
    return acc / draft, (1 + acc / drafts) if drafts > 0 else None


def main(root, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    for run in sorted(glob.glob(os.path.join(root, "mid-*"))):
        cfg = os.path.basename(run).split("-")[1]
        for pdir in sorted(glob.glob(os.path.join(run, "*_r*"))):
            m = re.match(r"(prefill|decode)_r([\d.]+)$", os.path.basename(pdir))
            if not m or not os.path.isdir(pdir):
                continue
            wl, rate = m.groups()
            recs = []
            for f in glob.glob(os.path.join(pdir, "rec_*.jsonl")):
                if f.endswith(".partial.jsonl"):
                    continue
                recs += read_jsonl(f)
            sched = []
            if not glob.glob(os.path.join(pdir, "rec_*.manifest.json")):
                continue  # point still running
            for f in glob.glob(os.path.join(pdir, "sched_*.jsonl")):
                sched += read_jsonl(f)
            if not recs:
                continue
            s = metrics.summarize(recs, {k: v for k, v in SLO.items() if k == wl},
                                  window_s=WINDOW_S, drain_s=DRAIN_S, n_gpu=N_GPU,
                                  schedule_rows=sched or None)
            acc_rate, mean_accept_len = spec_accept(pdir)
            outs = sorted(r.get("n_out") or 0 for r in recs if r.get("status") == "success")
            med_out = outs[len(outs) // 2] if outs else None
            c = s["by_class"].get(wl, {}) if "by_class" in s else {}
            rows.append({
                "config": cfg, "workload": wl, "offered_rps": float(rate),
                "n_scheduled": s["n_scheduled"], "n_success": s["n_success"],
                "n_qualified": s["n_qualified"],
                "qual_frac": round(s["qualification_fraction"] or 0, 3),
                "goodput_rps": round(s["G"], 3),
                "ttft_p50": s["ttft_arrival"]["p50"], "ttft_p95": s["ttft_arrival"]["p95"],
                "tpot_mean": s["tpot"]["mean"], "tpot_p95": s["tpot"]["p95"],
                "gap_p99": s["content_gap_pooled"]["p99"],
                "timeouts_or_fail": s["n_scheduled"] - s["n_success"],
                "draft_accept_rate": acc_rate, "mean_accept_len": mean_accept_len,
                "median_out_tokens": med_out,
            })
            json.dump(s, open(os.path.join(out, f"summary_{cfg}_{wl}_r{rate}.json"), "w"), indent=1)
    if not rows:
        print("no results found"); return
    rows.sort(key=lambda r: (r["workload"], r["config"], r["offered_rps"]))
    keys = list(rows[0])
    with open(os.path.join(out, "midpoint_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    def fmt(v, ms=False):
        if v is None:
            return "-"
        if ms:
            return f"{v * 1000:.0f}"
        return f"{v:.3g}" if isinstance(v, float) else str(v)

    md = ["| Workload | Config | Offered (req/s) | Goodput (req/s) | Qualified | TTFT p50 / p95 (ms) | TPOT mean / p95 (ms) | Draft acceptance |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['workload']} | {r['config']} | {fmt(r['offered_rps'])} | {fmt(r['goodput_rps'])} | "
                  f"{r['n_qualified']}/{r['n_scheduled']} | {fmt(r['ttft_p50'], 1)} / {fmt(r['ttft_p95'], 1)} | "
                  f"{fmt(r['tpot_mean'], 1)} / {fmt(r['tpot_p95'], 1)} | {fmt(r['draft_accept_rate'])} |")
    open(os.path.join(out, "midpoint_results.md"), "w").write("\n".join(md) + "\n")
    tl = [r"\begin{table}[h]\centering\small",
          r"\begin{tabular}{@{}llrrrrrrr@{}}\toprule",
          r"Workload & Config & Offered & Goodput & Qualified & TTFT p50 & TTFT p95 & TPOT mean & Accept. \\",
          r" & & (req/s) & (req/s) & & (ms) & (ms) & (ms) & rate \\\midrule"]
    prev = None
    for r in [x for x in rows if x["config"] != "M2"]:
        if prev is not None and r["workload"] != prev:
            tl.append(r"\midrule")
        prev = r["workload"]
        tl.append(f"{r['workload']} & {r['config']} & {fmt(r['offered_rps'])} & {fmt(r['goodput_rps'])} & "
                  f"{r['n_qualified']}/{r['n_scheduled']} & {fmt(r['ttft_p50'], 1)} & {fmt(r['ttft_p95'], 1)} & "
                  f"{fmt(r['tpot_mean'], 1)} & {fmt(r['draft_accept_rate'])} \\\\")
    tl += [r"\bottomrule\end{tabular}",
           r"\caption{First controlled comparison on 2$\times$A40 (one repetition, provisional SLOs). "
           r"Goodput counts requests meeting both TTFT and TPOT objectives per second of window plus drain, for the whole 2-GPU deployment. "
           r"Acceptance rate: accepted / proposed draft tokens (M3 only).}\label{tab:res}\end{table}"]
    open(os.path.join(out, "results_table.tex"), "w").write("\n".join(tl) + "\n")
    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; skipped plots"); return
    colors = {"B0": "#7f7f7f", "M1": "#1f77b4", "M2": "#2ca02c", "M3": "#d62728", "M4": "#9467bd"}
    for wl in ("prefill", "decode"):
        sub = [r for r in rows if r["workload"] == wl and r["config"] != "M2"]
        if not sub:
            continue
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
        for cfg in sorted({r["config"] for r in sub}):
            pts = [r for r in sub if r["config"] == cfg]
            x = [r["offered_rps"] for r in pts]
            kw = dict(marker="o", label=cfg, color=colors.get(cfg))
            ax[0].plot(x, [r["goodput_rps"] for r in pts], **kw)
            ax[1].plot(x, [(r["ttft_p95"] or float("nan")) * 1000 for r in pts], **kw)
            ax[2].plot(x, [(r["tpot_mean"] or float("nan")) * 1000 for r in pts], **kw)
        for a, t in zip(ax, ("Goodput (req/s)", "TTFT p95 (ms)", "TPOT mean (ms)")):
            a.set_xlabel("Offered load (req/s, 2 GPUs)"); a.set_title(t, fontsize=10); a.grid(alpha=.3)
        ax[1].axhline(SLO[wl]["ttft_s"] * 1000, ls="--", c="k", lw=.8)
        ax[1].set_yscale("log")
        ax[2].axhline(SLO[wl]["tpot_s"] * 1000, ls="--", c="k", lw=.8)
        ax[0].legend(fontsize=8)
        fig.suptitle(f"{wl}-heavy workload (preliminary, 1 repetition)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"midpoint_{wl}.png"), dpi=200)
        fig.savefig(os.path.join(out, f"midpoint_{wl}.pdf"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
