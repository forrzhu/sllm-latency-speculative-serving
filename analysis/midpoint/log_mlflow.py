"""Log every midpoint load point as a local MLflow run (file store under ./mlruns; nothing is uploaded)."""
import csv, os
import mlflow
HERE = os.path.dirname(os.path.abspath(__file__))
mlflow.set_tracking_uri("sqlite:///" + os.path.join(HERE, "mlflow.db"))
mlflow.set_experiment("sllm-midpoint-2xA40")
for k, path in ((3, "agg/midpoint_results.csv"), (1, "agg-k1/midpoint_results.csv"), (5, "agg-k5/midpoint_results.csv")):
    for r in csv.DictReader(open(os.path.join(HERE, path))):
        with mlflow.start_run(run_name=f"{r['config']}-K{k if r['config'] in ('M3','M4') else 0}-{r['workload']}-{r['offered_rps']}"):
            mlflow.log_params({"config": r["config"], "workload": r["workload"], "offered_rps": r["offered_rps"],
                               "num_speculative_tokens": k if r["config"] in ("M3", "M4") else 0,
                               "model": "Qwen/Qwen3-8B@b968826", "drafter": "RedHatAI/Qwen3-8B-speculator.eagle3@08610ff",
                               "vllm": "0.32.0", "gpus": "2xA40"})
            for m in ("goodput_rps", "qual_frac", "ttft_p50", "ttft_p95", "tpot_mean", "tpot_p95", "gap_p99", "draft_accept_rate", "mean_accept_len"):
                if r.get(m) not in (None, ""):
                    mlflow.log_metric(m, float(r[m]))
for f in ("stats.txt", "profile_summary.txt", "fig_main.pdf", "fig_k.pdf"):
    pass
print("logged")
