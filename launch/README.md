# Server launchers

Each script starts, checks or stops the vLLM servers for one run. Settings come from the file named
by `PILOT_COMMON_ENV` (`final.env` for the final results, see `experiments/podenv.sh`); each run
directory keeps a copy of that file and its SHA-256.

| File | What it does |
|---|---|
| `serve_colocated.sh` | Starts one co-located replica of B0, M1 or M3 on one GPU; called once per GPU. M3D and M5N are M3 with `PILOT_SPEC_JSON_OVERRIDE` set to their speculative config (for M3D, `experiments/m3d_spec.json`) |
| `serve_pd_nixl.sh` | Starts one prefill worker, one decode worker and the proxy for P/D over vLLM's NixlConnector |
| `wait_ready.sh` | Waits until every server of a run is ready and saves what each server actually resolved |
| `stop_all.sh` | Stops only the processes this run started |
| `_lib.sh` | Shared helpers, sourced by the scripts above |
| `common.env`, `final.env` | Every pinned version and server setting (`final.env` was used for the final results) |
| `final_c512.env`, `final_c1024.env` | Smaller chunk budgets (prepared; these runs did not complete) |
| `serve_pd.sh`, `runpod*.env` | Mooncake P/D and mid-point settings; not used for the final results |

Example (two co-located replicas, one per GPU):

```bash
export PILOT_COMMON_ENV=launch/final.env
launch/serve_colocated.sh B0 0 8001 run1
launch/serve_colocated.sh B0 1 8002 run1
launch/wait_ready.sh run1
# ... run the load generator ...
launch/stop_all.sh run1
```
