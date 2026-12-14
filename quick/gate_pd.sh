#!/usr/bin/env bash
# quick/gate_pd.sh -- final-phase P/D gate with NixlConnector (2026-12-13).
#   A1  20 sequential greedy requests via the proxy; outputs compared with colocated M1
#   A2  decode-heavy 4 req/s and prefill-heavy 1.5 req/s, 60 s each, via the proxy (M2)
#   A3  A2 again with M4 (P/D + EAGLE-3)
# Pass: A1 all success and identical tokens (or explained), A2/A3 success >= 99%.
set -uo pipefail
. /workspace/final/podenv.sh
G="${GATE_ROOT:-/workspace/final/gate}"; mkdir -p "$G"
PR=/workspace/final/control/prompts
PC="python3 -m pilot_client"
TS=$(date +%H%M%S)
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$G/gate.log"; }

# ---- reference outputs: colocated M1, one replica on GPU0
RID="gate-m1ref-$TS"
if launch/serve_colocated.sh M1 0 8001 "$RID" replica-a >"$G/m1_launch.txt" 2>&1 &&
   launch/wait_ready.sh "$RID" 1800 >"$G/m1_ready.txt" 2>&1; then
  $PC smoke --base-url http://127.0.0.1:8001 --model qwen3-8b --prompts "$PR/decode.jsonl" \
    --greedy --n 20 --max-tokens 128 --request-timeout-s 120 --out "$G/ref_m1" >"$G/ref_m1.summary.json" 2>&1
  log "M1 reference done (exit $?)"
else
  log "M1 reference launch failed"
fi
launch/stop_all.sh "$RID" >/dev/null 2>&1; sleep 5

load_point() { # CFG WL MAXTOK RATE
  local cfg="$1" wl="$2" mt="$3" rate="$4" tag="${1}_a2_${2}_r${4}"
  $PC schedule --prompts "$PR/$wl.jsonl" \
    --classes "{\"$wl\": {\"weight\": 1, \"prompt_class\": \"$wl\", \"max_tokens\": $mt}}" \
    --rate "$rate" --window-s 60 --seed 4242 --allow-prompt-reuse --id-prefix g_ \
    --out "$G/$tag.sched.jsonl" >/dev/null || return 1
  for p in 8010 8020; do $PC scrape --url "http://127.0.0.1:$p/metrics" --out "$G/$tag.before_$p.json" >/dev/null 2>&1; done
  log "$tag start"
  $PC run --base-url http://127.0.0.1:8000 --model qwen3-8b --greedy --prompts "$PR/$wl.jsonl" \
    --schedule "$G/$tag.sched.jsonl" --window-s 60 --drain-s 90 --request-timeout-s 120 \
    --out "$G/$tag" >"$G/$tag.log" 2>&1
  for p in 8010 8020; do $PC scrape --url "http://127.0.0.1:$p/metrics" --out "$G/$tag.after_$p.json" >/dev/null 2>&1; done
  python3 - "$G/$tag.jsonl" <<'EOF' | tee -a "$G/gate.log"
import json, sys
rs = [json.loads(l) for l in open(sys.argv[1])]
ok = sum(r.get("status") == "success" for r in rs)
errs = {}
for r in rs:
    if r.get("status") != "success":
        k = (r.get("error_kind"), str(r.get("error_text"))[:80])
        errs[k] = errs.get(k, 0) + 1
print(f"  {sys.argv[1].split('/')[-1]}: {ok}/{len(rs)} success ({100*ok/max(1,len(rs)):.1f}%) errors={list(errs.items())[:3]}")
EOF
}

for CFG in M2 M4; do
  RID="gate-$(echo $CFG | tr A-Z a-z)-$TS"
  if ! launch/serve_pd_nixl.sh "$CFG" "$RID" >"$G/${CFG}_launch.txt" 2>&1; then
    log "$CFG launch FAILED"; tail -20 "$G/${CFG}_launch.txt" >>"$G/gate.log"
    launch/stop_all.sh "$RID" >/dev/null 2>&1; sleep 5; continue
  fi
  log "$CFG ready"
  $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts "$PR/decode.jsonl" \
    --greedy --n 20 --max-tokens 128 --request-timeout-s 120 --out "$G/${CFG}_a1" >"$G/${CFG}_a1.summary.json" 2>&1
  python3 - "$G/ref_m1.jsonl" "$G/${CFG}_a1.jsonl" <<'EOF' | tee -a "$G/gate.log"
import json, sys
def load(p):
    try:
        return {r["prompt_id"]: r for r in map(json.loads, open(p))}
    except FileNotFoundError:
        return {}
a, b = load(sys.argv[1]), load(sys.argv[2])
same = diff = 0; first = []
for k, rb in b.items():
    ra = a.get(k)
    if ra is None or rb.get("status") != "success": continue
    ta, tb = ra.get("output_token_ids") or [], rb.get("output_token_ids") or []
    if ta == tb: same += 1
    else:
        diff += 1
        first.append(next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb))))
ok = sum(r.get("status") == "success" for r in b.values())
print(f"  A1 {sys.argv[2].split('/')[-1]}: success {ok}/{len(b)}; identical to M1 {same}, differ {diff}, first divergence positions {first}")
EOF
  load_point "$CFG" decode 512 4
  load_point "$CFG" prefill 128 1.5
  grep -h -i -E "KV Transfer|xfer|nixl" /workspace/final-runs/"$RID"/decode.log 2>/dev/null | tail -8 >"$G/${CFG}_nixl_lines.txt"
  grep -h -i -E "ucx|transport|backend" /workspace/final-runs/"$RID"/prefill.log 2>/dev/null | head -8 >>"$G/${CFG}_nixl_lines.txt"
  launch/stop_all.sh "$RID" >"$G/${CFG}_stop.txt" 2>&1; sleep 5
  log "$CFG done"
done
log "gate finished"
