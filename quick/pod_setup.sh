#!/usr/bin/env bash
# quick/pod_setup.sh -- one-time pod checks + pinned model download for the midpoint sweep.
# Run on the pod from /workspace/pilot. Downloads only the two pinned repos.
set -uo pipefail
export HF_HOME="${HF_HOME:-/workspace/hf}"
mkdir -p /workspace/midpoint "$HF_HOME/hub"
{
  date -u +"start %Y-%m-%dT%H:%M:%SZ"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  nvidia-smi topo -m
  python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
  ls /sys/class/infiniband 2>/dev/null || echo "no /sys/class/infiniband (tcp transport)"
  free -g | head -2; nproc
} 2>&1 | tee /workspace/midpoint/pod_env.txt
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 >/workspace/midpoint/dl_target.log 2>&1 &
hf download RedHatAI/Qwen3-8B-speculator.eagle3 --revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4 >/workspace/midpoint/dl_draft.log 2>&1 &
wait
tail -2 /workspace/midpoint/dl_target.log /workspace/midpoint/dl_draft.log
du -sh "$HF_HOME/hub"/* 2>/dev/null
