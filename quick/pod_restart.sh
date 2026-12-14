#!/usr/bin/env bash
# quick/pod_restart.sh -- bring a STOPPED-then-started pod back to the state the final runs used.
# Stop wipes the container disk (/root), so: remove the CUDA-13 torchcodec again, re-download the two
# pinned model repos into /root/hf (HF_HOME in /workspace/final/podenv.sh), and re-check the stack.
set -uo pipefail
OUT=/workspace/final/restart-$(date -u +%Y%m%d-%H%M).txt
{
  date -u +"start %FT%TZ"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  pip uninstall -y torchcodec 2>&1 | tail -1
  python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
  export HF_HOME=/root/hf; mkdir -p $HF_HOME/hub
  hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 >/dev/null 2>&1 &
  hf download RedHatAI/Qwen3-8B-speculator.eagle3 --revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4 >/dev/null 2>&1 &
  wait
  du -sh $HF_HOME/hub/* 2>/dev/null
  ls $HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/ $HF_HOME/hub/models--RedHatAI--Qwen3-8B-speculator.eagle3/snapshots/
  # the frozen-client point (E1 M3D seed 0, 7 req/s) is moved out of the results tree so it is rerun
  if [ -d /workspace/final/supp/E1/M3D/rep0/decode_r7 ]; then
    mkdir -p /workspace/final/supp/invalid
    mv /workspace/final/supp/E1/M3D/rep0/decode_r7 /workspace/final/supp/invalid/E1_M3D_rep0_decode_r7_client_froze
    echo "moved E1/M3D/rep0/decode_r7 -> supp/invalid/ (load client froze at 171 s)"
  fi
  df -h /workspace / | tail -2
  date -u +"end %FT%TZ"
} 2>&1 | tee "$OUT"
