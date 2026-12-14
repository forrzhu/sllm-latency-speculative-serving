while IFS= read -r -d "" kv; do case "$kv" in LD_LIBRARY_PATH=*|PATH=*|CUDA_*|VLLM_*|NVIDIA_*) export "$kv";; esac; done < /proc/1/environ
export HF_HOME=/root/hf PILOT_COMMON_ENV=launch/final.env
cd /workspace/pilot
