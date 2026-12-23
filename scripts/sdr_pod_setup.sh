#!/bin/bash
# GPU host for the agent campaign on the real aviation records. Started as the pod's entry command
# with HF_TOKEN and REPO_ID set: fetches the code bundle, builds llama.cpp b9918 (CUDA), downloads
# the Qwen GGUF and checks it byte-for-byte (SHA-256, runs/gpu_provenance/sha.txt), serves one
# llama-server, runs scripts/sdr_campaign.py, uploads results every 15 min, stops the pod.
# Only the Qwen family is served: every arm of this campaign runs on it.
exec > /workspace/setup.log 2>&1
set -x
cd /workspace
RESULT_NAME=${RESULT_NAME:-sdr_agent_results}
mkdir -p /workspace/lh/runs/sdr_agent
apt-get update -qq && apt-get install -y -qq cmake git > /dev/null
pip install -q psutil==7.2.2 huggingface_hub cmake==3.31.6
cat > /workspace/upload.py <<'PY'
import os, subprocess, sys
from huggingface_hub import HfApi
name = os.environ.get("RESULT_NAME", "sdr_agent_results")
subprocess.run("tar czf /workspace/%s.tgz -C /workspace lh/runs/sdr_agent campaign.log setup.log $(cd /workspace && ls smoke.log srv_qwen.log 2>/dev/null)" % name, shell=True)
for i in range(5):
    try:
        HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="/workspace/" + name + ".tgz",
            path_in_repo="results/" + name + ".tgz", repo_id=os.environ["REPO_ID"], repo_type="dataset",
            commit_message=sys.argv[1] if len(sys.argv) > 1 else "progress")
        break
    except Exception as e:
        print("upload retry", e)
PY
fail() { echo "SETUP_FAILED: $1" > /workspace/campaign.log; python3 /workspace/upload.py failed; runpodctl stop pod $RUNPOD_POD_ID; exit 1; }
# fail fast on a host whose GPU is not usable from the container (seen: ggml_cuda_init "unknown error")
python3 -c "import torch,sys; torch.zeros(1).cuda(); sys.exit(0 if torch.cuda.is_available() else 1)" || fail "CUDA unavailable in container"
python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download
hf_hub_download(os.environ["REPO_ID"], "bundle/lh_sdr_pod.tgz", repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir="/workspace")
PY
rm -rf lh/agents lh/scripts && mkdir -p lh && tar xzf bundle/lh_sdr_pod.tgz --no-same-owner -C lh
# resume: a fresh host restores the last uploaded results (completed arms are skipped)
if [ ! -d lh/runs/sdr_agent/AALA ]; then
python3 - <<'PY'
import os, subprocess
from huggingface_hub import hf_hub_download
try:
    f = hf_hub_download(os.environ["REPO_ID"], "results/" + os.environ.get("RESULT_NAME", "sdr_agent_results") + ".tgz", repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir="/workspace/prev")
    subprocess.run(["tar", "xzf", f, "--no-same-owner", "-C", "/workspace", "lh/runs/sdr_agent"])
except Exception as e:
    print("no previous results", e)
PY
fi
CMK=$(python3 -c "import cmake,os; print(os.path.join(cmake.CMAKE_BIN_DIR, 'cmake'))")
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
if [ ! -x llama.cpp/build/bin/llama-server ]; then
  [ -d llama.cpp ] || git clone -q --depth 1 --branch b9918 https://github.com/ggml-org/llama.cpp
  rm -rf llama.cpp/build
  # pre-built UI assets of the same release (the server embeds them; building them needs npm)
  mkdir -p llama.cpp/tools/ui/dist
  curl -sL https://github.com/ggml-org/llama.cpp/releases/download/b9918/llama-b9918-ui.tar.gz | tar xz --no-same-owner --strip-components=1 -C llama.cpp/tools/ui/dist
  $CMK -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null
  $CMK --build llama.cpp/build --target llama-server -j 16 > /dev/null
fi
mkdir -p models lh/runs/sdr_agent
[ -f models/qwen.gguf ] || curl -sL -o models/qwen.gguf https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
P=lh/runs/sdr_agent/provenance.txt
(cd models && grep -E "qwen.gguf" /workspace/lh/runs/gpu_provenance/sha.txt | sha256sum -c -) > $P 2>&1 || { echo SHA_MISMATCH >> $P; }
llama.cpp/build/bin/llama-server --version >> $P 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> $P
S=llama.cpp/build/bin/llama-server
# Slots share the context: each request may use CTX/NP tokens. The default 32x131072 gives 4096 per
# slot, which a handful of arms overrun when manual_search returns the longest real manual rows
# (one operator's rows reach 9 KB); those arms are rerun with NP=12 CTX=393216, i.e. 32768 per slot.
NP=${NP:-32}; CTX=${CTX:-131072}
echo "llama-server -np $NP -c $CTX ($((CTX / NP)) tokens per slot)" >> $P
nohup $S -m models/qwen.gguf --port 8080 -ngl 99 -np $NP -c $CTX --host 127.0.0.1 > srv_qwen.log 2>&1 &
for i in $(seq 1 120); do curl -s localhost:8080/health | grep -q ok && break; sleep 5; done
curl -s localhost:8080/health | grep -q ok || fail "server not healthy"
grep -q SHA_MISMATCH $P && fail "gguf sha mismatch"
grep -q "no usable GPU" /workspace/srv_qwen.log && fail "llama-server running without GPU"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $P
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ] || fail "model not resident in GPU memory"
# smoke run on one real plant: the agent must read the real records end to end
cd /workspace/lh && python3 agents/longrun.py --world runs/sdr_agent_plants/AALA/world.json --episodes runs/sdr_agent_plants/AALA/episodes.jsonl --operator reflect --policy rcpost_decay --p-hat 0.2 --tau 1000 --feedback-noise 0.4 --limit 4 --probe-every 2 --probe-size 1 --endpoint http://127.0.0.1:8080 --out /workspace/smoke > /workspace/smoke.log 2>&1 || fail "smoke run"
cd /workspace
(while true; do sleep 900; python3 /workspace/upload.py progress; done) &
UP=$!
cd /workspace/lh && python3 scripts/sdr_campaign.py --jobs ${JOBS:-32} --tiers ${TIERS:-1,2,3,4} > /workspace/campaign.log 2>&1
echo CAMPAIGN_DONE >> /workspace/campaign.log
kill $UP
python3 /workspace/upload.py done
runpodctl stop pod $RUNPOD_POD_ID
