#!/bin/sh
# Generic single-rank launcher for Amazon Ergo 1.1T MXFP4 + DSpark on 8x NVIDIA DGX Spark (GB10 / SM121).
# Uses vLLM native multi-node (--distributed-executor-backend mp, no Ray) + UMA memory fence.
# Usage: ./launch_rank.sh start|stop|status
set -eu

ACT=${1:-}
IMAGE=${IMAGE:-vllm/vllm-openai:amazon-fmr-ergo-arm64}
CONTAINER_NAME=${CONTAINER_NAME:-ergo-tp8}
STATE_DIR=${STATE_DIR:-$HOME/ergo-tp8}
PORT=${PORT:-8399}

NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-192.168.100.101}
MASTER_PORT=${MASTER_PORT:-29531}
NODE_IP=${NODE_IP:-$MASTER_ADDR}

CX7_IF_A=${CX7_IF_A:-enp1s0f0np0}
CX7_IF_B=${CX7_IF_B:-enP2p1s0f0np0}
NCCL_IB_HCA=${NCCL_IB_HCA:-rocep1s0f0,roceP2p1s0f0}
NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}

MODEL_DIR=${MODEL_DIR:-/models/ergo_mxfp4}
DSPARK_DIR=${DSPARK_DIR:-/models/ergo_dspark}

ENABLE_DSPARK=${ENABLE_DSPARK:-1}
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-8}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.74}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-2048}
ATTN_BACKEND=${ATTN_BACKEND:-FLASH_ATTN}
USE_RUST_FRONTEND=${USE_RUST_FRONTEND:-1}
MEM_START_GIB=${MEM_START_GIB:-100}
FENCE_FLOOR_MIB=${FENCE_FLOOR_MIB:-4096}
EXTRA_ARGS=${EXTRA_ARGS:-}

mem_gib() { awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo; }
mkdir -p "$STATE_DIR"

case "$ACT" in
start)
  # Release stale safetensors page cache before loading ~75.7 GiB into unified memory
  python3 -I - "$MODEL_DIR" "$DSPARK_DIR" <<'PY'
import os, sys
from pathlib import Path
for root in sys.argv[1:]:
    p = Path(root)
    if p.is_dir():
        for f in p.glob("*.safetensors"):
            with f.open("rb") as h:
                os.posix_fadvise(h.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
  avail=$(mem_gib)
  [ "$avail" -ge "$MEM_START_GIB" ] || { echo "LOW_MEM avail_gib=$avail need=$MEM_START_GIB"; exit 5; }
  rm -f "$STATE_DIR/STOP"

  set --
  if [ "$NODE_RANK" = 0 ]; then
    set -- "$@" --host 127.0.0.1 --port "$PORT"
  else
    set -- "$@" --headless
  fi
  set -- "$@" \
    --tensor-parallel-size 8 --nnodes 8 --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    --distributed-executor-backend mp --enable-expert-parallel --disable-custom-all-reduce \
    --attention-backend "$ATTN_BACKEND" \
    --kv-cache-dtype auto \
    --enable-ep-weight-filter --enable-batch-sharded-sampling \
    --tool-call-parser ergo --reasoning-parser ergo --tool-strict-level function --enable-auto-tool-choice \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" --gpu-memory-utilization "$GPU_MEM_UTIL"

  if [ "$ENABLE_DSPARK" = 1 ]; then
    [ -f "$DSPARK_DIR/config.json" ] || { echo "DSPARK_MISSING $DSPARK_DIR"; exit 2; }
    set -- "$@" --draft-kv-pool --speculative-config "{\"method\":\"dspark\",\"model\":\"/models/ergo-dspark\",\"num_speculative_tokens\":$NUM_SPEC_TOKENS,\"attention_backend\":\"$ATTN_BACKEND\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false}"
    # shellcheck disable=SC2086
    docker run -d --name "$CONTAINER_NAME" --restart no --network host --ipc host --gpus all \
      --device /dev/infiniband --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
      -v "$MODEL_DIR:/models/ergo:ro" -v "$DSPARK_DIR:/models/ergo-dspark:ro" \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
      -e VLLM_HOST_IP="$NODE_IP" -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
      -e VLLM_USE_RUST_FRONTEND="$USE_RUST_FRONTEND" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$NCCL_IB_HCA" -e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX" \
      -e NCCL_IB_TC=106 -e NCCL_SOCKET_IFNAME="$CX7_IF_A,$CX7_IF_B" -e GLOO_SOCKET_IFNAME="$CX7_IF_A" \
      -e NCCL_CROSS_NIC=1 -e NCCL_IB_QPS_PER_CONNECTION=1 -e NCCL_CUMEM_ENABLE=0 \
      -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_DEBUG=WARN \
      "$IMAGE" /models/ergo --served-model-name ergo "$@" $EXTRA_ARGS > "$STATE_DIR/container.id"
  else
    # shellcheck disable=SC2086
    docker run -d --name "$CONTAINER_NAME" --restart no --network host --ipc host --gpus all \
      --device /dev/infiniband --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
      -v "$MODEL_DIR:/models/ergo:ro" \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
      -e VLLM_HOST_IP="$NODE_IP" -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
      -e VLLM_USE_RUST_FRONTEND="$USE_RUST_FRONTEND" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$NCCL_IB_HCA" -e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX" \
      -e NCCL_IB_TC=106 -e NCCL_SOCKET_IFNAME="$CX7_IF_A,$CX7_IF_B" -e GLOO_SOCKET_IFNAME="$CX7_IF_A" \
      -e NCCL_CROSS_NIC=1 -e NCCL_IB_QPS_PER_CONNECTION=1 -e NCCL_CUMEM_ENABLE=0 \
      -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_DEBUG=WARN \
      "$IMAGE" /models/ergo --served-model-name ergo "$@" $EXTRA_ARGS > "$STATE_DIR/container.id"
  fi

  # Background UMA safety fence: kill container if MemAvailable stays < FENCE_FLOOR_MIB for 6s
  setsid nohup sh "$0" fence > "$STATE_DIR/fence.log" 2>&1 < /dev/null &
  docker ps -a --filter "name=^/$CONTAINER_NAME$" --format '{{.Names}} {{.Status}}'
  ;;
fence)
  low=0
  while [ -n "$(docker ps -q --filter "name=^/$CONTAINER_NAME$")" ]; do
    a=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
    if [ "$a" -lt "$FENCE_FLOOR_MIB" ]; then low=$((low+1)); else low=0; fi
    if [ "$low" -ge 3 ] || [ -e "$STATE_DIR/STOP" ]; then
      echo "$(date -u +%FT%TZ) FENCE kill avail_mib=$a"
      docker kill "$CONTAINER_NAME" || true
      exit 1
    fi
    sleep 2
  done
  ;;
stop)
  touch "$STATE_DIR/STOP"
  docker stop -t 20 "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  echo "STOPPED avail_gib=$(mem_gib)"
  ;;
status)
  docker ps -a --filter "name=^/$CONTAINER_NAME$" --format '{{.Names}} {{.Status}}'
  echo "avail_gib=$(mem_gib)"
  ;;
*)
  echo "Usage: $0 start|stop|status" >&2
  exit 64
  ;;
esac
