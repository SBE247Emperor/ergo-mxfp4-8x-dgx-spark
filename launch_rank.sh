#!/bin/sh
# Generic single-rank launcher for Amazon Ergo 1.1T MXFP4 + DSpark on 8x NVIDIA DGX Spark (GB10 / SM121).
# Supports PROFILE=stock (zero patches) and PROFILE=r22-fp8|r22-full|r16|r21 (mounts external Lightfoundry/dgx8-ergo).
# Uses vLLM native multi-node (--distributed-executor-backend mp, no Ray) + UMA memory fence.
# Usage: ./launch_rank.sh start|stop|status
set -eu

ACT=${1:-}
PROFILE=${PROFILE:-r22-fp8}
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
DGX8_ERGO_DIR=${DGX8_ERGO_DIR:-$HOME/dgx8-ergo}

ENABLE_DSPARK=${ENABLE_DSPARK:-1}
USE_RUST_FRONTEND=${USE_RUST_FRONTEND:-1}
MEM_START_GIB=${MEM_START_GIB:-100}
FENCE_FLOOR_MIB=${FENCE_FLOOR_MIB:-4096}
KV_CACHE_BYTES=${KV_CACHE_BYTES:-10750000000}
EXTRA_ARGS=${EXTRA_ARGS:-}

mem_gib() { awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo; }
mkdir -p "$STATE_DIR"

case "$ACT" in
start)
  # Release stale safetensors page cache before loading weights into unified memory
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

  if [ "$PROFILE" = r22-fp8 ] || [ "$PROFILE" = r22-full ] || [ "$PROFILE" = r16 ] || [ "$PROFILE" = r21 ]; then
    [ -f "$DGX8_ERGO_DIR/patches/vllm/models/ergo/model.py" ] || { echo "DGX8_ERGO_MISSING $DGX8_ERGO_DIR"; exit 2; }
    [ -f "$DGX8_ERGO_DIR/patches/ergo_opt/sitecustomize.py" ] || { echo "DGX8_OPT_MISSING $DGX8_ERGO_DIR"; exit 2; }
    [ -f "$DSPARK_DIR/config.json" ] || { echo "DSPARK_MISSING $DSPARK_DIR"; exit 2; }
    mkdir -p "$STATE_DIR/cache" "$STATE_DIR/live"
    [ -f "$STATE_DIR/live/verify_cap_live.json" ] || cp "$DGX8_ERGO_DIR/configs/verify_cap_live.json" "$STATE_DIR/live/"
    [ -f "$STATE_DIR/live/expert_hotrep_32_v2.pt" ] || cp "$DGX8_ERGO_DIR/configs/hotrep/"*.pt "$STATE_DIR/live/"
    [ -f "$STATE_DIR/live/expert_hotrep_40_v2.pt" ] || cp "$DGX8_ERGO_DIR/configs/hotrep/"*.pt "$STATE_DIR/live/"

    R22_CTX=${MAX_MODEL_LEN:-1048576}
    R22_UTIL=${GPU_MEM_UTIL:-0.85}
    R22_BTOK=${MAX_BATCHED_TOKENS:-8192}
    if [ "$PROFILE" = r16 ]; then
      R22_SEQS=${MAX_NUM_SEQS:-8}
      R22_K=${NUM_SPEC_TOKENS:-4}
      HOTREP_FILE=${HOTREP_TABLE:-expert_hotrep_40_v2.pt}
      DRAFT_QUANT=fp8_per_channel
    elif [ "$PROFILE" = r21 ]; then
      R22_SEQS=${MAX_NUM_SEQS:-8}
      R22_K=${NUM_SPEC_TOKENS:-5}
      HOTREP_FILE=${HOTREP_TABLE:-expert_hotrep_32_v2.pt}
      DRAFT_QUANT=nvfp4_weight_only
    else
      R22_SEQS=${MAX_NUM_SEQS:-12}
      R22_K=${NUM_SPEC_TOKENS:-5}
      HOTREP_FILE=${HOTREP_TABLE:-expert_hotrep_32_v2.pt}
      DRAFT_QUANT=fp8_per_channel
    fi
    if [ "$PROFILE" = r22-fp8 ]; then
      QCFG='{"targets":{"*.attention.wqkv":"fp8_per_channel","*.up":"fp8_per_channel","*.down":"fp8_per_channel"}}'
    else
      QCFG='{"targets":{"*.attention.wqkv":"fp8_per_channel","*.attention.wo":"nvfp4_weight_only","*.up":"fp8_per_channel","*.down":"fp8_per_channel","*.shared_*":"nvfp4_weight_only"}}'
    fi

    set --
    if [ "$NODE_RANK" = 0 ]; then
      set -- "$@" --host 127.0.0.1 --port "$PORT"
    else
      set -- "$@" --headless
    fi
    set -- "$@" \
      --tensor-parallel-size 8 --nnodes 8 --node-rank "$NODE_RANK" \
      --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
      --distributed-executor-backend mp --enable-expert-parallel --all2all-backend allgather_reducescatter \
      --moe-backend humming --attention-backend FLASHINFER --enable-prefix-caching --async-scheduling \
      --max-model-len "$R22_CTX" --max-num-seqs "$R22_SEQS" --max-num-batched-tokens "$R22_BTOK" \
      --gpu-memory-utilization "$R22_UTIL" --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
      --override-generation-config '{"max_new_tokens": 32768}' \
      --quantization-config "$QCFG" \
      --tool-call-parser ergo --reasoning-parser ergo --tool-strict-level function --enable-auto-tool-choice \
      --draft-kv-pool --speculative-config "{\"method\":\"dspark\",\"model\":\"/models/ergo-dspark\",\"num_speculative_tokens\":$R22_K,\"attention_backend\":\"FLASH_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"quantization\":\"$DRAFT_QUANT\"}"

    # shellcheck disable=SC2086
    docker run -d --name "$CONTAINER_NAME" --restart no --network host --ipc host --shm-size 10gb --gpus all \
      --memory 112g --memory-swap 118g --cap-add IPC_LOCK \
      --device /dev/infiniband --ulimit memlock=-1:-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 --ulimit core=0 \
      -v "$MODEL_DIR:/models/ergo:ro" -v "$DSPARK_DIR:/models/ergo-dspark:ro" -v "$STATE_DIR/cache:/root/.cache" \
      -v "$DGX8_ERGO_DIR/patches/vllm/models/ergo/model.py:/usr/local/lib/python3.14/dist-packages/vllm/models/ergo/model.py:ro" \
      -v "$DGX8_ERGO_DIR/patches/ergo_opt:/var/tmp/ergo-patches/opt-v1:ro" \
      -v "$STATE_DIR/live:/var/tmp/ergo-patches/live" \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e PYTHONUNBUFFERED=1 \
      -e VLLM_HOST_IP="$NODE_IP" -e VLLM_USE_RUST_FRONTEND="$USE_RUST_FRONTEND" \
      -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
      -e VLLM_ALLREDUCE_USE_SYMM_MEM=0 -e TORCH_CUDA_ARCH_LIST=12.1a -e CUTE_DSL_ARCH=sm_121a \
      -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e PYTHONPATH=/var/tmp/ergo-patches/opt-v1 \
      -e VLLM_HUMMING_MOE_GEMM_TYPE=grouped \
      -e 'VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32}' \
      -e ERGO_MERGE_SHARED_ROUTED_AR=1 -e ERGO_PARALLEL_SHARED_STREAM=1 -e ERGO_PARALLEL_SHARED_MAX_M=128 \
      -e ERGO_ROCE_AR=1 -e ERGO_ROCE_MAX_SIZE=4MB -e ERGO_ROCE_AG=1 -e ERGO_FAST_FINALIZE=1 -e ERGO_NO_MXFP8_EMUL=0 \
      -e ERGO_STATIC_HOTREP="/var/tmp/ergo-patches/live/$HOTREP_FILE" -e ERGO_LOGICAL_ROUTER=1 \
      -e ERGO_DSPARK_FAST=1 -e ERGO_DRAFT_HEAD_FP8=1 -e ERGO_TARGET_HEAD_FP8=1 \
      -e ERGO_DSPARK_TOPK=512 -e ERGO_DSPARK_FUSED_TOPK=1 \
      -e ERGO_VERIFY_CAP=conf:0.11 -e ERGO_VERIFY_CAP_MIN=1 -e ERGO_VERIFY_ALPHA=0.0 \
      -e ERGO_VERIFY_CAP_FILE=/var/tmp/ergo-patches/live/verify_cap_live.json \
      -e ERGO_VERIFY_CAP_STATS=/var/tmp/ergo-patches/live/verify_cap_stats.json \
      -e B12X_ROCE_CACHE_DIR=/root/.cache/b12x-roce -e B12X_COMPILE_CACHE_DIR=/root/.cache/b12x-compile \
      -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_HCA="$NCCL_IB_HCA" -e NCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX" \
      -e NCCL_SOCKET_IFNAME="$CX7_IF_A" -e GLOO_SOCKET_IFNAME="$CX7_IF_A" -e NCCL_CROSS_NIC=1 \
      -e NCCL_MAX_NCHANNELS=8 -e NCCL_CUMEM_ENABLE=0 -e NCCL_NVLS_ENABLE=0 -e NCCL_DEBUG=WARN \
      "$IMAGE" /models/ergo --served-model-name ergo "$@" $EXTRA_ARGS > "$STATE_DIR/container.id"
  else
    NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-8}
    GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.74}
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
    MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
    MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-2048}
    ATTN_BACKEND=${ATTN_BACKEND:-FLASH_ATTN}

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
