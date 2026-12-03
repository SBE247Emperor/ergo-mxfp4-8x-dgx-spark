# Amazon Ergo 1.1T MXFP4 + DSpark on 8× NVIDIA DGX Spark (GB10 / SM121)

Verified, reproducible recipe for serving the official **626 GB MXFP4** checkpoint of [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) alongside its **6.48 GB** speculative draft model [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) on an **8-node NVIDIA DGX Spark (GB10 / SM121)** cluster over 200 Gb/s Mellanox ConnectX-7 RoCEv2.

Published as a verified SM121 baseline so the community can collaborate on further GB10 tuning.

## Hardware & Software Tested

- **Cluster:** 8× NVIDIA DGX Spark (Grace Blackwell GB10, SM121, 128 GB unified LPDDR5X per node)
- **Interconnect:** 200 Gb/s ConnectX-7 RoCEv2 (MTU 9000, PFC priority 3, DSCP trust, GID index 3)
- **Host Driver / Kernel:** NVIDIA Driver `580.173.02`, Linux `6.17.0-1029-nvidia` (pin to 580.x; avoid Driver 590.x UMA/CUDAGraph deadlocks)
- **Container Image:** `vllm/vllm-openai:amazon-fmr-ergo-arm64` (digest `sha256:76fa1e0c83d260a2c2590af53b7a699037bc1f7c2bbcc34f12a6707aabad16bc`)
- **Models:**
  - `Amazon-FMR/Ergo` (commit `5700ec7df58ec686f71aff5705e640c03aa530f9`, 65 safetensors, 626 GB)
  - `Amazon-FMR/Ergo-dspark` (commit `dd6ea892381880c614a3b6167efb37ebd6dc781f`, 1 safetensors, 6.48 GB)
- **Parallelism:** `TP8 + EP8` using native `--distributed-executor-backend mp` (no Ray, no DP)
- **Active Kernels (auto-selected on SM121):**
  - Routed MoE experts (63 layers): `MarlinExperts [w=mxfp4, a=none]`
  - Attention (64 layers + 5 DSpark layers): `FLASH_ATTN`
  - Dense / shared experts / LM head: BF16 (`embed_tokens` FP32)
  - Frontend: `VLLM_USE_RUST_FRONTEND=1`

> **Note on SGLang:** `lmsysorg/sglang:ergo` MXFP4/MXFP8 MoE kernels require SM100+ and do not run on GB10 (SM121).

---

## Verified Benchmarks (8× DGX Spark, TP8 + EP8)

| Configuration | C1 Structured Code/Math | C1 Heavy Reasoning (2048 tok) | C4 Aggregate | C8 Aggregate | DSpark Mean Accepted | Steady `MemAvailable`/node |
|---|---:|---:|---:|---:|---:|---:|
| Bare MXFP4 (`util=0.68`, no DSpark, `ctx=131072`) | 13.6 tok/s | 13.6 tok/s | 34.6 tok/s | — | N/A | 18–21 GiB |
| **MXFP4 + DSpark (`util=0.74`, `ctx=65536`, `seqs=8`)** | **34.4–34.9 tok/s (2.53×)** | **20.3 tok/s (1.49×)** | **31.3 tok/s** (`7.8–9.2`/req) | **51.25 tok/s** (`6.4–7.2`/req) | **3.22 tok/step** (`10,417` / `4,684` steps; pos-0 `70.1%`) | **11–12 GiB** |

- **Quality / Integrity:** Exact Golden-Set math/code outputs verified (`0` repetition loops, `0` logit corruption). Long-context needle-in-a-haystack verified 4/4 up to 102K tokens on the bare `util=0.68` run.

---

## Verified GB10 / SM121 Gotchas (Save Yourself Hours)

1. **`FLASH_ATTN` rejects `--kv-cache-dtype fp8` on SM121:**
   vLLM raises `ValueError: FP8 KV requires FA3 (SM90), equal-d512 FA4 (SM90), or FA4 (SM100)`. Use `--kv-cache-dtype auto` (BF16) with `FLASH_ATTN`.
2. **`FLASH_ATTN` rejects `enable_adaptive_verification=true`:**
   Datacenter SM100 recipes use FlashInfer with adaptive verification. On `FLASH_ATTN`, vLLM raises `Adaptive verification replays decode cudagraphs whose per-request query lengths vary up to 9, but FlashAttentionBackend allows none`. Set `"enable_adaptive_verification": false` in `--speculative-config`.
3. **UMA activation spike at high `max_num_batched_tokens`:**
   Setting `--max-num-batched-tokens 8192 --max-num-seqs 32` spikes UMA memory during vLLM's profiling pass and drops host `MemAvailable` below 2 GiB on 128 GB Sparks. Keep `--max-num-batched-tokens 2048 --max-num-seqs 8`.
4. **Tight UMA budget with DSpark (`75.7 GiB` weights/rank):**
   - Bare Ergo (`73.61 GiB` weights/rank) runs safely at `--gpu-memory-utilization 0.68` (`18–21 GiB` free; `0.82` dropped head `MemAvailable` to `4.3 GiB`).
   - Ergo + DSpark (`75.7 GiB` weights/rank) leaves `0` KV cache blocks at `0.68` due to draft graph workspace. Raising to `--gpu-memory-utilization 0.74` on clean `115+ GiB`-free nodes boots cleanly and holds `11–12 GiB` `MemAvailable` steady under C8 load.
   - Always drop stale safetensors page cache (`posix_fadvise(..., POSIX_FADV_DONTNEED)`) before launch so Linux page cache does not compete with CUDA allocations on unified memory.
5. **Always-on reasoning & client limits:**
   Ergo always reasons (`reasoning_effort="none"` returns HTTP 400). Setting `max_completion_tokens=2048` truncates complex prompts mid-thought leaving `content: ""`. Use `max_completion_tokens >= 8192` (`16384+` for coding agents) and `--reasoning-parser ergo --tool-call-parser ergo --tool-strict-level function --enable-auto-tool-choice`.
6. **Do not set `VLLM_MXFP4_BACKEND` or `VLLM_NVFP4_GEMM_BACKEND`:**
   Neither env var exists in `vllm/vllm-openai:amazon-fmr-ergo-arm64`; `MarlinExperts [w=mxfp4, a=none]` is selected automatically on SM121. Verify `MarlinExperts [w=mxfp4` in startup logs and reject `Auto-selected: CUTLASS_FP4`.

---

## Quickstart

### 1. Stage Weights on All 8 Nodes

Place both checkpoints locally on every node (e.g., `/models/ergo_mxfp4` and `/models/ergo_dspark`), and pull `vllm/vllm-openai:amazon-fmr-ergo-arm64`.

### 2. Launch Across All 8 Nodes (`NODE_RANK=0..7`)

Run [`launch_rank.sh`](launch_rank.sh) on all 8 nodes simultaneously (rank `0` serves the OpenAI API on `127.0.0.1:8399`; ranks `1..7` run `--headless`):

```sh
# Example on Rank 0 (head node, 192.168.100.101)
NODE_RANK=0 \
MASTER_ADDR=192.168.100.101 \
NODE_IP=192.168.100.101 \
CX7_IF_A=enp1s0f0np0 \
CX7_IF_B=enP2p1s0f0np0 \
NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 \
NCCL_IB_GID_INDEX=3 \
MODEL_DIR=/models/ergo_mxfp4 \
DSPARK_DIR=/models/ergo_dspark \
ENABLE_DSPARK=1 \
GPU_MEM_UTIL=0.74 \
MAX_MODEL_LEN=65536 \
./launch_rank.sh start
```

Repeat on ranks `1..7` with each node's `NODE_RANK` and `NODE_IP`. To stop all ranks cleanly: `./launch_rank.sh stop`.

### 3. Verify Backend & Run Smoke / Benchmark Probe

```sh
# Confirm Marlin MXFP4 + DSpark in rank 0 logs
docker logs ergo-tp8 2>&1 | grep -E "MarlinExperts|Qwen3DSpark|Auto-selected"

# Run 4-concurrent grouped smoke + Golden-Set C1 check + /metrics readout
python3 smoke_probe.py --url http://127.0.0.1:8399
```

---

## Open Tuning Targets (PRs & Benchmarks Welcome)

We would love community help testing and contributing improvements for GB10 (SM121):

1. **SM121 Block-Scaled CUTLASS MXFP4 Kernels:** Benchmarking SM121-patched 64×128 CUTLASS MXFP4 kernels against `MarlinExperts [w=mxfp4]` on Ergo's 256-expert MoE layers.
2. **C4 Concurrency Regression with DSpark:** At C4, fixed-width `4×9` verification (`enable_adaptive_verification=false`) dropped aggregate throughput slightly (`31.3` vs `34.6 tok/s` bare). Testing:
   - Lower `num_speculative_tokens` (`3`, `4`, `5` vs `8`).
   - Alternative SM121 attention backends (`TRITON_ATTN`, `FLASHINFER` with GB10 fixes) that unlock both FP8 KV cache and `enable_adaptive_verification=true`.
3. **RoCEv2 Collective Tuning:** Measuring NCCL `QPS_PER_CONNECTION`, `NCCL_ALGO`, and `--disable-custom-all-reduce` impact across 191 collectives/token on 8× ConnectX-7 200G.
4. **4-Spark EXL3 + Quantized DSpark:** Side-by-side quality and throughput comparisons once 4-Spark EXL3 runtimes add FP8 KV and DSpark support.
