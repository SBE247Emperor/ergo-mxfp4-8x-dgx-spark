# Amazon Ergo 1.1T MXFP4 + DSpark on 8× NVIDIA DGX Spark (GB10 / SM121)

Verified, reproducible recipe for serving the official **626 GB MXFP4** checkpoint of [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) alongside its **6.48 GB** speculative draft model [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) on an **8-node NVIDIA DGX Spark (GB10 / SM121)** cluster over dual-port 200 Gb/s Mellanox ConnectX-7 RoCEv2.

Supports both a **zero-patch stock vLLM baseline** (`PROFILE=stock`) and an **accelerated 1M-context stack** (`PROFILE=r22-fp8` / `PROFILE=r22-full` / `r16` / `r21`) integrating [`Lightfoundry/dgx8-ergo`](https://github.com/Lightfoundry/dgx8-ergo) runtime patches (Humming grouped `MXFP4×MXFP8` MoE, `b12x.comm.roce` 1-shot RDMA collectives, static `HotRep-32-v2` expert replication, 2-stream shared-expert overlap, `FLASHINFER`, and live `conf:0.11` verification cap) over the **exact same pinned vLLM container image** (`sha256:6929924182c9...`).

---

## Hardware & Software Pinned

- **Cluster:** 8× NVIDIA DGX Spark (Grace Blackwell GB10, SM121, 128 GB unified LPDDR5X per node)
- **Interconnect:** Dual-port 200 Gb/s ConnectX-7 RoCEv2 (MTU 9000, PFC priority 3, DSCP trust, GID index 3)
- **Host Driver / Kernel:** NVIDIA Driver `580.173.02`, Linux `6.17.0-1029-nvidia` (pin to 580.x; avoid Driver 590.x UMA/CUDAGraph deadlocks)
- **Container Image:** `vllm/vllm-openai:amazon-fmr-ergo-arm64` (image ID `sha256:6929924182c9fd9dc4037ba5411de755ad8e5225bb449df80e24610c036129e0`)
- **Models:**
  - `Amazon-FMR/Ergo` (commit `5700ec7df58ec686f71aff5705e640c03aa530f9`, 65 safetensors, 626 GB)
  - `Amazon-FMR/Ergo-dspark` (commit `dd6ea892381880c614a3b6167efb37ebd6dc781f`, 1 safetensors, 6.48 GB)
- **Optional Runtime Patches (cloned separately, not vendored):** [`Lightfoundry/dgx8-ergo`](https://github.com/Lightfoundry/dgx8-ergo) @ `4a58daf4e9c047a744c57ffc46657a2bc7e17a04` (note: `patches/ergo_opt/*` is AGPL-3.0; `patches/vllm/models/ergo/model.py` is Apache-2.0)

> **Note on SGLang:** `lmsysorg/sglang:ergo` MXFP4/MXFP8 MoE kernels require SM100+ and do not run on GB10 (SM121).

---

## Verified Benchmarks (8× DGX Spark, TP8 + EP8)

| Profile | Context / KV | C1 Code (no-think) | Golden-Set `1027` (`max=8192`) | C1 Reasoning | C1 Prose | C4 Aggregate | C8 Aggregate | C12 Structured JSON | Teacher-Forced KL vs Bare | Steady `MemAvailable`/node |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` bare (`util=0.68`, no DSpark) | 65K–128K BF16 | 13.4 tok/s (think) | — | 13.4 tok/s | 13.3 tok/s | 36.9 tok/s | — | — | 0.000 nats (ref) | 18–21 GiB |
| `stock` + DSpark `K=8` (`util=0.74`) | 65K BF16 | — | 34.9 tok/s | 20.3 tok/s | — | 31.3 tok/s | 51.3 tok/s | — | — | 11–12 GiB |
| **`r22-fp8`** (`Humming` + `b12x` + `HotRep-32` + `K=5`, **FP8 linear only**) | **1,048,576** (`10.75 GB` BF16) | **48.24 tok/s** | **46.29 tok/s** | **34.87 tok/s** | **29.86 tok/s** | **59.04 tok/s** (`70.5` smoke) | — | **`99.77 tok/s`** (`12/12` valid, `8.62M tok/day`) | **`0.157 nats`** (`code=0.050`, `math=0.077`, `json=0.139`; `98.7%` code / `98.3%` math Top-1) | 10.6–13.1 GiB |
| **`r22-full`** (adds `nvfp4_weight_only` on `wo`/`shared_*`) | **1,048,576** (`10.75 GB` BF16) | **55.19 tok/s** | **53.25 tok/s** | **43.40 tok/s** | **34.74 tok/s** | **63.19 tok/s** | **`94.63–101.38 tok/s`** | `96.53 tok/s` (`12/12` valid, `8.34M tok/day`) | `0.208 nats` (`code=0.045`, `math=0.088`, `json=0.263`) | **13.4–14.7 GiB** |

### Key Ablation Findings (`r22-fp8` vs `r22-full`)

1. **`r22-fp8` (no `nvfp4_weight_only` on `wo`/`shared_*`) wins high-concurrency structured JSON batching on both throughput and fidelity:** at C12 it reached **`99.77 tok/s`** (`12/12` valid JSON, `12/12` clean `stop`, `~359K tok/hr`) while cutting teacher-forced KL vs bare Marlin by **25% overall** (`0.157` vs `0.208` nats) and **47% on structured JSON** (`0.139` vs `0.263` nats).
2. **`r22-full` wins single-stream C1 latency and UMA headroom:** `55.19 tok/s` C1 code (`4.12×` bare), `53.25 tok/s` Golden-Set, `43.40 tok/s` C1 reasoning, `101.38 tok/s` C8 CoT aggregate, and **`13.4–14.7 GiB`** free `MemAvailable` per node at full 1M context (`+2.8 GiB/node` over `r22-fp8`).
3. **CoT token budget:** Ergo's reasoning traces frequently consume 800–1,500 tokens before final output. Use `max_completion_tokens >= 2048` (or `>= 8192` for complex coding/math) when thinking is enabled, or pass `chat_template_kwargs: {"enable_thinking": false}` for direct JSON/code generation.

---

## Verified GB10 / SM121 Gotchas

1. **Exact image match for `r22-*`:** Verify container `/usr/local/lib/python3.14/dist-packages/vllm/models/ergo/model.py` has MD5 `62515ae3ecc4fef4d0370574699ec47e` and `import b12x.comm.roce` succeeds before mounting `dgx8-ergo` patches.
2. **Stock `FLASH_ATTN` limits:** In `PROFILE=stock`, `FLASH_ATTN` rejects `--kv-cache-dtype fp8` and `enable_adaptive_verification=true` on SM121; keep `--kv-cache-dtype auto` and `enable_adaptive_verification=false`.
3. **UMA memory guards are mandatory:** Always drop stale safetensors page cache (`posix_fadvise(..., POSIX_FADV_DONTNEED)`) before start, keep Docker `--memory 112g --memory-swap 118g` on `r22-*`, and keep the host `4096 MB` `MemAvailable` self-kill fence active.
4. **Reject `CUTLASS_FP4`:** Confirm `humming` (for `r22-*`) or `MarlinExperts [w=mxfp4` (for `stock`) in startup logs and reject `Auto-selected: CUTLASS_FP4`.

---

## Quickstart

### 1. Stage Weights (and Optional `dgx8-ergo` Patches) on All 8 Nodes

Place both checkpoints locally on every node (`/models/ergo_mxfp4` and `/models/ergo_dspark`), pull `vllm/vllm-openai:amazon-fmr-ergo-arm64`, and for `r22-fp8` / `r22-full` / `r16` / `r21` clone [`Lightfoundry/dgx8-ergo`](https://github.com/Lightfoundry/dgx8-ergo) (`4a58daf4`) to `$HOME/dgx8-ergo` on each node and verify its `versions.lock.json` SHA-256 hashes.

### 2. Launch Across All 8 Nodes (`NODE_RANK=0..7`)

```sh
# Example on Rank 0 (head node, 192.168.100.101) — r22-fp8 (best C12 batch + KL) or r22-full (best C1)
PROFILE=r22-fp8 \
DGX8_ERGO_DIR=$HOME/dgx8-ergo \
NODE_RANK=0 \
MASTER_ADDR=192.168.100.101 \
NODE_IP=192.168.100.101 \
CX7_IF_A=enp1s0f0np0 \
CX7_IF_B=enP2p1s0f0np0 \
NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 \
NCCL_IB_GID_INDEX=3 \
MODEL_DIR=/models/ergo_mxfp4 \
DSPARK_DIR=/models/ergo_dspark \
./launch_rank.sh start
```

Repeat on ranks `1..7` with each node's `NODE_RANK` and `NODE_IP` (use `PROFILE=stock` for zero external patches). To stop all ranks cleanly: `./launch_rank.sh stop`.

### 3. Verify & Benchmark

```sh
# 4-concurrent grouped smoke probe
python3 smoke_probe.py --url http://127.0.0.1:8399/v1/chat/completions

# Decode + teacher-forced single-step KL/Top-1 parity (save ref on stock bare, compare on r22-*)
python3 bench_parity.py --url http://127.0.0.1:8399/v1/chat/completions --save-ref bare_ref.json
python3 bench_parity.py --url http://127.0.0.1:8399/v1/chat/completions --compare-ref bare_ref.json

# C8/C12 structured JSON batch reliability & throughput
python3 bench_structured_batch.py --url http://127.0.0.1:8399/v1/chat/completions --concurrencies 8,12 --thinking-off
```

---

## Attribution & Licensing

- Scripts and documentation in this repository are licensed under the MIT License (`LICENSE`).
- Accelerated `r22-*` / `r16` / `r21` profiles integrate runtime patches from [`Lightfoundry/dgx8-ergo`](https://github.com/Lightfoundry/dgx8-ergo) (cloned externally; see its `LICENSE` and `NOTICE` for AGPL-3.0 / Apache-2.0 terms).
- Model weights remain under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
