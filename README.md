# Ergo-1.1T-EXL3 on 4× NVIDIA DGX Sparks (TensorFold TP4/EP4 + Ergo-dspark)

Production serving recipe and CUDA/Zig patchset to run **[Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks)** (2.50 bpw EXL3 quantization of `Amazon-FMR/Ergo-bf16`) with **[Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (5-layer block-8 VanillaMarkov speculative drafter) across **4× NVIDIA DGX Sparks (GB10, `sm_121`)** using **[TensorFold](https://github.com/ashhart/TensorFold)** over Direct Dual-HCA 200G RoCE.

## Credits

- **Model Quantization:** **[Mia-AiLab](https://huggingface.co/Mia-AiLab)** for quantizing and releasing [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) (EXL3 2.50 bpw specifically sized to fit 4× 128 GB DGX Sparks with 128K+ context and speculative drafter headroom).
- **Base Model & Speculative Drafter:** **[Amazon-FMR](https://huggingface.co/Amazon-FMR)** for [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (including `chat_template.jinja`) and [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark).
- **Inference Engine:** **[Ash Hart / TensorFold](https://github.com/ashhart/TensorFold)** for TensorFold, the SM_121 EXL3 grouped GEMM kernels (`mcg` codebook), and Direct Dual-HCA 200G RoCE mailbox collectives (`tp_mailbox`).

---

## Highlights & Measured Benchmarks (4× DGX Spark, GB10 `sm_121`)

- **TP4 + EP4 hybrid sharding:** Attention, dense/shared FFNs, and `output.weight` are TP4-sharded; the 256 routed EXL3 experts are EP4-sharded (64 experts/rank) so `moe_expert_output_rms_norm` stays local per rank without extra AllReduces. `tok_embeddings.weight` (F32, 8 GiB) is host-mmap'd, keeping device weight footprint at **`88.01 GiB/rank`** (+ **`2.20 GiB/rank`** for TP4 `Ergo-dspark` + **`0.63 GiB/rank`** for 32K×4 drafter KV ring).
- **Exact greedy parity:** Verified **`0/64` mismatches** between non-speculative greedy decode and block-8 `Ergo-dspark` speculative decode.
- **Hill-climb progression** (all measured on 4× DGX Sparks with dual 200G RoCE HCAs `rocep1s0f1` + `roceP2p1s0f1`):

| Stage | Key Optimization | C1 Decode | C4 Aggregate | Notes |
|---|---|---:|---:|---|
| Baseline (v0) | cuBLASLt + FP32 NCCL Ring | `9.28 tok/s` native (`8.91` HTTP) | — | `107.8 ms/tok` |
| v1 | Vectorized `uint4` BF16 GEMV (`M=1..4`, 246.6 GB/s = 90.3% peak) + fused ReLU² + BF16 AllReduce | `9.45 tok/s` native | `37.52 tok/s` (`9.38`/stream) | PF512 `188.1 tok/s` |
| v3 | `-Dtp-nvcc` Direct Dual-HCA 200G RoCE `allGather` + fused 4-way FP32 sum in `ergo_residual_norm` | `9.94 tok/s` native (`9.23` HTTP) | `38.93 tok/s` (`9.73`/stream) | `100.65 ms/tok` |
| v4 (`Ergo-dspark`) | 5-layer block-8 TP4 drafter + post-layer 5-tap capture + VanillaMarkov head + `512 KB` RoCE mailbox | `15.54 tok/s` (`1.59×`) | — | `0/64` parity mismatches; `draft8=28.33 ms`, `verify9=170.54 ms` |
| **v5 (`Ergo-dspark` + `uint4` Markov)** | Coalesced `uint4` warp-per-vocab Markov kernel + `last_row_only` graph-key fix | **`19.7 tok/s`** decode (`16.13` E2E HTTP on math+code, **`2.13×`**); `14.0 tok/s` on coding | `23.48 tok/s` (`5.87`/stream) | `draft8=21.14 ms`, `verify9=155.28 ms`, `4.0 tok/round` |

> **Tip:** To run pure high-throughput batched C4 mode (`~38.9 tok/s` aggregate) without drafting, launch with `ERGO_DRAFTER=none`.

---

## Prerequisites

- **Hardware:** 4× NVIDIA DGX Sparks (GB10, `sm_121`, 128 GB unified memory each) connected over 200G RoCEv2 (e.g. dual HCAs `rocep1s0f1` + `roceP2p1s0f1`).
- **Storage:** Model weights accessible on all 4 nodes (e.g. exported over 200G NFS4 from rank 0 to `/var/tmp/models/hf-ergo/`).
- **Toolchain (on build node / rank 0):**
  - CUDA 13.0+ (`/usr/local/cuda/bin/nvcc`)
  - Zig `0.17.0` (`aarch64-linux`)
  - Passwordless SSH from rank 0 to ranks 1–3.

---

## Step 1: Download Weights & Chat Template

Download [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks), the official `chat_template.jinja` from [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16), and the [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) speculative drafter:

```bash
mkdir -p /var/tmp/models/hf-ergo

# 1. Target model (EXL3 2.50 bpw by Mia-AiLab, ~364 GB)
hf download Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks \
  --local-dir /var/tmp/models/hf-ergo/Ergo-1.1T-EXL3

# 2. Official chat template (required for /v1/chat/completions)
hf download Amazon-FMR/Ergo-bf16 chat_template.jinja \
  --local-dir /var/tmp/models/hf-ergo/Ergo-1.1T-EXL3

# 3. Block-8 speculative drafter (~6.1 GB)
hf download Amazon-FMR/Ergo-dspark \
  --local-dir /var/tmp/models/hf-ergo/Ergo-dspark
```

---

## Step 2: Clone TensorFold, Apply Patch, and Build

The patch [`patches/tensorfold-ergo-tp4-dspark.patch`](patches/tensorfold-ergo-tp4-dspark.patch) applies cleanly to [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) at commit `624b0852510f7754d5e7bd9544b7faaa3d966cf0`:

```bash
# Run on rank 0 (or any DGX Spark build node)
git clone https://github.com/ashhart/TensorFold /var/tmp/ergo-tf/TensorFold
cd /var/tmp/ergo-tf/TensorFold
git checkout 624b0852510f7754d5e7bd9544b7faaa3d966cf0
git apply /path/to/Ergo-1.1T-EXL3-4x-DGX-Sparks/patches/tensorfold-ergo-tp4-dspark.patch

# Build tf-ergo (~10s) and tensorfold-native (~5m) with SM_121 + Direct RoCE mailbox kernel
bash /path/to/Ergo-1.1T-EXL3-4x-DGX-Sparks/scripts/build.sh
```

> **Important:** Passing `-Dtp-nvcc=/usr/local/cuda/bin/nvcc` is required so `tp_mailbox.fatbin` is compiled and embedded; without it, Direct Dual-HCA 200G RoCE falls back to NCCL Ring.

---

## Step 3: Deploy Binaries & Shared Rank Secret

Generate a shared secret for TensorFold's multi-host TP bootstrap (`chmod 600`) and copy `tf-ergo` + `rank.secret` to ranks 1–3:

```bash
mkdir -p /var/tmp/ergo-tf/bin
cp /var/tmp/ergo-tf/TensorFold/zig-out/native/bin/tensorfold-native /var/tmp/ergo-tf/bin/
cp /var/tmp/ergo-tf/TensorFold/zig-out/bin/tf-ergo /var/tmp/ergo-tf/bin/

openssl rand -hex 32 > /var/tmp/ergo-tf/rank.secret
chmod 600 /var/tmp/ergo-tf/rank.secret

for host in "$RANK1_SSH" "$RANK2_SSH" "$RANK3_SSH"; do
  ssh "$host" "mkdir -p /var/tmp/ergo-tf/bin"
  scp /var/tmp/ergo-tf/bin/tf-ergo "$host:/var/tmp/ergo-tf/bin/"
  scp /var/tmp/ergo-tf/rank.secret "$host:/var/tmp/ergo-tf/rank.secret"
  ssh "$host" "chmod 600 /var/tmp/ergo-tf/rank.secret"
done
```

---

## Step 4: Launch & Verify

Configure your fabric IPs / SSH targets via environment variables (or edit the defaults in `scripts/start_ergo.sh` and `scripts/stop_ergo.sh`):

```bash
export ERGO_MASTER_IP=10.73.0.3
export ERGO_RANK1_SSH=spark@10.73.0.1
export ERGO_RANK2_SSH=spark2@10.73.0.2
export ERGO_RANK3_SSH=spark4@10.73.0.4
export ERGO_PORT=8888

bash scripts/start_ergo.sh
```

Cold load over 200G NFS takes ~4–5 minutes across all 4 Sparks, after which `/v1/models` and `/v1/chat/completions` are live on `http://<RANK0_IP>:8888/v1`.

Run the included HTTP C1 + C4 benchmark:

```bash
python3 scripts/bench_http.py --url http://127.0.0.1:8888/v1/chat/completions
```

To stop all 4 ranks cleanly:

```bash
bash scripts/stop_ergo.sh
```

---

## Standalone Speculative Parity Benchmark (`tf-ergo bench`)

To verify bit-exact greedy parity (`0/64` mismatches) and inspect per-stage timings (`draft8`, `verify9`, `absorb`) without starting the HTTP server:

```bash
# Launch followers on ranks 1..3 with --drafter, then on rank 0:
TF_TP_RANK=0 TF_TP_MAILBOX_MAX_KB=512 \
  /var/tmp/ergo-tf/bin/tf-ergo bench /var/tmp/models/hf-ergo/Ergo-1.1T-EXL3 64 \
  --drafter /var/tmp/models/hf-ergo/Ergo-dspark
```

---

## What's Inside the Patch

- `zig/kernels/cuda/ergo/ops.cu`:
  - Bit-exact Ergo CUDA operators (`ergo_residual_norm_f32_bf16_k` with fused 4-way rank-gather FP32 sum, `ergo_qkv_prep_k` with interleaved RoPE / global NoPE, chunked HD=128 GQA attention with 512-window ring buffer on 48 local layers + global attention on 16 layers, `ergo_sigmoid_topk_router_k`, `ergo_relu2_bf16_k`, `ergo_expert_rmsnorm_weighted_sum_bf16_k`).
  - EP4 EXL3 2-projection ReLU² epilogue (`ergo_filter_ep_picks_k`, `ergo_exl3_up_relu2_rot_k`).
  - Vectorized `uint4` BF16 GEMV (`ergo_gemv_bf16_m{1,2,3,4}_k`) with optional fused ReLU².
  - `Ergo-dspark` kernels (`ergo_f32_to_bf16_tap_k`, `ergo_dspark_rmsnorm_k` with fused 4-rank gather-sum, split-half RoPE `ergo_dspark_qk_rope_store_k`, causal sliding-window `ergo_dspark_sw_attn_k`, `ergo_dspark_swiglu_bf16_k`, and coalesced `uint4` warp-per-vocab `ergo_dspark_markov_stage1_k` + `stage2`).
- `zig/src/families/ergo/`: Full CUDA TP4/EP4 Ergo family (`config.zig`, `load.zig`, `ops.zig`, `forward.zig`, `dspark.zig`, `engine.zig`, `native.zig`, `ergo_main.zig`, `root.zig`) wired into `tensorfold-native` (`--drafter`) and `tf-ergo`.
- `zig/build/ergo.zig`, `zig/build/cuda*.zig`, `zig/src/cuda/kernels.zig`, `zig/src/native/cuda_families.zig`: Build and family registration hooks.

## License

MIT — see [LICENSE](LICENSE). Model weights and TensorFold remain subject to their respective upstream licenses.
