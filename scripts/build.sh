#!/usr/bin/env bash
set -euo pipefail

TF_DIR="${TF_DIR:-/var/tmp/ergo-tf/TensorFold}"
ZIG_BIN="${ZIG_BIN:-/var/tmp/ergo-tf/zig-aarch64-linux-0.17.0/zig}"
NVCC_BIN="${NVCC_BIN:-/usr/local/cuda/bin/nvcc}"
SM_ARCH="${SM_ARCH:-121}"

cd "$TF_DIR"
"$ZIG_BIN" build tf-ergo native \
  -Doptimize=ReleaseFast \
  -Dnvcc="$NVCC_BIN" \
  -Dtp-nvcc="$NVCC_BIN" \
  -Dsm="$SM_ARCH"

ls -lh zig-out/bin/tf-ergo zig-out/native/bin/tensorfold-native
