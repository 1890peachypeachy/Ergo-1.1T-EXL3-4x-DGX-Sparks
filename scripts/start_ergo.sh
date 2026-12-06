#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/stop_ergo.sh"

MODEL="${ERGO_MODEL:-/var/tmp/models/hf-ergo/Ergo-1.1T-EXL3}"
DRAFTER="${ERGO_DRAFTER:-/var/tmp/models/hf-ergo/Ergo-dspark}"
BIN_DIR="${ERGO_BIN_DIR:-/var/tmp/ergo-tf/bin}"
SECRET_FILE="${TF_RANK_SECRET_FILE:-/var/tmp/ergo-tf/rank.secret}"
LIB_DIR="${ERGO_LIB_DIR:-}"

MASTER_IP="${ERGO_MASTER_IP:-10.73.0.3}"
TP_PORT="${ERGO_TP_PORT:-29700}"
RANK1_SSH="${ERGO_RANK1_SSH:-spark@10.73.0.1}"
RANK2_SSH="${ERGO_RANK2_SSH:-spark2@10.73.0.2}"
RANK3_SSH="${ERGO_RANK3_SSH:-spark4@10.73.0.4}"

NET_IFACE="${ERGO_NET_IFACE:-enp1s0f1np1}"
ROCE_HCAS="${ERGO_ROCE_HCAS:-rocep1s0f1,roceP2p1s0f1}"
ROCE_GID="${ERGO_ROCE_GID:-3}"
ROCE_TC="${ERGO_ROCE_TC:-106}"

CTX="${ERGO_CONTEXT:-131072}"
LANES="${ERGO_LANES:-4}"
NAME="${ERGO_NAME:-Ergo-1.1T-EXL3}"
PORT="${ERGO_PORT:-8888}"
COMM="${TF_COMM_BACKEND:-roce}"
EXTRA_ENV="${ERGO_EXTRA_ENV:-}"

DRAFTER_FLAG=""
if [[ -n "$DRAFTER" && "$DRAFTER" != "none" ]]; then
  DRAFTER_FLAG="--drafter $DRAFTER"
fi

LD_PREFIX=""
if [[ -n "$LIB_DIR" ]]; then
  LD_PREFIX="LD_LIBRARY_PATH=$LIB_DIR"
fi

ENV_COMMON="$LD_PREFIX TF_RANK_SECRET_FILE=$SECRET_FILE NCCL_SOCKET_IFNAME=$NET_IFACE NCCL_IB_HCA=$ROCE_HCAS NCCL_IB_GID_INDEX=$ROCE_GID NCCL_IB_TC=$ROCE_TC NCCL_CROSS_NIC=1 NCCL_IB_MERGE_NICS=0 NCCL_IB_SUBNET_AWARE_ROUTING=1 NCCL_IB_SUBNET_PREFIX_LEN=24 NCCL_CUMEM_ENABLE=1 NCCL_IGNORE_CPU_AFFINITY=1 NCCL_IB_DISABLE=0 NCCL_RUNTIME_CONNECT=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_ALGO=Ring NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4 TF_TP_WORLD=4 TF_TP_MASTER=$MASTER_IP TF_TP_PORT=$TP_PORT TF_COMM_BACKEND=$COMM TF_TP_ROCE_FAST=1 TF_ROCE_HCA=$ROCE_HCAS TF_ROCE_GID_INDEX=$ROCE_GID TF_TP_MAILBOX_MAX_KB=512 $EXTRA_ENV"

LOG_DIR="${ERGO_LOG_DIR:-/var/tmp/ergo-tf/logs}"
mkdir -p "$LOG_DIR"

ssh -o BatchMode=yes "$RANK3_SSH" "nohup env $ENV_COMMON TF_TP_RANK=3 $BIN_DIR/tf-ergo follow $MODEL $DRAFTER_FLAG >/tmp/tf_ergo_r3.log 2>&1 </dev/null &"
echo "launched rank 3 on $RANK3_SSH"
ssh -o BatchMode=yes "$RANK2_SSH" "nohup env $ENV_COMMON TF_TP_RANK=2 $BIN_DIR/tf-ergo follow $MODEL $DRAFTER_FLAG >/tmp/tf_ergo_r2.log 2>&1 </dev/null &"
echo "launched rank 2 on $RANK2_SSH"
ssh -o BatchMode=yes "$RANK1_SSH" "nohup env $ENV_COMMON TF_TP_RANK=1 $BIN_DIR/tf-ergo follow $MODEL $DRAFTER_FLAG >/tmp/tf_ergo_r1.log 2>&1 </dev/null &"
echo "launched rank 1 on $RANK1_SSH"

nohup env $ENV_COMMON TF_TP_RANK=0 "$BIN_DIR/tensorfold-native" serve "$MODEL" $DRAFTER_FLAG \
  --backend cuda --host 0.0.0.0 --port "$PORT" --name "$NAME" --context "$CTX" --parallel "$LANES" \
  >"$LOG_DIR/tf_ergo_r0.log" 2>&1 </dev/null &
echo "launched rank 0 locally (log: $LOG_DIR/tf_ergo_r0.log)"

echo "waiting for http://127.0.0.1:$PORT/v1/models ..."
for i in $(seq 1 180); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/tmp/tf_ergo_models.json 2>/dev/null; then
    echo "READY after $((i*3))s:"
    cat /tmp/tf_ergo_models.json
    echo ""
    exit 0
  fi
  if ! pgrep -f "[e]rgo-tf/bin/tensorfold-native" >/dev/null 2>&1; then
    echo "ERROR: rank 0 exited early! Tail of log:"
    tail -n 60 "$LOG_DIR/tf_ergo_r0.log"
    exit 1
  fi
  sleep 3
done
echo "TIMEOUT waiting for /v1/models! Tail of log:"
tail -n 40 "$LOG_DIR/tf_ergo_r0.log"
exit 1
