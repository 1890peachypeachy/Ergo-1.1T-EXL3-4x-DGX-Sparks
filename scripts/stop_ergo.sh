#!/usr/bin/env bash
set -euo pipefail

RANK1_SSH="${ERGO_RANK1_SSH:-spark@10.73.0.1}"
RANK2_SSH="${ERGO_RANK2_SSH:-spark2@10.73.0.2}"
RANK3_SSH="${ERGO_RANK3_SSH:-spark4@10.73.0.4}"

pkill -f "[e]rgo-tf/bin/tensorfold-native" 2>/dev/null || true
pkill -f "[e]rgo-tf/bin/tf-ergo" 2>/dev/null || true
for host in "$RANK1_SSH" "$RANK2_SSH" "$RANK3_SSH"; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" "pkill -f '[e]rgo-tf/bin/tf-ergo' 2>/dev/null || true" || true
done
sleep 1
