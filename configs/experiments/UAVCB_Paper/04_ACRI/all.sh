#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GPU="${TRAIN_GPU:-7}" bash "$here/train.sh" "$@"
GPU="${TEST_GPU:-0}" bash "$here/test.sh" "$@"
