#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
exec python -u "$here/../suite.py" run 05 resume "$@"
