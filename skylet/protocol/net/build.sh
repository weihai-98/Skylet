#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/.target}"
exec cargo build --release --locked "$@"
