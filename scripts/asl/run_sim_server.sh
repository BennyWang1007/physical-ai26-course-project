#!/usr/bin/env bash
# Start the ASL cup-pyramid sim server (Isaac Sim 5.1, .venv-sim) on the GPU in CUDA_VISIBLE_DEVICES.
# usage: run_sim_server.sh <port> <authkey_file> [extra server args...]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOSTLIBS="${PAI26_HOSTLIBS:-/mnt/pve/uhome/cjchang/.cache/pai26/hostlibs}"
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/sim_env.sh
export PYTHONUNBUFFERED=1
if [ -d "$HOSTLIBS" ]; then export LD_LIBRARY_PATH="${HOSTLIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"; fi
PORT="$1"; KEY="$2"; shift 2
exec python scripts/asl/cup_pyramid_sim_server.py --port "$PORT" --authkey-file "$KEY" --headless --enable_cameras \
    --device cuda "$@"
