#!/usr/bin/env bash
set -euo pipefail
NX_DEPLOY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export NX_PYTHON="${NX_PYTHON:-$HOME/clt_rl/venv-nx/bin/python3}"
exec "$NX_DEPLOY_ROOT/run_nx.sh" run-actor \
    --bundle "$NX_DEPLOY_ROOT/bundles/selected_nx_policy" \
    --port "${CLT_ACTOR_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C7B018519-if00}" \
    --duration 0 --execute
