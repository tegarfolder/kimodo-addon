#!/usr/bin/env bash
# Start the Kimodo motion server (Linux / WSL2).
# Extra arguments go to kimodo_server.py, e.g.:  bash run_server.sh --model Kimodo-SOMA-RP-v1.2
#
# TEXT_ENCODER_DEVICE defaults to "cpu": the Llama 3 text encoder then uses system RAM
# (~16 GB) and the GPU needs only ~3 GB. On a 24 GB+ card you can set it to "cuda".
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${KIMODO_VENV:-$HOME/kimodo-venv}"

if [ ! -f "$VENV/bin/activate" ]; then
    echo "No virtualenv at $VENV. Run: bash setup_wsl.sh"
    exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
export TEXT_ENCODER_DEVICE="${TEXT_ENCODER_DEVICE:-cpu}"
exec python "$HERE/kimodo_server.py" "$@"
