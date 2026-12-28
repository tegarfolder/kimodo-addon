#!/usr/bin/env bash
# One-time setup of the Kimodo motion server inside WSL2 Ubuntu
# (or any Linux machine with an NVIDIA GPU).
#
#   bash setup_wsl.sh
#
# Environment overrides:
#   KIMODO_VENV   where to create the virtualenv     (default: ~/kimodo-venv)
#   TORCH_INDEX   PyTorch wheel index for your CUDA  (default: cu128)
set -euo pipefail

VENV="${KIMODO_VENV:-$HOME/kimodo-venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

need() { command -v "$1" >/dev/null 2>&1; }

if ! need python3; then
    echo "python3 not found. Run: sudo apt update && sudo apt install -y python3 python3-venv python3-pip git"
    exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "Kimodo needs Python 3.10 or newer (found $(python3 --version))."
    exit 1
fi
if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
    echo "Python venv support is missing. Run: sudo apt install -y python3-venv"
    exit 1
fi
if ! need git; then
    echo "git not found. Run: sudo apt install -y git"
    exit 1
fi
if ! need nvidia-smi; then
    echo "warning: nvidia-smi not found. Install the NVIDIA Windows driver (it provides CUDA inside WSL2)."
fi

echo "== Creating virtualenv in $VENV"
python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip wheel

echo "== Installing PyTorch from $TORCH_INDEX"
pip install torch --index-url "$TORCH_INDEX"

echo "== Installing Kimodo"
pip install "git+https://github.com/nv-tlabs/kimodo.git"
pip install --upgrade huggingface_hub

python - <<'PY'
import torch
print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB")
PY

cat <<EOF

Setup done. Three steps left:
  1. On huggingface.co, request access to meta-llama/Meta-Llama-3-8B-Instruct
     (Kimodo's text encoder) and wait for approval.
  2. Log in once:   source "$VENV/bin/activate" && hf auth login

  3. Download the models once into server/models (~17 GB):   python model_files.py

Then start the server with:   bash run_server.sh
EOF
