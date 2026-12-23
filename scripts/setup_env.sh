#!/usr/bin/env bash
# Build the Python environment (Python 3.12, CUDA build of PyTorch).
# PyTorch is a ~3 GB download. If you already have the same build in another Python 3.12
# environment, point TORCH_SRC at its site-packages folder and it is copied instead.
# Usage: bash scripts/setup_env.sh            (or: TORCH_SRC=/path/to/site-packages bash scripts/setup_env.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
DST=.venv/lib/python3.12/site-packages
rm -rf .venv
uv venv --python 3.12 .venv
if [ -n "${TORCH_SRC:-}" ]; then
  SRC=$TORCH_SRC
  cp -r "$SRC"/torch "$SRC"/torch-2.14.1+cu130.dist-info "$SRC"/torchgen "$SRC"/functorch \
        "$SRC"/torchvision "$SRC"/torchvision.libs "$SRC"/torchvision-0.29.1+cu130.dist-info \
        "$SRC"/nvidia "$SRC"/nvidia_*.dist-info "$SRC"/triton "$SRC"/triton-3.8.0.dist-info \
        "$SRC"/cuda "$SRC"/cuda_*.dist-info "$DST"/
else
  uv pip install --python .venv/bin/python "torch==2.14.1" "torchvision==0.29.1" \
    --index-url https://download.pytorch.org/whl/cu130
fi
uv pip install --python .venv/bin/python "transformers==5.27.1" "peft==0.22.0" "bitsandbytes==0.51.0" \
  "accelerate==1.16.0" "datasets==5.2.0" pillow num2words fastapi "uvicorn[standard]" playwright \
  huggingface_hub pyarrow pytest python-multipart
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
