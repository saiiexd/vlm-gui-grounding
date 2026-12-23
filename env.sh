# Source this before running anything: keeps the model cache inside the project.
# Usage:  source env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HF_HOME="$ROOT/.cache/hf"
export PLAYWRIGHT_BROWSERS_PATH="$ROOT/.cache/playwright"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# transformers can fetch optional compiled "kernels" from the Hub; not needed here.
export USE_HUB_KERNELS=NO
