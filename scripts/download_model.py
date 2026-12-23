"""Download the base model's weights and processor files (not the ONNX exports).
Usage: uv run python scripts/download_model.py [500m|2.2b]"""
import sys

from huggingface_hub import snapshot_download

from screenagent.model import MODELS

name = sys.argv[1] if len(sys.argv) > 1 else "500m"
for attempt in range(20):
    try:
        path = snapshot_download(MODELS[name], allow_patterns=["*.json", "*.txt", "*.safetensors"])
        print("ready:", path)
        break
    except Exception as err:  # slow or dropped connections: resume and try again
        print("retry after:", type(err).__name__, err, flush=True)
