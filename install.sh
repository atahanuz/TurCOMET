#!/usr/bin/env bash
# Install dependencies for xcomet_tr inference.
# Note the two-step order: unbabel-comet pins numpy<2 / protobuf<5 too tightly,
# so we install it first and then restore a working numpy/protobuf afterwards.
set -euo pipefail

# A CUDA build of torch is recommended (xCOMET-XL is a 3.5B-param model).
# If torch is not already present, install the build matching your CUDA, e.g.:
#   pip install torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch" 2>/dev/null || pip install "torch>=2.1"

pip install \
  "unbabel-comet==2.2.7" \
  "sentence-transformers>=3.0.0" \
  "sacrebleu>=2.4.0" \
  "zemberek-python>=0.2.3" \
  "huggingface_hub>=0.23"

# Restore a working numpy/protobuf (the comet pins are too tight; these work).
pip install "numpy==2.0.2" "protobuf>=5.29,<6"

echo "install complete."
