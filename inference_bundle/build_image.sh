#!/usr/bin/env bash
set -euo pipefail

bundle_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$bundle_dir/.." && pwd)"
image_kind="${1:-gpu}"
case "$image_kind" in
  gpu) dockerfile="Dockerfile.gpu"; image_tag="levir-inference:cuda" ;;
  cpu) dockerfile="Dockerfile"; image_tag="levir-inference:cpu" ;;
  *) echo "Usage: $0 [gpu|cpu]" >&2; exit 2 ;;
esac

# Stream only inference code into Docker. The project root contains large datasets
# and 4.59 GiB of weights, neither of which belongs in the build context.
tar -C "$project_dir" -cf - \
  "inference_bundle/$dockerfile" \
  inference_bundle/requirements.txt \
  inference_bundle/app.py \
  inference_bundle/catalog.py \
  inference_bundle/inference.py \
  inference_bundle/metrics.py \
  inference_bundle/int8_backend.py \
  inference_bundle/worker.py \
  inference_bundle/dataset_router.py \
  inference_bundle/router_preprocessing.py \
  inference_bundle/classifier_router_squeezenet_trimmed_128_v1_cuda.onnx \
  inference_bundle/recommended_models.json \
  inference_bundle/download_checkpoints.py \
  inference_bundle/static \
  inference_bundle/jetson_api/Logo_Trường_Đại_học_FPT.svg.webp \
  ultralytics \
  | docker build --file "inference_bundle/$dockerfile" --tag "$image_tag" -
