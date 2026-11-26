# Workstation Inference UI

The workstation UI is a FastAPI application with plain HTML/CSS/JavaScript. It
can run detector inference locally or proxy inference requests to the Jetson API
in `inference_bundle/jetson_api/`.

## Dataset router and manual fallback

`app.py` exposes `POST /api/route`, which uses
`classifier_router_squeezenet_trimmed_128_v1_cuda.onnx` through ONNX Runtime
CPU. Its exact image preprocessing is in `router_preprocessing.py`: RGB
letterbox to 128×128 with fill color `(114, 114, 114)`, then ImageNet
normalization. The router only suggests a dataset. The Dataset selector remains
available so the user can override a wrong suggestion; the configured seed-42
checkpoint for that dataset is then selected.

Images wider or taller than 640 pixels automatically use 640×640 windows with
stride 512 and merge detections with NMS. TinyPerson keeps tiled inference on by
default. The workstation gateway enforces this rule before forwarding to
Jetson, and the UI locks the tile controls while automatic tiling is active.

## Local run

The UI needs the checkpoint manifest locally to resolve the configured
seed-42 model IDs. Download the checkpoints using the repository's existing
HF access, then start the service from the repository root:

```bash
python -m pip install -r inference_bundle/requirements.txt
MODEL_ROOT="$PWD/inference_bundle/checkpoints" \
CUSTOM_CODE_ROOT="$PWD" \
JETSON_BACKEND_URL="http://192.168.55.1:8765" \
SUPPORTED_PRECISIONS="fp32,fp16" \
python -m uvicorn --app-dir inference_bundle app:app --host 127.0.0.1 --port 8501
```

Open <http://127.0.0.1:8501>. Keep the USB network and Jetson API online while
using the proxy mode. The UI sends the selected checkpoint ID expected by the
Jetson API; it does not upload checkpoints to the device per request.

To build the workstation Docker image, run `bash inference_bundle/build_image.sh
cpu` or `bash inference_bundle/build_image.sh gpu`. The build context includes
only application source, the router ONNX model, the logo, and custom Ultralytics
code; it excludes detector checkpoints, datasets, caches, results, and keys.

Detector checkpoints and dataset data are not stored in this Git repository.
