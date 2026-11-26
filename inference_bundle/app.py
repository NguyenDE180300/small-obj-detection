"""FastAPI backend for the plain HTML/CSS/JavaScript inference studio."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import sys
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
_default_source_dir = APP_DIR.parent / "Levir_ship_training_YOLO"
if not _default_source_dir.is_dir():
    _default_source_dir = APP_DIR.parent
SOURCE_DIR = Path(os.environ.get("CUSTOM_CODE_ROOT", _default_source_dir))
sys.path.insert(0, str(SOURCE_DIR))

MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", APP_DIR / "checkpoints")).resolve()
CALIBRATION_ROOT = Path(os.environ.get("CALIBRATION_ROOT", APP_DIR.parent / "processed_coco_exports")).resolve()
INT8_CACHE_ROOT = Path(os.environ.get("INT8_CACHE_ROOT", APP_DIR / "int8_cache")).resolve()
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 32 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", 100_000_000))
AUTO_TILE_THRESHOLD = 640
AUTO_TILE_SIZE = 640
AUTO_TILE_STRIDE = 512
JETSON_BACKEND_URL = os.environ.get("JETSON_BACKEND_URL", "").rstrip("/")
SUPPORTED_PRECISIONS = tuple(
    item.strip().lower()
    for item in os.environ.get("SUPPORTED_PRECISIONS", "fp32,fp16,int8").split(",")
    if item.strip()
)

from catalog import load_recommended  # noqa: E402
from inference import annotate, png_bytes  # noqa: E402
from dataset_router import DatasetRouter  # noqa: E402
from worker import InferenceWorker  # noqa: E402


ENTRIES = load_recommended(MODEL_ROOT, APP_DIR / "recommended_models.json")
ENTRY_BY_ID = {
    hashlib.sha256(entry["local_path"].encode("utf-8")).hexdigest()[:20]: entry
    for entry in ENTRIES
}
ENTRY_BY_DATASET = {entry["dataset"]: entry for entry in ENTRIES}
WORKER = InferenceWorker(calibration_root=CALIBRATION_ROOT, cache_root=INT8_CACHE_ROOT)
ROUTER_ONNX = Path(
    os.environ.get(
        "DATASET_ROUTER_ONNX",
        APP_DIR / "classifier_router_squeezenet_trimmed_128_v1_cuda.onnx",
    )
)


def _resolve_large_image_tiling(width: int, height: int, tiled: bool,
                                tile_size: int, tile_stride: int) -> tuple[bool, int, int, bool]:
    """Automatically tile oversized inputs; preserve requested settings otherwise."""
    automatic = width > AUTO_TILE_THRESHOLD or height > AUTO_TILE_THRESHOLD
    if automatic:
        return True, AUTO_TILE_SIZE, AUTO_TILE_STRIDE, True
    return tiled, tile_size, tile_stride, False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    WORKER._executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Inference Studio API", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/assets/fpt-logo.webp", include_in_schema=False)
def fpt_logo() -> FileResponse:
    logo = APP_DIR.parent / "Logo_Trường_Đại_học_FPT.svg.webp"
    if not logo.is_file():
        logo = APP_DIR / "jetson_api/Logo_Trường_Đại_học_FPT.svg.webp"
    if not logo.is_file():
        raise HTTPException(status_code=404, detail="Logo asset is unavailable")
    return FileResponse(logo, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/health")
def health() -> dict:
    if JETSON_BACKEND_URL:
        try:
            import httpx

            response = httpx.get(f"{JETSON_BACKEND_URL}/api/health", timeout=5.0)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Jetson backend unavailable: {exc}") from exc
    return {"status": "ok", "checkpoints": len(ENTRIES), "cuda_available": torch.cuda.is_available()}


@app.get("/api/catalog")
def catalog() -> dict:
    backend_catalog = None
    if JETSON_BACKEND_URL:
        try:
            import httpx

            response = httpx.get(f"{JETSON_BACKEND_URL}/api/catalog", timeout=10.0)
            response.raise_for_status()
            backend_catalog = response.json()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not load Jetson model catalog: {exc}") from exc
    datasets = {
        "levir_ship": "LEVIR-Ship",
        "varroa": "Varroa",
        "tinyperson": "TinyPerson",
    }
    checkpoints = []
    for checkpoint_id, entry in ENTRY_BY_ID.items():
        if backend_catalog is not None:
            remote_ids = {item.get("id") for item in backend_catalog.get("checkpoints", [])}
            if checkpoint_id not in remote_ids:
                continue
        checkpoints.append({
            "id": checkpoint_id,
            "dataset": entry["dataset"],
            "dataset_label": datasets.get(entry["dataset"], entry["dataset"]),
            "case": entry["case"],
            "run_tag": entry["run_tag"],
            "seed": entry["seed"],
            "family": entry["family"],
            "image_size": entry["image_size"],
            "selection_metrics": entry["selection_metrics"],
        })
    if backend_catalog is not None and not checkpoints:
        raise HTTPException(
            status_code=502,
            detail="The Jetson catalog does not contain the locally recommended seed-42 checkpoints.",
        )
    return {
        "checkpoints": checkpoints,
        "selection_rule": "Automatically selects the seed-42 checkpoint with the highest test mAP50-95 for the chosen dataset.",
        "dataset_router": {
            "available": ROUTER_ONNX.is_file(),
            "name": "trimmed_squeezenet_128_v1_onnx",
            "confidence_threshold": 0.80,
            "mode": "suggestion_with_manual_confirmation",
            "runtime": "ONNX Runtime CPU",
        },
        "devices": backend_catalog.get("devices", []) if backend_catalog is not None else (
            ([{"id": "0", "label": torch.cuda.get_device_name(0)}] if torch.cuda.is_available() else [])
            + [{"id": "cpu", "label": "CPU"}]
        ),
        "precisions": backend_catalog.get("precisions", []) if backend_catalog is not None else [
            {"id": "fp32", "label": "FP32"},
            {"id": "fp16", "label": "FP16"},
            *([{"id": "int8", "label": "INT8 / FP32 hybrid (CPU · ONNX Runtime)"}]
              if "int8" in SUPPORTED_PRECISIONS else []),
        ],
    }


@lru_cache(maxsize=1)
def _get_dataset_router() -> DatasetRouter:
    return DatasetRouter(ROUTER_ONNX)


@app.post("/api/route")
async def route_dataset(image_file: UploadFile = File(...)) -> dict:
    """Suggest a dataset for an uploaded image; never starts detector inference."""
    payload = await image_file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the configured pixel limit.")
            image.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.") from exc

    started = time.perf_counter()
    try:
        result = _get_dataset_router().predict(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Dataset-router checkpoint is not installed.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset routing failed: {type(exc).__name__}: {exc}") from exc
    result["router_latency_ms"] = (time.perf_counter() - started) * 1000
    return result


@app.post("/api/infer")
async def infer(
    image_file: UploadFile = File(...),
    dataset: str = Form(...),
    imgsz: int = Form(...),
    conf: float = Form(...),
    iou: float = Form(...),
    device: str = Form("cpu"),
    precision: str = Form("fp32"),
    tiled: bool = Form(False),
    tile_size: int = Form(640),
    tile_stride: int = Form(512),
) -> dict:
    entry = ENTRY_BY_DATASET.get(dataset)
    if entry is None:
        raise HTTPException(status_code=422, detail="Choose one of the supported datasets.")
    checkpoint_id = hashlib.sha256(entry["local_path"].encode("utf-8")).hexdigest()[:20]
    if JETSON_BACKEND_URL:
        if not 256 <= imgsz <= 2048 or imgsz % 32:
            raise HTTPException(status_code=422, detail="Image size must be a multiple of 32 between 256 and 2048.")
        if not 0.01 <= conf <= 0.95 or not 0.10 <= iou <= 0.95:
            raise HTTPException(status_code=422, detail="Confidence or NMS IoU is outside the supported range.")
        if precision not in SUPPORTED_PRECISIONS:
            raise HTTPException(status_code=422, detail=f"Precision {precision} is unavailable on the active inference backend.")
        if not 256 <= tile_size <= 2048 or not 128 <= tile_stride <= tile_size:
            raise HTTPException(status_code=422, detail="Tile size or stride is invalid.")
        payload = await image_file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB.")
        try:
            with Image.open(io.BytesIO(payload)) as uploaded_image:
                image_width, image_height = uploaded_image.size
                if image_width * image_height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image dimensions exceed the configured pixel limit.")
                uploaded_image.verify()
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.") from exc
        tiled, tile_size, tile_stride, automatic_tiling = _resolve_large_image_tiling(
            image_width, image_height, tiled, tile_size, tile_stride
        )
        started = time.perf_counter()
        try:
            import httpx

            async with httpx.AsyncClient(timeout=180.0) as client:
                response = await client.post(
                    f"{JETSON_BACKEND_URL}/api/infer",
                    data={
                        "checkpoint_id": checkpoint_id,
                        "imgsz": str(imgsz),
                        "conf": str(conf),
                        "iou": str(iou),
                        "device": device,
                        "precision": precision,
                        "tiled": str(tiled).lower(),
                        "tile_size": str(tile_size),
                        "tile_stride": str(tile_stride),
                    },
                    files={"image_file": (image_file.filename or "image", payload, image_file.content_type or "application/octet-stream")},
                )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Jetson inference request failed: {exc}") from exc
        try:
            result = response.json()
        except ValueError as exc:
            raise HTTPException(status_code=502, detail="Jetson returned a non-JSON response.") from exc
        if response.is_error:
            raise HTTPException(status_code=response.status_code, detail=result.get("detail", "Jetson inference failed."))
        result.setdefault("metrics", {})["ui_gateway_roundtrip_ms"] = (time.perf_counter() - started) * 1000
        result["tiling"] = {
            "enabled": tiled,
            "automatic": automatic_tiling,
            "tile_size": tile_size,
            "tile_stride": tile_stride,
        }
        return result

    if not 256 <= imgsz <= 2048 or imgsz % 32:
        raise HTTPException(status_code=422, detail="Image size must be a multiple of 32 between 256 and 2048.")
    if not 0.01 <= conf <= 0.95 or not 0.10 <= iou <= 0.95:
        raise HTTPException(status_code=422, detail="Confidence or NMS IoU is outside the supported range.")
    if precision not in {"fp32", "fp16", "int8"}:
        raise HTTPException(status_code=422, detail="Unsupported precision.")
    if device != "cpu" and (not torch.cuda.is_available() or device != "0"):
        raise HTTPException(status_code=422, detail="The selected GPU device is unavailable.")
    if precision == "fp16" and device == "cpu":
        raise HTTPException(status_code=422, detail="FP16 requires CUDA in this inference app.")
    if not 256 <= tile_size <= 2048 or not 128 <= tile_stride <= tile_size:
        raise HTTPException(status_code=422, detail="Tile size or stride is invalid.")

    decode_started = time.perf_counter()
    payload = image_file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB.")
    try:
        image = Image.open(io.BytesIO(payload))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions exceed the configured pixel limit.")
        image.load()
        image = image.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.") from exc
    input_decode_ms = (time.perf_counter() - decode_started) * 1000
    tiled, tile_size, tile_stride, automatic_tiling = _resolve_large_image_tiling(
        image.width, image.height, tiled, tile_size, tile_stride
    )

    checkpoint = (MODEL_ROOT / entry["local_path"]).resolve()
    if not checkpoint.is_relative_to(MODEL_ROOT) or not checkpoint.is_file():
        raise HTTPException(status_code=404, detail="Checkpoint file is missing from the model directory.")

    started = time.perf_counter()
    try:
        detections, measured = WORKER.predict(
            checkpoint,
            image,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
            precision=precision,
            dataset=entry["dataset"],
        )
        annotation_started = time.perf_counter()
        annotated = png_bytes(annotate(image, detections))
        measured["annotation_ms"] = (time.perf_counter() - annotation_started) * 1000
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(exc).__name__}: {exc}",
        ) from exc

    measured["input_decode_ms"] = input_decode_ms
    measured["server_total_ms"] = input_decode_ms + (time.perf_counter() - started) * 1000
    return {
        "filename": image_file.filename or "image",
        "image_width": image.width,
        "image_height": image.height,
        "tiling": {
            "enabled": tiled,
            "automatic": automatic_tiling,
            "tile_size": tile_size,
            "tile_stride": tile_stride,
        },
        "annotated_png": base64.b64encode(annotated).decode("ascii"),
        "detections": detections,
        "metrics": measured,
    }
