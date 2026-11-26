FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    CUSTOM_CODE_ROOT=/app/custom_code MODEL_ROOT=/models \
    YOLO_CONFIG_DIR=/tmp/ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY inference_bundle/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY ultralytics /app/custom_code/ultralytics
COPY inference_bundle/*.py /app/ui/
COPY inference_bundle/recommended_models.json /app/ui/
COPY inference_bundle/classifier_router_squeezenet_trimmed_128_v1_cuda.onnx /app/ui/
COPY inference_bundle/static /app/ui/static
COPY inference_bundle/jetson_api/Logo_Trường_Đại_học_FPT.svg.webp /app/Logo_Trường_Đại_học_FPT.svg.webp

ENV PYTHONPATH=/app/custom_code:/app/ui
EXPOSE 8501
CMD ["uvicorn", "app:app", "--app-dir", "/app/ui", "--host", "0.0.0.0", "--port", "8501"]
