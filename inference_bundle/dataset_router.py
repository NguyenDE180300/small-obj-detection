"""ONNX Runtime image-domain router for LEVIR-Ship, Varroa and TinyPerson."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from router_preprocessing import preprocess_image


CLASSES = ("varroa", "levirship", "tinyperson")
DATASET_BY_CLASS = {
    "varroa": "varroa",
    "levirship": "levir_ship",
    "tinyperson": "tinyperson",
}
EXPECTED_SHA256 = "fd513c3fe48bc118da02bfa9ca227fe4ed7352a0c6ae117433b0362904a3688c"
MIN_CONFIDENCE = 0.80


class DatasetRouter:
    """Run the supplied 128x128 ONNX classifier using shared preprocessing."""

    def __init__(self, checkpoint: Path) -> None:
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Dataset-router ONNX model is missing: {checkpoint}")

        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError(f"Dataset-router ONNX SHA-256 mismatch: {digest}")

        # The router is intentionally lightweight and runs on the UI host CPU.
        # Detector inference may still be delegated to Jetson independently.
        self.session = ort.InferenceSession(
            str(checkpoint), providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected the router ONNX model to have one input and one output.")
        if inputs[0].shape[-3:] != [3, 128, 128]:
            raise ValueError(f"Unexpected router input shape: {inputs[0].shape}")
        if outputs[0].shape[-1] != len(CLASSES):
            raise ValueError(f"Unexpected router output shape: {outputs[0].shape}")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    @staticmethod
    def _input(image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as source:
            return preprocess_image(source)

    def predict(self, image_bytes: bytes) -> dict:
        logits = np.asarray(
            self.session.run(
                [self.output_name], {self.input_name: self._input(image_bytes)}
            )[0],
            dtype=np.float32,
        )
        if logits.shape != (1, len(CLASSES)):
            raise ValueError(f"Unexpected router logits shape: {logits.shape}")

        shifted = logits[0] - np.max(logits[0])
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum()
        winner = int(np.argmax(probabilities))
        class_name = CLASSES[winner]
        confidence = float(probabilities[winner])
        return {
            "dataset": DATASET_BY_CLASS[class_name],
            "class_name": class_name,
            "confidence": confidence,
            "accepted": confidence >= MIN_CONFIDENCE,
            "threshold": MIN_CONFIDENCE,
            "probabilities": {
                name: float(probabilities[index])
                for index, name in enumerate(CLASSES)
            },
            "router": "trimmed_squeezenet_128_v1_onnx",
        }
