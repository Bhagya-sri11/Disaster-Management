import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from app.config import DAMAGE_CLASSES, DEFAULT_ONNX_MODEL_PATH

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


class DamageModelEngine:
    """
    Wraps optional trained ONNX deep-learning inference (via onnxruntime or OpenCV DNN)
    and transparent OpenCV Siamese structural change analysis when no trained
    disaster-damage checkpoint is present.
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        env_path = os.environ.get("SITESCAN_MODEL_PATH")
        self.model_path = Path(env_path) if env_path else (model_path or DEFAULT_ONNX_MODEL_PATH)
        self.ort_session = None
        self.cv_net = None
        self.is_trained_model = False
        self.model_mode = "cv_demo_heuristic"
        self.model_name = "OpenCV Siamese Structural Change + Demo Calibration"
        self.model_disclaimer = (
            "Demo Calibration Mode: Damage classes and confidence scores are computed "
            "deterministically from real OpenCV pre/post structural, edge, texture, and "
            "color-shift metrics. No xBD-trained deep-learning weights are currently loaded."
        )
        self._try_load_model()

    def _try_load_model(self) -> None:
        if not self.model_path.exists():
            return

        if ort is not None:
            try:
                self.ort_session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
                self.is_trained_model = True
                self.model_mode = "trained_onnx"
                self.model_name = f"ONNX Deep Siamese Classifier ({self.model_path.name})"
                self.model_disclaimer = (
                    f"Trained ONNX model loaded from {self.model_path.name}."
                )
                return
            except Exception:
                self.ort_session = None

        try:
            self.cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.is_trained_model = True
            self.model_mode = "trained_onnx"
            self.model_name = f"OpenCV-DNN ONNX Classifier ({self.model_path.name})"
            self.model_disclaimer = (
                f"Trained ONNX model loaded via OpenCV DNN from {self.model_path.name}."
            )
        except Exception:
            self.cv_net = None

    def get_metadata(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_mode": self.model_mode,
            "is_trained_model": self.is_trained_model,
            "model_disclaimer": self.model_disclaimer,
            "onnx_path": str(self.model_path),
            "onnxruntime_available": ort is not None,
        }

    def predict_from_onnx(
        self, pre_crop_bgr: np.ndarray, post_crop_bgr: np.ndarray
    ) -> Optional[Dict[str, float]]:
        """
        Run a trained 6-channel [pre_rgb, post_rgb] (1, 6, 128, 128) ONNX model
        if loaded. Returns class probability dict or None if unavailable.
        """
        if not self.is_trained_model:
            return None

        pre_rgb = cv2.cvtColor(cv2.resize(pre_crop_bgr, (128, 128)), cv2.COLOR_BGR2RGB)
        post_rgb = cv2.cvtColor(cv2.resize(post_crop_bgr, (128, 128)), cv2.COLOR_BGR2RGB)
        tensor = np.concatenate(
            [pre_rgb.astype(np.float32) / 255.0, post_rgb.astype(np.float32) / 255.0],
            axis=2,
        )
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # (1, 6, 128, 128)

        logits = None
        if self.ort_session is not None:
            input_name = self.ort_session.get_inputs()[0].name
            outputs = self.ort_session.run(None, {input_name: tensor})
            logits = np.asarray(outputs[0]).reshape(-1)
        elif self.cv_net is not None:
            self.cv_net.setInput(tensor)
            logits = np.asarray(self.cv_net.forward()).reshape(-1)

        if logits is None or logits.size != len(DAMAGE_CLASSES):
            return None

        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / (exp_l.sum() + 1e-8)
        return {cls: round(float(p), 4) for cls, p in zip(DAMAGE_CLASSES, probs)}


_ENGINE_SINGLETON: Optional[DamageModelEngine] = None


def get_model_engine() -> DamageModelEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        _ENGINE_SINGLETON = DamageModelEngine()
    return _ENGINE_SINGLETON
