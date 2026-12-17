# SiteScan Trained Model Slot

By default, SiteScan runs in **CV Structural Change + Demo Calibration Mode** (`is_trained_model: false`), computing deterministic damage indicators from pre/post OpenCV structural similarity (SSIM), edge disruption, Lab color shift, and texture chaos.

## Plugging in a Real Trained Deep-Learning Model

To enable real neural network inference (`model_mode: "trained_onnx"`, `is_trained_model: true`):

1. Export your trained Siamese / xBD building damage classifier (e.g. PyTorch ResNet/UNet/ConvNeXt trained on xBD) to ONNX format:
   - **Input tensor**: `float32` shape `(1, 6, 128, 128)` — concatenated `[pre_rgb, post_rgb]` normalized to `[0.0, 1.0]`.
   - **Output tensor**: `float32` logits shape `(1, 4)` corresponding to `["No Damage", "Minor Damage", "Major Damage", "Destroyed"]`.
2. Save the ONNX file as:
   `models/sitescan_damage_classifier.onnx`
   (or set the environment variable `SITESCAN_MODEL_PATH=/path/to/your_model.onnx`).
3. Restart the SiteScan server. Both `onnxruntime` (if installed) and `cv2.dnn.readNetFromONNX` are supported automatically.
