"""Grad-CAM explainability module for visualizing CNN spatial attention on face crops."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from ml.config import EMOTION_LABELS

GRADCAM_EXPLANATION = (
    "Grad-CAM highlights image regions whose spatial feature activations contributed most "
    "to the predicted class score. It illustrates model attention patterns rather than "
    "definitive proof of human emotion reasoning."
)


def find_last_conv_layer_name(model: keras.Model) -> str:
    """Locate the target convolutional activation layer for Grad-CAM."""
    preferred_names = ("last_conv_relu", "last_conv")
    layer_names = {layer.name for layer in model.layers}
    for candidate in preferred_names:
        if candidate in layer_names:
            return candidate

    # Fallback: walk backward to find the last 4D feature-map layer (Conv2D or Activation).
    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None:
            try:
                output_shape = layer.output.shape
            except Exception:
                continue
        if isinstance(output_shape, tuple) and len(output_shape) == 4:
            if isinstance(layer, (keras.layers.Conv2D, keras.layers.Activation, keras.layers.ReLU)):
                return layer.name

    raise ValueError(
        "No compatible 4D convolutional layer found in the model for Grad-CAM."
    )


def compute_gradcam_heatmap(
    model: keras.Model,
    preprocessed_face: np.ndarray,
    target_class_index: int | None = None,
    layer_name: str | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single (1, 48, 48, 1) face crop.

    Returns:
        (heatmap_2d, class_index, class_probability)
    """
    if preprocessed_face.ndim == 3:
        preprocessed_face = preprocessed_face[np.newaxis, ...]

    target_layer_name = layer_name or find_last_conv_layer_name(model)
    target_layer = model.get_layer(target_layer_name)

    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    input_tensor = tf.convert_to_tensor(preprocessed_face, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        if target_class_index is None:
            class_idx = int(tf.argmax(predictions[0]).numpy())
        else:
            class_idx = int(target_class_index)
        class_channel = predictions[:, class_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradient computation returned None.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val.numpy()) > 1e-8:
        heatmap = heatmap / max_val

    return heatmap.numpy().astype(np.float32), class_idx, float(predictions[0, class_idx].numpy())


def _encode_png_b64(img: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode Grad-CAM visualization as PNG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def generate_gradcam_visuals(
    model: keras.Model,
    raw_face_uint8: np.ndarray,
    target_class_index: int | None = None,
    display_size: int = 192,
    alpha: float = 0.45,
) -> dict[str, Any]:
    """Generate original face, heatmap overlay, and side-by-side Grad-CAM visual outputs."""
    if raw_face_uint8.ndim == 3:
        raw_face_uint8 = raw_face_uint8[:, :, 0]

    resized_48 = cv2.resize(raw_face_uint8, (48, 48), interpolation=cv2.INTER_AREA)
    model_input = (resized_48.astype(np.float32) / 255.0)[np.newaxis, ..., np.newaxis]

    heatmap, class_idx, prob = compute_gradcam_heatmap(
        model=model,
        preprocessed_face=model_input,
        target_class_index=target_class_index,
    )

    face_display_gray = cv2.resize(
        resized_48, (display_size, display_size), interpolation=cv2.INTER_CUBIC
    )
    face_display_bgr = cv2.cvtColor(face_display_gray, cv2.COLOR_GRAY2BGR)

    heatmap_resized = cv2.resize(
        heatmap, (display_size, display_size), interpolation=cv2.INTER_CUBIC
    )
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(face_display_bgr, 1.0 - alpha, heatmap_colored, alpha, 0.0)
    divider = np.full((display_size, 6, 3), 255, dtype=np.uint8)
    side_by_side = np.hstack([face_display_bgr, divider, overlay])

    return {
        "target_emotion": EMOTION_LABELS[class_idx],
        "target_probability": round(prob, 6),
        "target_layer": find_last_conv_layer_name(model),
        "original_face_base64": _encode_png_b64(face_display_bgr),
        "heatmap_overlay_base64": _encode_png_b64(overlay),
        "side_by_side_base64": _encode_png_b64(side_by_side),
        "explanation": GRADCAM_EXPLANATION,
    }


def save_gradcam_comparison(side_by_side_base64: str, output_path: Path) -> Path:
    """Decode and save a generated side-by-side Grad-CAM PNG to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(side_by_side_base64))
    return output_path
