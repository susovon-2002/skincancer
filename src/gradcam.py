"""Grad-CAM for actual differentiable seven-class Keras models."""
from __future__ import annotations
import numpy as np


def gradcam(model, image: np.ndarray, layer_name: str | None = None, class_index: int | None = None) -> np.ndarray:
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("TensorFlow is required for Grad-CAM") from exc
    if layer_name is None:
        candidates = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
        if not candidates: raise ValueError("No convolutional feature layer found")
        layer_name = candidates[-1].name
    target = model.get_layer(layer_name)
    probe = tf.keras.Model(model.inputs, [target.output, model.output])
    batch = np.expand_dims(image.astype(np.float32), 0)
    with tf.GradientTape() as tape:
        features, predictions = probe([batch], training=False)
        index = int(tf.argmax(predictions[0])) if class_index is None else class_index
        score = predictions[:, index]
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heatmap = tf.reduce_sum(weights * features, axis=-1)[0]
    heatmap = tf.maximum(heatmap, 0)
    return (heatmap / (tf.reduce_max(heatmap) + 1e-8)).numpy()
