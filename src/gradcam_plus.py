"""Grad-CAM++ visualization for actual differentiable Keras convolutional models."""
from __future__ import annotations
import numpy as np


def gradcam_plus(model, image: np.ndarray, layer_name: str | None = None, class_index: int | None = None) -> np.ndarray:
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("TensorFlow is required for Grad-CAM++") from exc
    if layer_name is None:
        convs=[layer for layer in model.layers if isinstance(layer,tf.keras.layers.Conv2D)]
        if not convs: raise ValueError("No convolutional feature layer found")
        layer_name=convs[-1].name
    probe=tf.keras.Model(model.inputs,[model.get_layer(layer_name).output,model.output])
    batch=np.expand_dims(image.astype(np.float32),0)
    with tf.GradientTape() as tape:
        activations,predictions=probe([batch],training=False)
        index=int(tf.argmax(predictions[0])) if class_index is None else int(class_index)
        score=predictions[:,index]
    gradients=tape.gradient(score,activations)
    first=tf.nn.relu(gradients)
    second=gradients*gradients
    third=second*gradients
    sum_activations=tf.reduce_sum(activations,axis=(1,2),keepdims=True)
    alpha=second/(2*second+sum_activations*third+1e-8)
    alpha=tf.where(tf.math.is_finite(alpha),alpha,tf.zeros_like(alpha))
    weights=tf.reduce_sum(alpha*first,axis=(1,2),keepdims=True)
    heatmap=tf.reduce_sum(weights*activations,axis=-1)[0]
    heatmap=tf.nn.relu(heatmap)
    return (heatmap/(tf.reduce_max(heatmap)+1e-8)).numpy()
