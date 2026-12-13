"""Lazy TensorFlow model builders; importing the project does not require TensorFlow."""
from __future__ import annotations


def build_model(name: str, input_size: int = 224, num_classes: int = 7, weights: str | None = "imagenet"):
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("TensorFlow is not installed. Install requirements.txt under Python 3.11.") from exc
    inputs = tf.keras.Input((input_size, input_size, 3), name="image")
    if name.lower() == "cnn":
        x = inputs
        for filters in (32, 64, 128, 256):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
            x = tf.keras.layers.BatchNormalization()(x); x = tf.keras.layers.Activation("relu")(x)
            x = tf.keras.layers.MaxPooling2D()(x); x = tf.keras.layers.Dropout(0.15)(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
    else:
        constructors = {"efficientnetb0": tf.keras.applications.EfficientNetB0,
                        "mobilenetv3": tf.keras.applications.MobileNetV3Small,
                        "mobilenetv3small": tf.keras.applications.MobileNetV3Small,
                        "densenet121": tf.keras.applications.DenseNet121,
                        "resnet50": tf.keras.applications.ResNet50}
        if name.lower() not in constructors: raise ValueError(f"Unsupported architecture: {name}")
        backbone_input = inputs
        if name.lower() == "densenet121":
            backbone_input = tf.keras.layers.Lambda(tf.keras.applications.densenet.preprocess_input, name="densenet_preprocess")(inputs)
        elif name.lower() == "resnet50":
            backbone_input = tf.keras.layers.Lambda(tf.keras.applications.resnet50.preprocess_input, name="resnet_preprocess")(inputs)
        backbone = constructors[name.lower()](include_top=False, weights=weights,
                                               input_shape=(input_size,input_size,3),pooling="avg")
        backbone.trainable = False
        x = backbone(backbone_input)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name=f"dermascan_{name.lower()}")


def get_backbone(model):
    """Return the nested pretrained Keras application model across Keras versions."""
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("TensorFlow is required") from exc
    for layer in model.layers:
        if isinstance(layer,tf.keras.Model) and layer is not model:
            return layer
    raise ValueError("No nested transfer-learning backbone found")


def load_model(tf, path, compile: bool = False):
    """Load project Keras artifacts, including the serialised DenseNet preprocessor."""
    custom_objects={"preprocess_input":tf.keras.applications.densenet.preprocess_input}
    return tf.keras.models.load_model(path,compile=compile,custom_objects=custom_objects)
