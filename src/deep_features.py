"""Optional ImageNet transfer embeddings for downstream classical classifiers."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .preprocessing import load_rgb


def extractor(architecture: str = "efficientnetb0", image_size: int = 224):
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("TensorFlow is required for deep feature extraction") from exc
    constructors={"efficientnetb0":tf.keras.applications.EfficientNetB0,
                  "mobilenetv3":tf.keras.applications.MobileNetV3Small,
                  "densenet121":tf.keras.applications.DenseNet121}
    key=architecture.lower()
    if key not in constructors: raise ValueError(f"Unsupported feature backbone: {architecture}")
    return constructors[key](include_top=False,weights="imagenet",pooling="avg",input_shape=(image_size,image_size,3))


def extract_embedding(path: Path, model, image_size: int = 224) -> np.ndarray:
    image=load_rgb(path,image_size).astype(np.float32)
    if "densenet" in model.name.lower():
        import tensorflow as tf
        image=tf.keras.applications.densenet.preprocess_input(image)
    embedding=model.predict(image[None,...],verbose=0)[0]
    return np.asarray(embedding,dtype=np.float32)


def extract_dataset_embeddings(frame, trained_model_path: Path, cache_dir: Path, batch_size: int = 8,
                               image_size: int = 224) -> np.ndarray:
    """Stream a manifest through the trained EfficientNet backbone and cache each vector on disk."""
    import tensorflow as tf
    cache_dir.mkdir(parents=True,exist_ok=True)
    cache_paths=[]; missing=[]; missing_rows=[]
    for row in frame.itertuples():
        key=str(row.sha256) if hasattr(row,"sha256") and row.sha256 else str(row.image_id)
        cache_path=cache_dir/f"{key}.npy"; cache_paths.append(cache_path)
        if not cache_path.exists(): missing.append(str(row.image_path)); missing_rows.append((len(cache_paths)-1,cache_path))
    if missing:
        trained=tf.keras.models.load_model(trained_model_path,compile=False)
        from .dl_models import get_backbone
        try: backbone=get_backbone(trained)
        except ValueError as exc: raise ValueError("The selected encoder has no transfer-learning backbone") from exc
        # Re-call the nested backbone on the loaded classifier's input. Using
        # ``backbone.output`` directly points at the backbone's private graph
        # input after Keras 3 reloads and can raise a KeyError during predict.
        encoder=tf.keras.Model(trained.inputs,backbone(trained.inputs,training=False),
                               name=f"{backbone.name}_embedding_encoder")
        ds=tf.data.Dataset.from_tensor_slices(missing)
        ds=ds.map(lambda p:(tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(p),channels=3),(image_size,image_size))),
                  num_parallel_calls=2).batch(batch_size).prefetch(1)
        embeddings=encoder.predict(ds,verbose=1)
        for (row_index,path),vector in zip(missing_rows,embeddings):
            temp=path.with_suffix(".npy.tmp")
            with temp.open("wb") as f: np.save(f,np.asarray(vector,dtype=np.float32))
            temp.replace(path)
        del trained,encoder,ds,embeddings
    return np.stack([np.load(path) for path in cache_paths]).astype(np.float32,copy=False)
