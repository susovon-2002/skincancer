"""Optional gradient and occlusion explanations for compatible saved TensorFlow models."""
from __future__ import annotations
import numpy as np


def _normalized_map(values):
    values=np.asarray(values,dtype=np.float32)
    values=np.maximum(values,0)
    maximum=float(values.max()) if values.size else 0.0
    return values/maximum if maximum>1e-9 else np.zeros_like(values)


def integrated_gradients(model, image: np.ndarray, class_index: int, steps: int = 24) -> np.ndarray:
    """Integrated gradients relative to a black baseline; class score attribution only."""
    import tensorflow as tf
    x=tf.convert_to_tensor(image[None,...],dtype=tf.float32)
    baseline=tf.zeros_like(x); total=tf.zeros_like(x)
    for alpha in tf.linspace(0.0,1.0,int(np.clip(steps,8,64))):
        sample=baseline+alpha*(x-baseline)
        with tf.GradientTape() as tape:
            tape.watch(sample); score=model(sample,training=False)[:,int(class_index)]
        grad=tape.gradient(score,sample)
        if grad is not None: total+=grad
    attribution=(x-baseline)*total/float(np.clip(steps,8,64))
    heat=tf.reduce_sum(tf.abs(attribution),axis=-1)[0].numpy()
    return _normalized_map(heat)


def saliency_map(model, image: np.ndarray, class_index: int) -> np.ndarray:
    """Absolute input-gradient saliency for one model class score."""
    import tensorflow as tf
    x=tf.convert_to_tensor(image[None,...],dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x); score=model(x,training=False)[:,int(class_index)]
    grad=tape.gradient(score,x)
    if grad is None: raise ValueError("This model does not expose an input gradient.")
    return _normalized_map(tf.reduce_mean(tf.abs(grad),axis=-1)[0].numpy())


def occlusion_sensitivity(model, image: np.ndarray, class_index: int, patch: int = 32, stride: int = 32) -> np.ndarray:
    """Coarse class-score reduction when local patches are replaced by the image mean."""
    x=np.asarray(image,dtype=np.float32); h,w=x.shape[:2]
    baseline=np.mean(x,axis=(0,1),keepdims=True)
    original=float(model.predict(x[None,...],verbose=0)[0,int(class_index)])
    heat=np.zeros((h,w),dtype=np.float32); counts=np.zeros((h,w),dtype=np.float32)
    for y in range(0,h,int(stride)):
        for xx in range(0,w,int(stride)):
            y2=min(h,y+patch); x2=min(w,xx+patch); occluded=x.copy(); occluded[y:y2,xx:x2]=baseline
            score=float(model.predict(occluded[None,...],verbose=0)[0,int(class_index)])
            heat[y:y2,xx:x2]=max(0.0,original-score); counts[y:y2,xx:x2]+=1
    heat/=np.maximum(counts,1)
    return _normalized_map(heat)
