"""Atomic full-model epoch checkpoints for interruption-safe Keras training."""
from __future__ import annotations
import json, math, os
from pathlib import Path


def resume_callback(tf, last_path: Path, best_path: Path, state_path: Path):
    """Create a callback that saves optimizer/model state each epoch and best val loss."""
    class AtomicEpochCheckpoint(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.state={"completed_epochs":0,"best_val_loss":float("inf"),"history":{}}
            if state_path.exists():
                try: self.state=json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError,json.JSONDecodeError): pass
        def _save(self, path):
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_name(path.stem+".writing.keras")
            if temp.exists(): temp.unlink()
            self.model.save(temp,overwrite=True)
            os.replace(temp,path)
        def on_epoch_end(self, epoch, logs=None):
            logs=logs or {}
            self._save(last_path)
            value=float(logs.get("val_loss",math.inf))
            if math.isfinite(value) and value<float(self.state.get("best_val_loss",math.inf)):
                self._save(best_path); self.state["best_val_loss"]=value
            self.state["completed_epochs"]=int(epoch)+1
            for key,val in logs.items():
                if val is not None: self.state.setdefault("history",{}).setdefault(key,[]).append(float(val))
            temp_state=state_path.with_suffix(".tmp")
            temp_state.write_text(json.dumps(self.state,indent=2),encoding="utf-8")
            os.replace(temp_state,state_path)
    return AtomicEpochCheckpoint()
