"""Training orchestration for ML, lightweight smoke mode, and transfer learning."""
from __future__ import annotations
from pathlib import Path
import json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, classification_report
from .config import ROOT, SPLIT_ROOT, MODELS, RESULTS, CLASS_CODES
from .ml_models import model_registry


def _load_features(frame: pd.DataFrame, cache: Path, size: int = 128) -> np.ndarray:
    from .feature_extraction import extract_features
    cache.mkdir(parents=True, exist_ok=True)
    vectors = []
    for row in frame.itertuples():
        key = str(row.sha256) if hasattr(row, "sha256") and row.sha256 else str(row.image_id)
        path = cache / f"{key}.npy"
        if path.exists(): vector = np.load(path)
        else:
            vector = extract_features(Path(row.image_path), size)
            np.save(path, vector)
        vectors.append(vector)
    return np.stack(vectors)


def train_ml(smoke: bool = False, model_names: list[str] | None = None) -> dict:
    if not (SPLIT_ROOT / "train.csv").exists() or not (SPLIT_ROOT / "validation.csv").exists():
        raise FileNotFoundError("Dataset splits are missing. Run `python prepare_data.py --extract` then `python prepare_data.py` first.")
    train = pd.read_csv(SPLIT_ROOT / "train.csv"); val = pd.read_csv(SPLIT_ROOT / "validation.csv")
    if smoke:
        # Bounded smoke run; do not emit or describe accuracy as final.
        train = train.groupby("dx", group_keys=False).head(4).reset_index(drop=True)
        val = val.groupby("dx", group_keys=False).head(2).reset_index(drop=True)
    if train.empty or val.empty: raise ValueError("Train/validation splits are empty; run prepare_data.py first")
    cache = ROOT / "features" / "handcrafted"
    Xtr, Xv = _load_features(train, cache), _load_features(val, cache)
    model_dir = MODELS / ("smoke" if smoke else "") / "ml"
    model_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    import joblib
    from .model_selection import validation_metrics
    scores={}; candidates=model_registry()
    selected_names=model_names or list(candidates)
    missing=set(selected_names)-set(candidates)
    if missing: raise ValueError(f"Unknown ML candidate(s): {sorted(missing)}")
    for name in selected_names:
        model=candidates[name]
        if name=="svm_rbf" and not smoke:
            tuning_path=RESULTS/"metrics"/"optimization.json"
            if tuning_path.exists():
                params=json.loads(tuning_path.read_text(encoding="utf-8")).get("best_params",{})
                if params: model.set_params(**{f"model__{key}":value for key,value in params.items()})
        artifact=model_dir/f"{name}.joblib"
        resumed=False
        if not smoke and artifact.exists():
            try:
                saved=joblib.load(artifact)
                if (saved.get("name")==name and saved.get("class_order")==list(CLASS_CODES)
                        and saved.get("training_rows")==len(train)):
                    model=saved["model"]; resumed=True
                    print(f"Resuming {name} from its saved fitted production artifact.",flush=True)
            except Exception:
                resumed=False
        if not resumed:
            if name=="random_forest" and not smoke:
                # RandomForest supports warm_start, so persist growing tree
                # batches and continue from the last complete batch on restart.
                checkpoint=ROOT/"checkpoints"/"ml"/"random_forest.joblib"
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                total=int(model.get_params()["model__n_estimators"])
                completed=0
                if checkpoint.exists():
                    try:
                        saved=joblib.load(checkpoint)
                        if saved.get("training_rows")==len(train) and saved.get("name")==name:
                            model=saved["model"]; completed=int(saved.get("completed_trees",0))
                            print(f"Resuming random_forest at {completed} saved trees.",flush=True)
                    except Exception:
                        completed=0
                while completed<total:
                    next_count=min(total,completed+50)
                    model.set_params(model__n_estimators=next_count,model__warm_start=True)
                    model.fit(Xtr,train.dx.to_numpy())
                    completed=next_count
                    checkpoint_payload={"model":model,"name":name,"class_order":list(CLASS_CODES),
                                        "training_rows":len(train),"completed_trees":completed}
                    tmp=checkpoint.with_name(checkpoint.stem+".writing.joblib")
                    joblib.dump(checkpoint_payload,tmp); os.replace(tmp,checkpoint)
                model.set_params(model__warm_start=False)
            else:
                model.fit(Xtr,train.dx.to_numpy())
            # Persist immediately after fit, before validation/calibration, so a
            # shutdown during those later steps does not repeat model fitting.
            payload={"model":model,"name":name,"class_order":list(CLASS_CODES),
                     "training_rows":len(train),"training_partition":"full_train" if not smoke else "smoke"}
            tmp=artifact.with_name(artifact.stem+".writing.joblib")
            joblib.dump(payload,tmp)
            os.replace(tmp,artifact)
        raw=model.predict_proba(Xv); model_classes=list(model.classes_)
        probabilities=np.zeros((len(val),len(CLASS_CODES)),dtype=np.float64)
        for column,label in enumerate(model_classes): probabilities[:,CLASS_CODES.index(str(label))]=raw[:,column]
        scores[name]=validation_metrics(val.dx.to_numpy(),probabilities)
        if not smoke:
            from .calibration import fit_temperature
            calibration={"method":"scalar temperature scaling","fit_split":"validation","class_order":list(CLASS_CODES),
                         "temperature":fit_temperature(probabilities,val.dx.to_numpy(),CLASS_CODES)}
            calibration_path=model_dir/f"{name}.temperature.json"
            calibration_path.write_text(json.dumps(calibration,indent=2),encoding="utf-8")
            from .model_registry import register_candidate
            register_candidate(name,"ml",model_dir/f"{name}.joblib",scores[name],calibration_path.relative_to(MODELS).as_posix())
        pred_dir=RESULTS/"predictions"; pred_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(pred_dir/f"validation_{'smoke_' if smoke else ''}{name}.npz",probabilities=probabilities,labels=val.dx.to_numpy())
        del model,raw,probabilities
        import gc; gc.collect()
    if not smoke and (RESULTS/"metrics"/"ml_validation.json").exists():
        prior=json.loads((RESULTS/"metrics"/"ml_validation.json").read_text(encoding="utf-8"))["validation_metrics"]
        scores={**prior,**scores}
    best=max(scores,key=lambda n:(scores[n]["macro_f1"],scores[n]["balanced_accuracy"],scores[n].get("melanoma_sensitivity",0)))
    result = {"selected_model": best, "selection_metric": "validation macro F1", "smoke_test_only": smoke,
              "validation_metrics": scores, "class_order": list(CLASS_CODES), "trained_at_epoch": int(time.time())}
    (RESULTS / "metrics" / ("smoke_ml.json" if smoke else "ml_validation.json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train_dl(architecture: str = "efficientnetb0", smoke: bool = False) -> dict:
    try: import tensorflow as tf
    except ImportError as exc: raise RuntimeError("Install TensorFlow with: py -3.11 -m pip install -r requirements.txt") from exc
    from .dl_models import build_model, load_model as load_dl_model
    if not (SPLIT_ROOT / "train.csv").exists() or not (SPLIT_ROOT / "validation.csv").exists():
        raise FileNotFoundError("Dataset splits are missing. Run `python prepare_data.py --extract` then `python prepare_data.py` first.")
    train = pd.read_csv(SPLIT_ROOT / "train.csv"); val = pd.read_csv(SPLIT_ROOT / "validation.csv")
    if smoke:
        train = train.groupby("dx", group_keys=False).head(2); val = val.groupby("dx", group_keys=False).head(1)
    class_to_id = {c: i for i, c in enumerate(CLASS_CODES)}
    size = 224; batch = 4 if smoke else 8
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass  # TensorFlow runtime may already be initialized by an embedding caller.
    tf.keras.utils.set_random_seed(42)
    from sklearn.utils.class_weight import compute_class_weight
    weights=compute_class_weight(class_weight="balanced",classes=np.asarray(CLASS_CODES),y=train.dx.to_numpy())
    class_weights={i:float(weight) for i,weight in enumerate(weights)}
    weight_tensor=tf.constant([class_weights[i] for i in range(7)],dtype=tf.float32)
    def dataset(frame, training=False):
        paths = frame.image_path.astype(str).to_numpy(); labels = frame.dx.map(class_to_id).to_numpy(np.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        def load(path, label):
            image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
            image = tf.image.resize(image, (size, size))
            if training:
                image = tf.image.random_flip_left_right(image); image = tf.image.random_flip_up_down(image)
                image = tf.image.rot90(image, tf.random.uniform([], 0, 4, dtype=tf.int32))
                image = tf.image.random_brightness(image, 0.04); image = tf.clip_by_value(image, 0., 255.)
            target=tf.one_hot(label, 7)
            return (image,target,tf.gather(weight_tensor,label)) if training else (image,target)
        ds = ds.map(load, num_parallel_calls=2)
        if training: ds = ds.shuffle(min(len(frame), 512), seed=42)
        return ds.batch(batch).prefetch(1)
    out = MODELS / ("smoke" if smoke else "") / "dl"; out.mkdir(parents=True, exist_ok=True)
    history_dir=RESULTS/"training_history"/("smoke" if smoke else ""); history_dir.mkdir(parents=True,exist_ok=True)
    checkpoint_root=ROOT/"checkpoints"/("smoke" if smoke else "")/"dl"/architecture; checkpoint_root.mkdir(parents=True,exist_ok=True)
    head_path=out/f"{architecture}_head_best.keras"; head_record=history_dir/f"{architecture}_head.json"
    head_last=checkpoint_root/"head_last.keras"; head_state=checkpoint_root/"head_state.json"
    fine_path=out/f"{architecture}_finetune_best.keras"; fine_record=history_dir/f"{architecture}_finetune.json"
    fine_last=checkpoint_root/"finetune_last.keras"; fine_state=checkpoint_root/"finetune_state.json"
    head_history_data=None
    if head_record.exists() and head_path.exists():
        head_history_data=json.loads(head_record.read_text(encoding="utf-8"))
        model=load_dl_model(tf,head_path,compile=False)
        head_best=float(head_history_data["best_val_loss"])
    else:
        head_start=0
        if head_last.exists() and head_state.exists():
            model=load_dl_model(tf,head_last,compile=True)
            head_start=int(json.loads(head_state.read_text(encoding="utf-8"))["completed_epochs"])
            print(f"Resuming {architecture} head from completed epoch {head_start}.",flush=True)
        else:
            model=build_model(architecture,size)
            model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3),loss="categorical_crossentropy",metrics=["accuracy"])
        from .resume import resume_callback
        head_callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.2,patience=2,min_lr=1e-6,verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=2 if smoke else 5,restore_best_weights=True),
            resume_callback(tf,head_last,head_path,head_state)]
        target_epochs=1 if smoke else 15
        if head_start<target_epochs:
            model.fit(dataset(train,True),validation_data=dataset(val),initial_epoch=head_start,epochs=target_epochs,callbacks=head_callbacks,verbose=2)
        head_checkpoint_state=json.loads(head_state.read_text(encoding="utf-8"))
        head_best=float(head_checkpoint_state["best_val_loss"])
        head_history_data={"epochs":int(head_checkpoint_state["completed_epochs"]),"best_val_loss":head_best,
                           **head_checkpoint_state.get("history",{})}
        head_record.write_text(json.dumps(head_history_data,indent=2),encoding="utf-8")
        model=load_dl_model(tf,head_path,compile=False)
    selected_path=head_path; fine_history_data=None
    if not smoke and architecture.lower()!="cnn":
        if fine_record.exists() and fine_path.exists():
            fine_history_data=json.loads(fine_record.read_text(encoding="utf-8"))
            if float(fine_history_data["best_val_loss"])<head_best: selected_path=fine_path
        else:
            fine_start=0
            if fine_last.exists() and fine_state.exists():
                model=load_dl_model(tf,fine_last,compile=True)
                fine_start=int(json.loads(fine_state.read_text(encoding="utf-8"))["completed_epochs"])
                print(f"Resuming {architecture} fine-tuning from completed epoch {fine_start}.",flush=True)
            else:
                from .dl_models import get_backbone
                backbone=get_backbone(model); backbone.trainable=True
                cut=max(0,len(backbone.layers)-30)
                for index,layer in enumerate(backbone.layers):
                    layer.trainable=index>=cut and not isinstance(layer,tf.keras.layers.BatchNormalization)
                model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-5),loss="categorical_crossentropy",metrics=["accuracy"])
            from .resume import resume_callback
            fine_callbacks=[
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.2,patience=2,min_lr=1e-7,verbose=1),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=5,restore_best_weights=True),
                resume_callback(tf,fine_last,fine_path,fine_state)]
            if fine_start<10:
                model.fit(dataset(train,True),validation_data=dataset(val),initial_epoch=fine_start,epochs=10,callbacks=fine_callbacks,verbose=2)
            fine_checkpoint_state=json.loads(fine_state.read_text(encoding="utf-8"))
            fine_best=float(fine_checkpoint_state["best_val_loss"])
            fine_history_data={"epochs":int(fine_checkpoint_state["completed_epochs"]),"best_val_loss":fine_best,
                               **fine_checkpoint_state.get("history",{})}
            fine_record.write_text(json.dumps(fine_history_data,indent=2),encoding="utf-8")
            if fine_best<head_best: selected_path=fine_path
    final_path=out/f"{architecture}.keras"
    import shutil
    shutil.copy2(selected_path,final_path)
    final_model=load_dl_model(tf,final_path,compile=False)
    validation_probabilities=final_model.predict(dataset(val),verbose=0)
    from .model_selection import validation_metrics
    val_metrics=validation_metrics(val.dx.to_numpy(),validation_probabilities)
    pred_dir=RESULTS/"predictions"; pred_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(pred_dir/f"validation_{'smoke_' if smoke else ''}{architecture}.npz",probabilities=validation_probabilities,labels=val.dx.to_numpy())
    calibration=None
    if not smoke:
        from .calibration import fit_temperature
        calibration={"method":"scalar temperature scaling","fit_split":"validation","class_order":list(CLASS_CODES),
                     "temperature":fit_temperature(validation_probabilities,val.dx.to_numpy(),CLASS_CODES)}
        calibration_path=out/f"{architecture}.temperature.json"
        calibration_path.write_text(json.dumps(calibration,indent=2),encoding="utf-8")
        from .model_registry import register_candidate
        register_candidate(architecture,"dl",final_path,val_metrics,calibration_path.relative_to(MODELS).as_posix())
    else:
        (RESULTS/"metrics"/f"smoke_{architecture}.json").write_text(json.dumps({"smoke_test_only":True,"validation_metrics":val_metrics},indent=2),encoding="utf-8")
    payload={"head":head_history_data,
             "fine_tune":fine_history_data,
             "selected_checkpoint":selected_path.name,"selection_metric":"validation loss",
             "validation_metrics":val_metrics,"calibration_temperature":None if calibration is None else calibration["temperature"]}
    (history_dir/f"{architecture}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    epochs_ran=int(head_history_data["epochs"])+(int(fine_history_data["epochs"]) if fine_history_data else 0)
    del final_model,validation_probabilities
    import gc; gc.collect()
    return {"model": architecture, "epochs_ran": epochs_ran, "smoke_test_only": smoke, "history": payload}


def train_deep_embedding_xgb() -> dict:
    """Fit XGBoost on EfficientNet embeddings from train data; select and calibrate on validation."""
    encoder_path=MODELS/"dl"/"efficientnetb0.keras"
    if not encoder_path.exists(): raise FileNotFoundError("Train EfficientNetB0 first; its production encoder is required for deep embeddings.")
    train=pd.read_csv(SPLIT_ROOT/"train.csv"); val=pd.read_csv(SPLIT_ROOT/"validation.csv")
    from .deep_features import extract_dataset_embeddings
    cache=ROOT/"features"/"efficientnetb0_embeddings"
    print("Extracting training embeddings in streaming batches; cached vectors will be reused on resume.",flush=True)
    Xtr=extract_dataset_embeddings(train,encoder_path,cache)
    Xv=extract_dataset_embeddings(val,encoder_path,cache)
    from .ml_models import model_registry
    model=model_registry()["xgboost"]
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights=compute_sample_weight(class_weight="balanced",y=train.dx.to_numpy())
    model.fit(Xtr,train.dx.to_numpy(),model__sample_weight=sample_weights)
    classes=list(model.classes_); raw=model.predict_proba(Xv)
    probabilities=np.zeros((len(val),len(CLASS_CODES)),dtype=np.float64)
    for column,label in enumerate(classes): probabilities[:,CLASS_CODES.index(str(label))]=raw[:,column]
    from .model_selection import validation_metrics
    metrics=validation_metrics(val.dx.to_numpy(),probabilities)
    model_dir=MODELS/"ml"; model_dir.mkdir(parents=True,exist_ok=True)
    import joblib
    artifact=model_dir/"xgboost_deep.joblib"
    joblib.dump({"model":model,"name":"xgboost_deep","class_order":list(CLASS_CODES),
                 "feature_source":"EfficientNetB0 trained backbone global average pooled embeddings"},artifact)
    from .calibration import fit_temperature
    calibration={"method":"scalar temperature scaling","fit_split":"validation","class_order":list(CLASS_CODES),
                 "temperature":fit_temperature(probabilities,val.dx.to_numpy(),CLASS_CODES)}
    calibration_path=model_dir/"xgboost_deep.temperature.json"
    calibration_path.write_text(json.dumps(calibration,indent=2),encoding="utf-8")
    pred_dir=RESULTS/"predictions"; pred_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(pred_dir/"validation_xgboost_deep.npz",probabilities=probabilities,labels=val.dx.to_numpy())
    from .model_registry import register_candidate
    register_candidate("xgboost_deep","hybrid",artifact,metrics,calibration_path.relative_to(MODELS).as_posix())
    out=RESULTS/"metrics"; out.mkdir(parents=True,exist_ok=True)
    (out/"xgboost_deep_validation.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    return {"model":"xgboost_deep","metrics":metrics,"calibration_temperature":calibration["temperature"]}
