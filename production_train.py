"""Sequential, resumable production run with RSS monitoring and per-stage logs."""
from __future__ import annotations
import argparse, csv, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import psutil
from src.config import ROOT, MODELS, RESULTS, CLASS_CODES

STAGES=[
    ("efficientnetb0",["train.py","--mode","dl","--model","efficientnetb0"]),
    ("mobilenetv3",["train.py","--mode","dl","--model","mobilenetv3"]),
    ("xgboost_deep",["train.py","--mode","hybrid"]),
    ("optimization",["optimize.py","--trials","2"]),
    ("svm_rbf",["train.py","--mode","ml","--model","svm_rbf"]),
    ("random_forest",["train.py","--mode","ml","--model","random_forest"]),
    ("cnn",["train.py","--mode","dl","--model","cnn"]),
    ("densenet121",["train.py","--mode","dl","--model","densenet121"]),
    ("ensemble",["build_ensemble.py"]),
    ("evaluate",["evaluate.py"]),
    ("verify_inference",["verify_inference.py"]),
]


def preflight() -> dict:
    audit=json.loads((RESULTS/"dataset_audit.json").read_text(encoding="utf-8"))
    summary=json.loads((ROOT/"dataset"/"splits"/"split_summary.json").read_text(encoding="utf-8"))
    assert audit["metadata_rows"]==10015 and audit["unique_image_ids"]==10015 and audit["valid_image_files"]==10015
    assert audit["invalid_image_files"]==0 and audit["missing_images"]==0
    sets={name:set(__import__("pandas").read_csv(ROOT/"dataset"/"splits"/f"{name}.csv").split_group)
          for name in ("train","validation","test")}
    for left,right in (("train","validation"),("train","test"),("validation","test")):
        if sets[left]&sets[right]: raise RuntimeError(f"Leakage found between {left} and {right}")
    disk=psutil.disk_usage(str(ROOT))
    ram=psutil.virtual_memory()
    if disk.free<20*1024**3: raise RuntimeError("Less than 20 GB free; stopping before model checkpoints risk filling the disk.")
    return {"dataset_images":audit["valid_image_files"],"metadata_rows":audit["metadata_rows"],
            "split_sizes":{k:v["rows"] for k,v in summary["partitions"].items()},
            "patient_independence_guaranteed":summary["patient_independence_guaranteed"],
            "free_disk_gb":round(disk.free/1024**3,2),"available_ram_gb":round(ram.available/1024**3,2)}


def stage_complete(name: str) -> bool:
    if name=="optimization": return (RESULTS/"metrics"/"optimization.json").exists()
    if name=="ensemble": return (RESULTS/"metrics"/"ensemble_selection.json").exists()
    if name=="evaluate": return (RESULTS/"metrics"/"test_metrics.json").exists()
    if name=="verify_inference": return (RESULTS/"metrics"/"inference_verification.json").exists()
    if name in {"efficientnetb0","mobilenetv3","cnn","densenet121"}:
        return (MODELS/"dl"/f"{name}.keras").exists() and (RESULTS/"predictions"/f"validation_{name}.npz").exists()
    if name=="xgboost_deep":
        return (MODELS/"ml"/"xgboost_deep.joblib").exists() and (RESULTS/"predictions"/"validation_xgboost_deep.npz").exists()
    return (MODELS/"ml"/f"{name}.joblib").exists() and (RESULTS/"predictions"/f"validation_{name}.npz").exists()


def main():
    try: sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    except (AttributeError,ValueError): pass
    parser=argparse.ArgumentParser(); parser.add_argument("--start-from",choices=[n for n,_ in STAGES],default=None)
    parser.add_argument("--skip-densenet",action="store_true"); parser.add_argument("--memory-limit-gb",type=float,default=14.2)
    args=parser.parse_args(); report=preflight(); print("PREFLIGHT",json.dumps(report),flush=True)
    log_dir=ROOT/"logs"/"production"; log_dir.mkdir(parents=True,exist_ok=True)
    RESULTS.joinpath("metrics").mkdir(parents=True,exist_ok=True)
    monitor_path=RESULTS/"metrics"/"training_resource_monitor.csv"
    if not monitor_path.exists():
        with monitor_path.open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(["timestamp","stage","rss_gb","available_ram_gb","cpu_percent"])
    state_path=RESULTS/"metrics"/"production_run.json"
    state={"started_at":datetime.now(timezone.utc).isoformat(),"preflight":report,"stages":{},"order":[n for n,_ in STAGES]}
    if state_path.exists():
        try: state=json.loads(state_path.read_text(encoding="utf-8")); state.setdefault("stages",{})
        except json.JSONDecodeError: pass
    state.pop("halted_at_stage",None)
    active=args.start_from is None
    for name,command in STAGES:
        if not active:
            if name==args.start_from: active=True
            else: continue
        if args.skip_densenet and name=="densenet121":
            state["stages"][name]={"status":"skipped_by_user"}; state_path.write_text(json.dumps(state,indent=2),encoding="utf-8"); continue
        if stage_complete(name):
            print(f"STAGE {name}: existing production artifact and validation predictions found; skipping.",flush=True)
            state["stages"][name]={"status":"complete","resumed":"artifact verified"}; continue
        if name=="xgboost_deep" and not stage_complete("efficientnetb0"):
            state["stages"][name]={"status":"blocked","reason":"EfficientNetB0 encoder is unavailable"}
            print("STAGE xgboost_deep blocked: EfficientNetB0 is not available.",flush=True); continue
        log_path=log_dir/f"{name}.log"
        print(f"STAGE {name}: starting {' '.join(command)}; batch size 8, CPU thread caps enabled by trainer.",flush=True)
        log_handle=log_path.open("a",encoding="utf-8")
        child=subprocess.Popen([sys.executable,*command],cwd=ROOT,stdout=log_handle,
                               stderr=subprocess.STDOUT,env={**os.environ,"PYTHONUNBUFFERED":"1","PYTHONIOENCODING":"utf-8","PYTHONUTF8":"1"})
        process=psutil.Process(child.pid); last_size=0; current_stage={"status":"running","pid":child.pid,"started_at":datetime.now(timezone.utc).isoformat(),"log":str(log_path.relative_to(ROOT))}
        state["stages"][name]=current_stage; state_path.write_text(json.dumps(state,indent=2),encoding="utf-8")
        while child.poll() is None:
            time.sleep(15)
            try:
                rss=sum(p.memory_info().rss for p in process.children(recursive=True) if p.is_running())+process.memory_info().rss
                available=psutil.virtual_memory().available; cpu=process.cpu_percent(interval=None)
            except (psutil.NoSuchProcess,psutil.AccessDenied): rss=0; available=psutil.virtual_memory().available; cpu=0
            with monitor_path.open("a",newline="",encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(),name,round(rss/1024**3,3),round(available/1024**3,3),cpu])
            print(f"MONITOR {name}: RSS={rss/1024**3:.2f} GB, available RAM={available/1024**3:.2f} GB, CPU={cpu:.0f}%",flush=True)
            try:
                size=log_path.stat().st_size
                if size>last_size:
                    with log_path.open("r",encoding="utf-8",errors="replace") as f:
                        f.seek(last_size); recent=f.read(); last_size=size
                    for line in recent.splitlines()[-8:]: print(f"[{name}] {line}",flush=True)
            except OSError: pass
            if rss>args.memory_limit_gb*1024**3 or available<1.25*1024**3:
                print(f"MEMORY LIMIT: process RSS={rss/1024**3:.2f} GB, system available={available/1024**3:.2f} GB; terminating stage so its last epoch checkpoint can be resumed.",flush=True)
                child.terminate(); child.wait(timeout=30); break
        return_code=child.returncode
        complete=return_code==0 and stage_complete(name)
        state["stages"][name]={"status":"complete" if complete else "failed","exit_code":return_code,"log":str(log_path.relative_to(ROOT)),
                                "finished_at":datetime.now(timezone.utc).isoformat()}
        log_handle.close()
        state_path.write_text(json.dumps(state,indent=2),encoding="utf-8")
        print(f"STAGE {name}: {'complete' if complete else 'failed'} (exit {return_code}).",flush=True)
        if not complete:
            if name=="efficientnetb0":
                state["stages"]["xgboost_deep"]={"status":"blocked","reason":"EfficientNetB0 training did not complete"}
            state["halted_at_stage"]=name
            print(f"RUN HALTED at {name}; fix the stage error, then resume with --start-from {name}.",flush=True)
            break
    state["updated_at"]=datetime.now(timezone.utc).isoformat()
    state_path.write_text(json.dumps(state,indent=2),encoding="utf-8")
    print("RUN_STATE",json.dumps(state["stages"]),flush=True)


if __name__=="__main__": main()
