"""Conservative local hardware detection without requiring ML frameworks."""
from __future__ import annotations
import os, platform, shutil, subprocess
from pathlib import Path


def detect_hardware(path: str | Path = ".") -> dict:
    result = {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
              "logical_cores": os.cpu_count() or 1, "physical_cores": None,
              "ram_gb": None, "nvidia_gpu": False, "gpu_name": None, "gpu_vram_mb": None,
              "cuda": False, "tensorflow_installed": False, "disk_free_gb": round(shutil.disk_usage(path).free / 2**30, 2)}
    try:
        import psutil
        result["physical_cores"] = psutil.cpu_count(logical=False)
        result["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
    except ImportError:
        if os.name == "nt":
            try:
                raw = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"], text=True, timeout=5)
                result["ram_gb"] = round(int(raw.strip()) / 2**30, 2)
            except (ValueError, subprocess.SubprocessError): pass
    if os.name == "nt" and (not result["physical_cores"] or "Family" in result["cpu"] or result["cpu"] in {"AMD64", "x86_64"}):
        try:
            import json
            raw = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"],
                text=True, timeout=5)
            data = json.loads(raw.strip())
            data = data[0] if isinstance(data, list) else data
            result["cpu"] = data.get("Name", result["cpu"])
            result["physical_cores"] = int(data.get("NumberOfCores", 0)) or result["physical_cores"]
            result["logical_cores"] = int(data.get("NumberOfLogicalProcessors", 0)) or result["logical_cores"]
        except (ValueError, subprocess.SubprocessError, TypeError): pass
    try:
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=5).splitlines()[0]
        name, memory = raw.rsplit(",", 1)
        result.update(nvidia_gpu=True, gpu_name=name.strip(), gpu_vram_mb=int(memory.strip()))
    except (FileNotFoundError, subprocess.SubprocessError, IndexError, ValueError): pass
    try:
        import importlib.util
        result["tensorflow_installed"] = importlib.util.find_spec("tensorflow") is not None
        if result["tensorflow_installed"]:
            import tensorflow as tf
            result["cuda"] = bool(tf.config.list_physical_devices("GPU"))
    except (ImportError, RuntimeError): pass
    ram = result["ram_gb"] or 8
    result["recommended"] = {"mode": "cpu", "image_size": 224, "batch_size": 8 if ram <= 16 else 16,
                             "workers": max(1, min(4, (os.cpu_count() or 2) // 2)), "precision": "float32"}
    if result["cuda"]:
        result["recommended"].update(mode="gpu", batch_size=16 if (result["gpu_vram_mb"] or 0) < 8000 else 32)
    return result
