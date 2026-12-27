"""Record the machine and package versions (Windows, NVIDIA GPU)."""
import datetime
import importlib.metadata as md
import json
import platform
import subprocess

from common import ROOT


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()


def ps(cmd):
    return run("powershell", "-NoProfile", "-Command", cmd)


name, vram, driver = run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader").split(", ")
env = {
    "os": ps("(Get-CimInstance Win32_OperatingSystem).Caption") + " " + platform.version(),
    "cpu": ps("(Get-CimInstance Win32_Processor).Name"),
    "ram_gb": round(int(ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")) / 2**30, 1),
    "gpu": name, "vram": vram, "gpu_driver": driver,
    "power_plan": ps("powercfg /getactivescheme").split("(")[-1].rstrip(")"),
    "python": platform.python_version(),
    "ollama": run("ollama", "--version"),
    "ollama_python": md.version("ollama"), "requests_python": md.version("requests"),
    "recorded_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
}
out = ROOT / "results" / "environment.json"
out.write_text(json.dumps(env, indent=2), encoding="utf-8")
print(json.dumps(env, indent=2))
