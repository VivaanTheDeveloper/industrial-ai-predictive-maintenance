"""Time the diagnosis of one window: ``python -m pdm.benchmark``.

Measured twice: calling the code directly, and as an HTTP request to a running API on this machine.
The difference is the cost of sending and checking JSON. Network delay is not included.
"""

import json
import os
import platform
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import requests

from pdm.config import PROJECT_ROOT, load_config
from pdm.inference import Diagnoser, default_model_dir
from pdm.synthetic import bearing_fault

WARM_UP, REPEATS = 20, 500


def time_calls(call: Callable[[], object], repeats: int = REPEATS) -> dict[str, float]:
    """Median and 95th percentile in ms. First calls are dropped: they fill caches."""
    for _ in range(WARM_UP):
        call()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        times.append(1000 * (time.perf_counter() - started))
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
    }


def processor() -> str:
    """Name of the processor."""
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def free_port() -> int:
    """A port nothing is using."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def time_api(body: dict) -> dict[str, float]:
    """Start the API in its own process, time requests to it, and stop it."""
    port = free_port()
    command = [sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port)]
    server = subprocess.Popen(
        [*command, "--log-level", "warning"], cwd=PROJECT_ROOT, env=os.environ.copy()
    )
    url = f"http://127.0.0.1:{port}"
    try:
        with requests.Session() as session:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("the API did not start")
                try:
                    session.get(f"{url}/health", timeout=1).raise_for_status()
                    break
                except requests.RequestException:
                    time.sleep(0.5)
            else:
                raise RuntimeError("the API did not start")

            def call() -> None:
                session.post(f"{url}/predict", json=body, timeout=30).raise_for_status()

            return time_calls(call)
    finally:
        server.terminate()
        server.wait(timeout=30)


def main() -> None:
    """Run both measurements and save them."""
    diagnoser = Diagnoser(default_model_dir())
    fs, size = diagnoser.config.signal.fs_hz, diagnoser.config.segmentation.window_samples
    signal = bearing_fault(np.random.default_rng(0), fs=fs)[:size]
    prepared = diagnoser.prepare(signal, fs, 1750)[np.newaxis]
    body = {"signal": signal.tolist(), "fs": fs, "rpm": 1750}
    result = {
        "model_version": diagnoser.version,
        "window_samples": size,
        "window_seconds": round(size / fs, 3),
        "repeats": REPEATS,
        "features_and_model": time_calls(lambda: diagnoser.probabilities(prepared, 1750)),
        "full_diagnosis": time_calls(lambda: diagnoser.diagnose(signal, fs, 1750)),
        "through_api": time_api(body),
        "hardware": {
            "processor": processor(),
            "logical_cores": os.cpu_count(),
            "system": f"{platform.system()} {platform.version()}",
            "python": platform.python_version(),
        },
    }
    path = PROJECT_ROOT / load_config().paths.results / "latency.json"
    text = json.dumps(result, indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
