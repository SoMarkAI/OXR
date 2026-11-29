"""Start and supervise the three local OXR services without CUDA or Docker."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]


def wait_ready(process: subprocess.Popen, url: str, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"service exited with code {process.returncode}: {url}")
        try:
            with opener.open(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"service did not become ready within {timeout}s: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/OXR-1.0")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-port", type=int, default=8080)
    parser.add_argument("--layout-port", type=int, default=8081)
    args = parser.parse_args()
    args.model_path = args.model_path.resolve()
    ports = [args.port, args.model_port, args.layout_port]
    if len(set(ports)) != 3 or any(not 1 <= port <= 65535 for port in ports):
        parser.error("all three ports must be distinct integers between 1 and 65535")
    for port in ports:
        with socket.socket() as probe:
            # Match uvicorn's reuse behavior so recently closed connections do
            # not make a stopped service look like an occupied listener.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                parser.error(f"127.0.0.1:{port} is in use; choose another port")
    for name in ["model.safetensors", "modeling_oxr.py", "configuration_oxr.py",
                 "config.json", "layout_analysis/last.pth", "layout_analysis/metadata.json"]:
        if not (args.model_path / name).is_file():
            parser.error(f"missing {args.model_path / name}; download the complete model first")

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    processes = []

    def start(module, directory, port, env):
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", f"{module}:app", "--app-dir", str(ROOT / directory),
             "--host", "127.0.0.1", "--port", str(port), "--workers", "1"],
            cwd=ROOT, env={**os.environ, **env},
        )
        processes.append(process)
        return process

    try:
        model = start("transformers_server", "services/oxr", args.model_port,
                      {"MODEL_PATH": str(args.model_path), "OXR_DEVICE": args.device})
        wait_ready(model, f"http://127.0.0.1:{args.model_port}/health")
        layout = start("dfine_la.api", "services/layout_analyze", args.layout_port,
                       {"MODEL_PATH": str(args.model_path / "layout_analysis/last.pth"),
                        "DFINE_DEVICE": args.device, "DFINE_CUDA_GRAPH": "0"})
        wait_ready(layout, f"http://127.0.0.1:{args.layout_port}/health")
        api = subprocess.Popen(
            [sys.executable, "-m", "oxr.cli.main", "serve", "--config",
             str(ROOT / "config.apple-silicon.yaml"), "--host", "127.0.0.1",
             "--port", str(args.port), "--oxr-model-url", f"http://127.0.0.1:{args.model_port}/v1",
             "--layout-analyze-model-url", f"http://127.0.0.1:{args.layout_port}"],
            cwd=ROOT,
        )
        processes.append(api)
        wait_ready(api, f"http://127.0.0.1:{args.port}/demo")
        print(f"\nOXR is ready: http://127.0.0.1:{args.port}/demo\nPress Ctrl+C to stop all services.", flush=True)
        while True:
            for process in processes:
                if process.poll() is not None:
                    raise RuntimeError(f"service {process.pid} exited with code {process.returncode}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping OXR services.", flush=True)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
