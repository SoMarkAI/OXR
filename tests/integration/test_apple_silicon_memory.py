"""Opt-in memory regression against a local, supervised Apple Silicon stack.

Run the PDF fixture tests first to create the input corpus. This check samples
macOS physical footprint, which includes Metal allocations missed by RSS.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlparse

import httpx
import pytest


pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or os.getenv("OXR_TEST_MEMORY") != "1",
    reason="requires macOS and OXR_TEST_MEMORY=1 with a running local stack",
)


def test_memory_stabilizes_across_repeated_pdfs():
    assert urlparse(os.environ["OXR_TEST_URL"]).hostname in {"127.0.0.1", "localhost", "::1"}
    parent = int(os.environ["OXR_TEST_SUPERVISOR_PID"])
    corpus = Path(os.environ["OXR_PDF_OUTPUT_DIR"])
    paths = [corpus / f"{name}.pdf" for name in ["native-invoice", "scanned-report"]]
    assert all(path.is_file() for path in paths), "Run test_apple_silicon_pdfs.py to create the corpus first"
    pids = [parent]
    for line in subprocess.check_output(["ps", "-axo", "pid=,ppid=,command="], text=True).splitlines():
        pid, ppid, command = line.strip().split(None, 2)
        if int(ppid) == parent and any(name in command for name in [
            "transformers_server:app", "dfine_la.api:app", "oxr.cli.main",
        ]):
            pids.append(int(pid))
    assert len(pids) == 4, "Expected a supervisor and all three OXR services"

    class Usage(ctypes.Structure):
        # rusage_info_v0 from the macOS SDK's sys/resource.h.
        _fields_ = [("uuid", ctypes.c_ubyte * 16)] + [
            (name, ctypes.c_uint64) for name in [
                "user", "system", "pkg", "interrupt", "pageins", "wired",
                "resident", "footprint", "start", "exit",
            ]
        ]

    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    def footprint():
        total = 0
        for pid in pids:
            usage = Usage()
            assert lib.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0, f"Cannot sample PID {pid}"
            total += usage.footprint
        return total

    def parse(path):
        with httpx.Client(timeout=900, trust_env=False) as client, path.open("rb") as handle:
            response = client.post(
                os.environ["OXR_TEST_URL"].rstrip("/") + "/v1/parse/sync",
                files={"file": (path.name, handle, "application/pdf")},
                data={"api_key": "dummy", "output_formats": ["markdown", "json"]},
            )
        response.raise_for_status()
        payload = response.json()
        assert payload["code"] == 0, payload
        return payload["data"]["result"]["outputs"]["markdown"]

    rows, expected = [], {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for round_index in range(3):
            peak = footprint()
            for path in paths:
                future = pool.submit(parse, path)
                while not future.done():
                    peak = max(peak, footprint())
                    time.sleep(0.1)
                markdown = future.result()
                expected.setdefault(path.name, markdown)
                assert markdown == expected[path.name], "Extraction changed across identical requests"
                if path.stem == "native-invoice":
                    assert "INV-2026-001" in markdown and "$123.45" in markdown
                else:
                    assert markdown.index("ALPHA-742") < markdown.index("BETA-913")
            rows.append({"round": round_index + 1, "peak_bytes": max(peak, footprint()),
                         "retained_bytes": footprint()})
            (corpus / "memory-regression.json").write_text(json.dumps(rows, indent=2))

    max_bytes = float(os.getenv("OXR_TEST_MAX_MEMORY_GIB", "12")) * 1024**3
    max_growth = float(os.getenv("OXR_TEST_MAX_GROWTH_MIB", "256")) * 1024**2
    assert max(row["peak_bytes"] for row in rows) < max_bytes, rows
    # First pass warms the corpus; compare the two subsequent equal workloads.
    assert rows[-1]["retained_bytes"] - rows[-2]["retained_bytes"] < max_growth, rows
