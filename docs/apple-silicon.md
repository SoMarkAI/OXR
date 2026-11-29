# Apple Silicon

This local port runs OXR recognition and D-FINE layout analysis on Apple's GPU
using PyTorch MPS. It preserves the existing document API and demo. Recognition
uses the checkpoint's Transformers implementation instead of vLLM. Docker,
CUDA, Triton, and FlashAttention are not required.

Tested on an Apple M5 Pro with 64 GB unified memory, macOS 27.3, and Python 3.12.
Other Apple Silicon generations have not been tested. This backend processes
recognition requests serially; vLLM throughput figures do not apply.

## Install

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -c docker/requirements.allinone.txt -e . \
  -r services/oxr/requirements.apple-silicon.txt

hf download SoMarkAI/OXR-1.0 \
  --revision c708407f9d2b4df658f2543d9132b62bb7221df4 \
  --local-dir models/OXR-1.0
```

The revision pins the model code and weights validated with this port. Loading
the model executes its bundled Python code, as the original CUDA launcher does.
The recognition weights occupy approximately 3.1 GB; layout weights add 79 MB.

## Run

```bash
source .venv/bin/activate
python services/oxr/start_apple_silicon.py --port 8002
```

Open <http://127.0.0.1:8002/demo>. API documentation is at
<http://127.0.0.1:8002/docs>. Ctrl+C stops all three services. The launcher checks
for occupied ports before loading models and stops its children on failure.

Defaults: document API 8000, recognition 8080, layout 8081. The example uses
8002; choose a different `--port` if it is already occupied. Use `--model-port`,
`--layout-port`, and `--model-path` to change the remaining settings.
Use `--device cpu` for CPU inference; CPU performance has not been benchmarked.

```bash
curl --fail-with-body http://127.0.0.1:8002/v1/parse/sync \
  -F 'file=@document.pdf' \
  -F 'api_key=dummy' \
  -F 'output_formats=markdown' \
  -F 'output_formats=json'
```

For separate terminals, the equivalent commands from the repository root are:

```bash
MODEL_PATH="$PWD/models/OXR-1.0" OXR_DEVICE=mps \
  python -m uvicorn transformers_server:app --app-dir services/oxr \
  --host 127.0.0.1 --port 8080 --workers 1

MODEL_PATH="$PWD/models/OXR-1.0/layout_analysis/last.pth" \
DFINE_DEVICE=mps DFINE_CUDA_GRAPH=0 \
  python -m uvicorn dfine_la.api:app --app-dir services/layout_analyze \
  --host 127.0.0.1 --port 8081 --workers 1

oxr serve --config config.apple-silicon.yaml --port 8002
```

## Implementation details

- Recognition uses BF16 on MPS, FP32 on CPU, cached autoregressive generation,
  and PyTorch attention. PyTorch 2.15 supplies the memory-efficient MPS prefill
  kernel for the vision encoder's 72-wide attention heads. The language decoder
  explicitly uses SDPA via a per-backbone setting. A global `eager` setting would
  override it. The vision grid remains on CPU because the checkpoint constructs
  host-side positional indices from it.
- The model class and its own config class are loaded together to avoid the
  duplicate dynamic config classes created by the Transformers 5 Auto loaders.
  Downloaded checkpoint files are left unmodified.
- Layout accepts `DFINE_DEVICE=mps`. `auto` prefers CUDA, then MPS, then CPU.
  Layout inference stays FP32 on MPS; CUDA Graphs remain disabled there.
- `config.apple-silicon.yaml` limits model concurrency to one and allows 600
  seconds per recognition call. The local recognition API supports inline
  base64 images and non-streaming chat completions used by the document pipeline.
- Services bind to loopback. The model service is a local adapter, not a complete
  implementation of the OpenAI API.

## Validation

End-to-end tests submit PDFs to `/v1/parse/sync` and verify the model output:

| PDF | Pages | Observed result |
| --- | ---: | --- |
| Native invoice | 1 | Title, invoice number, body text, and all table cells recovered; total `$123.45` |
| Scanned project report | 2 | Both reference codes and body text recovered in page order |
| [Attention Is All You Need](https://arxiv.org/pdf/1706.03762), first page | 1 | Title, author blocks, abstract, and footnotes; checked numeric results against PDF text |

These are smoke tests, not an OCR accuracy benchmark. Processing time depends on
page layout, crop count, and generated token count. Results and input PDFs from
the local run are saved in `outputs/apple-silicon/`.

To repeat the fixture checks against a running server:

```bash
uv pip install pytest reportlab
OXR_TEST_URL=http://127.0.0.1:8002 \
OXR_PDF_OUTPUT_DIR=outputs/apple-silicon \
  python -m pytest tests/integration/test_apple_silicon_pdfs.py -v
```

Unit tests, including MPS selection and OpenAI client compatibility:

```bash
uv pip install pytest pytest-asyncio
PYTHONPATH=services/layout_analyze \
  python -m pytest tests services/layout_analyze/tests --import-mode=importlib -q
```

## Measured resource usage

The original upstream suite passes on this machine: 658 passed, 5 skipped.
The five skips concern Linux container process groups. The port adds 18 unit
cases, two live PDF tests, and an opt-in memory regression test. Upstream tests
mostly use model mocks; passing them does not establish OCR accuracy or
CUDA/MPS numerical parity. The full
published accuracy benchmarks have not been reproduced on MPS.

External profiling includes all four service processes and Metal allocations:

| Workload | Before: peak / time | After: peak / time |
| --- | ---: | ---: |
| Cold idle | 4.51 GiB | 4.53 GiB |
| Native invoice, 1 page | 24.08 GiB / 16.5 s | 7.60 GiB / 6.7 s |
| Scanned report, 2 pages | 35.84 GiB / 27.3 s | 8.32 GiB / 7.7 s |
| Research paper, first page | 39.92 GiB / 43.9 s | 9.42 GiB / 15.9 s |

Each column uses one session with the PDFs submitted consecutively. Later
footprints include allocations retained from earlier requests. Three passes
over all three PDFs peaked at 10.54 GiB. Eight additional invoice/report
requests settled near 11 GiB, rather than the previous growth to 42 GiB.
All nine profiled Markdown outputs exactly matched the pre-fix output.
Timing varies with other GPU workloads; these are illustrative smoke runs.

The fix updates only the Apple Silicon runtime to PyTorch 2.15 / torchvision
0.29.2 and corrects the per-backbone attention setting. In PyTorch 2.11, the
vision attention fell back to an MPSGraph implementation that materialized
quadratic attention matrices and retained large shape-specific allocations.
Calling `empty_cache()` did not release all of those allocations. The new
kernel avoids that path. Weights, BF16 precision, image resolution, and token
limits are unchanged. The Linux/CUDA dependency pins are unchanged.

Ordinary RSS excludes much of this footprint. GPU allocations are already part
of unified memory, not additional VRAM. Only this 64 GiB machine has been
validated; the measurements are not minimum RAM requirements for other Macs or
guarantees for longer documents and larger input shapes. The validation run
saved local before/after traces to `outputs/apple-silicon/profile/` and
`outputs/apple-silicon/memory-fix/`; these artifacts are not bundled in the repo.

After running the PDF fixture tests above, repeat the memory regression against
the local supervisor (replace the PID with the `start_apple_silicon.py` PID):

```bash
OXR_TEST_URL=http://127.0.0.1:8002 \
OXR_TEST_MEMORY=1 OXR_TEST_SUPERVISOR_PID=12345 \
OXR_PDF_OUTPUT_DIR=outputs/apple-silicon \
  python -m pytest tests/integration/test_apple_silicon_memory.py -v
```

This submits six PDFs across three passes. It samples the complete stack every
100 ms, checks repeated Markdown equality, requires a peak below 12 GiB, and
allows less than 256 MiB retained growth between the last two passes. Optional
`OXR_TEST_MAX_MEMORY_GIB` and `OXR_TEST_MAX_GROWTH_MIB` override those test budgets.
The measurements are saved to `OXR_PDF_OUTPUT_DIR/memory-regression.json`.
