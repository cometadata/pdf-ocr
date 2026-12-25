# pdf-ocr

Convert PDFs to Markdown using vision-language models via [vLLM](https://docs.vllm.ai/). Based on [batch-ocr-inference](https://github.com/fgbelidji/llm-lab/tree/main/batch-ocr-inference) by [@fgbelidji](https://github.com/fgbelidji).

Accepts a PDF file, a directory of PDFs, or a HuggingFace dataset as input. Outputs Markdown to local files, stdout, or a HuggingFace dataset repo. Supports server and offline inference backends with automatic multi-GPU data parallelism.

## Usage

### CLI

```bash
# Single PDF to stdout
pdf_ocr paper.pdf

# Directory of PDFs to local markdown files
pdf_ocr ./pdfs/ --output ./output/

# Offline mode (in-process vLLM, auto multi-GPU)
pdf_ocr paper.pdf --backend offline --output ./output/

# Use an existing vLLM server
pdf_ocr paper.pdf --base-url http://localhost:8000

# HuggingFace dataset input, push results to HF
pdf_ocr hf://org/dataset --hf-repo org/output-dataset --private
```

### Python API

```python
from pdf_ocr import convert

results = convert("paper.pdf")
for result in results:
    for page in result.pages:
        print(page.markdown)

# Offline mode with an output directory
results = convert("./pdfs/", backend="offline", output="./output/")

# With an existing vLLM server
results = convert("./pdfs/", base_url="http://localhost:8000", output="./output/")
```

## CLI Options

| Flag | Description |
|---|---|
| `source` | PDF file, directory, or HF dataset reference |
| `--model` | Model config name, HF model ID, or YAML config path (default: `lighton_ocr_3_0_8b`) |
| `--output`, `-o` | Local output directory |
| `--hf-repo` | HF repo ID to push results to |
| `--private` | Create private HF dataset (with `--hf-repo`) |
| `--base-url` | Existing vLLM server URL (skips server launch) |
| `--backend` | `server` (default) or `offline` (in-process vLLM) |
| `--batch-size` | Override inference batch size |
| `--max-pages` | Limit total pages processed |
| `--pdf-column` | Column name for PDFs in HF datasets |
| `--split` | HF dataset split (default: `train`) |
| `--port` | vLLM server port (default: `8000`) |
| `--log-level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` (default: `INFO`) |

## Inference Backends

**Server mode** (default). Launches a local vLLM server and streams page requests through the OpenAI-compatible API. On multi-GPU hosts, it sets `--data-parallel-size` to match the visible GPUs. On a single high-VRAM GPU (75 GB or more) when `servers_per_gpu > 1` and `nvidia-cuda-mps-control` is available, it starts a private CUDA MPS daemon and runs multiple local vLLM replicas behind least-inflight client routing with dead-replica failover, falling back to a single server if MPS is unavailable. When a config sets `non_kv_reserve_gb` (as `lighton_ocr_3_0_8b` does at `8.5`), single-GPU launches derive deterministic `--kv-cache-memory` from `gpu-memory-utilization` and skip vLLM memory profiling; custom models omit `non_kv_reserve_gb` and let vLLM profile weights normally. Local servers pass rendered pages via `/dev/shm` `file://` URLs with `--allowed-local-media-path` to skip base64 PNG encoding. Containers running `max_concurrency: 512` should provide more than 16 GiB of `/dev/shm` (for example `--shm-size=20g` or `--ipc=host`); if `/dev/shm` has less than 16 GiB free, `pdf_ocr` automatically falls back to the system temp directory. On GPUs with compute capability below 8.9 (such as Ampere A100), `quantization: fp8` automatically falls back to native model precision. Use `--base-url` to connect to an existing server instead.

**Offline mode** (`--backend offline`): Runs vLLM directly in-process. Automatically detects multiple GPUs and distributes batches across them via round-robin data parallelism with automatic dead-worker detection and restart. GPU-specific vLLM settings (memory utilization, batched tokens) are auto-tuned based on detected VRAM. Install with `pip install .[offline]` to include the vLLM dependency.

## Model Configuration

Models are configured via YAML files in `models/`. Two configs are bundled:

| Config | Model | Rendering | Notes |
|---|---|---|---|
| `lighton_ocr_3_0_8b` (default) | [LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) | 400 DPI, longest edge 2048 px | Qwen3.5 architecture; served with thinking disabled, FP8 weights on compute capability 8.9+, compiled vision encoder, and 2 CUDA MPS replicas on 75+ GB single GPUs (override `max_dimension: 1792` in YAML for ~1,324 to 1,367 pages/min steady with a ~0.4% recall drop vs BF16 2048 px or ~0.65% vs FP8 2048 px) |
| `lighton_ocr_2_1b` | [LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B) | 200 DPI, longest edge 1540 px | `--model lighton_ocr_2_1b` |

Both models take the page image alone (no text prompt) and return the page as Markdown. The LightOnOCR-3 settings follow its [model card](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) (temperature 0.2, top-p 0.9, 4096 max tokens) and the `vllm serve` flags in the [LightOnOCR repository](https://github.com/lightonai/LightOnOCR).

**vLLM version:** use vLLM 0.30.0 (Docker image `vllm/vllm-openai:v0.30.0`); LightOnOCR reports that vLLM 0.27.1 makes the models loop. The `offline` extra pins `vllm==0.30.0` with `transformers==5.16.1`, the combination LightOnOCR tests: transformers 5.17 (the version in the v0.30.0 Docker image) breaks LightOnOCR-2-1B on vLLM 0.30.0, so install `transformers==5.16.1` in that image to run `lighton_ocr_2_1b`.

To use a different model, create a YAML config and pass it by path:

```yaml
# my_model.yaml — only model_id is required; everything else has defaults
model_id: your-org/your-model
```

```bash
pdf_ocr paper.pdf --model ./my_model.yaml
pdf_ocr ./pdfs/ --model ./my_model.yaml --backend offline --output ./output/
```

Full config reference (all fields shown with their defaults):

```yaml
model_id: lightonai/LightOnOCR-2-1B
served_model_name: lighton-ocr

vllm_args:
  limit-mm-per-prompt: '{"image": 1}'
  no-enable-prefix-caching: true
  mm-processor-cache-gb: 0
  enable-chunked-prefill: true
  max-model-len: 4096
  gpu-memory-utilization: 0.90
  trust-remote-code: true

inference:
  max_tokens: 4000
  temperature: 0.2
  top_p: 0.9
  batch_size: 4              # server mode batch size
  max_concurrency: 4         # concurrent server requests
  request_timeout: 120
  max_retries: 3
  retry_backoff: 2.0
  offline_batch_size: 128    # offline mode batch size
  render_workers: 4          # parallel PDF rendering workers
  max_retry_depth: 3         # recursive subdivision on failure
  flush_every: 10            # batches between HF Hub uploads
  servers_per_gpu: 1         # local vLLM replicas per 75+ GB GPU when CUDA MPS is available
  non_kv_reserve_gb: null    # optional non-KV VRAM reserve in GiB for deterministic --kv-cache-memory

pdf_rendering:
  dpi: 200
  max_dimension: 1540
```

## Package Structure

```
pdf_ocr/
├── __init__.py          # Public convert() API
├── __main__.py          # python -m entry point
├── cli.py               # Argument parsing
├── config.py            # YAML model config loading
├── convert.py           # Streaming batch conversion with checkpoint/resume
├── engine_factory.py    # Creates offline inference engine
├── gpu.py               # GPU detection and VRAM-based auto-tuning
├── offline.py           # In-process vLLM engine with multi-GPU data parallelism
├── pdf_input.py         # PDF loading/rendering (files, dirs, HF datasets)
├── server.py            # vLLM server lifecycle and async OpenAI-compatible client
├── storage.py           # Output to local files or HF Hub, checkpointing
├── models/
│   ├── lighton_ocr_2_1b.yaml
│   └── lighton_ocr_3_0_8b.yaml
└── hf_jobs/
    └── hf_job_runner.py # Entry point for HuggingFace Jobs execution
```
