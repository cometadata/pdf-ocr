"""vLLM server management and async inference client."""

from __future__ import annotations

import asyncio
import atexit
import base64
import concurrent.futures
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import httpx
import requests
from openai import AsyncOpenAI

from .config import ModelConfig

if TYPE_CHECKING:
    from PIL import Image
    from .gpu import GPUInfo

LOGGER = logging.getLogger(__name__)

_REAL_POPEN_TYPE = subprocess.Popen
_ACTIVE_LOCAL_SERVERS: Dict[int, tuple[subprocess.Popen, Path, bool]] = {}
_LOCAL_MEDIA_LOCK = threading.Lock()

_MIN_SINGLE_KV_VRAM_MB = 40_000
_MIN_MULTI_REPLICA_VRAM_MB = 75_000
_MIN_REPLICA_KV_BYTES = int(14 * (1024 ** 3))
_MIN_SHM_FREE_BYTES = int(2 * (1024 ** 3))

_MPSInfo = tuple[Dict[str, str], Path, Path]


def _register_atexit_cleanup(fn: Callable[..., Any], *args: Any) -> Callable[[], None]:
    def _cb() -> None:
        try:
            fn(*args)
        except Exception:
            pass

    atexit.register(_cb)
    return _cb


def _create_local_media_dir(
    port: int,
    min_shm_free_bytes: int = _MIN_SHM_FREE_BYTES,
) -> Path:
    shm = Path("/dev/shm")
    use_shm = False
    if shm.is_dir() and os.access(shm, os.W_OK):
        try:
            free_bytes = shutil.disk_usage(shm).free
            if free_bytes >= min_shm_free_bytes:
                use_shm = True
            else:
                LOGGER.info(
                    "/dev/shm has %.1f GiB free (< %.1f GiB required); using %s for local media",
                    free_bytes / (1024 ** 3),
                    min_shm_free_bytes / (1024 ** 3),
                    tempfile.gettempdir(),
                )
        except OSError:
            use_shm = False
    base = shm if use_shm else Path(tempfile.gettempdir())
    media_dir = base / f"pdf_ocr_media_{os.getpid()}_{port}_{uuid.uuid4().hex[:8]}"
    media_dir.mkdir(parents=True, exist_ok=True)
    return media_dir


def get_active_local_media_dir(port: Optional[int] = None) -> Optional[Path]:
    with _LOCAL_MEDIA_LOCK:
        if port is not None:
            entry = _ACTIVE_LOCAL_SERVERS.get(port)
            if entry is None:
                return None
            proc, media_dir, _owned = entry
            if isinstance(proc, _REAL_POPEN_TYPE) and proc.poll() is None and media_dir.is_dir():
                return media_dir
            return None
        live_dirs: set[Path] = set()
        for proc, media_dir, _owned in _ACTIVE_LOCAL_SERVERS.values():
            if isinstance(proc, _REAL_POPEN_TYPE) and proc.poll() is None and media_dir.is_dir():
                live_dirs.add(media_dir)
        if len(live_dirs) == 1:
            return next(iter(live_dirs))
        return None


def _resolve_local_media_dir_for_url(base_url: str) -> Optional[Path]:
    parsed = urlparse(base_url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "0.0.0.0"}:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return get_active_local_media_dir(port=port)


def _resolve_replica_urls_for_url(base_url: str) -> List[str]:
    parsed = urlparse(base_url)
    if parsed.hostname not in {"127.0.0.1", "localhost", "0.0.0.0"}:
        return [base_url]
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    with _LOCAL_MEDIA_LOCK:
        entry = _ACTIVE_LOCAL_SERVERS.get(port)
        if entry is None:
            return [base_url]
        proc = entry[0]
        if isinstance(proc, _REAL_POPEN_TYPE) and proc.poll() is None:
            raw_urls = getattr(proc, "_replica_urls", None)
            if isinstance(raw_urls, (list, tuple)) and len(raw_urls) > 1:
                return [str(u).rstrip("/") for u in raw_urls]
    return [base_url]


def encode_image(image: "Image.Image") -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _format_arg(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _stop_mps_daemon(mps_info: Optional[_MPSInfo]) -> None:
    if mps_info is None:
        return
    mps_env, pipe_dir, log_dir = mps_info
    env = os.environ.copy()
    env.update(mps_env)
    try:
        subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="quit\n",
            text=True,
            env=env,
            capture_output=True,
            timeout=5.0,
        )
    except Exception:
        LOGGER.debug("Failed to stop CUDA MPS daemon cleanly", exc_info=True)
    shutil.rmtree(pipe_dir, ignore_errors=True)
    shutil.rmtree(log_dir, ignore_errors=True)


def _start_mps_daemon() -> Optional[_MPSInfo]:
    if shutil.which("nvidia-cuda-mps-control") is None:
        return None
    suffix = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
    pipe_dir = Path(tempfile.gettempdir()) / f"pdf_ocr_mps_{suffix}"
    log_dir = Path(tempfile.gettempdir()) / f"pdf_ocr_mps_log_{suffix}"
    pipe_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    mps_env = {
        "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir),
        "CUDA_MPS_LOG_DIRECTORY": str(log_dir),
    }
    env = os.environ.copy()
    env.update(mps_env)
    try:
        res = subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except Exception:
        shutil.rmtree(pipe_dir, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)
        return None
    if res.returncode != 0:
        LOGGER.warning(
            "nvidia-cuda-mps-control -d exited with code %d: %s",
            res.returncode,
            (res.stderr or res.stdout or "").strip(),
        )
        shutil.rmtree(pipe_dir, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)
        return None
    mps_info: _MPSInfo = (mps_env, pipe_dir, log_dir)
    LOGGER.info("Started NVIDIA CUDA MPS daemon at %s", pipe_dir)
    return mps_info


def _resolve_replica_plan(
    config: ModelConfig,
    data_parallel_size: int | None = None,
    gpus: Optional[Sequence["GPUInfo"]] = None,
) -> tuple[int, int, Optional[_MPSInfo]]:
    """Return (num_replicas, kv_cache_bytes_per_replica, mps_info)."""
    if data_parallel_size is not None and data_parallel_size > 1:
        return 1, 0, None

    from .gpu import detect_gpus_smi, supports_native_fp8

    detected = list(gpus) if gpus is not None else detect_gpus_smi()
    if len(detected) != 1:
        return 1, 0, None

    vram_mb = detected[0].vram_mb
    vram_bytes = vram_mb * 1024 * 1024
    requested = int(getattr(config.inference, "servers_per_gpu", 1) or 1)
    raw_util = float(config.vllm_args.get("gpu-memory-utilization", 0.85))
    util = min(max(raw_util, 0.1), 0.95)

    raw_reserve = getattr(config.inference, "non_kv_reserve_gb", None)
    reserve_gb: Optional[float] = (
        float(raw_reserve) if raw_reserve is not None and float(raw_reserve) > 0 else None
    )
    if (
        reserve_gb is not None
        and str(config.vllm_args.get("quantization", "")).lower() == "fp8"
        and not supports_native_fp8(detected)
    ):
        reserve_gb += 1.5
    reserve_bytes = int(reserve_gb * (1024 ** 3)) if reserve_gb is not None else None
    has_explicit_kv = "kv-cache-memory" in config.vllm_args

    if requested > 1 and vram_mb >= _MIN_MULTI_REPLICA_VRAM_MB:
        n = requested
        kv_bytes = 0
        if reserve_bytes is not None and not has_explicit_kv:
            kv_bytes = int(vram_bytes * (util / n)) - reserve_bytes
            while n > 1 and kv_bytes < _MIN_REPLICA_KV_BYTES:
                n -= 1
                kv_bytes = int(vram_bytes * (util / n)) - reserve_bytes
        if n > 1:
            mps_info = _start_mps_daemon()
            if mps_info is not None:
                return n, kv_bytes, mps_info
            LOGGER.warning("CUDA MPS unavailable; falling back to single vLLM server")

    if (
        subprocess.Popen is _REAL_POPEN_TYPE
        and vram_mb >= _MIN_SINGLE_KV_VRAM_MB
        and not has_explicit_kv
        and reserve_bytes is not None
    ):
        kv_bytes = int(vram_bytes * util) - reserve_bytes
        if kv_bytes >= _MIN_REPLICA_KV_BYTES:
            return 1, kv_bytes, None

    return 1, 0, None


def _scale_config_for_replica(
    config: ModelConfig,
    num_replicas: int,
    kv_cache_bytes: int,
    gpus: Optional[Sequence["GPUInfo"]] = None,
) -> ModelConfig:
    """Apply hardware FP8 guard, deterministic kv-cache-memory, and replica scaling."""
    from .gpu import supports_native_fp8

    vllm_args = dict(config.vllm_args)
    if (
        gpus is not None
        and str(vllm_args.get("quantization", "")).lower() == "fp8"
        and not supports_native_fp8(gpus)
    ):
        LOGGER.warning(
            "GPU compute capability < 8.9 does not support native FP8 tensor cores; "
            "disabling quantization='fp8'"
        )
        vllm_args.pop("quantization", None)

    if "kv-cache-memory" not in vllm_args and kv_cache_bytes > 0:
        vllm_args.pop("gpu-memory-utilization", None)
        vllm_args["kv-cache-memory"] = kv_cache_bytes
    elif num_replicas > 1 and "kv-cache-memory" not in vllm_args:
        raw_util = float(vllm_args.get("gpu-memory-utilization", 0.85))
        vllm_args["gpu-memory-utilization"] = round(
            max(0.10, min(raw_util, 0.95) / num_replicas), 2
        )

    if num_replicas <= 1:
        return replace(config, vllm_args=vllm_args)

    replica_seqs: Optional[int] = None
    if "max-num-seqs" in vllm_args:
        total_seqs = int(vllm_args["max-num-seqs"])
        replica_seqs = max(32, (total_seqs + num_replicas - 1) // num_replicas)
        vllm_args["max-num-seqs"] = replica_seqs

    if "max-num-batched-tokens" in vllm_args:
        cap = 24576 if num_replicas == 2 else 16384
        vllm_args["max-num-batched-tokens"] = min(int(vllm_args["max-num-batched-tokens"]), cap)

    if "api-server-count" in vllm_args:
        total_api = int(vllm_args["api-server-count"])
        vllm_args["api-server-count"] = max(2, (total_api + num_replicas - 1) // num_replicas)

    if "compilation-config" in vllm_args and replica_seqs is not None:
        raw_comp = vllm_args["compilation-config"]
        comp_cfg: Optional[Dict[str, Any]] = None
        if isinstance(raw_comp, dict):
            comp_cfg = dict(raw_comp)
        elif isinstance(raw_comp, str):
            try:
                parsed = json.loads(raw_comp)
                if isinstance(parsed, dict):
                    comp_cfg = parsed
            except (json.JSONDecodeError, ValueError):
                comp_cfg = None
        if comp_cfg is not None and "max_cudagraph_capture_size" in comp_cfg:
            try:
                if int(comp_cfg["max_cudagraph_capture_size"]) > replica_seqs:
                    comp_cfg["max_cudagraph_capture_size"] = replica_seqs
                    vllm_args["compilation-config"] = json.dumps(comp_cfg)
            except (TypeError, ValueError):
                pass

    return replace(config, vllm_args=vllm_args)


def _build_child_env(
    cache_dir: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    env = os.environ.copy()
    if importlib.util.find_spec("hf_transfer") is not None:
        env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    if cache_dir is not None:
        env["VLLM_CACHE_ROOT"] = str(cache_dir)
    if extra_env:
        env.update(extra_env)
    return env


def _prewarm_hf_model_cache(model_id: str) -> None:
    if Path(model_id).exists():
        return
    try:
        from huggingface_hub import snapshot_download

        if importlib.util.find_spec("hf_transfer") is not None:
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        t0 = time.monotonic()
        snapshot_download(model_id, max_workers=8)
        LOGGER.info("Pre-warmed HF cache for %s in %.2fs", model_id, time.monotonic() - t0)
    except Exception:
        LOGGER.debug("Pre-launch HF snapshot_download skipped", exc_info=True)


def build_vllm_command(
    config: ModelConfig,
    port: int = 8000,
    host: str = "0.0.0.0",
    data_parallel_size: int | None = None,
    allowed_local_media_path: str | None = None,
) -> List[str]:
    cmd = [
        "vllm", "serve", config.model_id,
        "--served-model-name", config.served_model_name,
        "--port", str(port),
        "--host", host,
    ]
    for flag, value in config.vllm_args.items():
        cmd.append(f"--{flag}")
        if value is not True:
            cmd.append(_format_arg(value))
    if data_parallel_size is not None and data_parallel_size > 1:
        cmd.extend(["--data-parallel-size", str(data_parallel_size)])
    if allowed_local_media_path and "allowed-local-media-path" not in config.vllm_args:
        cmd.extend(["--allowed-local-media-path", str(allowed_local_media_path)])
    return cmd


def _stream_output(pipe, prefix: str) -> None:
    try:
        for line in iter(pipe.readline, ""):
            if (
                '"POST /v1/chat/completions HTTP/1.1" 200 OK' in line
                and not LOGGER.isEnabledFor(logging.DEBUG)
            ):
                continue
            print(f"[{prefix}] {line.rstrip()}", flush=True)
    finally:
        pipe.close()


def _attach_log_threads(process: subprocess.Popen, label: str) -> None:
    threads = []
    for name, pipe in [("STDOUT", process.stdout), ("STDERR", process.stderr)]:
        if pipe:
            t = threading.Thread(
                target=_stream_output, args=(pipe, f"{label} {name}"), daemon=True
            )
            t.start()
            threads.append(t)
    process._log_threads = threads  # type: ignore[attr-defined]


def _terminate_processes(procs: Sequence[subprocess.Popen]) -> None:
    for proc in procs:
        try:
            proc.send_signal(signal.SIGTERM)
        except Exception:
            pass
    deadline = time.monotonic() + 10.0
    for proc in procs:
        remaining = max(0.1, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def launch_vllm(
    config: ModelConfig,
    port: int = 8000,
    host: str = "0.0.0.0",
    data_parallel_size: int | None = None,
) -> subprocess.Popen:
    from .gpu import detect_gpus_smi

    gpus = detect_gpus_smi()
    num_replicas, kv_cache_bytes, mps_info = _resolve_replica_plan(
        config, data_parallel_size, gpus=gpus
    )
    atexit_callbacks: List[Callable[[], None]] = []
    if mps_info is not None:
        atexit_callbacks.append(_register_atexit_cleanup(_stop_mps_daemon, mps_info))

    if subprocess.Popen is _REAL_POPEN_TYPE:
        _prewarm_hf_model_cache(config.model_id)

    owned_media_dir = "allowed-local-media-path" not in config.vllm_args
    if owned_media_dir:
        min_shm = max(
            _MIN_SHM_FREE_BYTES,
            int(getattr(config.inference, "max_concurrency", 4) or 4) * 32 * 1024 * 1024,
        )
        media_dir = _create_local_media_dir(port, min_shm_free_bytes=min_shm)
        atexit_callbacks.append(_register_atexit_cleanup(shutil.rmtree, str(media_dir), True))
        allowed_path: Optional[str] = str(media_dir)
    else:
        media_dir = Path(str(config.vllm_args["allowed-local-media-path"]))
        allowed_path = None

    if num_replicas <= 1:
        launch_cfg = _scale_config_for_replica(config, 1, kv_cache_bytes, gpus=gpus)
        cmd = build_vllm_command(
            launch_cfg,
            port=port,
            host=host,
            data_parallel_size=data_parallel_size,
            allowed_local_media_path=allowed_path,
        )
        LOGGER.info("Launching vLLM server: %s", " ".join(cmd))

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=_build_child_env(),
            )
        except Exception:
            for cb in atexit_callbacks:
                atexit.unregister(cb)
            if owned_media_dir:
                shutil.rmtree(media_dir, ignore_errors=True)
            if mps_info is not None:
                _stop_mps_daemon(mps_info)
            raise

        if isinstance(process, _REAL_POPEN_TYPE):
            process._local_port = port  # type: ignore[attr-defined]
            process._local_media_dir = media_dir  # type: ignore[attr-defined]
            process._owned_media_dir = owned_media_dir  # type: ignore[attr-defined]
            process._atexit_callbacks = atexit_callbacks  # type: ignore[attr-defined]
            with _LOCAL_MEDIA_LOCK:
                _ACTIVE_LOCAL_SERVERS[port] = (process, media_dir, owned_media_dir)
        else:
            for cb in atexit_callbacks:
                atexit.unregister(cb)
            if owned_media_dir:
                shutil.rmtree(media_dir, ignore_errors=True)

        _attach_log_threads(process, "vLLM")
        return process

    replica_config = _scale_config_for_replica(config, num_replicas, kv_cache_bytes, gpus=gpus)
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "127.0.0.1", "localhost"} else host
    mps_env = mps_info[0] if mps_info is not None else None

    replicas: List[subprocess.Popen] = []
    replica_urls: List[str] = []
    cache_dirs: List[Path] = []

    try:
        for idx in range(num_replicas):
            replica_port = port + idx
            cache_dir = (
                Path(tempfile.gettempdir())
                / f"vllm_cache_{os.getpid()}_{replica_port}_{uuid.uuid4().hex[:6]}"
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            atexit_callbacks.append(_register_atexit_cleanup(shutil.rmtree, str(cache_dir), True))
            cache_dirs.append(cache_dir)

            cmd = build_vllm_command(
                replica_config,
                port=replica_port,
                host=host,
                data_parallel_size=None,
                allowed_local_media_path=allowed_path,
            )
            LOGGER.info("Launching vLLM replica %d/%d: %s", idx + 1, num_replicas, " ".join(cmd))

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=_build_child_env(cache_dir=cache_dir, extra_env=mps_env),
            )
            replicas.append(proc)
            replica_urls.append(f"http://{connect_host}:{replica_port}")
            _attach_log_threads(proc, f"vLLM#{idx}")
    except Exception:
        _terminate_processes(replicas)
        for cb in atexit_callbacks:
            atexit.unregister(cb)
        if owned_media_dir:
            shutil.rmtree(media_dir, ignore_errors=True)
        for cache_dir in cache_dirs:
            shutil.rmtree(cache_dir, ignore_errors=True)
        if mps_info is not None:
            _stop_mps_daemon(mps_info)
        raise

    primary = replicas[0]
    if isinstance(primary, _REAL_POPEN_TYPE):
        primary._replica_processes = replicas[1:]  # type: ignore[attr-defined]
        primary._replica_urls = replica_urls  # type: ignore[attr-defined]
        primary._cache_dirs = cache_dirs  # type: ignore[attr-defined]
        primary._mps_info = mps_info  # type: ignore[attr-defined]
        primary._atexit_callbacks = atexit_callbacks  # type: ignore[attr-defined]
        with _LOCAL_MEDIA_LOCK:
            for idx, proc in enumerate(replicas):
                replica_port = port + idx
                owns_dir = idx == 0 and owned_media_dir
                proc._local_port = replica_port  # type: ignore[attr-defined]
                proc._local_media_dir = media_dir  # type: ignore[attr-defined]
                proc._owned_media_dir = owns_dir  # type: ignore[attr-defined]
                _ACTIVE_LOCAL_SERVERS[replica_port] = (proc, media_dir, owns_dir)
    else:
        primary._replica_processes = replicas[1:]  # type: ignore[attr-defined]
        primary._replica_urls = replica_urls  # type: ignore[attr-defined]
        primary._mps_info = mps_info  # type: ignore[attr-defined]
        primary._atexit_callbacks = []  # type: ignore[attr-defined]
        for cb in atexit_callbacks:
            atexit.unregister(cb)
        if owned_media_dir:
            shutil.rmtree(media_dir, ignore_errors=True)
        for cache_dir in cache_dirs:
            shutil.rmtree(cache_dir, ignore_errors=True)

    return primary


def shutdown_server(server_process: subprocess.Popen) -> None:
    LOGGER.info("Shutting down vLLM server")
    raw_replicas = getattr(server_process, "_replica_processes", None)
    replicas = list(raw_replicas) if isinstance(raw_replicas, (list, tuple)) else []
    all_procs = [server_process, *replicas]

    media_dir = getattr(server_process, "_local_media_dir", None)
    owned_media_dir = bool(getattr(server_process, "_owned_media_dir", False))
    raw_cache_dirs = getattr(server_process, "_cache_dirs", None)
    cache_dirs = list(raw_cache_dirs) if isinstance(raw_cache_dirs, (list, tuple)) else []
    raw_mps = getattr(server_process, "_mps_info", None)
    mps_info = raw_mps if isinstance(raw_mps, tuple) and len(raw_mps) == 3 else None

    with _LOCAL_MEDIA_LOCK:
        for proc in all_procs:
            local_port = getattr(proc, "_local_port", None)
            if isinstance(local_port, int):
                entry = _ACTIVE_LOCAL_SERVERS.get(local_port)
                if entry is not None and entry[0] is proc:
                    _ACTIVE_LOCAL_SERVERS.pop(local_port, None)

    for proc in all_procs:
        try:
            proc.send_signal(signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + 30.0
    for proc in all_procs:
        remaining = max(0.1, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            LOGGER.warning("Server did not exit in time, sending SIGKILL")
            try:
                proc.kill()
            except OSError:
                pass

    for proc in all_procs:
        raw_threads = getattr(proc, "_log_threads", None)
        threads = list(raw_threads) if isinstance(raw_threads, (list, tuple)) else []
        for thread in threads:
            thread.join(timeout=1)

    if owned_media_dir and isinstance(media_dir, Path):
        shutil.rmtree(media_dir, ignore_errors=True)
    for cache_dir in cache_dirs:
        if isinstance(cache_dir, Path):
            shutil.rmtree(cache_dir, ignore_errors=True)
    if mps_info is not None:
        _stop_mps_daemon(mps_info)
        try:
            server_process._mps_info = None  # type: ignore[attr-defined]
        except Exception:
            pass

    raw_cbs = getattr(server_process, "_atexit_callbacks", None)
    if isinstance(raw_cbs, (list, tuple)):
        for cb in raw_cbs:
            atexit.unregister(cb)
        try:
            server_process._atexit_callbacks = []  # type: ignore[attr-defined]
        except Exception:
            pass


def wait_for_server(
    url: str,
    timeout_s: int = 600,
    interval_s: int = 2,
    process: Optional[subprocess.Popen] = None,
) -> bool:
    start = time.time()
    all_procs: List[subprocess.Popen] = []
    if process is not None:
        raw_replicas = getattr(process, "_replica_processes", None)
        replicas = list(raw_replicas) if isinstance(raw_replicas, (list, tuple)) else []
        for proc in [process, *replicas]:
            if isinstance(proc, _REAL_POPEN_TYPE):
                all_procs.append(proc)

    health_urls: List[str] = [url]
    if process is not None:
        raw_urls = getattr(process, "_replica_urls", None)
        if isinstance(raw_urls, (list, tuple)):
            for replica_url in raw_urls:
                h_url = f"{str(replica_url).rstrip('/')}/health"
                if h_url not in health_urls:
                    health_urls.append(h_url)

    LOGGER.info("Waiting for vLLM server at %s ...", ", ".join(health_urls))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for proc in all_procs:
            rc = proc.poll()
            if rc is not None:
                LOGGER.error("vLLM server exited prematurely with code %d", rc)
                return False
        all_ready = True
        for h_url in health_urls:
            try:
                if not requests.get(h_url, timeout=5).ok:
                    all_ready = False
                    break
            except Exception:
                all_ready = False
                break
        if all_ready:
            elapsed = time.time() - start
            LOGGER.info("vLLM server ready in %.0fs (%d endpoint(s))", elapsed, len(health_urls))
            return True
        time.sleep(interval_s)
    LOGGER.error("vLLM server failed to start after %ds", timeout_s)
    return False


class VLLMClient:
    """Async batch and streaming inference client for VLM models via vLLM."""

    supports_streaming_submit: bool = True

    def __init__(self, base_url: str | Sequence[str], config: ModelConfig) -> None:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        if isinstance(base_url, str):
            raw_urls = [u.strip().rstrip("/") for u in base_url.split(",") if u.strip()]
        else:
            raw_urls = [str(u).strip().rstrip("/") for u in base_url if str(u).strip()]
        if not raw_urls:
            raise ValueError("base_url must contain at least one URL")
        if len(raw_urls) == 1:
            raw_urls = _resolve_replica_urls_for_url(raw_urls[0])

        self.base_urls: List[str] = raw_urls
        self.base_url: str = self.base_urls[0]
        self.config = config
        self.max_retries = max(0, config.inference.max_retries)
        self.retry_backoff = max(0.0, config.inference.retry_backoff)
        self.max_concurrency = config.inference.max_concurrency
        self._local_media_dir = _resolve_local_media_dir_for_url(self.base_url)
        self._resolved_media_cache: Optional[tuple[Path, Path]] = (
            (self._local_media_dir, self._local_media_dir.resolve())
            if self._local_media_dir is not None
            else None
        )

        n_endpoints = len(self.base_urls)
        per_client_max_conn = max(512, (self.max_concurrency * 2 + n_endpoints - 1) // n_endpoints)
        per_client_keepalive = max(256, (self.max_concurrency + n_endpoints - 1) // n_endpoints)
        if n_endpoints == 1:
            per_client_max_conn = max(1024, self.max_concurrency * 2)
            per_client_keepalive = max(512, self.max_concurrency)

        self._clients: List[AsyncOpenAI] = []
        for url in self.base_urls:
            http_client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=per_client_max_conn,
                    max_keepalive_connections=per_client_keepalive,
                ),
                timeout=httpx.Timeout(float(config.inference.request_timeout), connect=30.0),
            )
            self._clients.append(
                AsyncOpenAI(
                    api_key="vllm",
                    base_url=f"{url}/v1",
                    http_client=http_client,
                )
            )
        self._client = self._clients[0]

        self._inflight: List[int] = [0] * n_endpoints
        self._rr_cursor: int = 0
        self._cooldown_until: List[float] = [0.0] * n_endpoints
        self._consecutive_errors: List[int] = [0] * n_endpoints

        self._loop = asyncio.new_event_loop()
        self._closed = False
        self._loop_thread = threading.Thread(
            target=self._run_loop, name="vllm-client-loop", daemon=True
        )
        self._loop_thread.start()

        async def _init_sem() -> asyncio.Semaphore:
            return asyncio.Semaphore(self.max_concurrency)

        self._semaphore = asyncio.run_coroutine_threadsafe(_init_sem(), self._loop).result()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _get_client(self, idx: int) -> AsyncOpenAI:
        if idx == 0:
            return self._client
        return self._clients[idx]

    def _pick_endpoint(self, exclude: Optional[set[int]] = None) -> int:
        n = len(self.base_urls)
        if n == 1:
            return 0
        now = time.monotonic()
        excluded = exclude or set()
        start = self._rr_cursor
        ordered = [(start + offset) % n for offset in range(n)]

        healthy_fresh = [i for i in ordered if i not in excluded and now >= self._cooldown_until[i]]
        if healthy_fresh:
            best_idx = min(healthy_fresh, key=lambda i: self._inflight[i])
        else:
            fresh = [i for i in ordered if i not in excluded]
            if fresh:
                best_idx = min(fresh, key=lambda i: (self._cooldown_until[i], self._inflight[i]))
            else:
                healthy_all = [i for i in ordered if now >= self._cooldown_until[i]]
                if healthy_all:
                    best_idx = min(healthy_all, key=lambda i: self._inflight[i])
                else:
                    best_idx = min(ordered, key=lambda i: (self._cooldown_until[i], self._inflight[i]))

        self._rr_cursor = (best_idx + 1) % n
        return best_idx

    def _get_resolved_media_dir(self, media_dir: Path) -> Path:
        cached = self._resolved_media_cache
        if cached is not None and cached[0] == media_dir:
            return cached[1]
        resolved = media_dir.resolve()
        self._resolved_media_cache = (media_dir, resolved)
        return resolved

    def _build_payload_for_url(self, image_url: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.config.served_model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                    ],
                }
            ],
            "max_tokens": self.config.inference.max_tokens,
            "temperature": self.config.inference.temperature,
            "top_p": self.config.inference.top_p,
        }
        if self.config.inference.extra_body:
            payload["extra_body"] = self.config.inference.extra_body
        return payload

    def _prepare_payload(self, image: "Image.Image") -> Dict[str, Any]:
        return self._build_payload_for_url(f"data:image/png;base64,{encode_image(image)}")

    def _try_prepare_fast_local(
        self, image_or_page: Any
    ) -> Optional[tuple[Dict[str, Any], Optional[Path]]]:
        media_dir = self._local_media_dir
        if media_dir is None:
            return None
        if not (hasattr(image_or_page, "doc_id") and hasattr(image_or_page, "image")):
            return None
        existing_path = getattr(image_or_page, "image_path", None)
        if not existing_path:
            return None
        p = Path(existing_path)
        in_media_dir = p.parent == media_dir
        if not in_media_dir:
            try:
                p.resolve().relative_to(self._get_resolved_media_dir(media_dir))
                in_media_dir = True
            except ValueError:
                in_media_dir = False
        if not in_media_dir:
            return None
        image_or_page.image_path = None
        image_or_page.close(remove_file=False)
        return self._build_payload_for_url(f"file://{p}"), p

    def _prepare_request(self, image_or_page: Any) -> tuple[Dict[str, Any], Optional[Path]]:
        fast = self._try_prepare_fast_local(image_or_page)
        if fast is not None:
            return fast

        is_page = hasattr(image_or_page, "doc_id") and hasattr(image_or_page, "image")
        media_dir = self._local_media_dir

        if media_dir is not None and media_dir.is_dir():
            img = image_or_page.image if is_page else image_or_page
            bmp_path = media_dir / f"req_{uuid.uuid4().hex}.bmp"
            img.save(bmp_path, format="BMP")
            if is_page:
                image_or_page.close()
            return self._build_payload_for_url(f"file://{bmp_path}"), bmp_path

        img = image_or_page.image if is_page else image_or_page
        payload = self._prepare_payload(img)
        if is_page:
            image_or_page.close()
        return payload, None

    async def _async_completion(self, payload: Dict[str, Any]) -> str:
        timeout = self.config.inference.request_timeout
        last_exc: Exception | None = None
        tried_endpoints: set[int] = set()

        for attempt in range(1, self.max_retries + 1):
            idx = self._pick_endpoint(exclude=tried_endpoints)
            tried_endpoints.add(idx)
            client = self._get_client(idx)
            self._inflight[idx] += 1
            try:
                kwargs: Dict[str, Any] = dict(
                    model=payload["model"],
                    messages=payload["messages"],
                    max_tokens=payload["max_tokens"],
                    temperature=payload["temperature"],
                    top_p=payload.get("top_p"),
                    timeout=timeout,
                )
                extra_body = payload.get("extra_body")
                if extra_body:
                    kwargs["extra_body"] = extra_body

                response = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_exc = exc
                self._consecutive_errors[idx] += 1
                cooldown = min(2.0 * (2 ** min(self._consecutive_errors[idx] - 1, 4)), 30.0)
                now = time.monotonic()
                self._cooldown_until[idx] = now + cooldown
                if attempt < self.max_retries:
                    has_healthy_alt = any(
                        j not in tried_endpoints and now >= self._cooldown_until[j]
                        for j in range(len(self.base_urls))
                    )
                    wait = 0.0 if has_healthy_alt else min(
                        self.retry_backoff * 2 ** (attempt - 1), 60.0
                    )
                    LOGGER.warning(
                        "vLLM request failed on %s (attempt %d/%d): %s, retrying in %.1fs",
                        self.base_urls[idx], attempt, self.max_retries, exc, wait,
                    )
                    if wait > 0:
                        await asyncio.sleep(wait)
                    continue
                LOGGER.error(
                    "vLLM request failed after %d attempts: %s", self.max_retries, exc
                )
                raise
            finally:
                self._inflight[idx] -= 1

            self._consecutive_errors[idx] = 0
            self._cooldown_until[idx] = 0.0

            if not response.choices:
                return ""
            return getattr(response.choices[0].message, "content", "") or ""

        assert last_exc is not None
        raise last_exc

    async def _throttled_single(self, image_or_page: Any) -> str:
        page_transferred = False
        try:
            async with self._semaphore:
                fast = self._try_prepare_fast_local(image_or_page)
                if fast is not None:
                    payload, cleanup_path = fast
                else:
                    payload, cleanup_path = await asyncio.to_thread(
                        self._prepare_request, image_or_page
                    )
                page_transferred = True
                try:
                    return await self._async_completion(payload)
                finally:
                    if cleanup_path is not None:
                        try:
                            cleanup_path.unlink(missing_ok=True)
                        except Exception:
                            pass
        finally:
            if not page_transferred and hasattr(image_or_page, "close"):
                try:
                    image_or_page.close(remove_file=True)
                except Exception:
                    pass

    def submit(self, image_or_page: Any) -> concurrent.futures.Future[str]:
        fut = asyncio.run_coroutine_threadsafe(
            self._throttled_single(image_or_page), self._loop
        )
        if hasattr(image_or_page, "close"):
            def _cleanup_if_cancelled(f: concurrent.futures.Future[str]) -> None:
                if f.cancelled():
                    try:
                        image_or_page.close(remove_file=True)
                    except Exception:
                        pass

            fut.add_done_callback(_cleanup_if_cancelled)
        return fut

    def infer_batch(self, images: Sequence["Image.Image"]) -> List[str]:
        if not images:
            return []
        return self._run_async(self._async_infer_batch(images))

    async def _async_infer_batch(self, images: Sequence["Image.Image"]) -> List[str]:
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _throttled(image: "Image.Image") -> str:
            async with semaphore:
                fast = self._try_prepare_fast_local(image)
                if fast is not None:
                    payload, cleanup_path = fast
                else:
                    payload, cleanup_path = await asyncio.to_thread(
                        self._prepare_request, image
                    )
                try:
                    return await self._async_completion(payload)
                finally:
                    if cleanup_path is not None:
                        try:
                            cleanup_path.unlink(missing_ok=True)
                        except Exception:
                            pass

        tasks = [asyncio.create_task(_throttled(img)) for img in images]
        return await asyncio.gather(*tasks)

    def _run_async(self, coro: Awaitable[Any]) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop.is_running():
            seen_ids: set[int] = set()
            to_close: List[Any] = []
            for c in [self._client, *self._clients]:
                if id(c) not in seen_ids:
                    seen_ids.add(id(c))
                    to_close.append(c)
            for c in to_close:
                close_fn = getattr(c, "close", None)
                if callable(close_fn):
                    try:
                        maybe_coro = close_fn()
                        if asyncio.iscoroutine(maybe_coro):
                            asyncio.run_coroutine_threadsafe(maybe_coro, self._loop).result(
                                timeout=5.0
                            )
                    except Exception:
                        pass
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join(timeout=5.0)
        if not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
