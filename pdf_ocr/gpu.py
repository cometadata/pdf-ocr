from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

LOGGER = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    vram_mb: int
    compute_cap: Optional[tuple[int, int]] = None


def _parse_compute_cap(raw: str) -> Optional[tuple[int, int]]:
    parts = raw.strip().split(".")
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def supports_native_fp8(gpus: Sequence[GPUInfo]) -> bool:
    """Return False when any detected GPU has compute capability below 8.9 (Ada/Hopper)."""
    for gpu in gpus:
        if gpu.compute_cap is not None and gpu.compute_cap < (8, 9):
            return False
    return True


def _gpu_count_from_env() -> int:
    """Fallback GPU count from CUDA_VISIBLE_DEVICES or torch.cuda.device_count()."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        devices = [d.strip() for d in cvd.split(",") if d.strip()]
        if devices:
            return len(devices)
    if torch is not None:
        try:
            return torch.cuda.device_count()
        except Exception:
            pass
    return 0


def detect_gpus() -> List[GPUInfo]:
    if torch is None or not torch.cuda.is_available():
        return []
    try:
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            cc = (major, minor) if isinstance(major, int) and isinstance(minor, int) else None
            gpus.append(GPUInfo(
                index=i,
                name=str(props.name),
                vram_mb=props.total_memory // (1024 * 1024),
                compute_cap=cc,
            ))
        return gpus
    except Exception:
        LOGGER.warning("GPU property detection failed, falling back to device count", exc_info=True)
        count = _gpu_count_from_env()
        return [GPUInfo(index=i, name="unknown", vram_mb=0) for i in range(count)]


def detect_gpus_smi() -> List[GPUInfo]:
    """Query visible GPUs via nvidia-smi without initializing a CUDA context."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_filter: List[str] | None = None
    if cvd is not None:
        stripped = cvd.strip()
        if not stripped or stripped in {"-1", "NoDevFiles"}:
            return []
        visible_filter = [d.strip() for d in stripped.split(",") if d.strip()]

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
    except Exception:
        return detect_gpus()

    if not out:
        return detect_gpus()

    by_index: Dict[str, tuple[str, int, Optional[tuple[int, int]]]] = {}
    by_uuid: Dict[str, tuple[str, int, Optional[tuple[int, int]]]] = {}
    ordered: List[GPUInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        idx_str, uuid_str, name, mem_str = parts[0], parts[1], parts[2], parts[3]
        cc = _parse_compute_cap(parts[4]) if len(parts) >= 5 else None
        try:
            idx = int(idx_str)
            vram_mb = int(float(mem_str))
        except ValueError:
            continue
        by_index[idx_str] = (name, vram_mb, cc)
        by_uuid[uuid_str] = (name, vram_mb, cc)
        ordered.append(GPUInfo(index=idx, name=name, vram_mb=vram_mb, compute_cap=cc))

    if not ordered:
        return detect_gpus()

    if visible_filter is not None:
        filtered: List[GPUInfo] = []
        for pos, token in enumerate(visible_filter):
            match = by_index.get(token) or by_uuid.get(token)
            if match is not None:
                filtered.append(
                    GPUInfo(index=pos, name=match[0], vram_mb=match[1], compute_cap=match[2])
                )
        return filtered

    return ordered


def get_physical_gpu_ids() -> List[str]:
    """Return physical GPU IDs from CUDA_VISIBLE_DEVICES or torch device count."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        devices = [d.strip() for d in cvd.split(",") if d.strip()]
        if devices:
            return devices
    if torch is not None:
        try:
            count = torch.cuda.device_count()
            return [str(i) for i in range(count)]
        except Exception:
            pass
    return []


def recommend_engine_kwargs(gpus: List[GPUInfo]) -> Dict[str, Any]:
    """Return default vLLM engine kwargs; user YAML config takes precedence."""
    if not gpus:
        return {}

    kwargs: Dict[str, Any] = {}

    vram_mb = gpus[0].vram_mb
    if vram_mb > 0:
        if vram_mb >= 65536:  # 64 GB+
            kwargs["max_num_batched_tokens"] = 16384
            kwargs["gpu_memory_utilization"] = 0.90
        elif vram_mb >= 30720:  # 30 GB+
            kwargs["max_num_batched_tokens"] = 8192
            kwargs["gpu_memory_utilization"] = 0.90
        else:
            kwargs["max_num_batched_tokens"] = 4096
            kwargs["gpu_memory_utilization"] = 0.85

    return kwargs
