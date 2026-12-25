from __future__ import annotations

import enum
import logging
import multiprocessing
import os
import queue
import signal as _signal
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set

import pypdfium2 as pdfium
from PIL import Image

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:  # pragma: no cover
    HfApi = None  # type: ignore[assignment,misc]
    hf_hub_download = None  # type: ignore[assignment]

from .config import ModelConfig, PdfRenderingConfig

LOGGER = logging.getLogger(__name__)


class InputType(enum.Enum):
    PDF_FILE = "pdf_file"
    DIRECTORY = "directory"
    HF_DATASET = "hf_dataset"


class PageImage:
    __slots__ = ("doc_id", "source", "page_index", "_image", "image_path")

    def __init__(
        self,
        doc_id: str,
        source: str,
        page_index: int,
        image: Optional[Image.Image] = None,
        image_path: Optional[str] = None,
    ) -> None:
        self.doc_id = doc_id
        self.source = source
        self.page_index = page_index
        self._image = image
        self.image_path = image_path

    @property
    def image(self) -> Optional[Image.Image]:
        if self._image is None and self.image_path is not None:
            with Image.open(self.image_path) as loaded:
                self._image = loaded.convert("RGB")
        return self._image

    @image.setter
    def image(self, value: Optional[Image.Image]) -> None:
        self._image = value

    def close(self, *, remove_file: bool = True) -> None:
        if self._image is not None:
            try:
                self._image.close()
            except Exception:
                pass
            self._image = None
        if remove_file and self.image_path is not None:
            try:
                Path(self.image_path).unlink(missing_ok=True)
            except Exception:
                pass
            self.image_path = None

    def __getstate__(self) -> tuple:
        return (self.doc_id, self.source, self.page_index, self._image, self.image_path)

    def __setstate__(self, state: tuple) -> None:
        self.doc_id, self.source, self.page_index, self._image, self.image_path = state


def render_page(page, cfg: PdfRenderingConfig) -> Image.Image:
    scale = cfg.dpi / 72
    get_size = getattr(page, "get_size", None)
    if callable(get_size):
        size = get_size()
        if (
            isinstance(size, tuple)
            and len(size) == 2
            and isinstance(size[0], (int, float))
            and isinstance(size[1], (int, float))
        ):
            max_pt = max(size[0], size[1])
            if max_pt > 0 and max_pt * scale > cfg.max_dimension:
                scale = cfg.max_dimension / max_pt
    bitmap = page.render(scale=scale)
    image = bitmap.to_pil()
    close_bitmap = getattr(bitmap, "close", None)
    if callable(close_bitmap):
        close_bitmap()
    w, h = image.size
    if max(w, h) > cfg.max_dimension:
        ratio = cfg.max_dimension / max(w, h)
        image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def render_pdf(source: str | Path, cfg: PdfRenderingConfig, doc_id: Optional[str] = None) -> Iterator[PageImage]:
    t0 = time.monotonic()
    path = Path(source)
    if doc_id is None:
        doc_id = path.stem

    pdf = pdfium.PdfDocument(str(path))
    n_pages = len(pdf)
    for i in range(n_pages):
        image = render_page(pdf[i], cfg)
        yield PageImage(doc_id=doc_id, source=str(path), page_index=i, image=image)
    LOGGER.info("Rendered %d pages from %s in %.2fs", n_pages, doc_id, time.monotonic() - t0)


def render_pdf_bytes(data: bytes, cfg: PdfRenderingConfig, doc_id: str, source: str = "") -> Iterator[PageImage]:
    t0 = time.monotonic()
    pdf = pdfium.PdfDocument(data)
    n_pages = len(pdf)
    for i in range(n_pages):
        image = render_page(pdf[i], cfg)
        yield PageImage(doc_id=doc_id, source=source or doc_id, page_index=i, image=image)
    LOGGER.info("Rendered %d pages from %s in %.2fs", n_pages, doc_id, time.monotonic() - t0)


_RENDER_CHILD_TIMEOUT = 600


def _render_worker_loop(cfg: PdfRenderingConfig, task_queue, result_queue) -> None:
    """Persistent subprocess worker loop rendering PDFs in crash-isolated children."""
    import faulthandler

    faulthandler.enable()
    pid = os.getpid()

    while True:
        task = task_queue.get()
        if task is None:
            break
        path_str, doc_id, completed_set, media_dir_str = task
        rendered = 0
        t0 = time.monotonic()
        try:
            pdf = pdfium.PdfDocument(path_str)
            try:
                n_pages = len(pdf)
                if len(completed_set) < n_pages:
                    for i in range(n_pages):
                        if i in completed_set:
                            continue
                        image = render_page(pdf[i], cfg)
                        if media_dir_str:
                            bmp_path = os.path.join(
                                media_dir_str,
                                f"p_{pid}_{uuid.uuid4().hex}.bmp",
                            )
                            image.save(bmp_path, format="BMP")
                            image.close()
                            page_obj = PageImage(
                                doc_id=doc_id,
                                source=path_str,
                                page_index=i,
                                image=None,
                                image_path=bmp_path,
                            )
                        else:
                            page_obj = PageImage(
                                doc_id=doc_id,
                                source=path_str,
                                page_index=i,
                                image=image,
                            )
                        result_queue.put(("page", page_obj))
                        rendered += 1
            finally:
                pdf.close()
        except Exception:
            LOGGER.warning("Failed to render %s in subprocess", doc_id, exc_info=True)
        result_queue.put(("done", doc_id, rendered, time.monotonic() - t0, pid))


class _PersistentRenderSlot:
    """Supervises one persistent pdfium subprocess and respawns it on crash or timeout."""

    def __init__(self, cfg: PdfRenderingConfig, mp_ctx) -> None:
        self._cfg = cfg
        self._mp_ctx = mp_ctx
        self._proc = None
        self._task_q = None
        self._result_q = None

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._cleanup_dead()
        self._task_q = self._mp_ctx.Queue()
        self._result_q = self._mp_ctx.Queue(maxsize=32)
        self._proc = self._mp_ctx.Process(
            target=_render_worker_loop,
            args=(self._cfg, self._task_q, self._result_q),
        )
        self._proc.start()

    def _drain_result_q_discard(self) -> None:
        if self._result_q is None:
            return
        while True:
            try:
                msg = self._result_q.get_nowait()
            except Exception:
                break
            if isinstance(msg, tuple) and len(msg) >= 2 and msg[0] == "page":
                msg[1].close()

    def _cleanup_dead(self, *, force_kill: bool = False) -> None:
        if self._proc is not None:
            if force_kill and self._proc.is_alive():
                self._proc.kill()
            if self._proc.is_alive():
                self._proc.terminate()
            self._drain_result_q_discard()
            self._proc.join(timeout=5)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=5)
            self._proc = None
        for q in (self._task_q, self._result_q):
            if q is not None:
                try:
                    q.cancel_join_thread()
                    q.close()
                except Exception:
                    pass
        self._task_q = None
        self._result_q = None

    def render_doc(
        self,
        item: tuple[Path, str],
        completed_pages: Dict[str, Set[int]],
        out_queue: queue.Queue,
        stop_event: threading.Event,
        media_dir_str: Optional[str] = None,
    ) -> None:
        path, doc_id = item
        doc_completed = completed_pages.get(doc_id, set())
        LOGGER.debug("Starting render of %s", doc_id)
        t0 = time.monotonic()

        self._ensure_started()
        assert self._proc is not None and self._task_q is not None and self._result_q is not None

        self._task_q.put((str(path), doc_id, doc_completed, media_dir_str))
        rendered = 0
        deadline = t0 + _RENDER_CHILD_TIMEOUT

        def _put_out(page_obj: PageImage) -> bool:
            while not stop_event.is_set():
                try:
                    out_queue.put(page_obj, timeout=0.5)
                    return True
                except queue.Full:
                    continue
            page_obj.close()
            return False

        while not stop_event.is_set():
            if time.monotonic() > deadline:
                LOGGER.warning(
                    "Render of %s timed out after %ds, killing child (recovered %d pages)",
                    doc_id, _RENDER_CHILD_TIMEOUT, rendered,
                )
                self._cleanup_dead(force_kill=True)
                return

            try:
                msg = self._result_q.get(timeout=0.2)
            except queue.Empty:
                if not self._proc.is_alive():
                    while True:
                        try:
                            msg = self._result_q.get_nowait()
                        except queue.Empty:
                            break
                        if msg[0] == "page":
                            if _put_out(msg[1]):
                                rendered += 1
                    exitcode = self._proc.exitcode
                    if exitcode and exitcode < 0:
                        sig = -exitcode
                        sig_name = (
                            _signal.Signals(sig).name
                            if sig in _signal.Signals._value2member_map_
                            else str(sig)
                        )
                        LOGGER.warning(
                            "Render of %s crashed (signal %s), recovered %d pages",
                            doc_id, sig_name, rendered,
                        )
                    elif exitcode and exitcode > 0:
                        LOGGER.warning(
                            "Render of %s exited with code %d, recovered %d pages",
                            doc_id, exitcode, rendered,
                        )
                    self._cleanup_dead()
                    return
                continue

            if msg[0] == "page":
                if _put_out(msg[1]):
                    rendered += 1
            elif msg[0] == "done":
                LOGGER.info(
                    "Rendered %d pages from %s in %.2fs (skipped %d completed)",
                    rendered, doc_id, time.monotonic() - t0, len(doc_completed),
                )
                return

    def close(self) -> None:
        if self._proc is not None and self._proc.is_alive() and self._task_q is not None:
            try:
                self._task_q.put_nowait(None)
            except Exception:
                pass
            deadline = time.monotonic() + 5.0
            while self._proc.is_alive() and time.monotonic() < deadline:
                self._drain_result_q_discard()
                self._proc.join(timeout=0.1)
        self._cleanup_dead(force_kill=True)


def _get_local_media_dir_str() -> Optional[str]:
    try:
        from .server import get_active_local_media_dir

        media_dir = get_active_local_media_dir()
        return str(media_dir) if media_dir is not None else None
    except Exception:
        return None


def parallel_render(
    pdf_items: Iterable[tuple[Path, str]],
    cfg: PdfRenderingConfig,
    completed_pages: Dict[str, Set[int]],
    num_workers: int = 2,
    queue_size: int = 256,
    _use_processes: bool = True,
    local_media_dir: Optional[Path | str | bool] = None,
) -> Iterator[PageImage]:
    effective_queue_size = max(queue_size, num_workers * 16)
    out_queue: queue.Queue[PageImage | None] = queue.Queue(maxsize=effective_queue_size)
    stop_event = threading.Event()
    error: list[BaseException] = []
    error_lock = threading.Lock()

    if _use_processes:
        mp_ctx = multiprocessing.get_context("spawn")
        if local_media_dir is False:
            media_dir_str = None
        elif isinstance(local_media_dir, (str, Path)):
            media_dir_str = str(local_media_dir)
        else:
            media_dir_str = _get_local_media_dir_str()
        items_iter = iter(pdf_items)
        items_lock = threading.Lock()

        def _slot_worker() -> None:
            slot = _PersistentRenderSlot(cfg, mp_ctx)
            try:
                while not stop_event.is_set():
                    with items_lock:
                        try:
                            item = next(items_iter)
                        except StopIteration:
                            return
                    slot.render_doc(
                        item,
                        completed_pages=completed_pages,
                        out_queue=out_queue,
                        stop_event=stop_event,
                        media_dir_str=media_dir_str,
                    )
            finally:
                slot.close()

        def _producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=num_workers) as pool:
                    futures = [pool.submit(_slot_worker) for _ in range(num_workers)]
                    for f in futures:
                        f.result()
            except Exception as exc:
                with error_lock:
                    error.append(exc)
            finally:
                while True:
                    try:
                        out_queue.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            break
    else:
        def _render_one(item: tuple[Path, str]) -> None:
            if stop_event.is_set():
                return
            path, doc_id = item
            try:
                pdf = pdfium.PdfDocument(str(path))
                n_pages = len(pdf)
                doc_completed = completed_pages.get(doc_id, set())
                if len(doc_completed) >= n_pages:
                    LOGGER.debug("Skipping fully completed doc %s (%d pages)", doc_id, n_pages)
                    return
                t0 = time.monotonic()
                rendered = 0
                for i in range(n_pages):
                    if stop_event.is_set():
                        return
                    if i in doc_completed:
                        continue
                    image = render_page(pdf[i], cfg)
                    page_obj = PageImage(
                        doc_id=doc_id, source=str(path), page_index=i, image=image,
                    )
                    while not stop_event.is_set():
                        try:
                            out_queue.put(page_obj, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    else:
                        page_obj.close()
                        return
                    rendered += 1
                LOGGER.info(
                    "Rendered %d pages from %s in %.2fs (skipped %d completed)",
                    rendered, doc_id, time.monotonic() - t0, len(doc_completed),
                )
            except Exception:
                LOGGER.warning("Failed to render %s, skipping document", doc_id, exc_info=True)

        def _producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=num_workers) as pool:
                    futures = []
                    for item in pdf_items:
                        if stop_event.is_set():
                            break
                        futures.append(pool.submit(_render_one, item))
                    for f in futures:
                        f.result()
            except Exception as exc:
                with error_lock:
                    error.append(exc)
            finally:
                while True:
                    try:
                        out_queue.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            break

    producer = threading.Thread(target=_producer, daemon=True)
    producer.start()

    try:
        while True:
            item = out_queue.get()
            if item is None:
                break
            yield item
    finally:
        stop_event.set()
        while True:
            try:
                leftover = out_queue.get_nowait()
            except queue.Empty:
                break
            if leftover is not None:
                leftover.close()
        producer.join(timeout=5.0)

    with error_lock:
        if error:
            raise error[0]


def detect_input_type(source: str) -> InputType:
    if source.startswith("hf://"):
        return InputType.HF_DATASET
    path = Path(source)
    if path.is_file() and path.suffix.lower() == ".pdf":
        return InputType.PDF_FILE
    if path.is_dir():
        return InputType.DIRECTORY
    if "/" in source and not path.exists():
        return InputType.HF_DATASET
    raise ValueError(f"Cannot determine input type for: {source!r}")


def _load_single_pdf(source: str, cfg: PdfRenderingConfig) -> Iterator[PageImage]:
    LOGGER.info("Loading PDF: %s", source)
    yield from render_pdf(source, cfg)


def _load_directory(
    source: str,
    cfg: PdfRenderingConfig,
    completed_pages: Optional[Dict[str, Set[int]]] = None,
    render_workers: int = 4,
    local_media_dir: Optional[Path | str | bool] = None,
) -> Iterator[PageImage]:
    base = Path(source)
    pdf_files = sorted(base.rglob("*.pdf"))
    LOGGER.info("Found %d PDFs in %s", len(pdf_files), source)

    items = [(p, p.relative_to(base).with_suffix("").as_posix()) for p in pdf_files]
    yield from parallel_render(
        items, cfg,
        completed_pages=completed_pages or {},
        num_workers=render_workers,
        local_media_dir=local_media_dir,
    )


def _load_hf_dataset(source: str, cfg: PdfRenderingConfig, pdf_column: Optional[str] = None,
                     split: str = "train", token: Optional[str] = None,
                     completed_pages: Optional[Dict[str, Set[int]]] = None,
                     render_workers: int = 4,
                     local_media_dir: Optional[Path | str | bool] = None) -> Iterator[PageImage]:
    repo_id = source.removeprefix("hf://")

    try:
        yield from _load_hf_repo_files(
            repo_id, cfg, token=token,
            completed_pages=completed_pages, render_workers=render_workers,
            local_media_dir=local_media_dir,
        )
        return
    except Exception:
        pass

    from datasets import load_dataset
    try:
        ds = load_dataset(repo_id, split=split, token=token, streaming=True)
    except Exception as exc:
        raise ValueError(f"Could not load HF source {repo_id!r}: {exc}") from exc

    col = _detect_pdf_column(ds, pdf_column)
    if col is None:
        raise ValueError(
            f"No PDF column found in dataset {repo_id!r}. "
            f"Columns: {ds.column_names}. Use --pdf-column to specify."
        )

    LOGGER.info("Streaming column %r from dataset %s", col, repo_id)

    for idx, row in enumerate(ds):
        value = row[col]
        doc_id = row.get("id", row.get("doc_id", f"doc_{idx:05d}"))
        if isinstance(doc_id, int):
            doc_id = f"doc_{doc_id:05d}"

        try:
            if isinstance(value, bytes):
                yield from render_pdf_bytes(value, cfg, doc_id=str(doc_id), source=repo_id)
            elif isinstance(value, str):
                if value.startswith("http://") or value.startswith("https://"):
                    import requests as req
                    resp = req.get(value, timeout=60)
                    resp.raise_for_status()
                    yield from render_pdf_bytes(resp.content, cfg, doc_id=str(doc_id), source=value)
                else:
                    yield from render_pdf(value, cfg, doc_id=str(doc_id))
            elif isinstance(value, dict) and "bytes" in value:
                yield from render_pdf_bytes(value["bytes"], cfg, doc_id=str(doc_id), source=repo_id)
            else:
                LOGGER.warning("Skipping row %d: unsupported value type %s", idx, type(value))
        except Exception:
            LOGGER.warning("Failed to render document %s, skipping", doc_id, exc_info=True)


def _load_hf_repo_files(
    repo_id: str,
    cfg: PdfRenderingConfig,
    token: Optional[str] = None,
    completed_pages: Optional[Dict[str, Set[int]]] = None,
    render_workers: int = 4,
    local_media_dir: Optional[Path | str | bool] = None,
) -> Iterator[PageImage]:
    api = HfApi()
    all_files = api.list_repo_files(repo_id, repo_type="dataset", token=token)
    pdf_files = sorted(f for f in all_files if f.lower().endswith(".pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in repo {repo_id}")

    LOGGER.info("Found %d PDFs in HF repo %s (streaming downloads)", len(pdf_files), repo_id)

    def _download_one(filename: str) -> tuple[Path, str]:
        local_path = hf_hub_download(
            repo_id, filename, repo_type="dataset", token=token,
        )
        doc_id = Path(filename).with_suffix("").as_posix()
        return (Path(local_path), doc_id)

    def _iter_downloads() -> Iterator[tuple[Path, str]]:
        with ThreadPoolExecutor(max_workers=4) as dl_pool:
            yield from dl_pool.map(_download_one, pdf_files)

    yield from parallel_render(
        _iter_downloads(), cfg,
        completed_pages=completed_pages or {},
        num_workers=render_workers,
        local_media_dir=local_media_dir,
    )


def _detect_pdf_column(ds, pdf_column: Optional[str] = None) -> Optional[str]:
    if pdf_column and pdf_column in ds.column_names:
        return pdf_column

    candidates = ["pdf", "file", "content", "data", "document", "pdf_data", "pdf_bytes"]
    for name in candidates:
        if name in ds.column_names:
            return name

    return None


def load_pdfs(source: str, config: ModelConfig, pdf_column: Optional[str] = None,
              split: str = "train", token: Optional[str] = None,
              completed_pages: Optional[Set] = None,
              *,
              local_media_dir: Optional[Path | str | bool] = None) -> Iterator[PageImage]:
    input_type = detect_input_type(source)
    LOGGER.info("Detected input type: %s for source: %s", input_type.value, source)

    render_workers = config.inference.render_workers

    completed_by_doc: Dict[str, Set[int]] = {}
    if completed_pages:
        for doc_id, page_index in completed_pages:
            completed_by_doc.setdefault(doc_id, set()).add(page_index)

    if input_type == InputType.PDF_FILE:
        yield from _load_single_pdf(source, config.pdf_rendering)
    elif input_type == InputType.DIRECTORY:
        yield from _load_directory(
            source, config.pdf_rendering,
            completed_pages=completed_by_doc, render_workers=render_workers,
            local_media_dir=local_media_dir,
        )
    elif input_type == InputType.HF_DATASET:
        yield from _load_hf_dataset(
            source, config.pdf_rendering, pdf_column=pdf_column,
            split=split, token=token,
            completed_pages=completed_by_doc, render_workers=render_workers,
            local_media_dir=local_media_dir,
        )
