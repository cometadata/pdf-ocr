import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pdf_ocr.server import build_vllm_command, launch_vllm, VLLMClient
from pdf_ocr.config import ModelConfig, InferenceConfig, PdfRenderingConfig


def test_build_vllm_command_basic():
    config = ModelConfig(
        model_id="lightonai/LightOnOCR-2-1B",
        served_model_name="lighton-ocr",
        vllm_args={
            "trust-remote-code": True,
            "max-model-len": 4096,
            "gpu-memory-utilization": 0.90,
        },
    )
    cmd = build_vllm_command(config, port=8000, host="0.0.0.0")

    assert cmd[0] == "vllm"
    assert cmd[1] == "serve"
    assert "lightonai/LightOnOCR-2-1B" in cmd
    assert "--served-model-name" in cmd
    assert "lighton-ocr" in cmd
    assert "--trust-remote-code" in cmd
    assert "--max-model-len" in cmd
    assert "4096" in cmd
    assert "--gpu-memory-utilization" in cmd
    assert "0.90" in cmd
    assert "--port" in cmd
    assert "8000" in cmd


def test_build_vllm_command_boolean_flags():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        vllm_args={"no-enable-prefix-caching": True, "trust-remote-code": True},
    )
    cmd = build_vllm_command(config, port=8000, host="0.0.0.0")

    idx = cmd.index("--no-enable-prefix-caching")
    if idx + 1 < len(cmd):
        assert cmd[idx + 1].startswith("--") or cmd[idx + 1] == "8000"


def test_build_vllm_command_string_values():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        vllm_args={"limit-mm-per-prompt": '{"image": 1}'},
    )
    cmd = build_vllm_command(config, port=8000, host="0.0.0.0")

    idx = cmd.index("--limit-mm-per-prompt")
    assert cmd[idx + 1] == '{"image": 1}'


def test_build_vllm_command_lighton_ocr_3():
    from pdf_ocr.config import load_config

    cmd = build_vllm_command(load_config("lighton_ocr_3_0_8b"), port=8000, host="0.0.0.0")

    assert cmd[:3] == ["vllm", "serve", "lightonai/LightOnOCR-3-0.8B"]
    idx = cmd.index("--default-chat-template-kwargs")
    assert cmd[idx + 1] == '{"enable_thinking": false}'
    idx = cmd.index("--max-model-len")
    assert cmd[idx + 1] == "9216"


def test_build_vllm_command_chunked_prefill():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        vllm_args={"enable-chunked-prefill": True, "trust-remote-code": True},
    )
    cmd = build_vllm_command(config, port=8000, host="0.0.0.0")
    assert "--enable-chunked-prefill" in cmd
    idx = cmd.index("--enable-chunked-prefill")
    if idx + 1 < len(cmd):
        assert cmd[idx + 1].startswith("--") or cmd[idx + 1] in ("8000", "0.0.0.0")


def test_vllm_client_stores_retry_config():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_retries=5, retry_backoff=3.0),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)
    assert client.max_retries == 5
    assert client.retry_backoff == 3.0


def test_async_completion_retries_on_failure():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_retries=3, retry_backoff=0.01),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    mock_message = MagicMock()
    mock_message.content = "# OCR Result"
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    call_count = 0

    async def mock_create(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError("Server unavailable")
        return mock_response

    client._client = MagicMock()
    client._client.chat.completions.create = mock_create

    payload = {
        "model": "test",
        "messages": [],
        "max_tokens": 100,
        "temperature": 0.2,
    }

    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(client._async_completion(payload))
    finally:
        loop.close()

    assert result == "# OCR Result"
    assert call_count == 3


def test_async_completion_raises_after_max_retries():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_retries=2, retry_backoff=0.01),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    async def mock_create(**kwargs):
        raise ConnectionError("Server unavailable")

    client._client = MagicMock()
    client._client.chat.completions.create = mock_create

    payload = {
        "model": "test",
        "messages": [],
        "max_tokens": 100,
        "temperature": 0.2,
    }

    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(ConnectionError, match="Server unavailable"):
            loop.run_until_complete(client._async_completion(payload))
    finally:
        loop.close()


def test_prepare_payload_includes_extra_body():
    from PIL import Image

    extra = {"skip_special_tokens": False, "vllm_xargs": {"ngram_size": 30}}
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(extra_body=extra),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    img = Image.new("RGB", (10, 10))
    payload = client._prepare_payload(img)

    assert "extra_body" in payload
    assert payload["extra_body"]["skip_special_tokens"] is False
    assert payload["extra_body"]["vllm_xargs"]["ngram_size"] == 30
    img.close()


def test_prepare_payload_omits_extra_body_when_empty():
    from PIL import Image

    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    img = Image.new("RGB", (10, 10))
    payload = client._prepare_payload(img)

    assert "extra_body" not in payload
    img.close()


def test_async_completion_passes_extra_body():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_retries=1, extra_body={"skip_special_tokens": False}),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    mock_message = MagicMock()
    mock_message.content = "result"
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    captured_kwargs = {}

    async def mock_create(**kwargs):
        captured_kwargs.update(kwargs)
        return mock_response

    client._client = MagicMock()
    client._client.chat.completions.create = mock_create

    payload = {
        "model": "test",
        "messages": [],
        "max_tokens": 100,
        "temperature": 0.2,
        "extra_body": {"skip_special_tokens": False},
    }

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(client._async_completion(payload))
    finally:
        loop.close()

    assert "extra_body" in captured_kwargs
    assert captured_kwargs["extra_body"]["skip_special_tokens"] is False


def test_build_vllm_command_data_parallel_size():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        vllm_args={"trust-remote-code": True},
    )
    cmd = build_vllm_command(config, data_parallel_size=4)
    assert "--data-parallel-size" in cmd
    idx = cmd.index("--data-parallel-size")
    assert cmd[idx + 1] == "4"


def test_build_vllm_command_data_parallel_size_one_omitted():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
    )
    cmd = build_vllm_command(config, data_parallel_size=1)
    assert "--data-parallel-size" not in cmd


def test_build_vllm_command_data_parallel_size_none_omitted():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
    )
    cmd = build_vllm_command(config, data_parallel_size=None)
    assert "--data-parallel-size" not in cmd


@patch("pdf_ocr.server.subprocess.Popen")
def test_launch_vllm_passes_data_parallel_size(mock_popen):
    mock_popen.return_value = MagicMock()
    mock_popen.return_value.stdout = None
    mock_popen.return_value.stderr = None
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
    )
    launch_vllm(config, data_parallel_size=4)
    cmd = mock_popen.call_args[0][0]
    assert "--data-parallel-size" in cmd
    idx = cmd.index("--data-parallel-size")
    assert cmd[idx + 1] == "4"


def test_vllm_client_stores_max_concurrency():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_concurrency=8),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)
    assert client.max_concurrency == 8


def test_vllm_client_default_max_concurrency():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)
    assert client.max_concurrency == 4


def test_async_infer_batch_limits_concurrency():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_concurrency=2, max_retries=1),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    in_flight = 0
    max_in_flight = 0

    async def mock_completion(payload):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return "ok"

    client._async_completion = mock_completion

    from PIL import Image
    images = [Image.new("RGB", (8, 8))] * 5

    loop = asyncio.new_event_loop()
    try:
        results = loop.run_until_complete(client._async_infer_batch(images))
    finally:
        loop.close()

    assert results == ["ok"] * 5
    assert max_in_flight <= 2


def test_infer_batch_reuses_one_event_loop_across_batches():
    from PIL import Image

    config = ModelConfig(model_id="test/model", served_model_name="test")
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    loops = []

    async def mock_completion(payload):
        loops.append(asyncio.get_running_loop())
        assert payload["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
        return "ok"

    client._async_completion = mock_completion

    image = Image.new("RGB", (8, 8))
    assert client.infer_batch([image, image]) == ["ok", "ok"]
    assert client.infer_batch([image]) == ["ok"]
    assert len(set(map(id, loops))) == 1
    assert not loops[0].is_closed()
    client.close()


def test_vllm_client_submit_streams_and_respects_concurrency():
    from PIL import Image

    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_concurrency=2, max_retries=1),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)

    in_flight = 0
    max_in_flight = 0

    async def mock_completion(payload):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.03)
        in_flight -= 1
        return "streamed"

    client._async_completion = mock_completion
    try:
        image = Image.new("RGB", (8, 8))
        futures = [client.submit(image) for _ in range(5)]
        assert [f.result(timeout=5) for f in futures] == ["streamed"] * 5
        assert max_in_flight <= 2
    finally:
        client.close()


def test_encode_image_lossless_roundtrip():
    import base64
    from io import BytesIO
    from PIL import Image
    from pdf_ocr.server import encode_image

    src = Image.new("RGB", (12, 10), color=(12, 34, 56))
    raw = base64.b64decode(encode_image(src))
    decoded = Image.open(BytesIO(raw))
    assert decoded.size == (12, 10)
    assert decoded.getpixel((5, 5)) == (12, 34, 56)


def test_wait_for_server_fast_fails_when_process_exits():
    import subprocess
    from pdf_ocr.server import wait_for_server

    dead = subprocess.Popen(["python3", "-c", "import sys; sys.exit(1)"])
    dead.wait(timeout=5)
    assert wait_for_server("http://127.0.0.1:19999/health", timeout_s=30, interval_s=1, process=dead) is False


def test_vllm_client_uses_local_media_file_url_and_cleans_up(tmp_path):
    from PIL import Image
    from pdf_ocr.pdf_input import PageImage

    config = ModelConfig(model_id="test/model", served_model_name="test")
    client = VLLMClient(base_url="http://127.0.0.1:18765", config=config)
    client._local_media_dir = tmp_path

    captured_urls = []

    async def mock_completion(payload):
        url = payload["messages"][0]["content"][0]["image_url"]["url"]
        captured_urls.append(url)
        assert url.startswith("file://")
        assert Path(url.removeprefix("file://")).exists()
        return "ok"

    from pathlib import Path
    client._async_completion = mock_completion
    try:
        pre_bmp = tmp_path / "pre.bmp"
        Image.new("RGB", (8, 8), color=(1, 2, 3)).save(pre_bmp, format="BMP")
        page = PageImage(doc_id="d", source="d.pdf", page_index=0, image=None, image_path=str(pre_bmp))
        assert client.submit(page).result(timeout=5) == "ok"
        assert not pre_bmp.exists()

        mem_img = Image.new("RGB", (8, 8), color=(4, 5, 6))
        assert client.infer_batch([mem_img]) == ["ok"]
        assert len(captured_urls) == 2
        assert list(tmp_path.iterdir()) == []
    finally:
        client.close()


def test_resolve_replica_plan_requires_mps_and_scales_h200(tmp_path):
    import json
    from pdf_ocr.gpu import GPUInfo
    from pdf_ocr.server import _resolve_replica_plan, _scale_config_for_replica

    config = ModelConfig(
        model_id="lightonai/LightOnOCR-3-0.8B",
        served_model_name="lighton-ocr-3",
        vllm_args={
            "max-model-len": 9216,
            "max-num-seqs": 512,
            "max-num-batched-tokens": 32768,
            "compilation-config": '{"compile_mm_encoder": true, "max_cudagraph_capture_size": 512}',
            "gpu-memory-utilization": 0.85,
            "api-server-count": 8,
        },
        inference=InferenceConfig(servers_per_gpu=2, max_concurrency=512, non_kv_reserve_gb=8.5),
    )

    fake_mps = ({"CUDA_MPS_PIPE_DIRECTORY": str(tmp_path)}, tmp_path, tmp_path)
    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=[GPUInfo(0, "NVIDIA H200", 143771, compute_cap=(9, 0))]), \
         patch("pdf_ocr.server._start_mps_daemon", return_value=fake_mps):
        n, kv_bytes, mps = _resolve_replica_plan(config)
    assert n == 2
    assert kv_bytes > 45 * (1024 ** 3)
    assert mps == fake_mps

    scaled = _scale_config_for_replica(config, n, kv_bytes, gpus=[GPUInfo(0, "NVIDIA H200", 143771, compute_cap=(9, 0))])
    assert "gpu-memory-utilization" not in scaled.vllm_args
    assert scaled.vllm_args["kv-cache-memory"] == kv_bytes
    assert scaled.vllm_args["max-num-seqs"] == 256
    assert scaled.vllm_args["max-num-batched-tokens"] == 24576
    assert scaled.vllm_args["api-server-count"] == 4
    comp = json.loads(scaled.vllm_args["compilation-config"])
    assert comp["max_cudagraph_capture_size"] == 256

    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=[GPUInfo(0, "NVIDIA H200", 143771, compute_cap=(9, 0))]), \
         patch("pdf_ocr.server._start_mps_daemon", return_value=None):
        n_nomps, kv_nomps, mps_nomps = _resolve_replica_plan(config)
    assert n_nomps == 1
    assert kv_nomps > 95 * (1024 ** 3)
    assert mps_nomps is None

    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=[GPUInfo(0, "NVIDIA L4", 24576)]):
        n_small, kv_small, mps_small = _resolve_replica_plan(config)
    assert (n_small, kv_small, mps_small) == (1, 0, None)


def test_vllm_client_least_inflight_routing():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_concurrency=4, max_retries=1),
    )
    client = VLLMClient(
        base_url=["http://127.0.0.1:8000", "http://127.0.0.1:8001"],
        config=config,
    )

    gate_0 = asyncio.Event()
    calls_by_endpoint = [0, 0]

    def _make_resp(text: str):
        resp = MagicMock()
        choice = MagicMock()
        choice.message.content = text
        choice.finish_reason = "stop"
        resp.choices = [choice]
        resp.usage = MagicMock()
        resp.usage.prompt_tokens = 10
        resp.usage.completion_tokens = 5
        return resp

    async def create_0(**kwargs):
        calls_by_endpoint[0] += 1
        await gate_0.wait()
        return _make_resp("from_0")

    async def create_1(**kwargs):
        calls_by_endpoint[1] += 1
        if calls_by_endpoint[1] >= 2:
            gate_0.set()
        return _make_resp("from_1")

    client._client = MagicMock()
    client._client.chat.completions.create = create_0
    client._clients[1] = MagicMock()
    client._clients[1].chat.completions.create = create_1

    async def _run():
        payload = {"model": "test", "messages": [], "max_tokens": 64, "temperature": 0.2}
        t0 = asyncio.create_task(client._async_completion(payload))
        await asyncio.sleep(0.01)
        t1 = asyncio.create_task(client._async_completion(payload))
        t2 = asyncio.create_task(client._async_completion(payload))
        return await asyncio.gather(t0, t1, t2)

    try:
        out = client._run_async(_run())
        assert out == ["from_0", "from_1", "from_1"]
        assert calls_by_endpoint == [1, 2]
    finally:
        client.close()


@patch("pdf_ocr.server.subprocess.Popen")
def test_launch_vllm_spawns_mps_replicas_or_falls_back(mock_popen, tmp_path):
    from pdf_ocr.gpu import GPUInfo

    def fake_popen(*args, **kwargs):
        m = MagicMock()
        m.stdout = None
        m.stderr = None
        return m

    mock_popen.side_effect = fake_popen
    config = ModelConfig(
        model_id="lightonai/LightOnOCR-3-0.8B",
        served_model_name="lighton-ocr-3",
        vllm_args={"max-num-seqs": 512, "gpu-memory-utilization": 0.85, "api-server-count": 8},
        inference=InferenceConfig(servers_per_gpu=2, max_concurrency=512),
    )

    fake_mps = (
        {"CUDA_MPS_PIPE_DIRECTORY": str(tmp_path), "CUDA_MPS_LOG_DIRECTORY": str(tmp_path)},
        tmp_path,
        tmp_path,
    )
    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=[GPUInfo(0, "NVIDIA H200", 143771)]), \
         patch("pdf_ocr.server._start_mps_daemon", return_value=fake_mps):
        primary = launch_vllm(config, port=8000, host="127.0.0.1")

    assert mock_popen.call_count == 2
    assert mock_popen.call_args_list[0].kwargs["env"]["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path)
    assert mock_popen.call_args_list[1].kwargs["env"]["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path)
    assert primary._replica_urls == ["http://127.0.0.1:8000", "http://127.0.0.1:8001"]

    mock_popen.reset_mock()
    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=[GPUInfo(0, "NVIDIA H200", 143771)]), \
         patch("pdf_ocr.server._start_mps_daemon", return_value=None):
        launch_vllm(config, port=8000, host="127.0.0.1")
    assert mock_popen.call_count == 1


def test_custom_large_model_without_reserve_preserves_gpu_memory_utilization(tmp_path):
    from pdf_ocr.gpu import GPUInfo
    from pdf_ocr.server import _resolve_replica_plan, _scale_config_for_replica

    custom_32b = ModelConfig(
        model_id="org/custom-32b",
        served_model_name="custom-32b",
        vllm_args={"gpu-memory-utilization": 0.90},
        inference=InferenceConfig(servers_per_gpu=1, non_kv_reserve_gb=None),
    )
    h200 = [GPUInfo(0, "NVIDIA H200", 143771, compute_cap=(9, 0))]
    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=h200):
        n, kv_bytes, mps = _resolve_replica_plan(custom_32b)
    assert (n, kv_bytes, mps) == (1, 0, None)
    scaled_single = _scale_config_for_replica(custom_32b, n, kv_bytes, gpus=h200)
    assert scaled_single.vllm_args["gpu-memory-utilization"] == 0.90
    assert "kv-cache-memory" not in scaled_single.vllm_args

    custom_multi = ModelConfig(
        model_id="org/custom-7b",
        served_model_name="custom-7b",
        vllm_args={"gpu-memory-utilization": 0.84},
        inference=InferenceConfig(servers_per_gpu=2, non_kv_reserve_gb=None),
    )
    fake_mps = ({"CUDA_MPS_PIPE_DIRECTORY": str(tmp_path)}, tmp_path, tmp_path)
    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=h200), \
         patch("pdf_ocr.server._start_mps_daemon", return_value=fake_mps):
        n_m, kv_m, mps_m = _resolve_replica_plan(custom_multi)
    assert (n_m, kv_m, mps_m) == (2, 0, fake_mps)
    scaled_multi = _scale_config_for_replica(custom_multi, n_m, kv_m, gpus=h200)
    assert scaled_multi.vllm_args["gpu-memory-utilization"] == 0.42
    assert "kv-cache-memory" not in scaled_multi.vllm_args


def test_ampere_gpu_strips_fp8_quantization():
    from pdf_ocr.gpu import GPUInfo
    from pdf_ocr.server import _scale_config_for_replica

    config = ModelConfig(
        model_id="lightonai/LightOnOCR-3-0.8B",
        served_model_name="lighton-ocr-3",
        vllm_args={"quantization": "fp8", "gpu-memory-utilization": 0.85},
    )
    a100 = [GPUInfo(0, "NVIDIA A100-SXM4-80GB", 81920, compute_cap=(8, 0))]
    h200 = [GPUInfo(0, "NVIDIA H200", 143771, compute_cap=(9, 0))]

    scaled_a100 = _scale_config_for_replica(config, 1, 0, gpus=a100)
    assert "quantization" not in scaled_a100.vllm_args

    scaled_h200 = _scale_config_for_replica(config, 1, 0, gpus=h200)
    assert scaled_h200.vllm_args["quantization"] == "fp8"


def test_vllm_client_dead_replica_failover_under_inflight_load():
    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_concurrency=4, max_retries=3, retry_backoff=0.01),
    )
    client = VLLMClient(
        base_url=["http://127.0.0.1:8000", "http://127.0.0.1:8001"],
        config=config,
    )

    calls = [0, 0]

    def _make_resp(text: str):
        resp = MagicMock()
        choice = MagicMock()
        choice.message.content = text
        choice.finish_reason = "stop"
        resp.choices = [choice]
        resp.usage = None
        return resp

    async def healthy_0(**kwargs):
        calls[0] += 1
        await asyncio.sleep(0.01)
        return _make_resp("from_0")

    async def dead_1(**kwargs):
        calls[1] += 1
        raise ConnectionError("replica 1 crashed")

    client._client = MagicMock()
    client._client.chat.completions.create = healthy_0
    client._clients[1] = MagicMock()
    client._clients[1].chat.completions.create = dead_1

    async def _run():
        payload = {"model": "test", "messages": [], "max_tokens": 64, "temperature": 0.2}
        tasks = [asyncio.create_task(client._async_completion(payload)) for _ in range(5)]
        return await asyncio.gather(*tasks)

    try:
        results = client._run_async(_run())
        assert results == ["from_0"] * 5
        assert calls[0] == 5
        assert calls[1] == 1
    finally:
        client.close()


def test_create_local_media_dir_falls_back_when_shm_too_small(tmp_path):
    from collections import namedtuple
    from pdf_ocr.server import _create_local_media_dir

    Usage = namedtuple("usage", ["total", "used", "free"])
    with patch("pdf_ocr.server.Path.is_dir", return_value=True), \
         patch("pdf_ocr.server.os.access", return_value=True), \
         patch("pdf_ocr.server.shutil.disk_usage", return_value=Usage(64 * 1024**2, 0, 64 * 1024**2)), \
         patch("pdf_ocr.server.tempfile.gettempdir", return_value=str(tmp_path)):
        media_dir = _create_local_media_dir(8000, min_shm_free_bytes=2 * 1024**3)
    assert media_dir.parent == tmp_path
    assert media_dir.is_dir()


@patch("pdf_ocr.server.subprocess.Popen")
def test_launch_vllm_rolls_back_on_partial_replica_failure(mock_popen, tmp_path):
    from pdf_ocr.gpu import GPUInfo

    first_proc = MagicMock()
    first_proc.stdout = None
    first_proc.stderr = None
    mock_popen.side_effect = [first_proc, OSError("spawn failed")]

    config = ModelConfig(
        model_id="lightonai/LightOnOCR-3-0.8B",
        served_model_name="lighton-ocr-3",
        vllm_args={"max-num-seqs": 512, "gpu-memory-utilization": 0.85},
        inference=InferenceConfig(servers_per_gpu=2, max_concurrency=512, non_kv_reserve_gb=8.5),
    )
    fake_mps = (
        {"CUDA_MPS_PIPE_DIRECTORY": str(tmp_path), "CUDA_MPS_LOG_DIRECTORY": str(tmp_path)},
        tmp_path,
        tmp_path,
    )
    with patch("pdf_ocr.gpu.detect_gpus_smi", return_value=[GPUInfo(0, "NVIDIA H200", 143771, compute_cap=(9, 0))]), \
         patch("pdf_ocr.server._start_mps_daemon", return_value=fake_mps), \
         patch("pdf_ocr.server._stop_mps_daemon") as mock_stop_mps, \
         patch("pdf_ocr.server.atexit.unregister") as mock_unreg:
        with pytest.raises(OSError, match="spawn failed"):
            launch_vllm(config, port=8000, host="127.0.0.1")

    first_proc.send_signal.assert_called_once()
    mock_stop_mps.assert_called_once_with(fake_mps)
    assert mock_unreg.call_count >= 2


def test_shutdown_server_unregisters_atexit_callbacks():
    from pdf_ocr.server import shutdown_server

    proc = MagicMock()
    proc._replica_processes = []
    proc._log_threads = []
    cb1 = lambda: None
    cb2 = lambda: None
    proc._atexit_callbacks = [cb1, cb2]

    with patch("pdf_ocr.server.atexit.unregister") as mock_unreg:
        shutdown_server(proc)
    assert mock_unreg.call_count == 2
    assert proc._atexit_callbacks == []


def test_vllm_client_cancelled_submit_cleans_up_page_bmp(tmp_path):
    from PIL import Image
    from pdf_ocr.pdf_input import PageImage

    bmp = tmp_path / "cancel_me.bmp"
    Image.new("RGB", (8, 8)).save(bmp, format="BMP")

    config = ModelConfig(
        model_id="test/model",
        served_model_name="test",
        inference=InferenceConfig(max_concurrency=1, max_retries=1),
    )
    client = VLLMClient(base_url="http://localhost:8000", config=config)
    blocker = asyncio.Event()

    async def blocking_create(**kwargs):
        await blocker.wait()
        resp = MagicMock()
        choice = MagicMock()
        choice.message.content = "ok"
        resp.choices = [choice]
        resp.usage = None
        return resp

    client._client = MagicMock()
    client._client.chat.completions.create = blocking_create

    try:
        f1 = client.submit(Image.new("RGB", (8, 8)))
        page = PageImage(doc_id="d1", source="d1.pdf", page_index=0, image=None, image_path=str(bmp))
        f2 = client.submit(page)
        import time
        time.sleep(0.05)
        f2.cancel()
        deadline = time.monotonic() + 2.0
        while bmp.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not bmp.exists()
        client._loop.call_soon_threadsafe(blocker.set)
        assert f1.result(timeout=2.0) == "ok"
    finally:
        client.close()
