"""Exercise the local model API without downloading weights or requiring MPS."""

import base64
from io import BytesIO

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest

from services.oxr.transformers_server import ChatRequest, create_app, decode_messages


def image_url():
    payload = BytesIO()
    Image.new("RGB", (8, 6), "red").save(payload, format="PNG")
    return "data:image/png;base64," + base64.b64encode(payload.getvalue()).decode()


def request_body(url=None):
    return {"model": "oxr", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url or image_url()}},
        {"type": "text", "text": "Recognize the content of the image."},
    ]}], "max_tokens": 100, "temperature": 0, "top_p": 1, "repetition_penalty": 1}


class FakeRuntime:
    device = "mps"

    def complete(self, request):
        messages = decode_messages(request.messages)
        image = messages[0]["content"][0]["image"]
        assert image.size == (8, 6)
        assert image.getpixel((0, 0)) == (255, 0, 0)
        assert messages[0]["content"][1]["text"] == "Recognize the content of the image."
        return {"text": "Invoice total: $123.45", "finish_reason": "stop",
                "prompt_tokens": 20, "completion_tokens": 8}


def test_openai_client_contract():
    from openai import OpenAI

    with TestClient(create_app(FakeRuntime)) as http:
        assert http.get("/health").json() == {"status": "healthy", "device": "mps"}
        # A real SDK call checks response serialization as used by OXRModelClient.
        def transport(request):
            response = http.request(request.method, str(request.url), content=request.content,
                                    headers=dict(request.headers))
            return httpx.Response(response.status_code, content=response.content, headers=dict(response.headers))

        with OpenAI(base_url="http://testserver/v1", api_key="EMPTY",
                    http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client:
            assert client.models.list().data[0].id == "oxr"
            body = request_body()
            penalty = body.pop("repetition_penalty")
            response = client.chat.completions.create(**body, extra_body={"repetition_penalty": penalty})
            assert response.choices[0].message.content == "Invoice total: $123.45"
            assert response.choices[0].finish_reason == "stop"
            assert response.usage.total_tokens == 28


@pytest.mark.parametrize("url", ["https://example.com/remote.png", "file:///etc/passwd",
                               "data:image/png;base64,%%%", "data:image/png;base64,aGVsbG8="])
def test_rejects_remote_and_invalid_images(url):
    with TestClient(create_app(FakeRuntime)) as client:
        response = client.post("/v1/chat/completions", json=request_body(url))
        assert response.status_code == 400


@pytest.mark.parametrize("overrides", [{"max_tokens": 0}, {"max_tokens": 8193},
                                     {"model": "unknown"}, {"stream": True}, {"messages": []}])
def test_rejects_unsupported_requests(overrides):
    with TestClient(create_app(FakeRuntime)) as client:
        response = client.post("/v1/chat/completions", json={**request_body(), **overrides})
        assert response.status_code == 422


def test_preserves_text_only_messages():
    request = ChatRequest(messages=[{"role": "user", "content": "hello"}])
    assert decode_messages(request.messages) == [{"role": "user", "content": "hello"}]


def test_loader_keeps_sdpa_on_language_decoder(monkeypatch):
    """A top-level eager setting must not recursively override text SDPA."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from transformers import PretrainedConfig
    import transformers.dynamic_module_utils as dynamic
    from services.oxr.transformers_server import ModelRuntime

    class Config(PretrainedConfig):
        sub_configs = {"llm_config": PretrainedConfig, "vit_config": PretrainedConfig}

        def __init__(self):
            super().__init__()
            self.llm_config = PretrainedConfig()
            self.vit_config = PretrainedConfig()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class Checkpoint:
        config_class = Config

        @classmethod
        def from_pretrained(cls, path, *, config, attn_implementation, **kwargs):
            # Use Transformers' real recursive setter, just as its loader does.
            config._attn_implementation = attn_implementation
            instance = cls()
            instance.config = config
            instance.llm = SimpleNamespace(config=config.llm_config)
            return instance

        def eval(self):
            return self

        def to(self, device):
            return self

    monkeypatch.setenv("OXR_DEVICE", "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(dynamic, "get_class_from_dynamic_module", lambda *args, **kwargs: Checkpoint)
    runtime = ModelRuntime()
    assert runtime.model.llm.config._attn_implementation == "sdpa"
    assert runtime.model.config.vit_config._attn_implementation == "eager"
