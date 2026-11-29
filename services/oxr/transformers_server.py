"""Local OpenAI-compatible OXR inference using PyTorch MPS or CPU."""

from __future__ import annotations

import base64
import binascii
from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
import threading
import time
from typing import Literal
import uuid

from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ImageURL(BaseModel):
    url: str


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageURL


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart | ImagePart]


class ChatRequest(BaseModel):
    model: Literal["oxr"] = "oxr"
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=8192, ge=1, le=8192)
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    repetition_penalty: float = Field(default=1, gt=0)
    stream: Literal[False] = False


def decode_messages(messages: list[Message]) -> list[dict]:
    """Convert the pipeline's inline images to the checkpoint's PIL format."""
    result = []
    for message in messages:
        content = message.content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, TextPart):
                    parts.append(part.model_dump())
                    continue
                header, separator, data = part.image_url.url.partition(",")
                if not separator or not header.startswith("data:image/") or not header.endswith(";base64"):
                    raise ValueError("images must be inline base64 data:image URLs")
                try:
                    payload = base64.b64decode(data, validate=True)
                    with Image.open(BytesIO(payload)) as image:
                        decoded = image.convert("RGB")
                except (binascii.Error, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                    raise ValueError("invalid inline image") from exc
                parts.append({"type": "image", "image": decoded})
            content = parts
        result.append({"role": message.role, "content": content})
    return result


class ModelRuntime:
    def __init__(self) -> None:
        import torch
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_path = str(Path(os.getenv("MODEL_PATH", "models/OXR-1.0")).resolve())
        device = os.getenv("OXR_DEVICE", "mps")
        if device not in {"mps", "cpu"}:
            raise RuntimeError("OXR_DEVICE must be mps or cpu")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable; use OXR_DEVICE=cpu for CPU inference")

        # Load the config from the model's own class. AutoConfig and AutoModel
        # otherwise create distinct hashed copies of Siglip2NavitConfig in v5.
        model_class = get_class_from_dynamic_module(
            "modeling_oxr.OXR", model_path, local_files_only=True,
        )
        config = model_class.config_class.from_pretrained(model_path, local_files_only=True)
        self.model = model_class.from_pretrained(
            model_path, config=config, local_files_only=True,
            dtype=torch.bfloat16 if device == "mps" else torch.float32,
            # A string setting propagates recursively and would force the
            # language decoder back to eager attention as well.
            attn_implementation={"": "eager", "llm_config": "sdpa", "vit_config": "eager"},
        ).eval().to(device)
        self.device = device
        # A thread lock remains held if an HTTP client disconnects mid-generation.
        self.lock = threading.Lock()

    def complete(self, request: ChatRequest) -> dict:
        import torch

        messages = decode_messages(request.messages)
        with self.lock, torch.inference_mode():
            ids, pixels, grid = self.model.preprocess_inputs(messages)
            if ids.shape[-1] + request.max_tokens > 16384:
                raise ValueError("prompt and max_tokens exceed the 16384-token context limit")
            options = {
                "max_new_tokens": request.max_tokens,
                "do_sample": request.temperature > 0,
                "repetition_penalty": request.repetition_penalty,
                "use_cache": True,
                "eos_token_id": [151643, 151645],
                "pad_token_id": self.model.text_tokenizer.pad_token_id,
            }
            if request.temperature > 0:
                options.update(temperature=request.temperature, top_p=request.top_p)
            output = self.model.generate(
                inputs=ids.to(self.device),
                pixel_values=pixels.to(self.device, dtype=self.model.dtype) if pixels is not None else None,
                # The checkpoint builds host-side vision indices from this grid.
                grid_thws=grid,
                **options,
            )[0].cpu()
            text = self.model.text_tokenizer.decode(output, skip_special_tokens=True)
            completion_tokens = len(output)
            finished = completion_tokens > 0 and output[-1].item() in options["eos_token_id"]
            return {
                "text": text,
                "finish_reason": "stop" if finished or completion_tokens < request.max_tokens else "length",
                "prompt_tokens": ids.shape[-1],
                "completion_tokens": completion_tokens,
            }


def create_app(runtime_factory=ModelRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime_factory()
        yield
        del app.state.runtime

    app = FastAPI(title="OXR Transformers model service", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "healthy", "device": app.state.runtime.device}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": "oxr", "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def complete(request: ChatRequest):
        try:
            result = app.state.runtime.complete(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
            "created": int(time.time()), "model": "oxr",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result["text"]},
                         "finish_reason": result["finish_reason"]}],
            "usage": {"prompt_tokens": result["prompt_tokens"],
                      "completion_tokens": result["completion_tokens"],
                      "total_tokens": result["prompt_tokens"] + result["completion_tokens"]},
        }

    return app


app = create_app()
