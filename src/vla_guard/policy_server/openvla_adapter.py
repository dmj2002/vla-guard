"""OpenVLA / OpenVLA-OFT adapter supporting optional 4-bit/8-bit quantization for consumer GPUs."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from vla_guard.policy_server.base import BasePolicy
from vla_guard.schemas import ActionChunk, Observation


class OpenVLAPolicyAdapter(BasePolicy):
    """Wraps Hugging Face OpenVLA (``AutoModelForVision2Seq``) behind BasePolicy.

    Supports 4-bit / 8-bit ``bitsandbytes`` loading so 7B OpenVLA checkpoints fit on 6–8 GB GPUs,
    plus ``injected_processor`` / ``injected_model`` for fast zero-GPU CI testing.
    """

    policy_type: str = "openvla"
    action_dim: int = 7

    def __init__(
        self,
        model_id: str = "openvla/openvla-7b",
        unnorm_key: str = "bridge_orig",
        device: str = "cuda",
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        camera_name: str = "overview",
        prompt_template: str = "In: What action should the robot take to {instruction}?\nOut:",
        injected_processor: Any | None = None,
        injected_model: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.unnorm_key = unnorm_key
        self.device = device
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.camera_name = camera_name
        self.prompt_template = prompt_template
        self._processor = injected_processor
        self._model = injected_model

    def load(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and transformers are required for OpenVLAPolicyAdapter. "
                "Install with: uv sync --extra policy-openvla"
            ) from exc

        torch_dtype = (
            torch.bfloat16
            if self.dtype == "bfloat16"
            else (torch.float16 if self.dtype == "float16" else torch.float32)
        )
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        if self.load_in_4bit or self.load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "bitsandbytes + transformers are required for 4-bit/8-bit OpenVLA loading."
                ) from exc
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=self.load_in_4bit,
                load_in_8bit=self.load_in_8bit,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            load_kwargs["device_map"] = "auto"

        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        model = AutoModelForVision2Seq.from_pretrained(self.model_id, **load_kwargs)
        if not (self.load_in_4bit or self.load_in_8bit):
            resolved = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
            self.device = resolved
            model = model.to(resolved)
        self._model = model.eval()

    def reset(self) -> None:
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()

    def predict_chunk(self, obs: Observation, instruction: str) -> ActionChunk:
        self._ensure_loaded()
        t0 = time.perf_counter()

        cams = obs.all_images()
        frame = cams.get(self.camera_name)
        if frame is None:
            frame = obs.rgb_overview
        if frame is None:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        pil_img = Image.fromarray(np.asarray(frame, dtype=np.uint8))

        prompt = self.prompt_template.format(instruction=instruction.strip())
        inputs = self._processor(prompt, pil_img)
        if hasattr(inputs, "to"):
            try:
                import torch

                torch_dtype = (
                    torch.bfloat16
                    if self.dtype == "bfloat16"
                    else (torch.float16 if self.dtype == "float16" else torch.float32)
                )
                inputs = inputs.to(self.device, dtype=torch_dtype)
            except Exception:
                inputs = inputs.to(self.device)

        raw = self._model.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
        arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
        if arr.ndim == 1:
            actions = [arr.astype(float).tolist()]
        else:
            actions = [row.astype(float).tolist() for row in arr]

        if actions:
            self.action_dim = len(actions[0])

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ActionChunk(
            actions=actions,
            latency_ms=round(latency_ms, 3),
            model_name=self.model_id,
        )
