"""Slow-path VLM failure reasoner: keyframe grid builder + OpenAI-compatible & mock adapters."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from abc import ABC, abstractmethod

import httpx
import numpy as np
from PIL import Image, ImageDraw

from vla_guard.schemas import (
    FailureType,
    Observation,
    RecoveryPrimitive,
    VLMDiagnosis,
    WatchdogAlert,
)

SYSTEM_PROMPT = """You are a robotics execution monitor diagnosing Vision-Language-Action (VLA)
manipulation failures from a 2x2 labeled keyframe grid (Start, Pre-Alert, Current Overview,
Current Wrist) plus kinematic watchdog alerts.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "failure_detected": true | false,
  "failure_type": "NONE|GRASP_MISS|SLIP_DROP|COLLISION_STUCK|WRONG_OBJECT|UNRECOVERABLE",
  "root_cause": "<concise 1-sentence visual/physical explanation>",
  "recovery_primitive": "CONTINUE|RETREAT_AND_RETRY|RE_PROMPT|MICRO_OFFSET_RETRY|ABORT_SAFE",
  "refined_prompt": "<cleaned/disambiguated instruction or null>",
  "confidence": 0.0 to 1.0
}"""


def build_keyframe_grid(
    frames: list[tuple[str, np.ndarray | None]],
    tile_size: int = 224,
) -> Image.Image:
    """Compose up to 4 labeled RGB frames into a 2x2 composite PIL Image for VLM inspection."""
    canvas = Image.new("RGB", (tile_size * 2, tile_size * 2), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    positions = [(0, 0), (tile_size, 0), (0, tile_size), (tile_size, tile_size)]

    for idx, (label, arr) in enumerate(frames[:4]):
        x0, y0 = positions[idx]
        if arr is not None:
            img = Image.fromarray(np.asarray(arr, dtype=np.uint8)).resize(
                (tile_size, tile_size), Image.Resampling.BILINEAR
            )
            canvas.paste(img, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_size, y0 + 20], fill=(15, 15, 20))
        draw.text((x0 + 6, y0 + 4), label, fill=(240, 240, 245))
    return canvas


def _extract_json_block(raw_text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw_text[start : end + 1]
    return raw_text


class BaseVLMReasoner(ABC):
    """Abstract interface for event-triggered VLM failure diagnosis."""

    @abstractmethod
    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
    ) -> VLMDiagnosis:
        """Analyze keyframes and alert context to emit a structured VLMDiagnosis."""


class RuleBasedMockReasoner(BaseVLMReasoner):
    """Deterministic zero-cost VLM substitute for offline testing and CI verification."""

    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
    ) -> VLMDiagnosis:
        t0 = time.perf_counter()
        # Ensure keyframe composition stays exercised in tests
        _ = build_keyframe_grid(keyframes, tile_size=96)

        if bool(current_obs.metadata.get("unrecoverable", False)):
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.UNRECOVERABLE,
                root_cause="Target object left the reachable tabletop workspace.",
                recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
                refined_prompt=None,
                confidence=0.95,
                latency_ms=(time.perf_counter() - t0) * 1000.0 + 4.0,
            )

        clean_prompt = (
            instruction.replace("right away.", "")
            .replace("Hey robot, could you please ", "")
            .replace("Quickly try to ", "")
            .replace("Carefully ", "")
            .replace("Ignoring any clutter nearby, ", "")
            .strip()
        )
        noisy_prompt = clean_prompt != instruction.strip()

        if alert.trigger.value == "GRIPPER_SLIP":
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.SLIP_DROP,
                root_cause="Object slipped out of the gripper during lift; safe retreat required.",
                recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
                refined_prompt=clean_prompt if noisy_prompt else None,
                confidence=0.91,
                latency_ms=(time.perf_counter() - t0) * 1000.0 + 4.0,
            )

        if noisy_prompt:
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.GRASP_MISS,
                root_cause="Ambiguous noisy instruction caused misaligned grasp approach.",
                recovery_primitive=RecoveryPrimitive.RE_PROMPT,
                refined_prompt=clean_prompt,
                confidence=0.88,
                latency_ms=(time.perf_counter() - t0) * 1000.0 + 4.0,
            )

        return VLMDiagnosis(
            failure_detected=True,
            failure_type=FailureType.GRASP_MISS,
            root_cause=f"Triggered by {alert.trigger.value}: gripper stalled off-target.",
            recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
            refined_prompt=None,
            confidence=0.86,
            latency_ms=(time.perf_counter() - t0) * 1000.0 + 4.0,
        )


class OpenAICompatibleVLMReasoner(BaseVLMReasoner):
    """Production VLM client compatible with Qwen-VL (DashScope), Gemini, OpenAI, and vLLM."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("VLA_GUARD_VLM_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("VLA_GUARD_VLM_API_KEY", "")
        self.model = model or os.getenv("VLA_GUARD_VLM_MODEL", "qwen2.5-vl-7b-instruct")
        self.timeout_seconds = timeout_seconds

    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
    ) -> VLMDiagnosis:
        t0 = time.perf_counter()
        grid = build_keyframe_grid(keyframes, tile_size=224)
        buf = io.BytesIO()
        grid.save(buf, format="JPEG", quality=85)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        user_text = (
            f"Task instruction: {instruction}\n"
            f"Watchdog alert: {alert.trigger.value} at step {alert.step} ({alert.details})\n"
            f"Current EE pos: {current_obs.ee_pos}, "
            f"gripper_width: {current_obs.gripper_width:.2f}\n"
            "Inspect the 2x2 keyframe grid and diagnose the failure + recovery primitive."
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]

        parsed = json.loads(_extract_json_block(raw_content))
        diagnosis = VLMDiagnosis.model_validate(parsed)
        diagnosis.latency_ms = (time.perf_counter() - t0) * 1000.0
        return diagnosis
