"""Slow-path VLM failure reasoner: keyframe grid builder + OpenAI/Qwen-Omni streaming & mock."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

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
manipulation failures from a 2x2 labeled keyframe grid (1. Start, 2. Pre-Alert,
3. Current Overview, 4. Current Wrist) plus kinematic watchdog alerts.

Guidelines:
- If the task instruction contains noisy prefixes, distractor clauses, or verbose phrasing
  (e.g. "Hey robot...", "even though...", "right away"), choose "RE_PROMPT" and output the concise
  core manipulation command in "refined_prompt" (e.g. "pick up the black bowl between the plate
  and the ramekin and place it on the plate").
- If the gripper missed the object, stalled, collided, or dropped the object mid-lift while the
  object is still reachable on the table, choose "RETREAT_AND_RETRY" (and also clean
  "refined_prompt" if the original prompt was noisy).
- Choose "ABORT_SAFE" ONLY if the object clearly fell off the table or is physically unrecoverable.
- Choose "CONTINUE" ONLY if the robot is clearly succeeding normally (false alarm).

Respond ONLY with a valid JSON object matching this exact schema:
{
  "failure_detected": true | false,
  "failure_type": "NONE|GRASP_MISS|SLIP_DROP|COLLISION_STUCK|WRONG_OBJECT|UNRECOVERABLE",
  "root_cause": "<concise 1-sentence visual/physical explanation>",
  "recovery_primitive": "CONTINUE|RETREAT_AND_RETRY|RE_PROMPT|MICRO_OFFSET_RETRY|ABORT_SAFE",
  "refined_prompt": "<cleaned core instruction or null>",
  "confidence": 0.0 to 1.0
}"""


def load_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from .env without requiring python-dotenv."""
    path = env_path or Path(".env")
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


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


def parse_sse_text_chunks(lines: list[str] | object) -> str:
    """Assemble assistant text deltas from OpenAI-compatible Server-Sent Events (SSE) lines."""
    parts: list[str] = []
    for raw_line in lines:  # type: ignore[attr-defined]
        line = str(raw_line).strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            event = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    return "".join(parts)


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
    """Production VLM client for Qwen-Omni / Qwen-VL (DashScope), Gemini, OpenAI, and vLLM.

    Automatically detects Qwen-Omni models (e.g. ``qwen3.8-omni-flash``) and enables SSE streaming
    plus ``modalities=["text"]`` as required by DashScope's OpenAI-compatible endpoint.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 30.0,
        stream: bool | None = None,
        save_artifacts_dir: Path | None = None,
        env_path: Path | None = None,
    ) -> None:
        load_dotenv_file(env_path)
        raw_url = (
            base_url
            or os.getenv("VLA_GUARD_VLM_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ).rstrip("/")
        if raw_url.endswith("/api/v1") and "aliyuncs.com" in raw_url:
            raw_url = raw_url[: -len("/api/v1")] + "/compatible-mode/v1"
        self.base_url = raw_url
        self.api_key = api_key or os.getenv("VLA_GUARD_VLM_API_KEY", "")
        self.model = model or os.getenv("VLA_GUARD_VLM_MODEL", "qwen3.8-omni-flash")
        self.timeout_seconds = timeout_seconds
        self._is_omni = "omni" in self.model.lower()
        self.stream = self._is_omni if stream is None else stream
        self.save_artifacts_dir = save_artifacts_dir
        self._call_counter = 0
        if save_artifacts_dir is not None and save_artifacts_dir.is_dir():
            for existing in save_artifacts_dir.glob("call_*_diagnosis.json"):
                parts = existing.name.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    self._call_counter = max(self._call_counter, int(parts[1]))

    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
    ) -> VLMDiagnosis:
        t0 = time.perf_counter()
        self._call_counter += 1
        grid = build_keyframe_grid(keyframes, tile_size=224)
        buf = io.BytesIO()
        grid.save(buf, format="JPEG", quality=85)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        user_text = (
            f"Task instruction: {instruction}\n"
            f"Watchdog alert: {alert.trigger.value} at step {alert.step} ({alert.details})\n"
            f"Current EE pos: {[round(x, 3) for x in current_obs.ee_pos]}, "
            f"gripper_width: {current_obs.gripper_width:.2f}\n"
            "Inspect the 2x2 keyframe grid and return ONLY the JSON diagnosis."
        )
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0.1,
            "stream": self.stream,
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
        if self._is_omni:
            payload["modalities"] = ["text"]
            payload["enable_thinking"] = False

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                if self.stream:
                    with client.stream(
                        "POST",
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    ) as resp:
                        resp.raise_for_status()
                        raw_content = parse_sse_text_chunks(resp.iter_lines())
                else:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
                    resp.raise_for_status()
                    raw_content = resp.json()["choices"][0]["message"]["content"]

            parsed = json.loads(_extract_json_block(raw_content))
            diagnosis = VLMDiagnosis.model_validate(parsed)
            if diagnosis.refined_prompt:
                diagnosis.refined_prompt = diagnosis.refined_prompt.strip().rstrip(".!").lower()
        except Exception as exc:
            # Safe fallback so a transient API hiccup never crashes the robot control loop
            diagnosis = VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.GRASP_MISS,
                root_cause=f"VLM fallback ({type(exc).__name__}): triggering safe retreat retry.",
                recovery_primitive=RecoveryPrimitive.RETREAT_AND_RETRY,
                refined_prompt=None,
                confidence=0.70,
            )

        diagnosis.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if self.save_artifacts_dir is not None:
            self.save_artifacts_dir.mkdir(parents=True, exist_ok=True)
            stem = f"call_{self._call_counter:03d}_step_{alert.step:03d}"
            grid.save(self.save_artifacts_dir / f"{stem}_grid.jpg", format="JPEG", quality=90)
            (self.save_artifacts_dir / f"{stem}_diagnosis.json").write_text(
                diagnosis.model_dump_json(indent=2), encoding="utf-8"
            )

        return diagnosis
