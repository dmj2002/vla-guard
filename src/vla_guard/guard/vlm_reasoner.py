"""Slow-path VLM failure reasoner: keyframe grid builder + OpenAI/Qwen/vLLM, Local HF, & Mock."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw

from vla_guard.guard.prompt_guard import (
    needs_instruction_grounding,
    sanitize_noisy_instruction,
    verify_and_project_refined_prompt,
)
from vla_guard.schemas import (
    FailureType,
    Observation,
    RecoveryAttemptRecord,
    RecoveryPrimitive,
    VLMDiagnosis,
    WatchdogAlert,
)

SYSTEM_PROMPT = """You are a robotics execution monitor diagnosing Vision-Language-Action (VLA)
manipulation failures from a 2x2 labeled keyframe grid (1. Start, 2. Pre-Alert,
3. Current Primary View, 4. Current Secondary/Wrist View) plus kinematic watchdog alerts
and any prior failed recovery attempts in this episode.

Guidelines:
- If the task instruction contains noisy prefixes, distractor clauses, or verbose phrasing
  (e.g. "Hey robot...", "even though...", "right away"), output the cleaned core manipulation
  command in "refined_prompt".
- CRITICAL LEXICAL RULE: When producing "refined_prompt" or "sub_goal_prompt", strip ONLY
  filler prefixes, distractor clauses, and trailing urgency words. Preserve the EXACT target
  object and goal noun phrases from the input instruction verbatim (do NOT add extra colors,
  container words such as "bottle"/"can", or synonyms not present in the original command).
- Choose "RETREAT_AND_RETRY" for a FIRST failure (no prior attempts in this episode) when
  cleaning a noisy prompt or resetting to the canonical home posture is safest so the VLA
  restarts inside its nominal training distribution.
- Choose "VISUAL_SERVO_PREGRASP" or "MICRO_OFFSET_RETRY" when the target object physically
  shifted/slipped ("SLIP_DROP") OR a previous RETREAT_AND_RETRY already failed in this episode:
  provide either a bounded 3D "spatial_offset_xyz" ([dx, dy, dz] in meters, each in [-0.12, 0.12])
  or the target object's normalized location "target_bbox_norm" ([ymin, xmin, ymax, xmax] in
  [0.0, 1.0] on panel 3: Current Primary View) so the robot re-approaches from an improved pose.
- For multi-object or articulated multi-stage tasks ONLY: if panel 3 clearly shows stage 1 is
  PERMANENTLY completed even after opening the gripper (e.g. first object already resting inside
  the basket, or drawer already open), list it in "completed_subgoals" and set "sub_goal_prompt"
  to ONLY the remaining standalone stage (naming the explicit object, NEVER "place it...").
  NEVER mark "pick up X" as completed because open-gripper recovery releases any held item.
- GRASP-PRESERVING LOCAL UNSTICK & GUIDED PLACE:
  - If gripper_state is HOLDING_OBJECT and the arm collided with a basket rim, drawer edge, or
    obstacle while carrying (failure_type=COLLISION_STUCK), set "preserve_grasp": true and choose
    "MICRO_OFFSET_RETRY" with an upward/lateral "spatial_offset_xyz" (e.g. [0.0, 0.0, 0.08]) OR
    supply the destination container's "target_bbox_norm" so the robot lifts free and moves over
    the goal WITHOUT dropping the object!
  - If gripper_state is HOLDING_OBJECT and the held object is ALREADY positioned directly over or
    resting on the target plate/basket/stove rim (especially if a previous preserve_grasp lift
    already failed at the same location), choose "PLACE_AND_RELEASE" (with "preserve_grasp": false)
    so the robot gently seats the object, releases its gripper, lifts clear, and transitions to
    any remaining "sub_goal_prompt"!
- Choose "ABORT_SAFE" ONLY if the target object clearly fell off the table out of reach or
  sensors failed permanently (failure_type="UNRECOVERABLE"). NEVER choose "ABORT_SAFE" for a
  recoverable collision or grasp miss while target objects remain on the table!
- Choose "CONTINUE" ONLY if the robot is clearly succeeding normally (false alarm).

Respond ONLY with a valid JSON object matching this exact schema:
{
  "failure_detected": true | false,
  "failure_type": "NONE|GRASP_MISS|SLIP_DROP|COLLISION_STUCK|WRONG_OBJECT|UNRECOVERABLE",
  "root_cause": "<concise 1-sentence visual/physical explanation>",
  "recovery_primitive":
    "CONTINUE|RETREAT_AND_RETRY|RE_PROMPT|MICRO_OFFSET_RETRY|VISUAL_SERVO_PREGRASP|PLACE_AND_RELEASE|ABORT_SAFE",
  "refined_prompt": "<cleaned core instruction or null>",
  "spatial_offset_xyz": [0.0, 0.0, 0.0] or null,
  "target_bbox_norm": [ymin, xmin, ymax, xmax] or null,
  "sub_goal_prompt": "<remaining uncompleted stage instruction or null>",
  "completed_subgoals": ["<completed stage description>"],
  "preserve_grasp": false,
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


GROUNDING_SYSTEM_PROMPT = """You normalize noisy conversational robot commands into a clean,
concise manipulation instruction for a Vision-Language-Action (VLA) robot policy.

CRITICAL LEXICAL RULE:
- Strip ONLY polite prefixes, conversational fillers, distractor/concessive clauses (e.g.
  "even though...", "ignoring...", "without bumping..."), and urgency words ("right away").
- Preserve the EXACT core manipulation verb, target object noun phrases, and goal location
  verbatim from the user input. Do NOT add extra colors, container words ("bottle", "can"),
  or synonyms not present in the original command.
- Return ONLY the single cleaned lowercase command string (no quotes, no JSON, no punctuation)."""


_FAILURE_TYPE_ALIASES: dict[str, str] = {
    "NONE": "NONE",
    "NO_FAILURE": "NONE",
    "FALSE_ALARM": "NONE",
    "GRASP_MISS": "GRASP_MISS",
    "MISSED_GRASP": "GRASP_MISS",
    "GRASP_FAILURE": "GRASP_MISS",
    "SLIP": "SLIP_DROP",
    "DROP": "SLIP_DROP",
    "SLIP_DROP": "SLIP_DROP",
    "GRIPPER_SLIP": "SLIP_DROP",
    "COLLISION": "COLLISION_STUCK",
    "STUCK": "COLLISION_STUCK",
    "STAGNATION": "COLLISION_STUCK",
    "COLLISION_STUCK": "COLLISION_STUCK",
    "OSCILLATION": "OSCILLATION_LOOP",
    "OSCILLATION_LOOP": "OSCILLATION_LOOP",
    "WRONG_OBJECT": "WRONG_OBJECT",
    "TIMEOUT": "INCOMPLETE_TIMEOUT",
    "INCOMPLETE_TIMEOUT": "INCOMPLETE_TIMEOUT",
    "UNRECOVERABLE": "UNRECOVERABLE",
}

_PRIMITIVE_ALIASES: dict[str, str] = {
    "CONTINUE": "CONTINUE",
    "RETREAT": "RETREAT_AND_RETRY",
    "RETRY": "RETREAT_AND_RETRY",
    "RETREAT_AND_RETRY": "RETREAT_AND_RETRY",
    "RE_PROMPT": "RE_PROMPT",
    "REPROMPT": "RE_PROMPT",
    "OFFSET_RETRY": "MICRO_OFFSET_RETRY",
    "MICRO_OFFSET": "MICRO_OFFSET_RETRY",
    "MICRO_OFFSET_RETRY": "MICRO_OFFSET_RETRY",
    "LOCAL_UNSTICK": "MICRO_OFFSET_RETRY",
    "VISUAL_SERVO": "VISUAL_SERVO_PREGRASP",
    "PREGRASP": "VISUAL_SERVO_PREGRASP",
    "VISUAL_SERVO_PREGRASP": "VISUAL_SERVO_PREGRASP",
    "PLACE_AND_RELEASE": "PLACE_AND_RELEASE",
    "PLACE_RELEASE": "PLACE_AND_RELEASE",
    "RELEASE_AND_RETREAT": "PLACE_AND_RELEASE",
    "DROP_AND_RETREAT": "PLACE_AND_RELEASE",
    "GUIDED_PLACE": "PLACE_AND_RELEASE",
    "ABORT": "ABORT_SAFE",
    "ABORT_SAFE": "ABORT_SAFE",
}


def _normalize_vlm_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce common LLM JSON formatting quirks so valid diagnoses never trigger ValidationError."""
    data = dict(raw)
    ft = str(data.get("failure_type", "GRASP_MISS")).strip().upper().replace(" ", "_")
    data["failure_type"] = _FAILURE_TYPE_ALIASES.get(ft, "GRASP_MISS")

    rp = str(data.get("recovery_primitive", "RETREAT_AND_RETRY")).strip().upper().replace(" ", "_")
    data["recovery_primitive"] = _PRIMITIVE_ALIASES.get(rp, "RETREAT_AND_RETRY")

    if "failure_detected" not in data:
        data["failure_detected"] = data["failure_type"] != "NONE"
    if not data.get("root_cause"):
        data["root_cause"] = f"Detected {data['failure_type']}."

    # Normalize completed_subgoals (null -> [], str -> [str])
    completed = data.get("completed_subgoals")
    if completed is None:
        data["completed_subgoals"] = []
    elif isinstance(completed, str):
        data["completed_subgoals"] = [completed] if completed.strip() else []
    elif isinstance(completed, list):
        data["completed_subgoals"] = [str(x).strip() for x in completed if str(x).strip()]
    else:
        data["completed_subgoals"] = []

    # Normalize spatial_offset_xyz (handle dict, wrong length, or "null")
    off = data.get("spatial_offset_xyz")
    if isinstance(off, dict):
        try:
            data["spatial_offset_xyz"] = (
                float(off.get("dx", off.get("x", 0.0))),
                float(off.get("dy", off.get("y", 0.0))),
                float(off.get("dz", off.get("z", 0.0))),
            )
        except (TypeError, ValueError):
            data["spatial_offset_xyz"] = None
    elif isinstance(off, (list, tuple)) and len(off) == 3:
        try:
            data["spatial_offset_xyz"] = (float(off[0]), float(off[1]), float(off[2]))
        except (TypeError, ValueError):
            data["spatial_offset_xyz"] = None
    else:
        data["spatial_offset_xyz"] = None

    # Normalize target_bbox_norm (must be 2 or 4 numeric values)
    bbox = data.get("target_bbox_norm")
    if isinstance(bbox, (list, tuple)) and len(bbox) in (2, 4):
        try:
            data["target_bbox_norm"] = [float(v) for v in bbox]
        except (TypeError, ValueError):
            data["target_bbox_norm"] = None
    else:
        data["target_bbox_norm"] = None

    # Normalize confidence (support percentage 0..100 or out-of-range floats)
    try:
        conf = float(data.get("confidence", 0.8))
        if conf > 1.0:
            conf = conf / 100.0
        data["confidence"] = float(np.clip(conf, 0.0, 1.0))
    except (TypeError, ValueError):
        data["confidence"] = 0.8

    data["preserve_grasp"] = bool(data.get("preserve_grasp", False))
    for key in ("refined_prompt", "sub_goal_prompt"):
        val = data.get(key)
        if not isinstance(val, str) or not val.strip() or val.strip().lower() in ("null", "none"):
            data[key] = None
    return data


def _build_user_text(
    instruction: str,
    alert: WatchdogAlert,
    current_obs: Observation,
    attempt_history: list[RecoveryAttemptRecord] | None = None,
) -> str:
    gw = current_obs.gripper_width
    if 0.08 < gw < 0.80:
        grip_state = "HOLDING_OBJECT"
    elif gw >= 0.80:
        grip_state = "OPEN_EMPTY"
    else:
        grip_state = "CLOSED_EMPTY"

    lines = [
        f"Task instruction: {instruction}",
        f"Watchdog alert: {alert.trigger.value} at step {alert.step} ({alert.details})",
        (
            f"Current EE pos: {[round(x, 3) for x in current_obs.ee_pos]}, "
            f"gripper_width: {gw:.2f} (gripper_state={grip_state})"
        ),
    ]
    if attempt_history:
        lines.append("Prior failed recovery attempts in this episode (DO NOT repeat same plan):")
        for rec in attempt_history[-4:]:
            pos_str = [round(x, 3) for x in rec.ee_pos]
            lines.append(
                f"  - Attempt #{rec.attempt} at step {rec.step} ({rec.trigger}): "
                f"ee={pos_str}, primitive={rec.primitive}, offset={rec.spatial_offset_xyz}, "
                f"prompt='{rec.prompt_used}'"
            )
        lines.append(
            "Escalate strategy: use VISUAL_SERVO_PREGRASP / MICRO_OFFSET_RETRY with a concrete "
            "spatial_offset_xyz or target_bbox_norm, decompose remaining sub_goal_prompt, or "
            "ABORT_SAFE if unrecoverable."
        )
    lines.append("Inspect the 2x2 keyframe grid and return ONLY the JSON diagnosis.")
    return "\n".join(lines)


def _postprocess_diagnosis(
    diagnosis: VLMDiagnosis,
    original_instruction: str,
) -> VLMDiagnosis:
    """Apply strict lexical guardrail and safe geometric clamping to a parsed VLMDiagnosis."""
    updates: dict[str, Any] = {}
    if diagnosis.refined_prompt:
        updates["refined_prompt"] = verify_and_project_refined_prompt(
            original_instruction,
            diagnosis.refined_prompt,
            allow_subgoal_subset=False,
        )
    if diagnosis.sub_goal_prompt:
        updates["sub_goal_prompt"] = verify_and_project_refined_prompt(
            original_instruction,
            diagnosis.sub_goal_prompt,
            allow_subgoal_subset=True,
        )
    if diagnosis.spatial_offset_xyz is not None:
        clamped = tuple(float(np.clip(v, -0.15, 0.15)) for v in diagnosis.spatial_offset_xyz)
        updates["spatial_offset_xyz"] = clamped
    if diagnosis.target_bbox_norm is not None:
        if len(diagnosis.target_bbox_norm) in (2, 4):
            updates["target_bbox_norm"] = [
                float(np.clip(v, 0.0, 1.0)) for v in diagnosis.target_bbox_norm
            ]
        else:
            updates["target_bbox_norm"] = None
    return diagnosis.model_copy(update=updates) if updates else diagnosis


class BaseVLMReasoner(ABC):
    """Abstract interface for event-triggered VLM failure diagnosis."""

    provider_name: str = "generic"

    @property
    def model_name(self) -> str:
        return str(getattr(self, "model", self.provider_name))

    @abstractmethod
    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
        attempt_history: list[RecoveryAttemptRecord] | None = None,
    ) -> VLMDiagnosis:
        """Analyze keyframes and alert context to emit a structured VLMDiagnosis."""

    def ground_instruction(self, instruction: str) -> tuple[str, float]:
        """Optional lightweight pre-execution instruction normalization.

        Returns ``(grounded_instruction, latency_ms)``. Default falls back cleanly to the
        deterministic lexical sanitizer so custom VLM subclasses stay 100% compatible.
        """
        t0 = time.perf_counter()
        cleaned, _ = sanitize_noisy_instruction(instruction)
        return cleaned, round((time.perf_counter() - t0) * 1000.0, 2)


class RuleBasedMockReasoner(BaseVLMReasoner):
    """Deterministic zero-cost VLM substitute for offline testing and CI verification."""

    provider_name: str = "mock_vlm"
    model: str = "rule_based_mock_vlm"

    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
        attempt_history: list[RecoveryAttemptRecord] | None = None,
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

        clean_prompt, noisy_prompt = sanitize_noisy_instruction(instruction)
        prior_attempts = len(attempt_history) if attempt_history else 0

        if alert.trigger.value == "PERCEPTION_FAULT":
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.UNRECOVERABLE,
                root_cause="Primary camera remained blinded beyond safe hold threshold.",
                recovery_primitive=RecoveryPrimitive.ABORT_SAFE,
                refined_prompt=None,
                confidence=0.95,
                latency_ms=(time.perf_counter() - t0) * 1000.0 + 4.0,
            )

        if alert.trigger.value == "GRIPPER_SLIP":
            return VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.SLIP_DROP,
                root_cause="Object slipped out of the gripper during lift; safe retreat required.",
                recovery_primitive=(
                    RecoveryPrimitive.VISUAL_SERVO_PREGRASP
                    if prior_attempts >= 1
                    else RecoveryPrimitive.RETREAT_AND_RETRY
                ),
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
            failure_type=(
                FailureType.COLLISION_STUCK
                if alert.trigger.value in ("STAGNATION", "ACTION_MISMATCH")
                else FailureType.GRASP_MISS
            ),
            root_cause=f"Triggered by {alert.trigger.value}: gripper stalled off-target.",
            recovery_primitive=(
                RecoveryPrimitive.MICRO_OFFSET_RETRY
                if prior_attempts >= 1
                else RecoveryPrimitive.RETREAT_AND_RETRY
            ),
            refined_prompt=None,
            confidence=0.86,
            latency_ms=(time.perf_counter() - t0) * 1000.0 + 4.0,
        )


class OpenAICompatibleVLMReasoner(BaseVLMReasoner):
    """Production VLM client for OpenAI, Gemini, Qwen-VL/Qwen-Omni (DashScope), vLLM, and Ollama."""

    provider_name: str = "openai_compatible"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.6,
        stream: bool | None = None,
        prompt_context: str = "",
        extra_body: dict[str, Any] | None = None,
        save_artifacts_dir: Path | None = None,
        env_path: Path | None = None,
        http_client: httpx.Client | None = None,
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
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._is_omni = "omni" in self.model.lower()
        self._is_realtime = "realtime" in self.model.lower()
        self.stream = self._is_omni if stream is None else stream
        self.prompt_context = prompt_context.strip()
        self.extra_body = dict(extra_body or {})
        self.save_artifacts_dir = save_artifacts_dir
        self._http_client = http_client
        self._call_counter = 0
        if save_artifacts_dir is not None and save_artifacts_dir.is_dir():
            for existing in save_artifacts_dir.glob("call_*_diagnosis.json"):
                parts = existing.name.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    self._call_counter = max(self._call_counter, int(parts[1]))

    def _build_system_prompt(self) -> str:
        if self.prompt_context:
            return f"{SYSTEM_PROMPT}\n\nEnvironment Context:\n{self.prompt_context}"
        return SYSTEM_PROMPT

    def _resolve_realtime_ws_url(self) -> str:
        """Derive WebSocket Realtime endpoint from base_url or VLA_GUARD_VLM_REALTIME_URL."""
        override = os.getenv("VLA_GUARD_VLM_REALTIME_URL", "").strip()
        if override:
            sep = "&" if "?" in override else "?"
            return f"{override}{sep}model={self.model}" if "model=" not in override else override
        ws_base = re.sub(r"^https://", "wss://", self.base_url)
        ws_base = re.sub(r"^http://", "ws://", ws_base)
        if "aliyuncs.com" in ws_base:
            ws_base = re.sub(r"/compatible-mode/v1$", "/api-ws/v1/realtime", ws_base)
            if not ws_base.endswith("/realtime"):
                ws_base = ws_base.rstrip("/") + "/api-ws/v1/realtime"
        elif not ws_base.endswith("/realtime"):
            ws_base = ws_base.rstrip("/") + "/realtime"
        return f"{ws_base}?model={self.model}"

    def _call_realtime_ws(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_b64: str | None,
        temperature: float,
        timeout: float,
    ) -> str:
        """Execute a single multimodal or text turn over the OpenAI/DashScope Realtime WebSocket."""
        import asyncio

        import websockets

        ws_url = self._resolve_realtime_ws_url()
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async def _run() -> str:
            async with websockets.connect(
                ws_url,
                additional_headers=headers,
                open_timeout=min(timeout, 15.0),
            ) as ws:
                await asyncio.wait_for(ws.recv(), timeout=min(timeout, 10.0))
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {
                                "modalities": ["text"],
                                "instructions": system_prompt,
                                "turn_detection": None,
                                "temperature": float(temperature),
                            },
                        }
                    )
                )
                if image_b64 is not None:
                    # DashScope Realtime requires an audio buffer event before appending images
                    silent_pcm = base64.b64encode(b"\x00\x00" * 1600).decode("ascii")
                    await ws.send(
                        json.dumps({"type": "input_audio_buffer.append", "audio": silent_pcm})
                    )
                    await ws.send(
                        json.dumps({"type": "input_image_buffer.append", "image": image_b64})
                    )

                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": user_text}],
                            },
                        }
                    )
                )
                await ws.send(
                    json.dumps({"type": "response.create", "response": {"modalities": ["text"]}})
                )

                parts: list[str] = []
                deadline = time.perf_counter() + timeout
                while True:
                    remaining = max(0.5, deadline - time.perf_counter())
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=remaining))
                    etype = str(ev.get("type", ""))
                    if etype in ("response.text.delta", "response.audio_transcript.delta"):
                        parts.append(str(ev.get("delta", "")))
                    elif etype == "error":
                        err_msg = (ev.get("error") or {}).get("message", str(ev))
                        raise RuntimeError(f"Realtime WS error: {err_msg}")
                    elif etype == "response.done":
                        status = str((ev.get("response") or {}).get("status", "completed"))
                        if status == "failed":
                            raise RuntimeError(f"Realtime response failed: {ev}")
                        break
                return "".join(parts)

        return asyncio.run(_run())

    def _call_chat_completion(
        self,
        payload: dict[str, object],
        timeout: float,
    ) -> str:
        """Execute one chat completion request (HTTP streaming/JSON or Realtime WebSocket)."""
        if self._is_realtime and self._http_client is None:
            messages = payload.get("messages")
            sys_prompt = ""
            user_text = ""
            image_b64: str | None = None
            if isinstance(messages, list):
                for msg in messages:
                    if not isinstance(msg, dict):
                        continue
                    role = msg.get("role")
                    content = msg.get("content")
                    if role == "system" and isinstance(content, str):
                        sys_prompt = content
                    elif role == "user":
                        if isinstance(content, str):
                            user_text = content
                        elif isinstance(content, list):
                            for block in content:
                                if not isinstance(block, dict):
                                    continue
                                if block.get("type") == "text":
                                    user_text = str(block.get("text", ""))
                                elif block.get("type") == "image_url":
                                    img_obj = block.get("image_url")
                                    url_val = (
                                        img_obj.get("url", "") if isinstance(img_obj, dict) else ""
                                    )
                                    if isinstance(url_val, str) and "," in url_val:
                                        image_b64 = url_val.split(",", 1)[1]
            temp = float(payload.get("temperature", 0.1))  # type: ignore[arg-type]
            return self._call_realtime_ws(
                system_prompt=sys_prompt,
                user_text=user_text,
                image_b64=image_b64,
                temperature=temp,
                timeout=timeout,
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        def _exec(client: httpx.Client) -> str:
            if self.stream:
                with client.stream("POST", url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    return parse_sse_text_chunks(resp.iter_lines())
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"])

        if self._http_client is not None:
            return _exec(self._http_client)
        with httpx.Client(timeout=timeout) as client:
            return _exec(client)

    def ground_instruction(self, instruction: str) -> tuple[str, float]:
        """Use the live VLM/LLM (text-only) + lexical guardrail to clean conversational prompts."""
        if not needs_instruction_grounding(instruction):
            return instruction, 0.0
        t0 = time.perf_counter()
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0.0,
            "stream": self.stream,
            "messages": [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {"role": "user", "content": instruction},
            ],
            **self.extra_body,
        }
        if self._is_omni:
            payload.setdefault("modalities", ["text"])
            payload.setdefault("enable_thinking", False)

        for attempt in range(self.max_retries + 1):
            try:
                raw = self._call_chat_completion(payload, timeout=min(self.timeout_seconds, 15.0))
                candidate = raw.strip().strip('"').strip("'").rstrip(".!")
                verified = verify_and_project_refined_prompt(instruction, candidate)
                if verified:
                    return verified, round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception:
                if attempt < self.max_retries and self.retry_backoff_seconds > 0.0:
                    time.sleep(self.retry_backoff_seconds * (attempt + 1))

        cleaned, _ = sanitize_noisy_instruction(instruction)
        return cleaned, round((time.perf_counter() - t0) * 1000.0, 2)

    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
        attempt_history: list[RecoveryAttemptRecord] | None = None,
    ) -> VLMDiagnosis:
        t0 = time.perf_counter()
        self._call_counter += 1
        grid = build_keyframe_grid(keyframes, tile_size=224)
        buf = io.BytesIO()
        grid.save(buf, format="JPEG", quality=85)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        user_text = _build_user_text(instruction, alert, current_obs, attempt_history)
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0.1,
            "stream": self.stream,
            "messages": [
                {"role": "system", "content": self._build_system_prompt()},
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
            **self.extra_body,
        }
        if self._is_omni:
            payload.setdefault("modalities", ["text"])
            payload.setdefault("enable_thinking", False)

        last_exc: Exception | None = None
        diagnosis: VLMDiagnosis | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_content = self._call_chat_completion(payload, timeout=self.timeout_seconds)
                parsed = _normalize_vlm_payload(json.loads(_extract_json_block(raw_content)))
                diagnosis = _postprocess_diagnosis(VLMDiagnosis.model_validate(parsed), instruction)
                break
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries and self.retry_backoff_seconds > 0.0:
                    time.sleep(self.retry_backoff_seconds * (attempt + 1))

        if diagnosis is None:
            exc_name = type(last_exc).__name__ if last_exc is not None else "UnknownError"
            diagnosis = VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.GRASP_MISS,
                root_cause=f"VLM fallback ({exc_name}): triggering safe retreat retry.",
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


class LocalHFVLMReasoner(BaseVLMReasoner):
    """Offline local Hugging Face VLM reasoner (Qwen2.5-VL-3B/7B, SmolVLM2, LLaVA, etc.).

    Enables air-gapped, zero-API-cost slow-path diagnosis and local vs cloud VLM ablation.
    Supports optional 4-bit quantization and ``injected_generator`` for fast CPU unit tests.
    """

    provider_name: str = "local_hf"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        max_new_tokens: int = 256,
        prompt_context: str = "",
        save_artifacts_dir: Path | None = None,
        injected_generator: Any | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.prompt_context = prompt_context.strip()
        self.save_artifacts_dir = save_artifacts_dir
        self._injected_generator = injected_generator
        self._processor: Any = None
        self._hf_model: Any = None
        self._call_counter = 0

    def _ensure_loaded(self) -> None:
        if self._injected_generator is not None or self._hf_model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and transformers are required for LocalHFVLMReasoner. "
                "Install with: uv sync --extra vlm-local"
            ) from exc

        torch_dtype = (
            torch.bfloat16
            if self.dtype == "bfloat16"
            else (torch.float16 if self.dtype == "float16" else torch.float32)
        )
        load_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype, "low_cpu_mem_usage": True}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype
            )
            load_kwargs["device_map"] = "auto"

        self._processor = AutoProcessor.from_pretrained(self.model)
        mdl = AutoModelForImageTextToText.from_pretrained(self.model, **load_kwargs)
        if not self.load_in_4bit:
            resolved = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
            self.device = resolved
            mdl = mdl.to(resolved)
        self._hf_model = mdl.eval()

    def _generate_raw(self, grid: Image.Image, sys_prompt: str, user_text: str) -> str:
        if self._injected_generator is not None:
            return str(self._injected_generator(grid, sys_prompt, user_text))
        self._ensure_loaded()
        import torch

        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": grid},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        prompt_text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[prompt_text], images=[grid], return_tensors="pt")
        inputs = {
            k: v.to(self._hf_model.device) if hasattr(v, "to") else v for k, v in inputs.items()
        }
        with torch.inference_mode():
            out_ids = self._hf_model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = out_ids[:, prompt_len:]
        return str(self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0])

    def diagnose(
        self,
        instruction: str,
        alert: WatchdogAlert,
        keyframes: list[tuple[str, np.ndarray | None]],
        current_obs: Observation,
        attempt_history: list[RecoveryAttemptRecord] | None = None,
    ) -> VLMDiagnosis:
        t0 = time.perf_counter()
        self._call_counter += 1
        grid = build_keyframe_grid(keyframes, tile_size=224)

        sys_prompt = (
            f"{SYSTEM_PROMPT}\n\nEnvironment Context:\n{self.prompt_context}"
            if self.prompt_context
            else SYSTEM_PROMPT
        )
        user_text = _build_user_text(instruction, alert, current_obs, attempt_history)

        try:
            raw_content = self._generate_raw(grid, sys_prompt, user_text)
            parsed = _normalize_vlm_payload(json.loads(_extract_json_block(raw_content)))
            diagnosis = _postprocess_diagnosis(VLMDiagnosis.model_validate(parsed), instruction)
        except Exception as exc:
            diagnosis = VLMDiagnosis(
                failure_detected=True,
                failure_type=FailureType.GRASP_MISS,
                root_cause=f"Local VLM fallback ({type(exc).__name__}): triggering safe retreat.",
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
