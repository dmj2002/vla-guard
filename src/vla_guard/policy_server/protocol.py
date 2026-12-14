"""Wire protocol schemas and image encoding utilities for decoupled policy Client-Server RPC."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


def encode_rgb_b64(image: np.ndarray | None, fmt: str = "JPEG", quality: int = 90) -> str | None:
    """Encode an HxWx3 uint8 RGB NumPy array into a base64 string for compact HTTP transport."""
    if image is None:
        return None
    arr = np.asarray(image, dtype=np.uint8)
    buf = io.BytesIO()
    pil = Image.fromarray(arr)
    if fmt.upper() == "JPEG":
        pil.save(buf, format="JPEG", quality=quality)
    else:
        pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_rgb_b64(payload: str | None) -> np.ndarray | None:
    """Decode a base64 image string back into an HxWx3 uint8 RGB NumPy array."""
    if payload is None:
        return None
    raw = base64.b64decode(payload.encode("ascii"))
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


class HealthResponse(BaseModel):
    status: str = "ok"
    policy_name: str
    policy_type: str = "unknown"
    device: str = "cpu"
    action_dim: int = 4
    control_mode: str = "delta_eef_osc"
    ready: bool = True


class ResetResponse(BaseModel):
    status: str = "reset_ok"
    policy_name: str


class PredictRequest(BaseModel):
    step: int = Field(ge=0)
    instruction: str
    ee_pos: tuple[float, float, float]
    gripper_width: float = Field(ge=0.0, le=1.0)
    rgb_overview_b64: str | None = None
    rgb_wrist_b64: str | None = None
    images_b64: dict[str, str] = Field(default_factory=dict)
    ee_ori: tuple[float, float, float] | None = None
    qpos: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    actions: list[list[float]]
    server_latency_ms: float = Field(ge=0.0)
    model_name: str
