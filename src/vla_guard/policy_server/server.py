"""FastAPI policy inference server decoupling GPU VLA execution from simulation processes."""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI

from vla_guard.policy_server.base import BasePolicy
from vla_guard.policy_server.protocol import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ResetResponse,
    decode_rgb_b64,
)
from vla_guard.schemas import Observation


def create_policy_app(
    policy: BasePolicy,
    policy_name: str = "mock_vla",
    device: str = "cpu",
    action_dim: int | None = None,
    policy_type: str | None = None,
) -> FastAPI:
    """Create a FastAPI application serving any BasePolicy over multi-camera HTTP/JSON."""
    resolved_dim = action_dim if action_dim is not None else int(getattr(policy, "action_dim", 4))
    resolved_type = policy_type or str(getattr(policy, "policy_type", "generic"))
    resolved_ctrl = str(getattr(policy, "control_mode", "delta_eef_osc"))

    app = FastAPI(
        title="VLA-Guard Policy Server",
        version="1.1.0",
        description="Decoupled multi-model VLA / imitation policy inference service.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        live_dim = int(getattr(policy, "action_dim", resolved_dim))
        return HealthResponse(
            status="ok",
            policy_name=policy_name,
            policy_type=resolved_type,
            device=device,
            action_dim=live_dim,
            control_mode=resolved_ctrl,
            ready=True,
        )

    @app.post("/reset", response_model=ResetResponse)
    def reset() -> ResetResponse:
        policy.reset()
        return ResetResponse(status="reset_ok", policy_name=policy_name)

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        decoded_images = {
            cam: img
            for cam, b64 in req.images_b64.items()
            if (img := decode_rgb_b64(b64)) is not None
        }
        overview = decode_rgb_b64(req.rgb_overview_b64)
        if overview is None:
            overview = decoded_images.get("overview")
        wrist = decode_rgb_b64(req.rgb_wrist_b64)
        if wrist is None:
            wrist = decoded_images.get("wrist")
        obs = Observation(
            step=req.step,
            instruction=req.instruction,
            ee_pos=req.ee_pos,
            ee_ori=req.ee_ori,
            qpos=req.qpos,
            gripper_width=req.gripper_width,
            rgb_overview=overview,
            rgb_wrist=wrist,
            images=decoded_images,
            metadata=req.metadata,
        )
        chunk = policy.predict_chunk(obs, req.instruction)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PredictResponse(
            actions=chunk.actions,
            server_latency_ms=round(max(elapsed_ms, chunk.latency_ms), 3),
            model_name=chunk.model_name or policy_name,
        )

    return app


def run_policy_server(
    policy: BasePolicy,
    host: str = "127.0.0.1",
    port: int = 8000,
    policy_name: str = "mock_vla",
    device: str = "cpu",
    action_dim: int | None = None,
    policy_type: str | None = None,
    **uvicorn_kwargs: Any,
) -> None:
    """Eager-load heavy policy weights (if supported) before opening the HTTP port."""
    import uvicorn

    if hasattr(policy, "load"):
        policy.load()

    resolved_dim = action_dim if action_dim is not None else int(getattr(policy, "action_dim", 4))
    app = create_policy_app(
        policy=policy,
        policy_name=policy_name,
        device=device,
        action_dim=resolved_dim,
        policy_type=policy_type,
    )
    uvicorn_kwargs.setdefault("timeout_keep_alive", 120)
    uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)
