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
    action_dim: int = 4,
) -> FastAPI:
    """Create a FastAPI application serving a BasePolicy over HTTP/JSON."""
    app = FastAPI(
        title="VLA-Guard Policy Server",
        version="0.1.0",
        description="Decoupled VLA / imitation policy inference service.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            policy_name=policy_name,
            device=device,
            action_dim=action_dim,
            ready=True,
        )

    @app.post("/reset", response_model=ResetResponse)
    def reset() -> ResetResponse:
        policy.reset()
        return ResetResponse(status="reset_ok", policy_name=policy_name)

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        obs = Observation(
            step=req.step,
            instruction=req.instruction,
            ee_pos=req.ee_pos,
            gripper_width=req.gripper_width,
            rgb_overview=decode_rgb_b64(req.rgb_overview_b64),
            rgb_wrist=decode_rgb_b64(req.rgb_wrist_b64),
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
    action_dim: int = 4,
    **uvicorn_kwargs: Any,
) -> None:
    """Eager-load heavy policy weights (if supported) before opening the HTTP port."""
    import uvicorn

    if hasattr(policy, "load"):
        policy.load()

    app = create_policy_app(
        policy=policy,
        policy_name=policy_name,
        device=device,
        action_dim=action_dim,
    )
    uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)
