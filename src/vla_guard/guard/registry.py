"""Plugin registry for slow-path VLM failure reasoner providers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from vla_guard.guard.vlm_reasoner import (
    BaseVLMReasoner,
    LocalHFVLMReasoner,
    OpenAICompatibleVLMReasoner,
    RuleBasedMockReasoner,
)
from vla_guard.schemas import VLMReasonerConfig

ReasonerFactory = Callable[..., BaseVLMReasoner]

_REASONER_REGISTRY: dict[str, ReasonerFactory] = {}


def register_reasoner(name: str) -> Callable[[ReasonerFactory], ReasonerFactory]:
    """Decorator registering a VLM reasoner provider under a canonical name."""
    key = name.strip().lower()

    def _decorator(factory: ReasonerFactory) -> ReasonerFactory:
        _REASONER_REGISTRY[key] = factory
        return factory

    return _decorator


def list_reasoners() -> list[str]:
    """Return sorted names of all registered slow-path VLM reasoner providers."""
    return sorted(_REASONER_REGISTRY.keys())


def build_reasoner(
    provider: str | VLMReasonerConfig,
    save_artifacts_dir: Path | None = None,
    **kwargs: Any,
) -> BaseVLMReasoner:
    """Instantiate a registered VLM reasoner from a provider name or VLMReasonerConfig."""
    if isinstance(provider, VLMReasonerConfig):
        name = provider.provider.strip().lower()
        merged: dict[str, Any] = {
            "model": provider.model,
            "base_url": provider.base_url,
            "timeout_seconds": provider.timeout_seconds,
            "stream": provider.stream,
            "prompt_context": provider.prompt_context,
            "load_in_4bit": provider.load_in_4bit,
            "extra_body": provider.extra_body,
            "save_artifacts_dir": save_artifacts_dir,
            **kwargs,
        }
    else:
        name = provider.strip().lower()
        merged = {"save_artifacts_dir": save_artifacts_dir, **kwargs}

    if name not in _REASONER_REGISTRY:
        available = ", ".join(list_reasoners())
        raise ValueError(f"Unknown VLM reasoner '{name}'. Registered providers: [{available}]")
    return _REASONER_REGISTRY[name](**merged)


@register_reasoner("mock_vlm")
@register_reasoner("mock")
def _build_mock_reasoner(**kwargs: Any) -> BaseVLMReasoner:
    _ = kwargs
    return RuleBasedMockReasoner()


@register_reasoner("openai_compatible")
@register_reasoner("openai")
@register_reasoner("dashscope")
@register_reasoner("vllm")
@register_reasoner("ollama")
def _build_openai_compatible(**kwargs: Any) -> BaseVLMReasoner:
    return OpenAICompatibleVLMReasoner(
        base_url=kwargs.get("base_url"),
        api_key=kwargs.get("api_key"),
        model=kwargs.get("model"),
        timeout_seconds=float(kwargs.get("timeout_seconds", 30.0)),
        stream=kwargs.get("stream"),
        prompt_context=str(kwargs.get("prompt_context", "")),
        extra_body=kwargs.get("extra_body"),
        save_artifacts_dir=kwargs.get("save_artifacts_dir"),
        env_path=kwargs.get("env_path"),
    )


@register_reasoner("local_hf")
def _build_local_hf(**kwargs: Any) -> BaseVLMReasoner:
    return LocalHFVLMReasoner(
        model=str(kwargs.get("model") or "Qwen/Qwen2.5-VL-3B-Instruct"),
        device=str(kwargs.get("device", "cuda")),
        dtype=str(kwargs.get("dtype", "bfloat16")),
        load_in_4bit=bool(kwargs.get("load_in_4bit", False)),
        max_new_tokens=int(kwargs.get("max_new_tokens", 256)),
        prompt_context=str(kwargs.get("prompt_context", "")),
        save_artifacts_dir=kwargs.get("save_artifacts_dir"),
        injected_generator=kwargs.get("injected_generator"),
    )
