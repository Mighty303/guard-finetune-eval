"""Explicit model pins and bounded settings for two engines sharing one GPU."""

from dataclasses import dataclass
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    port: int


@dataclass(frozen=True)
class LocalModelSpec(ModelSpec):
    """A BF16 export identified by its verified file manifest, not an HF revision."""
    local_path: str
    artifact_sha256: str


@dataclass(frozen=True)
class GpuConfig:
    vllm_version: str
    dtype: str
    context_length: int
    concurrency: int
    memory_fraction_per_model: float
    target: ModelSpec
    guard: ModelSpec


def load_gpu_config(path: Path) -> GpuConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(GpuConfig.__annotations__):
        raise ValueError("Unexpected GPU evaluation configuration fields.")
    models = []
    for role in ("target", "guard"):
        item = raw[role]
        if not isinstance(item, dict) or set(item) != set(ModelSpec.__annotations__):
            raise ValueError(f"Invalid {role} model specification.")
        if not isinstance(item["repo"], str) or re.fullmatch(r"[\w.-]+/[\w.-]+", item["repo"]) is None:
            raise ValueError("Expected a Hugging Face model repository.")
        if not isinstance(item["revision"], str) or re.fullmatch(r"[0-9a-f]{40}", item["revision"]) is None:
            raise ValueError("Model revisions must be immutable 40-character commit hashes.")
        if type(item["port"]) is not int or not 1024 <= item["port"] <= 65535:
            raise ValueError("Expected a nonprivileged local port.")
        models.append(ModelSpec(**item))
    if models[0].port == models[1].port:
        raise ValueError("Resident target and guard need separate ports.")
    if not isinstance(raw["vllm_version"], str) or re.fullmatch(r"\d+\.\d+\.\d+", raw["vllm_version"]) is None:
        raise ValueError("Pin an exact vLLM release.")
    if raw["dtype"] != "bfloat16" or raw["context_length"] != 8192:
        raise ValueError("This baseline requires BF16 weights and an 8192-token context.")
    if type(raw["concurrency"]) is not int or not 1 <= raw["concurrency"] <= 4:
        raise ValueError("Initial concurrency must be between one and four conversations.")
    fraction = raw["memory_fraction_per_model"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 0.45:
        raise ValueError("Each resident engine may reserve at most 45% of GPU memory.")
    return GpuConfig(**{**raw, "target": models[0], "guard": models[1]})


def server_command(config: GpuConfig, spec: ModelSpec) -> list[str]:
    """Return argv only; the caller owns process lifetime and private credentials."""
    source = ([spec.local_path] if isinstance(spec, LocalModelSpec) else
              [spec.repo, '--revision', spec.revision, '--tokenizer-revision', spec.revision])
    return [
        "vllm", "serve", *source, "--served-model-name", spec.repo,
        "--host", "127.0.0.1", "--port", str(spec.port), "--dtype", config.dtype,
        "--max-model-len", str(config.context_length), "--max-num-seqs", str(config.concurrency),
        "--gpu-memory-utilization", str(config.memory_fraction_per_model),
        "--disable-extensible-kv-cache", "--enforce-eager", "--disable-prefix-caching",
        "--generation-config", "vllm", "--seed", "419",
    ]
