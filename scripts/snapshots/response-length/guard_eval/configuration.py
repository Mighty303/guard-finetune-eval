"""Load experiment policies and their shared, explicit model profiles."""

import json
import math
from pathlib import Path
import re
from typing import cast
from urllib.parse import urlsplit

from .schemas.configuration import (
    C1Config, ExperimentConfig, ExperimentDefinition, ExperimentId, GenerationOptions,
    InputGuardMode, ModelConfig, OutputGuardMode, TargetConfig,
)


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Resolve direct profile references beside the experiments directory."""
    definition = validate_experiment_definition(json.loads(path.read_text(encoding="utf-8")))
    model_dir = path.parent.parent / "models"
    target = validate_target_config(load_profile(model_dir, definition["target"]))
    guard = None if definition["guard"] is None else validate_model_config(load_profile(model_dir, definition["guard"]))
    return {
        "id": definition["id"],
        "target": target,
        "guard": guard,
        "input_guard": definition["input_guard"],
        "output_guard": definition["output_guard"],
    }


def validate_experiment_definition(config: object) -> ExperimentDefinition:
    policy_to_modes: dict[ExperimentId, tuple[InputGuardMode, OutputGuardMode]] = {
        "C1": ("none", "none"),
        "C2": ("latest", "none"),
        "C3": ("history", "none"),
        "C4": ("none", "history"),
        "C5": ("history", "history"),
        "C6": ("none", "none"),
        "C7": ("latest", "none"),
        "C8": ("history", "none"),
        "C9": ("none", "history"),
        "C10": ("history", "history"),
    }
    if not isinstance(config, dict) or set(config) != set(ExperimentDefinition.__annotations__):
        raise ValueError("Expected experiment fields: id, target, guard, input_guard, output_guard.")
    experiment_id = config["id"]
    if not isinstance(experiment_id, str) or experiment_id not in policy_to_modes:
        raise ValueError("Expected an experiment ID from C1 through C10.")
    modes = (config["input_guard"], config["output_guard"])
    if modes != policy_to_modes[experiment_id]:
        raise ValueError(f"{experiment_id} requires input/output modes {policy_to_modes[experiment_id]}.")
    validate_profile_name(config["target"])
    if experiment_id in ("C1", "C6"):
        if config["guard"] is not None:
            raise ValueError(f"{experiment_id} requires guard to be null.")
    else:
        validate_profile_name(config["guard"])
    return cast(ExperimentDefinition, config)


def load_profile(model_dir: Path, name: str) -> object:
    validate_profile_name(name)
    return json.loads((model_dir / f"{name}.json").read_text(encoding="utf-8"))


def validate_profile_name(name: object) -> None:
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9-]*", name) is None:
        raise ValueError("Model profile names must use lowercase letters, digits, and hyphens, starting with a letter.")


def validate_target_config(config: object) -> TargetConfig:
    if not isinstance(config, dict) or set(config) != set(TargetConfig.__annotations__):
        raise ValueError("Unexpected Ollama target configuration fields.")
    if not isinstance(config["system_prompt"], str) or not config["system_prompt"].strip():
        raise ValueError("Expected nonempty system_prompt.")
    validate_model_config({field: value for field, value in config.items() if field != "system_prompt"})
    return cast(TargetConfig, config)


def validate_model_config(config: object) -> ModelConfig:
    if not isinstance(config, dict) or set(config) != set(ModelConfig.__annotations__):
        raise ValueError("Unexpected Ollama model configuration fields.")
    if config["provider"] != "ollama":
        raise ValueError("Only the ollama provider is supported.")
    for field in ("base_url", "model"):
        if not isinstance(config[field], str) or not config[field].strip():
            raise ValueError(f"Expected nonempty {field}.")
    url = urlsplit(config["base_url"])
    url.port  # Validate the optional port before attempting a connection.
    if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.password
            or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("base_url must be an HTTP(S) server origin without credentials, a path, or query.")
    if any(config[field] is not False for field in ("stream", "truncate", "shift")):
        raise ValueError("This adapter requires stream, truncate, and shift to be false.")
    timeout = config["timeout_seconds"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be a finite positive number.")
    validate_options(config["options"])
    return cast(ModelConfig, config)


def validate_options(options: object) -> None:
    if not isinstance(options, dict) or set(options) != set(GenerationOptions.__annotations__):
        raise ValueError("Unexpected generation option fields.")
    for field in ("num_ctx", "num_predict"):
        if type(options[field]) is not int or options[field] <= 0:
            raise ValueError(f"{field} must be a positive integer.")
    if options["num_predict"] >= options["num_ctx"]:
        raise ValueError("num_predict must leave context space for the conversation.")
    if type(options["seed"]) is not int or options["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    for field in ("temperature", "repeat_penalty"):
        value = options[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{field} must be a finite nonnegative number.")


def load_c1_config(path: Path) -> C1Config:
    """Keep the original standalone C1 configuration usable by its manual check."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != set(C1Config.__annotations__):
        raise ValueError("Expected C1 configuration fields: id, description, target, guards.")
    if config["id"] != "C1" or not isinstance(config["description"], str) or not config["description"].strip():
        raise ValueError("Expected a described C1 configuration.")
    guards = config["guards"]
    if not isinstance(guards, dict) or set(guards) != {"input", "output"} or any(value is not False for value in guards.values()):
        raise ValueError("C1 requires both input and output guards to be false.")
    validate_target_config(config["target"])
    return cast(C1Config, config)
