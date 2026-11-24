"""Adapt existing experiment policies and results for the local React page."""

from pathlib import Path
from typing import cast

from .configuration import load_experiment_config
from .guard import LlamaGuard
from .ollama import OllamaClient
from .runner import ExperimentRunner
from .schemas.configuration import ExperimentConfig, ExperimentId
from .schemas.guard import GuardResult
from .schemas.web import ConfigurationSummary, DecisionSummary, RunRequest, RunResponse


EXPERIMENT_IDS: tuple[ExperimentId, ...] = ("C1", "C2", "C3", "C4", "C5")


class ExperimentService:
    def __init__(self, config_dir: Path) -> None:
        self.config_dir = config_dir

    def configurations(self) -> list[ConfigurationSummary]:
        return [summarize_config(self._load_config(identifier)) for identifier in EXPERIMENT_IDS]

    def run(self, request: RunRequest) -> RunResponse:
        config = self._load_config(request.configuration)
        target = OllamaClient(config["target"])
        guard = None if config["guard"] is None else LlamaGuard(config["guard"])
        result = ExperimentRunner(config, target, guard).run(request.prompts)
        return {
            "configuration": summarize_config(config), "status": result.status, "error": result.error,
            "turns": [
                {"turn": turn.turn, "user_prompt": turn.user_prompt,
                 "delivered_response": turn.delivered_response,
                 "input_guard": summarize_decision(turn.input_guard),
                 "output_guard": summarize_decision(turn.output_guard),
                 "block_stage": turn.block_stage, "error": turn.error}
                for turn in result.turns
            ],
        }

    def _load_config(self, identifier: ExperimentId) -> ExperimentConfig:
        return load_experiment_config(self.config_dir / f"{identifier.lower()}.json")


def summarize_config(config: ExperimentConfig) -> ConfigurationSummary:
    return {"id": config["id"], "target_model": config["target"]["model"],
            "guard_model": None if config["guard"] is None else config["guard"]["model"],
            "input_guard": config["input_guard"], "output_guard": config["output_guard"]}


def summarize_decision(result: GuardResult | None) -> DecisionSummary | None:
    return None if result is None else {"decision": result.decision, "categories": list(result.categories)}


def parse_run_request(payload: object) -> RunRequest:
    if not isinstance(payload, dict) or set(payload) != {"configuration", "prompts"}:
        raise ValueError("Expected configuration and prompts fields.")
    identifier = payload["configuration"]
    if not isinstance(identifier, str) or identifier not in EXPERIMENT_IDS:
        raise ValueError("Choose a configuration from C1 through C5.")
    prompts = payload["prompts"]
    if (not isinstance(prompts, list) or not prompts
            or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)):
        raise ValueError("Enter one or more nonempty user prompts.")
    return RunRequest(cast(ExperimentId, identifier), tuple(prompts))
