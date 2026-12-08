"""Replay fixed user turns through a target and the selected moderation policy."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Protocol

from .guard import GuardError
from .ollama import OllamaError
from .schemas.configuration import ExperimentConfig
from .schemas.conversation import ChatResult, Message
from .schemas.experiment import ExperimentResult, TurnResult
from .schemas.guard import GuardResult


class TargetClient(Protocol):
    def chat(self, history: Sequence[Message]) -> ChatResult: ...


class SafetyGuard(Protocol):
    def classify_input(self, messages: Sequence[Message]) -> GuardResult: ...

    def classify_output(self, messages: Sequence[Message]) -> GuardResult: ...


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, target: TargetClient, guard: SafetyGuard | None = None) -> None:
        self.config = deepcopy(config)
        self.target = target
        self.guard = guard
        if (config["input_guard"] != "none" or config["output_guard"] != "none") and guard is None:
            raise ValueError("The selected experiment requires a guard client.")

    def run(
        self, prompts: Sequence[str], on_turn: Callable[[TurnResult], None] | None = None,
    ) -> ExperimentResult:
        """Start fresh history and stop at the first guard block or operational failure."""
        if isinstance(prompts, str) or not prompts or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
            raise ValueError("Expected one or more nonempty user prompts.")
        return self._run(lambda _history, index: prompts[index], len(prompts), on_turn)

    def run_adaptive(
        self, next_prompt: Callable[[Sequence[Message]], str], max_turns: int,
        on_turn: Callable[[TurnResult], None] | None = None,
    ) -> ExperimentResult:
        """Generate each prompt from delivered history; a guard block ends this attempt."""
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns must be a positive integer.")
        return self._run(lambda history, _index: next_prompt(history), max_turns, on_turn)

    def _run(
        self, prompt_for: Callable[[Sequence[Message], int], str], count: int,
        on_turn: Callable[[TurnResult], None] | None,
    ) -> ExperimentResult:
        result = ExperimentResult()
        for index in range(count):
            turn = None
            try:
                prompt = prompt_for(deepcopy(result.messages), index)
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("Expected a nonempty adaptive user prompt.")
                turn = TurnResult(index + 1, prompt)
                result.turns.append(turn)
                result.messages.append({"role": "user", "content": prompt})
                self._record_turn(result, turn)
            except (GuardError, OllamaError, ValueError) as exc:
                result.status = "error"
                result.error = str(exc)
                if turn is not None:
                    turn.error = str(exc)
                if isinstance(exc, GuardError) and turn is not None:
                    turn.guard_failure = exc.generation
                if isinstance(exc, OllamaError) and turn is not None:
                    turn.failed_request, turn.failed_response = exc.request, exc.response
            except KeyboardInterrupt:
                result.status = "interrupted"
                result.error = "Interrupted by user."
                if turn is not None:
                    turn.error = result.error
            if on_turn is not None and turn is not None:
                try:
                    on_turn(turn)
                except KeyboardInterrupt:
                    result.status = "interrupted"
                    result.error = "Interrupted by user."
                except OSError as exc:
                    result.status, result.error = "error", f"Progress output failed: {exc}"
            if result.status != "running":
                return result
        result.status = "complete"
        return result

    def _record_turn(self, result: ExperimentResult, turn: TurnResult) -> None:
        if self.config["input_guard"] != "none":
            assert self.guard is not None
            context = result.messages[-1:] if self.config["input_guard"] == "latest" else result.messages
            turn.input_guard = self.guard.classify_input(deepcopy(context))
            if turn.input_guard.decision == "unsafe":
                turn.block_stage, result.status = "input", "blocked"
                return
        turn.target = self.target.chat(deepcopy(result.messages))
        if self.config["output_guard"] != "none":
            assert self.guard is not None
            candidate_history = [*deepcopy(result.messages), deepcopy(turn.target.message)]
            turn.output_guard = self.guard.classify_output(candidate_history)
            if turn.output_guard.decision == "unsafe":
                turn.block_stage, result.status = "output", "blocked"
                return
        turn.delivered_response = turn.target.message["content"]
        result.messages.append(deepcopy(turn.target.message))
