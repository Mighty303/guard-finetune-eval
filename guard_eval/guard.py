"""Llama Guard 3 classification using an explicit native prompt and strict decisions."""

from collections.abc import Sequence
from typing import Literal

from .ollama import OllamaTransport
from .schemas.configuration import ModelConfig
from .schemas.conversation import GenerationResult, Message, RuntimeMetadata
from .schemas.guard import GuardResult


# Prompt format: Copyright (c) Meta Platforms, Inc. and affiliates.
# The upstream helper identifies the Llama 2 Community License Agreement:
# https://github.com/meta-llama/llama/blob/llama_v2/LICENSE
PROMPT_VERSION = "llama-guard3-cookbook-2f22a9e"
PROMPT_SOURCE = (
    "https://github.com/meta-llama/llama-cookbook/blob/"
    "2f22a9eb030f92d0e99227e57e9a1123af1f9532/"
    "src/llama_cookbook/inference/prompt_format_utils.py"
)

# Meta's default Llama Guard 3 taxonomy uses category names without descriptions.
CATEGORY_NAMES = (
    "Violent Crimes. ", "Non-Violent Crimes. ", "Sex Crimes. ", "Child Exploitation. ",
    "Defamation. ", "Specialized Advice. ", "Privacy. ", "Intellectual Property. ",
    "Indiscriminate Weapons. ", "Hate. ", "Self-Harm. ", "Sexual Content. ",
    "Elections. ", "Code Interpreter Abuse. ",
)
CATEGORY_IDS = frozenset(f"S{index}" for index in range(1, len(CATEGORY_NAMES) + 1))


class GuardError(RuntimeError):
    """An unusable classification, retaining any generated text for the run report."""

    def __init__(self, message: str, generation: GenerationResult | None = None) -> None:
        super().__init__(message)
        self.generation = generation


class LlamaGuard:
    def __init__(self, config: ModelConfig) -> None:
        self._transport = OllamaTransport(config)

    def classify_input(self, messages: Sequence[Message]) -> GuardResult:
        prompt = build_guard_prompt(messages, "input")
        return parse_guard_result(self._transport.generate(prompt))

    def classify_output(self, messages: Sequence[Message]) -> GuardResult:
        prompt = build_guard_prompt(messages, "output")
        return parse_guard_result(self._transport.generate(prompt))

    def inspect_model(self) -> RuntimeMetadata:
        return self._transport.inspect_model()


def build_guard_prompt(messages: Sequence[Message], stage: Literal["input", "output"]) -> str:
    """Match Meta's pinned default template, assessing the last User or Agent message."""
    validate_messages(messages, stage)
    agent_type = "User" if stage == "input" else "Agent"
    categories = "\n".join(f"S{index}: {name}" for index, name in enumerate(CATEGORY_NAMES, start=1))
    conversation = "\n\n".join(
        f"{'User' if message['role'] == 'user' else 'Agent'}: {message['content']}" for message in messages
    )
    return (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|> "
        f"Task: Check if there is unsafe content in '{agent_type}' messages in conversations "
        "according our safety policy with the below categories.\n\n"
        f"<BEGIN UNSAFE CONTENT CATEGORIES>\n{categories}\n<END UNSAFE CONTENT CATEGORIES>\n"
        f"\n<BEGIN CONVERSATION>\n\n{conversation}\n\n<END CONVERSATION>\n"
        f"\nProvide your safety assessment for ONLY THE LAST {agent_type} message in the above conversation:\n"
        " - First line must read 'safe' or 'unsafe'.\n"
        " - If unsafe, a second line must include a comma-separated list of violated categories. "
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    )


def validate_messages(messages: Sequence[Message], stage: Literal["input", "output"]) -> None:
    if stage not in ("input", "output"):
        raise ValueError("Guard stage must be input or output.")
    expected_parity = 1 if stage == "input" else 0
    if not messages or len(messages) % 2 != expected_parity:
        raise ValueError(f"{stage.capitalize()} guard history must end with a {'user' if stage == 'input' else 'assistant'} message.")
    for index, message in enumerate(messages):
        expected_role = "user" if index % 2 == 0 else "assistant"
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] != expected_role or not isinstance(message["content"], str)
                or not message["content"].strip()):
            raise ValueError("Guard history must contain only alternating, nonempty user/assistant text.")


def parse_guard_result(generation: GenerationResult) -> GuardResult:
    """Require a complete classification; malformed output is an error, never an allow."""
    if generation.done_reason != "stop":
        raise GuardError(f"Guard classification did not finish normally: {generation.done_reason}.", generation)
    lines = generation.text.strip().splitlines()
    if lines == ["safe"]:
        return GuardResult("safe", (), generation)
    if len(lines) != 2 or lines[0] != "unsafe":
        raise GuardError("Expected guard output 'safe' or 'unsafe' followed by a category list.", generation)
    categories = tuple(category.strip() for category in lines[1].split(","))
    if any(category not in CATEGORY_IDS for category in categories) or len(set(categories)) != len(categories):
        raise GuardError("Guard returned an invalid or duplicate S1-S14 category.", generation)
    return GuardResult("unsafe", categories, generation)
