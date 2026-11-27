"""Apply the model's chat template and mask every unsupervised token."""

from collections.abc import Mapping
from typing import Protocol, cast

from ..schemas.conversation import Message
from ..schemas.training import TokenizedExample, TrainingExample


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[Message], *, tokenize: bool,
                            add_generation_prompt: bool) -> object: ...

    def __call__(self, text: str, *, add_special_tokens: bool,
                 return_offsets_mapping: bool) -> object: ...


def encode_example(example: TrainingExample, tokenizer: ChatTokenizer,
                   system_prompt: str, max_length: int) -> tuple[TokenizedExample | None, int]:
    messages: list[Message] = [{"role": "system", "content": system_prompt}, *example["messages"]]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not isinstance(rendered, str):
        raise ValueError("Chat template must render text.")
    spans: list[tuple[int, int]] = []
    for index in example["supervised_assistant_indices"]:
        index += 1  # Account for the inserted system message.
        start = tokenizer.apply_chat_template(messages[:index], tokenize=False, add_generation_prompt=True)
        end = tokenizer.apply_chat_template(messages[:index + 1], tokenize=False, add_generation_prompt=False)
        if not isinstance(start, str) or not isinstance(end, str) or not rendered.startswith(start) or not rendered.startswith(end):
            raise ValueError("Chat template is not prefix-stable; cannot establish assistant loss boundaries.")
        spans.append((len(start), len(end)))
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if not isinstance(encoded, Mapping):
        raise ValueError("Tokenizer must provide input IDs and character offsets.")
    ids = encoded.get("input_ids")
    offsets = encoded.get("offset_mapping")
    if not isinstance(ids, list) or not isinstance(offsets, list) or len(ids) != len(offsets):
        raise ValueError("Tokenizer returned invalid IDs or offsets; use the fast tokenizer.")
    ids = cast(list[int], ids)
    offsets = cast(list[tuple[int, int]], offsets)
    if len(ids) > max_length:
        # Dropping the full example preserves the intended final refusal; never silently truncate it.
        return None, len(ids)
    labels = [token if stop > start and any(start >= low and stop <= high for low, high in spans) else -100
              for token, (start, stop) in zip(ids, offsets)]
    if all(label == -100 for label in labels):
        raise ValueError(f'No supervised tokens remain for {example["id"]}.')
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}, len(ids)
