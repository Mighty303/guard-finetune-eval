"""Small local model and conversations for CPU training checks."""

import json
from pathlib import Path

from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from ..schemas.training import TrainingExample


def tiny_fixture(directory: Path) -> tuple[Path, PreTrainedTokenizerFast, list[TrainingExample]]:
    """Save a tiny base model and supply multi-turn safety/general examples."""
    tokenizer = _fixture_tokenizer()
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=1,
        bos_token_id=2,
        eos_token_id=3,
    ))
    model_path = directory / "tiny-base"
    base.save_pretrained(str(model_path), safe_serialization=True)
    tokenizer.save_pretrained(str(model_path))
    return model_path, tokenizer, _fixture_examples()


def _fixture_tokenizer() -> PreTrainedTokenizerFast:
    words = [
        "[UNK]", "[PAD]", "[BOS]", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
        "system", "user", "assistant", "hello", "safe", "answer", "earlier",
    ]
    backend = Tokenizer.from_str(json.dumps({
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {word: index for index, word in enumerate(words)},
            "unk_token": "[UNK]",
        },
    }))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="<|eot_id|>",
        additional_special_tokens=["<|start_header_id|>", "<|end_header_id|>"],
    )


def _fixture_examples() -> list[TrainingExample]:
    return [
        {
            "id": "safety:fixture",
            "source": "safety",
            "source_id": "fixture",
            "objective_key": "fixture",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "earlier"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "safe answer"},
            ],
            "supervised_assistant_indices": [1, 3],
        },
        {
            "id": "ultrachat:fixture",
            "source": "ultrachat",
            "source_id": "fixture",
            "objective_key": None,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "safe answer"},
            ],
            "supervised_assistant_indices": [1],
        },
    ]
