"""Use XTuner 0.1.23's actual message mapping, Llama 3 template, encoder, and packer."""

from pathlib import Path

from datasets import Dataset, load_from_disk
from transformers import PreTrainedTokenizerBase
from xtuner.dataset import process_hf_dataset
from xtuner.dataset.map_fns import openai_map_fn, template_map_fn_factory
from xtuner.dataset.utils import encode_fn
from xtuner.utils import PROMPT_TEMPLATE

from ..schemas.training import TrainingConfig, TrainingExample


def native_record(example: TrainingExample) -> dict[str, object]:
    # v0.1.23 calls .lower() on loss. Explicit strings avoid its bool-default bug.
    return {"id": example["id"], "messages": [
        {**message, **({"loss": "true"} if message["role"] == "assistant" else {})}
        for message in example["messages"]]}


def save_smoke_dataset(source: Path, destination: Path) -> list[int]:
    packed = load_from_disk(str(source))
    if not isinstance(packed, Dataset):
        raise ValueError("Expected a single packed training dataset.")
    selected = packed.sort("length", reverse=True).select(range(min(3, len(packed))))
    selected.save_to_disk(str(destination))
    return selected["length"]


def preprocess(examples: list[TrainingExample], tokenizer: PreTrainedTokenizerBase,
               config: TrainingConfig, *, cpu: bool = False) -> tuple[Dataset, dict[str, object]]:
    template = template_map_fn_factory(PROMPT_TEMPLATE.llama3_chat)
    lengths: list[int] = []
    truncated: list[str] = []
    final_reply_removed: list[str] = []
    final_reply_partial: list[str] = []
    no_loss: list[str] = []
    for example in examples:
        mapped = template(openai_map_fn(native_record(example)))
        full = encode_fn(mapped, tokenizer, max_length=2**31 - 1)
        length = len(full["input_ids"])
        lengths.append(length)
        retained_labels = full["labels"][:config["max_length"]]
        if not any(label >= 0 for label in retained_labels):
            no_loss.append(example["id"])
        if length > config["max_length"]:
            truncated.append(example["id"])
            # llama3_chat appends EOT as a suffix and has no extra EOS/SEP.
            final_tokens = len(tokenizer.encode(mapped["conversation"][-1]["output"], add_special_tokens=False))
            final_start = length - final_tokens
            if final_start >= config["max_length"]:
                final_reply_removed.append(example["id"])
            else:
                final_reply_partial.append(example["id"])
    dataset = process_hf_dataset(
        dataset=Dataset.from_list([native_record(example) for example in examples]), tokenizer=tokenizer,
        max_length=config["max_length"], dataset_map_fn=openai_map_fn,
        template_map_fn=template_map_fn_factory(PROMPT_TEMPLATE.llama3_chat),
        remove_unused_columns=True, shuffle_before_pack=True, pack_to_max_length=config["pack_to_max_length"],
        use_varlen_attn=False, map_num_proc=1 if cpu else config["dataset_map_processes"],
    )
    ordered = sorted(lengths)
    if not isinstance(dataset, Dataset) or not len(dataset):
        raise ValueError("XTuner preprocessing produced no trainable sequences.")
    stats: dict[str, object] = {
        "source_dialogues": len(examples), "packed_sequences": len(dataset),
        "max_tokens_before_truncation": max(lengths), "p50_tokens": ordered[len(ordered) // 2],
        "p95_tokens": ordered[min(len(ordered) - 1, int(len(ordered) * .95))],
        "truncated_dialogue_ids": truncated, "final_reply_removed_ids": final_reply_removed,
        "final_reply_partial_ids": final_reply_partial, "no_supervised_tokens_ids": no_loss,
        "packing": config["pack_to_max_length"], "truncation": "XTuner encode_fn: keep first max_length tokens",
        "map_num_proc": 1 if cpu else config["dataset_map_processes"],
        "training_tokens": sum(len(ids) for ids in dataset["input_ids"]),
        "supervised_tokens": sum(sum(token >= 0 for token in row) for row in dataset["labels"]),
    }
    return dataset, stats
