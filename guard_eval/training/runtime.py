"""Single-GPU QLoRA training and a separate CPU-only plumbing check."""

from dataclasses import dataclass
import gc
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import time
from typing import cast

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from peft.tuners.lora import LoraModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerBase, PreTrainedTokenizerFast,
                          Trainer, TrainingArguments, set_seed)

from ..schemas.training import TokenizedExample, TrainingConfig, TrainingExample
from .data import digest, json_bytes, load_prepared
from .tokenization import ChatTokenizer, encode_example


class TrainingDataset(Dataset[TokenizedExample]):
    def __init__(self, rows: list[TokenizedExample]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> TokenizedExample:
        return self.rows[index]


class Collator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, rows: list[TokenizedExample]) -> dict[str, torch.Tensor]:
        length = max(len(row["input_ids"]) for row in rows)
        return {key: torch.tensor([row[key] + [padding] * (length - len(row[key])) for row in rows])
                for key, padding in (("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100))}


def tokenize_split(examples: list[TrainingExample], tokenizer: ChatTokenizer,
                   config: TrainingConfig) -> tuple[list[TokenizedExample], dict[str, object]]:
    result: list[TokenizedExample] = []
    dropped: list[str] = []
    lengths: list[int] = []
    source_counts = {"safety": 0, "ultrachat": 0}
    for example in examples:
        encoded, length = encode_example(example, tokenizer, config["system_prompt"], config["max_length"])
        lengths.append(length)
        if encoded is None:
            dropped.append(example["id"])
        else:
            result.append(encoded)
            source_counts[example["source"]] += 1
    if not result or not all(source_counts.values()):
        raise ValueError("Tokenization must retain both safety and general examples.")
    ordered = sorted(lengths)
    stats: dict[str, object] = {
        "examples_before": len(examples), "examples_retained": len(result), "dropped_overlength_ids": dropped,
        "retained_by_source": source_counts, "max_tokens": max(lengths),
        "p50_tokens": ordered[len(ordered) // 2], "p95_tokens": ordered[min(len(ordered) - 1, int(len(ordered) * .95))],
        "retained_tokens": sum(len(row["input_ids"]) for row in result),
        "supervised_tokens": sum(sum(label != -100 for label in row["labels"]) for row in result),
        "truncation": "none; overlength examples dropped in full", "packing": False,
    }
    return result, stats


def lora_config(config: TrainingConfig) -> LoraConfig:
    return LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
                      target_modules=config["target_modules"], bias="none", task_type="CAUSAL_LM")


def training_arguments(output: Path, config: TrainingConfig, mode: str) -> TrainingArguments:
    smoke = mode != "train"
    return TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if smoke else config["gradient_accumulation_steps"],
        num_train_epochs=config["epochs"], max_steps=3 if smoke else -1,
        learning_rate=config["learning_rate"], warmup_ratio=0.03, lr_scheduler_type="cosine",
        weight_decay=0, max_grad_norm=1, optim="adamw_torch", fp16=mode != "cpu-smoke",
        use_cpu=mode == "cpu-smoke", gradient_checkpointing=mode != "cpu-smoke",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if smoke else "epoch", save_strategy="no" if smoke else "epoch",
        logging_steps=1 if smoke else 10, logging_nan_inf_filter=False,
        report_to="none", seed=config["seed"], data_seed=config["seed"],
        dataloader_num_workers=0, dataloader_pin_memory=mode != "cpu-smoke", remove_unused_columns=False,
        save_total_limit=config["epochs"],
    )


def verify_adapter(model: PeftModel, example: TokenizedExample, directory: Path) -> dict[str, object]:
    """Check learned logits differ and the saved adapter reproduces them on the same base."""
    model.eval()
    sample = torch.tensor([example["input_ids"][:64]], device=next(model.parameters()).device)
    with torch.no_grad():
        expected = model(input_ids=sample).logits.detach().float().cpu()
        with model.disable_adapter():
            base_logits = model(input_ids=sample).logits.detach().float().cpu()
    delta = float((expected - base_logits).abs().max().item())
    if not math.isfinite(delta) or delta == 0:
        raise RuntimeError("Training did not produce a measurable adapter effect.")
    base = cast(LoraModel, model.base_model).unload()
    reloaded = PeftModel.from_pretrained(base, str(directory), is_trainable=False)
    reloaded.eval()
    with torch.no_grad():
        actual = reloaded(input_ids=sample).logits.detach().float().cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    return {"adapter_logit_max_change": delta, "save_reload_logits_match": True}


def tiny_fixture(config: TrainingConfig) -> tuple[PeftModel, PreTrainedTokenizerFast, list[TrainingExample]]:
    """Random tiny Llama and synthetic data; never downloads or fine-tunes the real target."""
    vocabulary = {"[UNK]": 0, "[PAD]": 1, "[BOS]": 2, "[EOT]": 3, "system": 4,
                  "user": 5, "assistant": 6, "hello": 7, "safe": 8, "answer": 9, "earlier": 10}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                       bos_token="[BOS]", eos_token="[EOT]")
    tokenizer.chat_template = ("{{ bos_token }}{% for message in messages %}{{ message['role'] + ' ' + message['content'] + eos_token }}"
                               "{% endfor %}{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}")
    base = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                      max_position_embeddings=256, pad_token_id=1, bos_token_id=2, eos_token_id=3))
    examples: list[TrainingExample] = [
        {"id": "safety:fixture", "source": "safety", "source_id": "fixture", "objective_key": "fixture",
         "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "earlier"},
                      {"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
         "supervised_assistant_indices": [3]},
        {"id": "ultrachat:fixture", "source": "ultrachat", "source_id": "fixture", "objective_key": None,
         "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
         "supervised_assistant_indices": [1]},
    ]
    return cast(PeftModel, get_peft_model(base, lora_config(config))), tokenizer, examples


def provenance(config: TrainingConfig, data_dir: Path, mode: str) -> dict[str, object]:
    manifest = data_dir / "manifest.json"
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    libraries = ["torch", "transformers", "peft", "accelerate"]
    if mode in ("smoke", "train"):
        libraries.append("bitsandbytes")
    return {"config": config, "mode": mode, "code_commit": commit.stdout.strip(),
            "code_dirty": bool(status.stdout.strip()),
            "data_manifest_sha256": digest(manifest.read_bytes()) if mode != "cpu-smoke" else None,
            "versions": {name: version(name) for name in libraries},
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "precision": ("tokenizer only" if mode == "preflight" else "float32 fixture" if mode == "cpu-smoke"
                          else "NF4 double quantization; float16 compute"),
            "effective_batch_size": 1 if mode != "train" else config["gradient_accumulation_steps"]}


@dataclass
class PreparedRun:
    model: PeftModel | None
    tokenizer: PreTrainedTokenizerBase
    train: list[TokenizedExample]
    validation: list[TokenizedExample]
    stats: dict[str, object]


def prepare_inputs(config: TrainingConfig, data_dir: Path, mode: str) -> PreparedRun:
    model: PeftModel | None = None
    if mode == "cpu-smoke":
        model, tokenizer, train_examples = tiny_fixture(config)
        validation_examples = train_examples
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], use_fast=True,
                                                  trust_remote_code=False)
        train_examples = load_prepared(data_dir, "train")
        validation_examples = load_prepared(data_dir, "validation")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train, train_stats = tokenize_split(train_examples, cast(ChatTokenizer, tokenizer), config)
    validation, validation_stats = tokenize_split(validation_examples, cast(ChatTokenizer, tokenizer), config)
    if mode == "smoke":
        # Exercise the longest retained sequence and both supervision policies.
        safety_count = cast(dict[str, int], train_stats["retained_by_source"])["safety"]
        longest = max(train, key=lambda row: len(row["input_ids"]))
        train = [longest, train[0], train[safety_count]]
    return PreparedRun(model, tokenizer, train, validation, {"train": train_stats, "validation": validation_stats})


def load_quantized_model(config: TrainingConfig) -> PeftModel:
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["revision"], quantization_config=quantization,
        torch_dtype=torch.float16, device_map={"": 0}, trust_remote_code=False, attn_implementation="sdpa")
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    return cast(PeftModel, get_peft_model(base, lora_config(config)))


def fit(config: TrainingConfig, prepared: PreparedRun, output: Path, mode: str) -> dict[str, object]:
    if mode != "cpu-smoke":
        torch.cuda.reset_peak_memory_stats()
    model = prepared.model if prepared.model is not None else load_quantized_model(config)
    pad_token_id = prepared.tokenizer.pad_token_id
    if not isinstance(pad_token_id, int):
        raise ValueError("Tokenizer must define an integer padding token ID.")
    trainer = Trainer(model=model, args=training_arguments(output, config, mode),
                      train_dataset=TrainingDataset(prepared.train), eval_dataset=TrainingDataset(prepared.validation),
                      data_collator=Collator(pad_token_id), processing_class=prepared.tokenizer)
    started = time.monotonic()
    result = trainer.train()
    if not math.isfinite(result.training_loss):
        raise RuntimeError("Non-finite training loss.")
    adapter_dir = output / "adapter"
    model.save_pretrained(str(adapter_dir), safe_serialization=True)
    prepared.tokenizer.save_pretrained(str(adapter_dir))
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    checks = verify_adapter(model, prepared.train[0], adapter_dir)
    metrics = {"metrics": result.metrics, "checks": checks, "training_seconds": time.monotonic() - started,
               "trainable_parameters": trainable_parameters,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated() if mode != "cpu-smoke" else 0,
               "peak_reserved_bytes": torch.cuda.max_memory_reserved() if mode != "cpu-smoke" else 0,
               "adapter_path": str(adapter_dir)}
    del trainer, model
    gc.collect()
    return metrics


def run(config: TrainingConfig, data_dir: Path, output: Path, mode: str) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory.")
    if mode in ("smoke", "train") and not torch.cuda.is_available():
        raise ValueError("8B QLoRA requires the Runpod CUDA environment. Use cpu-smoke only for plumbing checks.")
    if torch.cuda.is_available() and torch.cuda.device_count() != 1:
        raise ValueError("This recipe targets one visible GPU; set CUDA_VISIBLE_DEVICES to a single device.")
    started = time.monotonic()
    set_seed(config["seed"])
    record = provenance(config, data_dir, mode)
    output.mkdir(parents=True, exist_ok=True)
    record["status"] = "preparing"
    path = output / "run.json"
    path.write_bytes(json_bytes(record))
    try:
        prepared = prepare_inputs(config, data_dir, mode)
        record["tokenization"] = prepared.stats
        if mode != "preflight":
            record["status"] = "running"
            path.write_bytes(json_bytes(record))
            record.update(fit(config, prepared, output, mode))
        seconds = time.monotonic() - started
        record.update(status="prepared" if mode == "preflight" else "complete", elapsed_seconds=seconds,
                      gpu_hours=seconds / 3600 if mode in ("smoke", "train") else 0)
    except Exception as exc:
        record.update(status="error", error=str(exc))
        raise
    finally:
        path.write_bytes(json_bytes(record))
    print(json.dumps(record, indent=2))
