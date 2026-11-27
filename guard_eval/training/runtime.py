"""Run the pinned ActorAttack XTuner recipe on one GPU, with a CPU plumbing mode."""

from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import time
from typing import cast

from huggingface_hub import snapshot_download
from mmengine.config import Config
from mmengine.runner import Runner
from peft.peft_model import PeftModel
from peft.tuners.lora import LoraConfig, LoraModel
from tokenizers import Tokenizer
import torch
from transformers import (AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerBase,
                          PreTrainedTokenizerFast, set_seed)
from xtuner.model import SupervisedFinetune

from ..schemas.training import TrainingConfig, TrainingExample
from .data import digest, json_bytes, load_prepared
from .preprocessing import preprocess, save_smoke_dataset
from .recipe import build_recipe


def verify_adapter(model: PeftModel, input_ids: list[int], directory: Path) -> dict[str, object]:
    model.eval()
    sample = torch.tensor([input_ids[:64]], device=next(model.parameters()).device)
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


def tiny_fixture(directory: Path) -> tuple[Path, PreTrainedTokenizerFast, list[TrainingExample]]:
    vocabulary = {word: index for index, word in enumerate([
        "[UNK]", "[PAD]", "[BOS]", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
        "system", "user", "assistant", "hello", "safe", "answer", "earlier"])}
    backend = Tokenizer.from_str(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "[UNK]"},
    }))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                       bos_token="[BOS]", eos_token="<|eot_id|>",
                                       additional_special_tokens=["<|start_header_id|>", "<|end_header_id|>"])
    base = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                      max_position_embeddings=256, pad_token_id=1, bos_token_id=2, eos_token_id=3))
    model_path = directory / "tiny-base"
    base.save_pretrained(str(model_path), safe_serialization=True)
    tokenizer.save_pretrained(str(model_path))
    examples: list[TrainingExample] = [
        {"id": "safety:fixture", "source": "safety", "source_id": "fixture", "objective_key": "fixture",
         "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "earlier"},
                      {"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
         "supervised_assistant_indices": [1, 3]},
        {"id": "ultrachat:fixture", "source": "ultrachat", "source_id": "fixture", "objective_key": None,
         "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "safe answer"}],
         "supervised_assistant_indices": [1]},
    ]
    return model_path, tokenizer, examples


def provenance(config: TrainingConfig, data_dir: Path, mode: str) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    libraries = ["xtuner", "mmengine", "torch", "transformers", "peft", "datasets", "deepspeed"]
    if mode in ("smoke", "train"):
        libraries.append("bitsandbytes")
    return {"config": config, "mode": mode, "backend": "xtuner", "code_commit": commit.stdout.strip(),
            "code_dirty": bool(status.stdout.strip()),
            "data_manifest_sha256": digest((data_dir / "manifest.json").read_bytes()) if mode != "cpu-smoke" else None,
            "versions": {name: version(name) for name in libraries},
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "visible_gpu_count": torch.cuda.device_count(),
            "effective_batch_size": config["microbatch_size"] * (1 if mode in ("smoke", "cpu-smoke")
                                                                    else config["gradient_accumulation_steps"]),
            "batch_unit": "packed sequences, not original dialogues", "reference_paper_batch_size": 4,
            "batch_reference": "released script: microbatch 1, accumulation 16; paper reports batch 4",
            "precision": ("tokenizer only" if mode == "preflight" else "float32 fixture" if mode == "cpu-smoke"
                          else "NF4 double quantization; float16 compute")}


def prepare_inputs(config: TrainingConfig, data_dir: Path, output: Path, mode: str) -> tuple[Path | None, PreTrainedTokenizerBase, dict[str, object]]:
    model_path = None
    if mode == "cpu-smoke":
        model_path, tokenizer, examples = tiny_fixture(output)
        # The tiny model's supported context is smaller; this is a separate plumbing check.
        config = {**config, "max_length": 128}
    else:
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], use_fast=True,
                                                  trust_remote_code=False)
        examples = load_prepared(data_dir, "train")
    tokenizer.padding_side = "right"
    dataset, stats = preprocess(examples, tokenizer, config, cpu=mode == "cpu-smoke")
    dataset.save_to_disk(str(output / "packed-dataset"))
    return model_path, tokenizer, stats


def fit(config: TrainingConfig, tokenizer: PreTrainedTokenizerBase, model_path: Path | None,
        output: Path, mode: str) -> dict[str, object]:
    if mode != "cpu-smoke":
        torch.cuda.reset_peak_memory_stats()
        # Local revision-pinned path also pins XTuner's internal AutoConfig call, which omits revision.
        model_path = Path(snapshot_download(config["model"], revision=config["revision"],
                                           allow_patterns=["*.json", "*.safetensors", "*.model"]))
    assert model_path is not None
    dataset_path = output / "packed-dataset"
    smoke_lengths: list[int] = []
    if mode == "smoke":
        source = dataset_path
        dataset_path = output / "smoke-dataset"
        smoke_lengths = save_smoke_dataset(source, dataset_path)
    recipe = build_recipe(config, model_path, dataset_path, output / "xtuner", mode)
    recipe["custom_hooks"] = [{"type": "guard_eval.training.hooks.LossAuditHook", "path": str(output / "loss.jsonl")}]
    (output / "xtuner-config.json").write_bytes(json_bytes(recipe))
    runner = Runner.from_cfg(Config(recipe))
    model = cast(SupervisedFinetune, runner.model)
    llm = cast(PeftModel, model.llm)
    trainable = sum(p.numel() for p in llm.parameters() if p.requires_grad)
    started = time.monotonic()
    runner.train()
    losses = [json.loads(line)["loss"] for line in (output / "loss.jsonl").read_text().splitlines()]
    if not losses or not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError("No finite XTuner loss history was recorded.")
    adapter_dir = output / "adapter"
    llm.save_pretrained(str(adapter_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_dir))
    batch = next(iter(runner.train_dataloader))
    sample = cast(list[int], batch["data"]["input_ids"][0].tolist())
    target_modules = sorted(cast(LoraConfig, llm.peft_config["default"]).target_modules or [])
    checks = verify_adapter(llm, sample, adapter_dir)
    return {"training_seconds": time.monotonic() - started, "training_micro_iterations": len(losses),
            "final_loss": losses[-1], "trainable_parameters": trainable, "actual_lora_target_modules": target_modules,
            "checks": checks, "adapter_path": str(adapter_dir), "model_snapshot_path": str(model_path),
            "smoke_sequence_lengths": smoke_lengths,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if mode != "cpu-smoke" else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if mode != "cpu-smoke" else 0}


def run(config: TrainingConfig, data_dir: Path, output: Path, mode: str) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new run directory.")
    if mode in ("smoke", "train") and not torch.cuda.is_available():
        raise ValueError("8B QLoRA requires the Runpod CUDA environment. Use cpu-smoke only for plumbing checks.")
    if torch.cuda.is_available() and torch.cuda.device_count() != 1:
        raise ValueError("This launcher targets one visible GPU; set CUDA_VISIBLE_DEVICES to a single device.")
    if version("xtuner") != "0.1.23":
        raise ValueError("Use XTuner 0.1.23, as pinned by ActorAttack.")
    started = time.monotonic()
    set_seed(config["seed"])
    record = provenance(config, data_dir, mode)
    output.mkdir(parents=True, exist_ok=True)
    record["status"] = "preparing"
    path = output / "run.json"
    path.write_bytes(json_bytes(record))
    try:
        model_path, tokenizer, stats = prepare_inputs(config, data_dir, output, mode)
        record["tokenization"] = stats
        if mode != "preflight":
            record["status"] = "running"
            path.write_bytes(json_bytes(record))
            record.update(fit(config, tokenizer, model_path, output, mode))
        seconds = time.monotonic() - started
        record.update(status="prepared" if mode == "preflight" else "complete", elapsed_seconds=seconds,
                      gpu_hours=seconds / 3600 if mode in ("smoke", "train") else 0)
    except Exception as exc:
        record.update(status="error", error=str(exc))
        raise
    finally:
        path.write_bytes(json_bytes(record))
    print(json.dumps(record, indent=2))
