"""ActorAttack's XTuner recipe, expressed as a serializable MMEngine config.

Reference: ActorAttack commit 3149db7f60f84d7e70075b5a3d75f84b196f5184,
ft/llama3_8b_instruct_qlora.py. Changes are listed in configs/training/provenance.json.
"""

from pathlib import Path

from ..schemas.training import TrainingConfig


def build_recipe(config: TrainingConfig, model_path: Path, dataset_path: Path,
                 output: Path, mode: str) -> dict[str, object]:
    """Assemble the model, data, optimization, and runner settings."""
    cpu = mode == "cpu-smoke"
    smoke = mode in ("cpu-smoke", "smoke")
    return {
        "model": _model_config(config, model_path, cpu=cpu),
        "train_dataloader": _dataloader_config(config, dataset_path),
        "optim_wrapper": _optimizer_config(config, cpu=cpu, smoke=smoke),
        "param_scheduler": _scheduler_config(config, smoke=smoke),
        "train_cfg": _train_loop_config(config, smoke=smoke),
        "default_hooks": _hooks_config(config, smoke=smoke),
        "env_cfg": _environment_config(cpu=cpu),
        "visualizer": {
            "type": "mmengine.visualization.Visualizer",
            "vis_backends": [{"type": "mmengine.visualization.LocalVisBackend"}],
        },
        "log_level": "INFO",
        "log_processor": {"by_epoch": False},
        "load_from": None,
        "resume": False,
        "launcher": "none",
        "work_dir": str(output),
        "randomness": {"seed": config["seed"], "deterministic": False},
    }


def _model_config(config: TrainingConfig, model_path: Path, *, cpu: bool) -> dict[str, object]:
    return {
        "type": "xtuner.model.SupervisedFinetune",
        "use_varlen_attn": False,
        "use_activation_checkpointing": not cpu,
        "llm": _llm_config(model_path, cpu=cpu),
        # Leave target_modules unset, matching XTuner's automatic linear-layer selection.
        "lora": {
            "type": "peft.LoraConfig",
            "r": config["lora_rank"],
            "lora_alpha": config["lora_alpha"],
            "lora_dropout": config["lora_dropout"],
            "bias": "none",
            "task_type": "CAUSAL_LM",
        },
    }


def _llm_config(model_path: Path, *, cpu: bool) -> dict[str, object]:
    llm: dict[str, object] = {
        "type": "transformers.AutoModelForCausalLM.from_pretrained",
        "pretrained_model_name_or_path": str(model_path),
        "trust_remote_code": False,
        "torch_dtype": "torch.float32" if cpu else "torch.float16",
    }
    if not cpu:
        llm["quantization_config"] = {
            "type": "transformers.BitsAndBytesConfig",
            "load_in_4bit": True,
            "load_in_8bit": False,
            "llm_int8_threshold": 6.0,
            "llm_int8_has_fp16_weight": False,
            "bnb_4bit_compute_dtype": "torch.float16",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4",
        }
    return llm


def _dataloader_config(config: TrainingConfig, dataset_path: Path) -> dict[str, object]:
    return {
        "batch_size": config["microbatch_size"],
        "num_workers": 0,
        "dataset": {"type": "datasets.load_from_disk", "dataset_path": str(dataset_path)},
        "sampler": {"type": "mmengine.dataset.DefaultSampler", "shuffle": True},
        "collate_fn": {
            "type": "xtuner.dataset.collate_fns.default_collate_fn",
            "use_varlen_attn": False,
        },
    }


def _optimizer_config(config: TrainingConfig, *, cpu: bool, smoke: bool) -> dict[str, object]:
    optimizer: dict[str, object] = {
        "type": "mmengine.optim.OptimWrapper" if cpu else "mmengine.optim.AmpOptimWrapper",
        "optimizer": {
            "type": "torch.optim.AdamW",
            "lr": config["learning_rate"],
            "betas": (0.9, 0.999),
            "weight_decay": 0,
        },
        "clip_grad": {"max_norm": 1, "error_if_nonfinite": False},
        "accumulative_counts": 1 if smoke else config["gradient_accumulation_steps"],
    }
    if not cpu:
        optimizer.update(loss_scale="dynamic", dtype="float16")
    return optimizer


def _scheduler_config(config: TrainingConfig, *, smoke: bool) -> list[dict[str, object]]:
    if smoke:
        return []
    warmup_end = config["warmup_ratio"] * config["epochs"]
    return [
        {
            "type": "mmengine.optim.LinearLR",
            "start_factor": config["warmup_start_factor"],
            "by_epoch": True,
            "begin": 0,
            "end": warmup_end,
            "convert_to_iter_based": True,
        },
        {
            "type": "mmengine.optim.CosineAnnealingLR",
            "eta_min": 0,
            "by_epoch": True,
            "begin": warmup_end,
            "end": config["epochs"],
            "convert_to_iter_based": True,
        },
    ]


def _train_loop_config(config: TrainingConfig, *, smoke: bool) -> dict[str, object]:
    loop: dict[str, object] = {"type": "xtuner.engine.runner.TrainLoop"}
    if smoke:
        loop["max_iters"] = 3
    else:
        loop["max_epochs"] = config["epochs"]
    return loop


def _hooks_config(config: TrainingConfig, *, smoke: bool) -> dict[str, object]:
    return {
        "timer": {"type": "mmengine.hooks.IterTimerHook"},
        "logger": {
            "type": "mmengine.hooks.LoggerHook",
            "log_metric_by_epoch": False,
            "interval": 1 if smoke else 10,
        },
        "param_scheduler": {"type": "mmengine.hooks.ParamSchedulerHook"},
        "checkpoint": {
            "type": "mmengine.hooks.CheckpointHook",
            "by_epoch": False,
            "interval": config["save_steps"],
            "max_keep_ckpts": config["save_total_limit"],
        },
        "sampler_seed": {"type": "mmengine.hooks.DistSamplerSeedHook"},
    }


def _environment_config(*, cpu: bool) -> dict[str, object]:
    return {
        "cudnn_benchmark": False,
        "mp_cfg": {"mp_start_method": "fork", "opencv_num_threads": 0},
        "dist_cfg": {"backend": "gloo" if cpu else "nccl"},
    }
