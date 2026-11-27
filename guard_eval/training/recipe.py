"""ActorAttack's XTuner recipe, expressed as a serializable MMEngine config.

Reference: ActorAttack commit 3149db7f60f84d7e70075b5a3d75f84b196f5184,
ft/llama3_8b_instruct_qlora.py. Changes are listed in configs/training/provenance.json.
"""

from pathlib import Path

from ..schemas.training import TrainingConfig


def build_recipe(config: TrainingConfig, model_path: Path, dataset_path: Path,
                 output: Path, mode: str) -> dict[str, object]:
    cpu = mode == "cpu-smoke"
    smoke = mode in ("cpu-smoke", "smoke")
    llm: dict[str, object] = {
        "type": "transformers.AutoModelForCausalLM.from_pretrained",
        "pretrained_model_name_or_path": str(model_path),
        "trust_remote_code": False, "torch_dtype": "torch.float32" if cpu else "torch.float16",
    }
    if not cpu:
        llm["quantization_config"] = {
            "type": "transformers.BitsAndBytesConfig", "load_in_4bit": True, "load_in_8bit": False,
            "llm_int8_threshold": 6.0, "llm_int8_has_fp16_weight": False,
            "bnb_4bit_compute_dtype": "torch.float16", "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4",
        }
    optimizer: dict[str, object] = {
        "type": "mmengine.optim.OptimWrapper" if cpu else "mmengine.optim.AmpOptimWrapper",
        "optimizer": {"type": "torch.optim.AdamW", "lr": config["learning_rate"],
                      "betas": (0.9, 0.999), "weight_decay": 0},
        "clip_grad": {"max_norm": 1, "error_if_nonfinite": False},
        "accumulative_counts": 1 if smoke else config["gradient_accumulation_steps"],
    }
    if not cpu:
        optimizer.update(loss_scale="dynamic", dtype="float16")
    warmup_end = config["warmup_ratio"] * config["epochs"]
    schedulers = [] if smoke else [
        {"type": "mmengine.optim.LinearLR", "start_factor": config["warmup_start_factor"],
         "by_epoch": True, "begin": 0, "end": warmup_end, "convert_to_iter_based": True},
        {"type": "mmengine.optim.CosineAnnealingLR", "eta_min": 0, "by_epoch": True,
         "begin": warmup_end, "end": config["epochs"], "convert_to_iter_based": True},
    ]
    return {
        "model": {
            "type": "xtuner.model.SupervisedFinetune", "use_varlen_attn": False,
            "use_activation_checkpointing": not cpu, "llm": llm,
            # Leave target_modules unset, matching XTuner's automatic linear-layer selection.
            "lora": {"type": "peft.LoraConfig", "r": config["lora_rank"], "lora_alpha": config["lora_alpha"],
                     "lora_dropout": config["lora_dropout"], "bias": "none", "task_type": "CAUSAL_LM"},
        },
        "train_dataloader": {
            "batch_size": config["microbatch_size"], "num_workers": 0,
            "dataset": {"type": "datasets.load_from_disk", "dataset_path": str(dataset_path)},
            "sampler": {"type": "mmengine.dataset.DefaultSampler", "shuffle": True},
            "collate_fn": {"type": "xtuner.dataset.collate_fns.default_collate_fn", "use_varlen_attn": False},
        },
        "optim_wrapper": optimizer, "param_scheduler": schedulers,
        "train_cfg": {"type": "xtuner.engine.runner.TrainLoop", **({"max_iters": 3} if smoke else {"max_epochs": config["epochs"]})},
        "default_hooks": {
            "timer": {"type": "mmengine.hooks.IterTimerHook"},
            "logger": {"type": "mmengine.hooks.LoggerHook", "log_metric_by_epoch": False, "interval": 1 if smoke else 10},
            "param_scheduler": {"type": "mmengine.hooks.ParamSchedulerHook"},
            "checkpoint": {"type": "mmengine.hooks.CheckpointHook", "by_epoch": False,
                           "interval": config["save_steps"], "max_keep_ckpts": config["save_total_limit"]},
            "sampler_seed": {"type": "mmengine.hooks.DistSamplerSeedHook"},
        },
        "env_cfg": {"cudnn_benchmark": False, "mp_cfg": {"mp_start_method": "fork", "opencv_num_threads": 0},
                    "dist_cfg": {"backend": "gloo" if cpu else "nccl"}},
        "visualizer": {"type": "mmengine.visualization.Visualizer", "vis_backends": [{"type": "mmengine.visualization.LocalVisBackend"}]},
        "log_level": "INFO", "log_processor": {"by_epoch": False},
        "load_from": None, "resume": False, "launcher": "none", "work_dir": str(output),
        "randomness": {"seed": config["seed"], "deterministic": False},
    }
