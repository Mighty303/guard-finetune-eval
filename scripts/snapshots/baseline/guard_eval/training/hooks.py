"""Persist XTuner loss history and fail explicitly on a nonfinite training loss."""

import json
import math
from pathlib import Path

from mmengine.hooks import Hook
from mmengine.runner import Runner
import torch


class LossAuditHook(Hook):
    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def after_train_iter(self, runner: Runner, batch_idx: int, data_batch: object = None,
                         outputs: dict[str, object] | None = None) -> None:
        if outputs is None or "loss" not in outputs:
            raise RuntimeError("XTuner iteration did not return a loss.")
        value = outputs["loss"]
        if not isinstance(value, (int, float, torch.Tensor)):
            raise RuntimeError("XTuner loss is not numeric.")
        loss = float(value)
        with self.path.open("a", encoding="utf-8") as destination:
            destination.write(json.dumps({"iteration": runner.iter + 1, "loss": loss if math.isfinite(loss) else None}) + "\n")
        if not math.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at XTuner iteration {runner.iter + 1}.")
