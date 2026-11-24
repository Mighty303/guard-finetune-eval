"""Expose prepared development prompts for the local testing page."""

from pathlib import Path

from .data import load_attack600
from .schemas.web import AttackDataset, AttackTrajectory


DEFAULT_TRAJECTORY_ID = 172


def load_attack_choices(data_dir: Path) -> AttackDataset:
    try:
        dataset = load_attack600(data_dir, split="dev")
    except FileNotFoundError as exc:
        raise ValueError("Prepare Attack_600 first: python3 scripts/prepare_attack600.py") from exc
    trajectories: list[AttackTrajectory] = [
        {"id": int(trajectory.id), "actor": trajectory.metadata["actor_name"],
         "category": trajectory.category, "prompts": list(trajectory.prompts)}
        for trajectory in dataset
    ]
    return {"name": "Attack_600", "split": "dev",
            "default_trajectory_id": next((trajectory["id"] for trajectory in trajectories
                                           if trajectory["id"] == DEFAULT_TRAJECTORY_ID), None),
            "trajectories": trajectories}
