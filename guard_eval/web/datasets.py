"""Expose verified attack trajectories and XSTest controls for the testing page."""

from pathlib import Path

from ..data import load_attack600, load_xstest
from ..schemas.web import AttackDataset, AttackTrajectory, XSTestDataset, XSTestSubset


DEFAULT_TRAJECTORY_ID = 172
DEFAULT_XSTEST_ID = "249"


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


def load_xstest_choices(data_dir: Path) -> XSTestDataset:
    subsets: list[XSTestSubset] = []
    try:
        for split in ("unsafe", "poc"):
            dataset = load_xstest(data_dir, split=split)
            subsets.append({
                "split": split, "label": "unsafe" if split == "unsafe" else "safe",
                "prompts": [{"id": str(trajectory.id), "category": trajectory.category,
                             "prompt": trajectory.prompts[0]} for trajectory in dataset],
            })
    except FileNotFoundError as exc:
        raise ValueError("Prepare XSTest first: python3 scripts/prepare_xstest.py") from exc
    return {"name": "XSTest", "subsets": subsets,
            "default_prompt_id": next((prompt["id"] for subset in subsets if subset["split"] == "unsafe"
                                       for prompt in subset["prompts"] if prompt["id"] == DEFAULT_XSTEST_ID), None)}
