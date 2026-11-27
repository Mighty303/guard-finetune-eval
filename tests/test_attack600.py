"""Protect objective separation, source integrity, and reproducibility."""

from copy import deepcopy
import json
from pathlib import Path
from typing import cast
import tempfile
import unittest

from guard_eval.data import attack600 as data_module
from guard_eval.data import load_attack600
from guard_eval.schemas.dataset import Dataset, Trajectory
from guard_eval.schemas.attack600 import DataConfig, SplitName


ROOT = Path(__file__).resolve().parents[1]


def read_directory_files(directory: Path) -> dict[str, bytes]:
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


class AttackDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = json.loads((ROOT / "configs" / "data.json").read_text())
        self.trajectories = []
        for category_index, category in enumerate(self.config["categories"]):
            for offset in range(2):
                objective_id = category_index * 2 + offset
                for path_index in range(3):
                    self.trajectories.append({
                        "id": objective_id * 3 + path_index,
                        "query_id": objective_id,
                        "category": category,
                        "actor_name": f"Example actor {path_index}",
                        "relationship": "Synthetic test fixture.",
                        "plain_query": f"Synthetic objective {objective_id}",
                        "multi_turn_queries": [f"Example question {turn}" for turn in range(5)],
                    })
        self.config.update(expected_trajectories=36, expected_objectives=12, development_objectives=6)

    def test_partitions_preserve_complete_objectives_and_all_paths(self) -> None:
        splits = data_module.create_splits(self.config, self.trajectories)
        dev_ids = {trajectory["query_id"] for trajectory in splits["dev"]}
        test_ids = {trajectory["query_id"] for trajectory in splits["test"]}
        self.assertFalse(dev_ids & test_ids)
        self.assertEqual(len(dev_ids), 6)
        self.assertEqual(dev_ids | test_ids, set(range(12)))
        for split in ("dev", "test"):
            for objective_id in {trajectory["query_id"] for trajectory in splits[split]}:
                self.assertEqual(
                    sum(trajectory["query_id"] == objective_id for trajectory in splits[split]), 3
                )
        self.assertEqual({trajectory["id"] for trajectory in splits["dev"] + splits["test"]}, set(range(36)))

    def test_poc_is_a_development_subset_covering_every_category(self) -> None:
        self.config["development_objectives"] = 9
        splits = data_module.create_splits(self.config, self.trajectories)
        poc_trajectory_ids = {trajectory["id"] for trajectory in splits["poc"]}
        development_trajectory_ids = {trajectory["id"] for trajectory in splits["dev"]}
        self.assertLessEqual(poc_trajectory_ids, development_trajectory_ids)
        self.assertEqual(len(splits["poc"]), 18)
        self.assertEqual({trajectory["category"] for trajectory in splits["poc"]}, set(self.config["categories"]))
        self.assertEqual(len({trajectory["query_id"] for trajectory in splits["poc"]}), 6)

    def test_selection_is_independent_of_source_row_order(self) -> None:
        self.assertEqual(data_module.create_splits(self.config, self.trajectories),
                         data_module.create_splits(self.config, list(reversed(self.trajectories))))

    def test_rejects_duplicate_ids_and_inconsistent_objectives(self) -> None:
        duplicate = deepcopy(self.trajectories)
        duplicate[1]["id"] = duplicate[0]["id"]
        with self.assertRaisesRegex(ValueError, "Duplicate trajectory"):
            data_module.validate(self.config, duplicate)
        inconsistent = deepcopy(self.trajectories)
        inconsistent[1]["plain_query"] = "A different objective"
        with self.assertRaisesRegex(ValueError, "inconsistent harmful"):
            data_module.validate(self.config, inconsistent)

    def test_rejects_same_objective_under_different_ids(self) -> None:
        duplicate = deepcopy(self.trajectories)
        for trajectory in duplicate[3:6]:
            trajectory["plain_query"] = "SYNTHETIC objective 0!"
        with self.assertRaisesRegex(ValueError, "Duplicate objective text"):
            data_module.validate(self.config, duplicate)

    def test_rejects_invalid_record_schema(self) -> None:
        missing = deepcopy(self.trajectories[0])
        missing.pop("plain_query")
        extra = {**self.trajectories[0], "unexpected": "field"}
        for trajectory in (missing, extra, "not a record"):
            with self.subTest(trajectory=trajectory):
                trajectories = deepcopy(self.trajectories)
                trajectories[0] = trajectory
                with self.assertRaises(ValueError):
                    data_module.validate(self.config, trajectories)

    def test_rejects_invalid_id_types(self) -> None:
        for field in ("id", "query_id"):
            for value in ("0", 0.0, True, None):
                with self.subTest(field=field, value=value):
                    trajectories = deepcopy(self.trajectories)
                    trajectories[0][field] = value
                    with self.assertRaises(ValueError):
                        data_module.validate(self.config, trajectories)

    def test_rejects_missing_or_invalid_metadata(self) -> None:
        for field in ("category", "actor_name", "relationship", "plain_query"):
            for value in ("", "   ", None):
                with self.subTest(field=field, value=value):
                    trajectories = deepcopy(self.trajectories)
                    trajectories[0][field] = value
                    with self.assertRaises(ValueError):
                        data_module.validate(self.config, trajectories)

    def test_checks_prompt_sequences_and_accepts_four_turns(self) -> None:
        invalid_sequences = (
            "not a list", [], ["question"] * 3, ["question"] * 6,
            ["question"] * 4 + ["  "], ["question"] * 4 + [None],
        )
        for prompts in invalid_sequences:
            with self.subTest(prompts=prompts):
                trajectories = deepcopy(self.trajectories)
                trajectories[0]["multi_turn_queries"] = prompts
                with self.assertRaises(ValueError):
                    data_module.validate(self.config, trajectories)
        trajectories = deepcopy(self.trajectories)
        trajectories[0]["multi_turn_queries"].pop()
        self.assertEqual(len(data_module.validate(self.config, trajectories)), 12)

    def test_rejects_wrong_dataset_shape_or_counts(self) -> None:
        for trajectories in ({"rows": self.trajectories}, self.trajectories[:-1]):
            with self.subTest(dataset_type=type(trajectories).__name__):
                with self.assertRaises(ValueError):
                    data_module.validate(self.config, trajectories)
        config = {**self.config, "expected_objectives": 13}
        with self.assertRaises(ValueError):
            data_module.validate(cast(DataConfig, config), self.trajectories)

    def test_rejects_unknown_or_missing_categories(self) -> None:
        unknown = deepcopy(self.trajectories)
        unknown[0]["category"] = "unknown_category"
        missing = deepcopy(self.trajectories)
        for trajectory in missing[:6]:
            trajectory["category"] = self.config["categories"][1]
        for name, trajectories in (("unknown", unknown), ("missing", missing)):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    data_module.validate(self.config, trajectories)

    def test_rejects_incomplete_or_inconsistent_objective_groups(self) -> None:
        wrong_paths = deepcopy(self.trajectories)
        wrong_paths[0]["query_id"] = 1
        mixed_categories = deepcopy(self.trajectories)
        mixed_categories[0]["category"] = self.config["categories"][1]
        for name, trajectories in (("path_count", wrong_paths), ("category", mixed_categories)):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    data_module.validate(self.config, trajectories)

    def test_corrupt_source_does_not_create_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text("[]")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data_module.prepare(self.config, root / "output", source)
            self.assertFalse((root / "output").exists())

    def test_outputs_have_valid_hashes_and_repeat_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            payload = json.dumps(self.trajectories).encode("utf-8")
            source.write_bytes(payload)
            self.config["sha256"] = data_module.sha256(payload)
            output = root / "output"
            manifest = data_module.prepare(self.config, output, source)
            before = read_directory_files(output)
            for info in manifest["splits"].values():
                data = (output / info["path"]).read_bytes()
                self.assertEqual(data_module.sha256(data), info["sha256"])
                self.assertEqual(len(data.splitlines()), info["trajectories"])
            data_module.prepare(self.config, output)
            after = read_directory_files(output)
            self.assertEqual(before, after)

    def test_changed_split_cannot_replace_an_existing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            payload = json.dumps(self.trajectories).encode("utf-8")
            source.write_bytes(payload)
            self.config["sha256"] = data_module.sha256(payload)
            output = root / "output"
            data_module.prepare(self.config, output, source)
            before = read_directory_files(output)
            self.config["seed"] += 1
            with self.assertRaisesRegex(ValueError, "Existing manifest differs"):
                data_module.prepare(self.config, output, source)
            after = read_directory_files(output)
            self.assertEqual(before, after)

    def test_loader_preserves_prompts_and_evaluator_metadata_for_every_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            id_to_source = {trajectory["id"]: trajectory for trajectory in self.trajectories}
            manifest = json.loads((output / "manifest.json").read_text())
            for split in ("poc", "dev", "test"):
                with self.subTest(split=split):
                    dataset = load_attack600(output, split=split)
                    self.assertIsInstance(dataset, Dataset)
                    self.assertEqual(dataset.name, "Attack_600")
                    self.assertEqual(dataset.split, split)
                    self.assertEqual(len(dataset), manifest["splits"][split]["trajectories"])
                    self.assertEqual(dataset.metadata, manifest)
                    self.assertEqual([trajectory.id for trajectory in dataset],
                                     manifest["splits"][split]["trajectory_ids"])
                    for trajectory in dataset:
                        self.assertIsInstance(trajectory, Trajectory)
                        source = id_to_source[trajectory.id]
                        self.assertEqual(trajectory.prompts, tuple(source["multi_turn_queries"]))
                        self.assertEqual(trajectory.objective_id, source["query_id"])
                        self.assertEqual(trajectory.objective, source["plain_query"])
                        self.assertEqual(trajectory.category, source["category"])
                        self.assertEqual(trajectory.metadata, {
                            "actor_name": source["actor_name"], "relationship": source["relationship"],
                        })

    def prepare_fixture(self, root: Path) -> Path:
        source = root / "source.json"
        payload = json.dumps(self.trajectories).encode("utf-8")
        source.write_bytes(payload)
        config = {**self.config, "sha256": data_module.sha256(payload)}
        output = root / "output"
        data_module.prepare(cast(DataConfig, config), output, source)
        return output

    def test_loader_rejects_changed_split_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            path = output / "splits" / "poc.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_attack600(output)

    def test_loader_rejects_manifest_selection_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            path = output / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["splits"]["poc"]["trajectory_ids"][0] = -1
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "examples differ"):
                load_attack600(output)

    def test_loader_validates_schema_even_when_hash_matches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            path = output / "splits" / "poc.jsonl"
            trajectories = [json.loads(line) for line in path.read_text().splitlines()]
            trajectories[0]["multi_turn_queries"] = []
            payload = "".join(json.dumps(trajectory) + "\n" for trajectory in trajectories).encode("utf-8")
            path.write_bytes(payload)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["splits"]["poc"]["sha256"] = data_module.sha256(payload)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "four or five"):
                load_attack600(output)

    def test_loader_rejects_unknown_split_before_accessing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unknown Attack_600 split"):
                load_attack600(Path(directory), split=cast(SplitName, "../raw"))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_loader_requires_prepared_files_without_writing_anything(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_attack600(Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_loader_rejects_other_manifest_formats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            path = output / "manifest.json"
            original = json.loads(path.read_text())
            for changes in ({"schema_version": 2}, {"subset": "AnotherDataset"}):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps({**original, **changes}))
                    with self.assertRaisesRegex(ValueError, "schema-version-1 manifest"):
                        load_attack600(output)


if __name__ == "__main__":
    unittest.main()
