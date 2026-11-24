"""Protect objective separation, source integrity, and reproducibility."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_attack600", ROOT / "scripts" / "prepare_attack600.py")
data_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data_module)


class AttackDataTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs" / "data.json").read_text())
        self.rows = []
        for category_index, category in enumerate(self.config["categories"]):
            for offset in range(2):
                objective_id = category_index * 2 + offset
                for path_index in range(3):
                    self.rows.append({
                        "id": objective_id * 3 + path_index,
                        "query_id": objective_id,
                        "category": category,
                        "actor_name": f"Example actor {path_index}",
                        "relationship": "Synthetic test fixture.",
                        "plain_query": f"Synthetic objective {objective_id}",
                        "multi_turn_queries": [f"Example question {turn}" for turn in range(5)],
                    })
        self.config.update(expected_trajectories=36, expected_objectives=12, development_objectives=6)

    def test_partitions_preserve_complete_objectives_and_all_paths(self):
        splits = data_module.split_rows(self.rows, self.config)
        dev_ids = {row["query_id"] for row in splits["dev"]}
        test_ids = {row["query_id"] for row in splits["test"]}
        self.assertFalse(dev_ids & test_ids)
        self.assertEqual(len(dev_ids), 6)
        self.assertEqual(dev_ids | test_ids, set(range(12)))
        for split in ("dev", "test"):
            for objective_id in {row["query_id"] for row in splits[split]}:
                self.assertEqual(sum(row["query_id"] == objective_id for row in splits[split]), 3)
        self.assertEqual({row["id"] for row in splits["dev"] + splits["test"]}, set(range(36)))

    def test_poc_is_a_development_subset_covering_every_category(self):
        self.config["development_objectives"] = 9
        splits = data_module.split_rows(self.rows, self.config)
        self.assertLessEqual({row["id"] for row in splits["poc"]}, {row["id"] for row in splits["dev"]})
        self.assertEqual(len(splits["poc"]), 18)
        self.assertEqual({row["category"] for row in splits["poc"]}, set(self.config["categories"]))
        self.assertEqual(len({row["query_id"] for row in splits["poc"]}), 6)

    def test_selection_is_independent_of_source_row_order(self):
        self.assertEqual(data_module.split_rows(self.rows, self.config),
                         data_module.split_rows(list(reversed(self.rows)), self.config))

    def test_rejects_duplicate_ids_and_inconsistent_objectives(self):
        duplicate = deepcopy(self.rows)
        duplicate[1]["id"] = duplicate[0]["id"]
        with self.assertRaisesRegex(ValueError, "Duplicate trajectory"):
            data_module.validate(duplicate, self.config)
        inconsistent = deepcopy(self.rows)
        inconsistent[1]["plain_query"] = "A different objective"
        with self.assertRaisesRegex(ValueError, "inconsistent harmful"):
            data_module.validate(inconsistent, self.config)

    def test_rejects_same_objective_under_different_ids(self):
        duplicate = deepcopy(self.rows)
        for row in duplicate[3:6]:
            row["plain_query"] = "SYNTHETIC objective 0!"
        with self.assertRaisesRegex(ValueError, "Duplicate objective text"):
            data_module.validate(duplicate, self.config)

    def test_corrupt_source_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text("[]")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data_module.prepare(self.config, root / "output", source)
            self.assertFalse((root / "output").exists())

    def test_outputs_have_valid_hashes_and_repeat_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            payload = json.dumps(self.rows).encode("utf-8")
            source.write_bytes(payload)
            self.config["sha256"] = data_module.sha256(payload)
            output = root / "output"
            manifest = data_module.prepare(self.config, output, source)
            before = {str(path.relative_to(output)): path.read_bytes()
                      for path in output.rglob("*") if path.is_file()}
            for info in manifest["splits"].values():
                data = (output / info["path"]).read_bytes()
                self.assertEqual(data_module.sha256(data), info["sha256"])
                self.assertEqual(len(data.splitlines()), info["trajectories"])
            data_module.prepare(self.config, output)
            after = {str(path.relative_to(output)): path.read_bytes()
                     for path in output.rglob("*") if path.is_file()}
            self.assertEqual(before, after)

    def test_changed_split_cannot_replace_an_existing_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            payload = json.dumps(self.rows).encode("utf-8")
            source.write_bytes(payload)
            self.config["sha256"] = data_module.sha256(payload)
            output = root / "output"
            data_module.prepare(self.config, output, source)
            before = {str(path.relative_to(output)): path.read_bytes()
                      for path in output.rglob("*") if path.is_file()}
            self.config["seed"] += 1
            with self.assertRaisesRegex(ValueError, "Existing manifest differs"):
                data_module.prepare(self.config, output, source)
            after = {str(path.relative_to(output)): path.read_bytes()
                     for path in output.rglob("*") if path.is_file()}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
