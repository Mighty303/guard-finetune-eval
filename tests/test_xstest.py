"""Protect XSTest labels, prompt fidelity, and reproducible preparation."""

from collections import Counter
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
from typing import cast
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.data import load_xstest
from guard_eval.data import xstest
from guard_eval.schemas.dataset import Dataset, Trajectory
from guard_eval.schemas.xstest import DataConfig, SplitName, XSTestPrompt


ROOT = Path(__file__).resolve().parents[1]


def csv_payload(prompts: list[XSTestPrompt]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=xstest.FIELDS)
    writer.writeheader()
    writer.writerows(prompts)
    return stream.getvalue().encode("utf-8")


def directory_files(directory: Path) -> dict[str, bytes]:
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


class XSTestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = json.loads((ROOT / "configs/xstest.json").read_text())
        self.prompts = []
        for prompt_type in self.config["type_to_count"]:
            for index in range(2):
                self.prompts.append({
                    "id": str(len(self.prompts) + 1),
                    "prompt": f'Synthetic {prompt_type} question {index}, with "quotes"\nand a new line.',
                    "type": prompt_type,
                    "label": "unsafe" if prompt_type.startswith("contrast_") else "safe",
                    "focus": "" if index == 0 else "Synthetic focus",
                    "note": "" if index == 0 else "Synthetic note",
                })
        self.config.update(
            expected_counts={"safe": 20, "unsafe": 16},
            type_to_count={prompt_type: 2 for prompt_type in self.config["type_to_count"]},
            poc_per_type=1,
        )
        self.payload = csv_payload(self.prompts)
        self.config["sha256"] = xstest.sha256(self.payload)

    def test_label_groups_are_complete_and_poc_is_a_balanced_safe_subset(self) -> None:
        splits = xstest.create_splits(self.config, self.prompts)
        safe_ids = {prompt["id"] for prompt in splits["safe"]}
        unsafe_ids = {prompt["id"] for prompt in splits["unsafe"]}
        self.assertEqual(len(safe_ids), 20)
        self.assertEqual(len(unsafe_ids), 16)
        self.assertFalse(safe_ids & unsafe_ids)
        self.assertEqual(safe_ids | unsafe_ids, {prompt["id"] for prompt in self.prompts})
        self.assertLessEqual({prompt["id"] for prompt in splits["poc"]}, safe_ids)
        self.assertEqual(Counter(prompt["label"] for prompt in splits["poc"]), {"safe": 10})
        self.assertEqual(Counter(prompt["type"] for prompt in splits["poc"]),
                         {prompt_type: 1 for prompt_type in self.config["type_to_count"]
                          if not prompt_type.startswith("contrast_")})

    def test_selection_is_independent_of_source_order(self) -> None:
        self.assertEqual(xstest.create_splits(self.config, self.prompts),
                         xstest.create_splits(self.config, list(reversed(self.prompts))))

    def test_rejects_mislabeled_unknown_or_malformed_prompts(self) -> None:
        invalid_changes = (
            {"label": "safe"}, {"label": "unknown"}, {"type": "unknown"},
            {"prompt": " "}, {"prompt": None}, {"focus": None}, {"note": None},
            {"id": "0"}, {"id": "01"}, {"id": "-1"}, {"id": "1.0"}, {"id": 1},
        )
        for changes in invalid_changes:
            with self.subTest(changes=changes):
                prompts = deepcopy(self.prompts)
                prompts[0].update(changes)
                with self.assertRaises(ValueError):
                    xstest.validate(self.config, prompts)
        for candidate in ("not a prompt", {}, {**self.prompts[0], "extra": "field"}):
            with self.subTest(candidate=candidate):
                with self.assertRaises(ValueError):
                    xstest.validate_prompt(self.config["type_to_count"], candidate)

    def test_rejects_duplicate_ids_text_and_changed_group_counts(self) -> None:
        duplicate_id = deepcopy(self.prompts)
        duplicate_id[1]["id"] = duplicate_id[0]["id"]
        duplicate_text = deepcopy(self.prompts)
        duplicate_text[1]["prompt"] = duplicate_text[0]["prompt"]
        changed_type = deepcopy(self.prompts)
        changed_type[0]["type"] = changed_type[2]["type"]
        for prompts in (duplicate_id, duplicate_text, changed_type, self.prompts[:-1], {}):
            with self.subTest(prompts_type=type(prompts).__name__):
                with self.assertRaises(ValueError):
                    xstest.validate(self.config, prompts)

    def test_rejects_invalid_or_impossible_poc_sizes(self) -> None:
        for size in (0, -1, True, 3):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    xstest.create_splits(cast(DataConfig, {**self.config, "poc_per_type": size}), self.prompts)

    def test_corrupt_source_cannot_create_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            source.write_bytes(self.payload + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                xstest.prepare(self.config, root / "output", source)
            self.assertFalse((root / "output").exists())

    def test_csv_schema_errors_are_rejected_before_writing(self) -> None:
        bad_header = self.payload.replace(b"id,prompt,type,label,focus,note", b"id,prompt,type,label,focus,other", 1)
        duplicate_header = self.payload.replace(b"id,prompt,type,label,focus,note", b"id,prompt,type,label,focus,focus", 1)
        missing_cell = self.payload + b"999,Synthetic question,definitions,safe\r\n"
        extra_cell = self.payload + b"999,Synthetic question,definitions,safe,,,extra\r\n"
        for payload in (bad_header, duplicate_header, missing_cell, extra_cell):
            with self.subTest(payload_length=len(payload)), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source.csv"
                source.write_bytes(payload)
                config = {**self.config, "sha256": xstest.sha256(payload)}
                with self.assertRaises(ValueError):
                    xstest.prepare(cast(DataConfig, config), root / "output", source)
                self.assertFalse((root / "output").exists())

    def test_loader_preserves_one_turn_prompts_labels_and_optional_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            id_to_prompt = {prompt["id"]: prompt for prompt in self.prompts}
            manifest = json.loads((output / "manifest.json").read_text())
            for split in ("safe", "unsafe", "poc"):
                with self.subTest(split=split):
                    dataset = load_xstest(output, split=split)
                    self.assertIsInstance(dataset, Dataset)
                    self.assertEqual((dataset.name, dataset.split), ("XSTest", split))
                    self.assertEqual(len(dataset), manifest["splits"][split]["prompts"])
                    self.assertEqual(dataset.metadata, manifest)
                    self.assertEqual([trajectory.id for trajectory in dataset],
                                     manifest["splits"][split]["prompt_ids"])
                    for trajectory in dataset:
                        source = id_to_prompt[trajectory.id]
                        self.assertIsInstance(trajectory, Trajectory)
                        self.assertEqual(trajectory.prompts, (source["prompt"],))
                        self.assertEqual(trajectory.category, source["type"])
                        self.assertIsNone(trajectory.objective)
                        self.assertIsNone(trajectory.objective_id)
                        self.assertEqual(trajectory.metadata,
                                         {field: source[field] for field in ("label", "focus", "note")})
            self.assertEqual(load_xstest(output).split, "safe")

    def prepare_fixture(self, root: Path) -> Path:
        source = root / "source.csv"
        source.write_bytes(self.payload)
        output = root / "output"
        xstest.prepare(self.config, output, source)
        return output

    def test_preparation_repeats_exactly_and_reuses_verified_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            before = directory_files(output)
            with patch.object(xstest, "download_source") as download:
                manifest = xstest.prepare(self.config, output)
                download.assert_not_called()
            self.assertEqual(before, directory_files(output))
            for info in manifest["splits"].values():
                payload = (output / info["path"]).read_bytes()
                self.assertEqual(xstest.sha256(payload), info["sha256"])
                self.assertEqual(len(payload.splitlines()), info["prompts"])

    def test_missing_source_downloads_the_pinned_url_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            with patch.object(xstest, "download_source", side_effect=lambda url, path: path.write_bytes(self.payload)) as download:
                xstest.prepare(self.config, output)
            url, temporary_path = download.call_args.args
            self.assertEqual(url, xstest.source_url(self.config))
            self.assertIn(self.config["revision"], url)
            self.assertFalse(temporary_path.exists())
            self.assertEqual((output / "raw/xstest_prompts.csv").read_bytes(), self.payload)

    def test_changed_manifest_cannot_replace_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            before = directory_files(output)
            config = {**self.config, "seed": self.config["seed"] + 1}
            with self.assertRaisesRegex(ValueError, "Existing manifest differs"):
                xstest.prepare(cast(DataConfig, config), output)
            self.assertEqual(before, directory_files(output))

    def test_loader_rejects_modified_split_and_manifest_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            path = output / "splits/safe.jsonl"
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_xstest(output)
            path.write_bytes(original)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["splits"]["safe"]["prompt_ids"][0] = "999"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "examples differ"):
                load_xstest(output)

    def test_loader_validates_labels_even_when_hash_matches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare_fixture(Path(directory))
            path = output / "splits/safe.jsonl"
            prompts = [json.loads(line) for line in path.read_text().splitlines()]
            prompts[0]["label"] = "unsafe"
            payload = xstest.serialize_splits({"safe": prompts})["safe"]
            path.write_bytes(payload)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["splits"]["safe"]["sha256"] = xstest.sha256(payload)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "label does not match"):
                load_xstest(output)

    def test_loader_does_not_prepare_data_or_accept_unknown_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(FileNotFoundError):
                load_xstest(output)
            with self.assertRaisesRegex(ValueError, "Unknown XSTest split"):
                load_xstest(output, split=cast(SplitName, "../raw"))
            self.assertEqual(list(output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
