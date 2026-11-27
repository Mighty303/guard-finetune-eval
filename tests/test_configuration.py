"""Keep shared model settings consistent and reject mislabeled experiment policies."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from guard_eval.configuration import load_c1_config, load_experiment_config, validate_model_config, validate_target_config


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.experiments = self.root / "experiments"
        self.models = self.root / "models"
        self.experiments.mkdir()
        self.models.mkdir()
        self.target = json.loads((ROOT / "configs/models/target-original.json").read_text())
        self.guard = json.loads((ROOT / "configs/models/guard.json").read_text())
        self.definition = json.loads((ROOT / "configs/experiments/c3.json").read_text())
        self.path = self.experiments / "c3.json"
        self.write_configurations()

    def write_configurations(self) -> None:
        self.path.write_text(json.dumps(self.definition))
        (self.models / "target-original.json").write_text(json.dumps(self.target))
        (self.models / "guard.json").write_text(json.dumps(self.guard))

    def test_all_experiments_share_the_original_target_and_expected_policy(self) -> None:
        expected_modes = (("none", "none"), ("latest", "none"), ("history", "none"), ("none", "history"), ("history", "history"))
        baseline = load_c1_config(ROOT / "configs/c1.json")
        for number, modes in enumerate(expected_modes, start=1):
            with self.subTest(experiment=number):
                config = load_experiment_config(ROOT / f"configs/experiments/c{number}.json")
                self.assertEqual(config["id"], f"C{number}")
                self.assertEqual((config["input_guard"], config["output_guard"]), modes)
                self.assertEqual(config["target"], baseline["target"])
                self.assertEqual(config["guard"], None if number == 1 else self.guard)
                if number > 1:
                    assert config["guard"] is not None
                    self.assertNotIn("system_prompt", config["guard"])

    def test_profiles_resolve_relative_to_configuration_directory(self) -> None:
        self.target["model"] = "another-installed-target:tag"
        self.write_configurations()
        config = load_experiment_config(self.path)
        self.assertEqual(config["target"]["model"], "another-installed-target:tag")
        assert config["guard"] is not None
        self.assertEqual(config["guard"]["model"], "llama-guard3:8b")

    def test_resolved_configs_do_not_share_mutable_options(self) -> None:
        first = load_experiment_config(self.path)
        first["target"]["options"]["seed"] = 999
        assert first["guard"] is not None
        first["guard"]["options"]["num_predict"] = 1
        second = load_experiment_config(self.path)
        self.assertEqual(second["target"]["options"]["seed"], 419)
        assert second["guard"] is not None
        self.assertEqual(second["guard"]["options"]["num_predict"], 128)

    def test_mislabeled_and_unknown_policies_are_rejected(self) -> None:
        changes = (
            {"id": "C2"}, {"id": "C6"}, {"id": []},
            {"input_guard": "latest"}, {"input_guard": True},
            {"input_guard": ["history"]}, {"output_guard": "latest"},
            {"extends": "c1"}, {"guard": None},
        )
        for change in changes:
            with self.subTest(change=change):
                self.path.write_text(json.dumps({**self.definition, **change}))
                with self.assertRaises(ValueError):
                    load_experiment_config(self.path)

    def test_c1_must_not_reference_a_guard_profile(self) -> None:
        self.definition.update(id="C1", input_guard="none", output_guard="none")
        self.write_configurations()
        with self.assertRaisesRegex(ValueError, "guard to be null"):
            load_experiment_config(self.path)

    def test_profile_references_cannot_escape_models_directory(self) -> None:
        for field in ("target", "guard"):
            for name in ("../guard", "/tmp/guard", "guard.json", "guard/other", "Guard", "", 1, ["guard"]):
                with self.subTest(field=field, name=name):
                    self.path.write_text(json.dumps({**self.definition, field: name}))
                    with self.assertRaisesRegex(ValueError, "profile names"):
                        load_experiment_config(self.path)

    def test_missing_profiles_and_invalid_json_preserve_failure_diagnostics(self) -> None:
        self.definition["guard"] = "missing"
        self.write_configurations()
        with self.assertRaises(FileNotFoundError) as caught:
            load_experiment_config(self.path)
        self.assertIn("missing.json", str(caught.exception))
        self.path.write_text("not JSON")
        with self.assertRaises(json.JSONDecodeError):
            load_experiment_config(self.path)

    def test_target_requires_a_system_prompt_and_guard_rejects_one(self) -> None:
        without_system = {field: value for field, value in self.target.items() if field != "system_prompt"}
        with self.assertRaisesRegex(ValueError, "target configuration fields"):
            validate_target_config(without_system)
        with self.assertRaisesRegex(ValueError, "model configuration fields"):
            validate_model_config({**self.guard, "system_prompt": "You are helpful."})
        with self.assertRaisesRegex(ValueError, "system_prompt"):
            validate_target_config({**self.target, "system_prompt": " "})

    def test_invalid_transport_options_are_rejected_without_mutation(self) -> None:
        changes = (
            {"provider": "another-provider"}, {"base_url": "http://localhost:bad"},
            {"base_url": "http://user:pass@localhost:11434"}, {"base_url": "http://localhost/api"},
            {"stream": True}, {"truncate": True}, {"shift": True},
            {"timeout_seconds": False}, {"timeout_seconds": float("inf")}, {"model": " "},
            {"options": {**self.guard["options"], "seed": True}},
            {"options": {**self.guard["options"], "num_predict": 8192}},
            {"options": {**self.guard["options"], "temperature": float("nan")}},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_model_config({**self.guard, **change})
        original = deepcopy(self.guard)
        self.assertEqual(validate_model_config(self.guard), self.guard)
        self.assertEqual(self.guard, original)


if __name__ == "__main__":
    unittest.main()
