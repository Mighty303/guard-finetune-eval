"""Verify per-item completion across configurations and independent XSTest sets."""
import importlib.util
import io
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("publish_gpu_progress", Path(__file__).resolve().parents[1] / "scripts/publish_gpu_progress.py")
assert spec is not None and spec.loader is not None
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class GpuProgressTests(unittest.TestCase):
    def setUp(self):
        self.index = {"rows": {}}
        for offset, bucket, item in ((0, "attack600", "a"), (5, "attack600", "b"),
                                     (10, "xstest_safe", "safe"), (15, "xstest_unsafe", "unsafe")):
            for number in range(1, 6):
                self.index["rows"][str(offset + number)] = {"dataset": bucket, "item": item, "configuration": f"C{number}"}

    def test_item_requires_every_configuration_and_error_retry_does_not_double_count(self):
        statuses = {1: "complete", 2: "blocked", 3: "complete", 4: "complete", 5: "error"}
        result = publisher.summarize(self.index, statuses)[0]
        self.assertEqual((result["completed_items"], result["partial_items"], result["errors"]), (0, 1, 1))
        self.assertEqual((result["saved_evaluations"], result["completed_evaluations"]), (5, 4))
        statuses[5] = "complete"
        result = publisher.summarize(self.index, statuses)[0]
        self.assertEqual((result["completed_items"], result["partial_items"], result["errors"]), (1, 0, 0))
        self.assertEqual(result["total_items"], 2)

    def test_xstest_safe_and_unsafe_are_separate_and_guard_blocks_are_valid_finishes(self):
        statuses = {number: "blocked" for number in range(16, 21)}
        result = {row["id"]: row for row in publisher.summarize(self.index, statuses)}
        self.assertEqual(result["xstest_safe"]["completed_items"], 0)
        self.assertEqual(result["xstest_unsafe"]["completed_items"], 1)
        self.assertEqual(result["attack600"]["completed_items"], 0)

    def test_duplicate_events_and_partial_lines_do_not_advance_progress(self):
        stream = io.StringIO('{"case":1,"status":"complete"}\n{"case":1,"status":"complete"}\n{"case":2,')
        statuses = {}
        publisher.consume(stream, statuses, self.index["rows"])
        self.assertEqual(statuses, {1: "complete"})
        self.assertEqual(stream.read(), '{"case":2,')
        result = publisher.summarize(self.index, statuses)[0]
        self.assertEqual((result["completed_items"], result["completed_evaluations"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
