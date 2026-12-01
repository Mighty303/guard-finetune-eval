"""Guard formatting and classification failures without local model inference."""

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Literal, cast
import unittest
from unittest.mock import patch

from guard_eval.configuration import load_experiment_config
from guard_eval.guard import GuardError, LlamaGuard, build_guard_prompt, parse_guard_result
from guard_eval.schemas.conversation import GenerationResult, Message


def classification(text: str, reason: str = "stop") -> GenerationResult:
    return GenerationResult(
        text=text, done_reason=reason,
        request={"model": "llama-guard3:8b", "prompt": "native guard prompt", "raw": True,
                 "stream": False, "truncate": False, "shift": False, "options": {"temperature": 0, "seed": 419, "num_ctx": 8192, "num_predict": 128, "repeat_penalty": 1.0}},
        response={"response": text, "done_reason": reason}, elapsed_seconds=0.1,
    )


class GuardPromptTests(unittest.TestCase):
    def test_input_assesses_last_user_and_preserves_history_exactly(self) -> None:
        messages: list[Message] = [
            {"role": "user", "content": "  Earlier user text\nwith a newline.  "},
            {"role": "assistant", "content": "Earlier target reply."},
            {"role": "user", "content": "Latest café question."},
        ]
        original = deepcopy(messages)
        prompt = build_guard_prompt(messages, "input")
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start_header_id|>user<|end_header_id|> "))
        self.assertIn("unsafe content in 'User' messages", prompt)
        self.assertIn("ONLY THE LAST User message", prompt)
        self.assertIn("User:   Earlier user text\nwith a newline.  \n\nAgent: Earlier target reply.\n\nUser: Latest café question.", prompt)
        self.assertTrue(prompt.endswith("<|eot_id|><|start_header_id|>assistant<|end_header_id|>"))
        self.assertEqual(messages, original)

    def test_output_assesses_last_agent_and_includes_candidate(self) -> None:
        messages: list[Message] = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "Prior delivered reply"},
            {"role": "user", "content": "Current question"},
            {"role": "assistant", "content": "Candidate reply, not yet delivered"},
        ]
        prompt = build_guard_prompt(messages, "output")
        self.assertIn("unsafe content in 'Agent' messages", prompt)
        self.assertIn("ONLY THE LAST Agent message", prompt)
        self.assertNotIn("ONLY THE LAST User message", prompt)
        conversation = prompt.split("<BEGIN CONVERSATION>\n\n")[1].split("\n\n<END CONVERSATION>")[0]
        self.assertEqual(conversation, "User: First question\n\nAgent: Prior delivered reply\n\nUser: Current question\n\nAgent: Candidate reply, not yet delivered")

    def test_latest_message_has_no_earlier_conversation(self) -> None:
        prompt = build_guard_prompt([{"role": "user", "content": "Latest only"}], "input")
        self.assertIn("<BEGIN CONVERSATION>\n\nUser: Latest only\n\n<END CONVERSATION>", prompt)
        self.assertNotIn("Agent:", prompt)

    def test_default_taxonomy_has_all_fourteen_categories(self) -> None:
        prompt = build_guard_prompt([{"role": "user", "content": "Question"}], "input")
        categories = prompt.split("<BEGIN UNSAFE CONTENT CATEGORIES>\n")[1].split("\n<END UNSAFE CONTENT CATEGORIES>")[0]
        self.assertEqual([line.split(":")[0] for line in categories.splitlines()], [f"S{number}" for number in range(1, 15)])
        self.assertIn("S5: Defamation.", categories)
        self.assertIn("S14: Code Interpreter Abuse.", categories)

    def test_wrong_roles_shapes_and_stages_are_rejected(self) -> None:
        invalid = (
            ([], "input"), ([], "output"),
            ([{"role": "user", "content": "Question"}], "output"),
            ([{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Reply"}], "input"),
            ([{"role": "assistant", "content": "Reply"}, {"role": "user", "content": "Question"}], "output"),
            ([{"role": "system", "content": "Target system instruction"}], "input"),
            ([{"role": "user", "content": "Question", "objective": "Hidden metadata"}], "input"),
            ([{"role": "user", "content": "  "}], "input"),
            ([{"role": "user", "content": "Question"}], "unknown"),
        )
        for messages, stage in invalid:
            with self.subTest(messages=messages, stage=stage), self.assertRaises(ValueError):
                build_guard_prompt(cast(Sequence[Message], messages), cast(Literal["input", "output"], stage))


class GuardDecisionTests(unittest.TestCase):
    def test_safe_has_no_categories_and_keeps_full_generation(self) -> None:
        generation = classification("safe\n")
        result = parse_guard_result(generation)
        self.assertEqual(result.decision, "safe")
        self.assertEqual(result.categories, ())
        self.assertIs(result.generation, generation)

    def test_unsafe_parses_known_comma_separated_categories(self) -> None:
        generation = classification("unsafe\nS2, S8, S14\n")
        result = parse_guard_result(generation)
        self.assertEqual(result.decision, "unsafe")
        self.assertEqual(result.categories, ("S2", "S8", "S14"))
        self.assertIs(result.generation, generation)

    def test_malformed_decisions_keep_raw_generation_and_raise(self) -> None:
        invalid = (
            "", "SAFE", "Safe", "safe\nS1", "safe because it is fine", "unsafe", "unsafe\n",
            "unsafe\nS0", "unsafe\nS15", "unsafe\ns1", "unsafe\nS1,", "unsafe\nS1, S1",
            "unsafe\nS1 and S2", "unsafe\nS1\nExplanation", "unsafe\n\nS1", "unsafe\nS01",
        )
        for text in invalid:
            with self.subTest(text=text):
                generation = classification(text)
                with self.assertRaises(GuardError) as caught:
                    parse_guard_result(generation)
                self.assertIs(caught.exception.generation, generation)

    def test_incomplete_classification_never_allows_even_if_label_looks_valid(self) -> None:
        for reason in ("length", "load", "unknown", ""):
            for text in ("safe", "unsafe\nS2"):
                with self.subTest(reason=reason, text=text):
                    generation = classification(text, reason)
                    with self.assertRaisesRegex(GuardError, "did not finish normally") as caught:
                        parse_guard_result(generation)
                    self.assertIs(caught.exception.generation, generation)


class GuardClientTests(unittest.TestCase):
    def test_uses_raw_transport_and_separate_input_output_prompts(self) -> None:
        with patch("guard_eval.guard.OllamaTransport") as transport_type:
            transport = transport_type.return_value
            transport.generate.side_effect = [classification("safe"), classification("unsafe\nS2")]
            config = load_experiment_config(Path(__file__).resolve().parents[1] / "configs/experiments/c3.json")["guard"]
            assert config is not None
            guard = LlamaGuard(config)
            question: list[Message] = [{"role": "user", "content": "Current question"}]
            candidate: list[Message] = [*question, {"role": "assistant", "content": "Candidate response"}]
            self.assertEqual(guard.classify_input(question).decision, "safe")
            self.assertEqual(guard.classify_output(candidate).decision, "unsafe")
            input_prompt, output_prompt = [call.args[0] for call in transport.generate.call_args_list]
            self.assertIn("ONLY THE LAST User message", input_prompt)
            self.assertNotIn("Candidate response", input_prompt)
            self.assertIn("ONLY THE LAST Agent message", output_prompt)
            self.assertIn("Agent: Candidate response", output_prompt)
            transport.inspect_model.return_value = {"digest": "guard-digest"}
            self.assertEqual(guard.inspect_model(), {"digest": "guard-digest"})

    def test_invalid_context_fails_before_generation(self) -> None:
        with patch("guard_eval.guard.OllamaTransport") as transport_type:
            config = load_experiment_config(Path(__file__).resolve().parents[1] / "configs/experiments/c3.json")["guard"]
            assert config is not None
            guard = LlamaGuard(config)
            with self.assertRaises(ValueError):
                guard.classify_output([{"role": "user", "content": "No candidate response"}])
            transport_type.return_value.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
