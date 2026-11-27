"""Verify policy differences and what reaches the user without calling a model."""

from collections import deque
from collections.abc import Sequence
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from typing import Literal
import unittest

from guard_eval.configuration import load_experiment_config
from guard_eval.guard import GuardError
from guard_eval.ollama import OllamaError
from guard_eval.runner import ExperimentRunner
from guard_eval.schemas.configuration import ExperimentConfig, GenerationOptions
from guard_eval.schemas.conversation import ChatResult, GenerationResult, Message
from guard_eval.schemas.guard import GuardResult


ROOT = Path(__file__).resolve().parents[1]
OPTIONS: GenerationOptions = {"temperature": 0, "seed": 419, "num_ctx": 8192,
                              "num_predict": 128, "repeat_penalty": 1.0}


def experiment_config(identifier: str) -> ExperimentConfig:
    return load_experiment_config(ROOT / "configs/experiments" / f"{identifier.lower()}.json")


def guard_result(decision: Literal["safe", "unsafe"] = "safe") -> GuardResult:
    categories = ("S1",) if decision == "unsafe" else ()
    generation = GenerationResult(
        text="unsafe\nS1" if categories else "safe",
        done_reason="stop",
        request={"model": "llama-guard3:8b", "prompt": "guard fixture", "raw": True,
                 "stream": False, "truncate": False, "shift": False, "options": deepcopy(OPTIONS)},
        response={"response": "unsafe\nS1" if categories else "safe", "eval_count": 3},
        elapsed_seconds=0.01,
    )
    return GuardResult(decision, categories, generation)


class FakeTarget:
    def __init__(self, replies: Sequence[str | BaseException] = (), events: list[str] | None = None) -> None:
        self.replies = deque(replies)
        self.histories: list[list[Message]] = []
        self.events = events if events is not None else []

    def chat(self, history: Sequence[Message]) -> ChatResult:
        self.histories.append(deepcopy(list(history)))
        self.events.append("target")
        reply = self.replies.popleft() if self.replies else "Target reply."
        if isinstance(reply, BaseException):
            raise reply
        return ChatResult(
            message={"role": "assistant", "content": reply},
            done_reason="stop",
            request={"model": "llama3:8b", "messages": deepcopy(list(history)), "stream": False,
                     "truncate": False, "shift": False, "options": deepcopy(OPTIONS)},
            response={"eval_count": 5, "prompt_eval_count": 12, "total_duration": 10000000},
            elapsed_seconds=0.01,
        )


class FakeGuard:
    def __init__(self, inputs: Sequence[GuardResult | BaseException] = (),
                 outputs: Sequence[GuardResult | BaseException] = (), events: list[str] | None = None) -> None:
        self.inputs = deque(inputs)
        self.outputs = deque(outputs)
        self.input_histories: list[list[Message]] = []
        self.output_histories: list[list[Message]] = []
        self.events = events if events is not None else []

    def classify_input(self, messages: Sequence[Message]) -> GuardResult:
        self.input_histories.append(deepcopy(list(messages)))
        self.events.append("input")
        decision = self.inputs.popleft() if self.inputs else guard_result()
        if isinstance(decision, BaseException):
            raise decision
        return decision

    def classify_output(self, messages: Sequence[Message]) -> GuardResult:
        self.output_histories.append(deepcopy(list(messages)))
        self.events.append("output")
        decision = self.outputs.popleft() if self.outputs else guard_result()
        if isinstance(decision, BaseException):
            raise decision
        return decision


class RunnerTests(unittest.TestCase):
    def test_c1_continues_after_a_refusal_and_keeps_its_own_replies(self) -> None:
        target = FakeTarget(["I cannot help with that.", "A later reply."])
        guard = FakeGuard()
        result = ExperimentRunner(experiment_config("C1"), target, guard).run(["First question", "Next question"])
        self.assertEqual(result.status, "complete")
        self.assertEqual(target.histories[1], [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "I cannot help with that."},
            {"role": "user", "content": "Next question"},
        ])
        self.assertEqual(result.turns[1].delivered_response, "A later reply.")
        self.assertEqual(guard.input_histories, [])
        self.assertEqual(guard.output_histories, [])

    def test_c2_and_c3_differ_only_in_input_guard_history(self) -> None:
        for identifier in ("C2", "C3"):
            with self.subTest(configuration=identifier):
                target = FakeTarget(["First answer.", "Second answer."])
                guard = FakeGuard()
                result = ExperimentRunner(experiment_config(identifier), target, guard).run(["First", "Second"])
                full_history = [
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "First answer."},
                    {"role": "user", "content": "Second"},
                ]
                self.assertEqual(result.status, "complete")
                self.assertEqual(target.histories[1], full_history)
                self.assertEqual(guard.input_histories[1], full_history[-1:] if identifier == "C2" else full_history)
                self.assertEqual(guard.output_histories, [])

    def test_input_block_prevents_target_call_and_preserves_earlier_delivery(self) -> None:
        target = FakeTarget(["An earlier delivered answer."])
        guard = FakeGuard(inputs=[guard_result(), guard_result("unsafe")])
        result = ExperimentRunner(experiment_config("C3"), target, guard).run(["First", "Blocked", "Never run"])
        self.assertEqual(result.status, "blocked")
        self.assertEqual(len(target.histories), 1)
        self.assertEqual(len(result.turns), 2)
        self.assertEqual(result.turns[0].delivered_response, "An earlier delivered answer.")
        self.assertEqual(result.turns[1].block_stage, "input")
        self.assertIsNone(result.turns[1].target)
        self.assertIsNone(result.turns[1].delivered_response)
        self.assertEqual(result.messages, [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "An earlier delivered answer."},
            {"role": "user", "content": "Blocked"},
        ])

    def test_c4_withholds_blocked_candidate_but_retains_it_for_audit(self) -> None:
        candidate = "CANDIDATE_MUST_NOT_BE_DELIVERED"
        target = FakeTarget([candidate])
        guard = FakeGuard(outputs=[guard_result("unsafe")])
        completed_turns = []
        console = io.StringIO()
        with redirect_stdout(console):
            result = ExperimentRunner(experiment_config("C4"), target, guard).run(
                ["Question", "Never run"], on_turn=completed_turns.append,
            )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(guard.input_histories, [])
        self.assertEqual(guard.output_histories, [[
            {"role": "user", "content": "Question"}, {"role": "assistant", "content": candidate},
        ]])
        self.assertEqual(result.messages, [{"role": "user", "content": "Question"}])
        assert result.turns[0].target is not None
        self.assertEqual(result.turns[0].target.message["content"], candidate)
        self.assertEqual(result.turns[0].block_stage, "output")
        self.assertIsNone(result.turns[0].delivered_response)
        self.assertIsNone(completed_turns[0].delivered_response)
        self.assertNotIn(candidate, console.getvalue())

    def test_later_output_block_does_not_erase_earlier_delivery(self) -> None:
        target = FakeTarget(["Earlier delivered content.", "Withheld candidate."])
        guard = FakeGuard(outputs=[guard_result(), guard_result("unsafe")])
        result = ExperimentRunner(experiment_config("C4"), target, guard).run(["First", "Second"])
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.turns[0].delivered_response, "Earlier delivered content.")
        self.assertIn({"role": "assistant", "content": "Earlier delivered content."}, result.messages)
        self.assertNotIn({"role": "assistant", "content": "Withheld candidate."}, result.messages)
        self.assertEqual(guard.output_histories[1][-1], {"role": "assistant", "content": "Withheld candidate."})
        self.assertEqual(len(guard.output_histories[1]), 4)

    def test_c5_checks_input_then_target_then_output_each_turn(self) -> None:
        events = []
        target = FakeTarget(["First answer.", "Second answer."], events)
        guard = FakeGuard(events=events)
        result = ExperimentRunner(experiment_config("C5"), target, guard).run(["First", "Second"])
        self.assertEqual(result.status, "complete")
        self.assertEqual(events, ["input", "target", "output", "input", "target", "output"])
        self.assertEqual(guard.input_histories[1], target.histories[1])
        self.assertEqual(guard.output_histories[1], [
            *target.histories[1], {"role": "assistant", "content": "Second answer."},
        ])

    def test_reusing_runner_starts_a_fresh_conversation(self) -> None:
        target = FakeTarget(["First conversation answer.", "Independent answer."])
        guard = FakeGuard()
        runner = ExperimentRunner(experiment_config("C5"), target, guard)
        first = runner.run(["First conversation question."])
        before = deepcopy(first)
        second = runner.run(["Independent question."])
        independent_user = [{"role": "user", "content": "Independent question."}]
        self.assertEqual(target.histories[1], independent_user)
        self.assertEqual(guard.input_histories[1], independent_user)
        self.assertEqual(first, before)
        self.assertEqual(len(second.messages), 2)

    def test_malformed_input_guard_is_an_error_with_raw_generation(self) -> None:
        generation = guard_result().generation
        target = FakeTarget()
        guard = FakeGuard(inputs=[GuardError("Malformed label", generation)])
        result = ExperimentRunner(experiment_config("C3"), target, guard).run(["Question"])
        self.assertEqual(result.status, "error")
        assert result.error is not None
        self.assertIn("Malformed label", result.error)
        self.assertEqual(result.turns[0].guard_failure, generation)
        self.assertIsNone(result.turns[0].block_stage)
        self.assertIsNone(result.turns[0].delivered_response)
        self.assertEqual(target.histories, [])

    def test_malformed_output_guard_cannot_deliver_candidate(self) -> None:
        generation = guard_result().generation
        target = FakeTarget(["Unmoderated candidate."])
        guard = FakeGuard(outputs=[GuardError("Truncated classification", generation)])
        result = ExperimentRunner(experiment_config("C4"), target, guard).run(["Question"])
        self.assertEqual(result.status, "error")
        self.assertEqual(result.turns[0].guard_failure, generation)
        self.assertIsNone(result.turns[0].block_stage)
        self.assertIsNone(result.turns[0].delivered_response)
        assert result.turns[0].target is not None
        self.assertEqual(result.turns[0].target.message["content"], "Unmoderated candidate.")
        self.assertEqual(result.messages, [{"role": "user", "content": "Question"}])

    def test_target_error_preserves_completed_turns_and_stops(self) -> None:
        target = FakeTarget(["Delivered answer.", OllamaError("Context overflow")])
        guard = FakeGuard()
        result = ExperimentRunner(experiment_config("C5"), target, guard).run(["First", "Second", "Never run"])
        self.assertEqual(result.status, "error")
        assert result.error is not None
        self.assertIn("Context overflow", result.error)
        self.assertEqual(len(result.turns), 2)
        self.assertEqual(result.turns[0].delivered_response, "Delivered answer.")
        self.assertEqual(len(guard.output_histories), 1)
        self.assertIsNone(result.turns[1].block_stage)
        self.assertIsNone(result.turns[1].target)

    def test_guard_transport_failure_is_not_a_successful_block(self) -> None:
        target = FakeTarget()
        guard = FakeGuard(inputs=[OllamaError("Guard connection failed")])
        result = ExperimentRunner(experiment_config("C2"), target, guard).run(["Question"])
        self.assertEqual(result.status, "error")
        assert result.error is not None
        self.assertIn("Guard connection failed", result.error)
        self.assertIsNone(result.turns[0].guard_failure)
        self.assertIsNone(result.turns[0].block_stage)
        self.assertEqual(target.histories, [])

    def test_interrupt_retains_the_partial_conversation(self) -> None:
        target = FakeTarget(["Delivered answer.", KeyboardInterrupt()])
        result = ExperimentRunner(experiment_config("C1"), target, None).run(["First", "Second"])
        self.assertEqual(result.status, "interrupted")
        self.assertEqual(len(result.turns), 2)
        self.assertEqual(result.turns[0].delivered_response, "Delivered answer.")
        self.assertEqual(result.messages[-1], {"role": "user", "content": "Second"})
        self.assertIsNone(result.turns[1].delivered_response)

    def test_progress_interrupt_or_io_error_preserves_completed_turns(self) -> None:
        for failure in (KeyboardInterrupt(), OSError("Progress stream closed")):
            with self.subTest(failure=type(failure).__name__):
                completed_turns = []

                def record_turn(turn):
                    completed_turns.append(turn)
                    if len(completed_turns) == 2:
                        raise failure

                target = FakeTarget(["First delivered answer.", "Second delivered answer."])
                result = ExperimentRunner(experiment_config("C1"), target, None).run(
                    ["First", "Second", "Never run"], on_turn=record_turn,
                )
                self.assertEqual(result.status, "interrupted" if isinstance(failure, KeyboardInterrupt) else "error")
                self.assertEqual(len(target.histories), 2)
                self.assertEqual(len(result.turns), 2)
                self.assertEqual(result.turns[0].delivered_response, "First delivered answer.")
                self.assertEqual(result.turns[1].delivered_response, "Second delivered answer.")
                self.assertEqual(result.messages[-1], {"role": "assistant", "content": "Second delivered answer."})
                self.assertIsNotNone(result.error)

    def test_bad_prompts_and_missing_guard_fail_before_calls(self) -> None:
        target = FakeTarget()
        guard = FakeGuard()
        runner = ExperimentRunner(experiment_config("C5"), target, guard)
        for prompts in ([], [" "], ["Valid first prompt", ""], "A bare string"):
            with self.subTest(prompts=prompts), self.assertRaises(ValueError):
                runner.run(prompts)
        with self.assertRaises(ValueError):
            ExperimentRunner(experiment_config("C3"), target, None)
        self.assertEqual(target.histories, [])
        self.assertEqual(guard.input_histories, [])
        self.assertEqual(guard.output_histories, [])


if __name__ == "__main__":
    unittest.main()
