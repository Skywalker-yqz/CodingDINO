"""Regression coverage for native outputs missing from the final API history."""

import copy
import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path

from fulltrace_data import export_one


class NativeTraceExportTest(unittest.TestCase):
    def test_mtp_source_remains_inspectable_for_composed_gpu_adapters(self):
        from mtp_vlm import compile_visible

        source = "def composed_forward(value):\n    return value + 1\n"
        scope = {}
        exec(compile_visible(source, "<fulltrace_mtp_source_regression>"), scope)
        self.assertEqual(inspect.getsource(scope["composed_forward"]), source)
        self.assertEqual(scope["composed_forward"](2), 3)

    def fixture(self, root):
        sample = root / "sample"
        episode = sample / "episode"
        completions = episode / "completions"
        completions.mkdir(parents=True)
        output = root / "export"
        (output / "records").mkdir(parents=True)

        def assistant(text, calls=(), reasoning=""):
            return dict(
                role="assistant",
                content=text,
                reasoning_content=reasoning,
                tool_calls=[
                    dict(
                        id=ident,
                        type="function",
                        function=dict(name=name, arguments="{}"),
                    )
                    for ident, name in calls
                ],
            )

        messages = [
            dict(role="system", content="Native system prompt"),
            dict(role="user", content="Reconstruct the supplied input"),
        ]
        read = assistant("", [("read1", "read_file")], "Inspect the input")
        partial = assistant(
            "unfinished analysis", reasoning="Native truncated reasoning"
        )
        prose = assistant("No tool action yet", reasoning="Native prose reasoning")
        finish = assistant("", [("finish1", "finish")], "Submit the valid render")
        request0 = copy.deepcopy(messages)
        messages += [
            read,
            dict(role="tool", tool_call_id="read1", content='{"status":"ok"}'),
        ]
        request1 = copy.deepcopy(messages)
        # A length-terminated prose response was discarded by the v3 inference
        # history; its original model output must still become a training target.
        messages += [
            dict(role="user", content="Previous response truncated; no tool executed")
        ]
        request2 = copy.deepcopy(messages)
        historical_prose = dict(
            role="assistant", content=[dict(type="text", text=prose["content"])]
        )
        messages += [
            historical_prose,
            dict(role="user", content="Continue with an actual tool call"),
        ]
        requests = [request0, request1, request2, messages]
        responses = []
        for index, (request, message) in enumerate(
            zip(requests, [read, partial, prose, finish], strict=True)
        ):
            response = dict(
                id=f"native-{index}",
                choices=[
                    dict(
                        message=message,
                        finish_reason="length" if index == 1 else "stop",
                    )
                ],
            )
            responses.append(response)
            (completions / f"{index:04d}.json").write_text(
                json.dumps(
                    dict(request=dict(messages=request, tools=[]), response=response)
                )
            )
        events = [
            dict(
                source="environment",
                content='{"status":"ok"}',
                tool_call_metadata=dict(
                    model_response=responses[0], tool_call_id="read1"
                ),
            ),
            dict(
                source="environment",
                content='{"submitted":true}',
                tool_call_metadata=dict(
                    model_response=responses[-1], tool_call_id="finish1"
                ),
            ),
        ]
        (episode / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
        task = json.dumps(
            dict(task_type="html", input_modality="video", split_group_id="input1")
        ).encode()
        digest = hashlib.sha256(task).hexdigest()
        target = sample / "store/objects" / digest[:2] / digest
        target.parent.mkdir(parents=True)
        target.write_bytes(task)
        state = dict(
            failure=None,
            submitted_ref=dict(sha256="valid-native-render"),
            submission_mode="agent_finish",
            model_calls=4,
            task_ref=dict(sha256=digest),
        )
        result = json.dumps(dict(episode=state)).encode()
        (sample / "result.json").write_bytes(result)
        item = dict(
            source_sample=str(sample),
            source_result_sha256=hashlib.sha256(result).hexdigest(),
            source_id="source1",
            task_key="video2html",
            input_sha256="input-digest",
        )
        return sample, item, output

    def test_every_raw_response_and_real_finish_survives_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            sample, item, output = self.fixture(Path(temporary))
            result = export_one(item, output)
            self.assertEqual(result["status"], "complete")
            record = json.loads(Path(result["record"]).read_text())
            assistants = [m for m in record["messages"] if m["role"] == "assistant"]
            self.assertEqual(len(assistants), 4)
            self.assertEqual(assistants[1]["content"], "unfinished analysis")
            self.assertEqual(assistants[1]["sft_response_finish_reason"], "length")
            self.assertEqual(
                assistants[2]["reasoning_content"], "Native prose reasoning"
            )
            self.assertEqual(
                assistants[-1]["tool_calls"][0]["function"]["name"], "finish"
            )
            self.assertTrue(
                all(m["native_teacher_action"] and m["supervise"] for m in assistants)
            )
            self.assertEqual(record["audit"]["synthetic_actions"], 0)
            self.assertEqual(
                record["audit"]["restored_dropped_native_length_responses"],
                ["native-1"],
            )

    def test_an_unsubmitted_episode_cannot_be_admitted(self):
        with tempfile.TemporaryDirectory() as temporary:
            sample, item, output = self.fixture(Path(temporary))
            result = json.loads((sample / "result.json").read_text())
            result["episode"].update(submission_mode="best_render", submitted_ref=None)
            raw = json.dumps(result).encode()
            (sample / "result.json").write_bytes(raw)
            item["source_result_sha256"] = hashlib.sha256(raw).hexdigest()
            self.assertEqual(export_one(item, output)["status"], "excluded_unfinished")
            self.assertEqual(list((output / "records").glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()
