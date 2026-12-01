# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Export complete original teacher traces, retaining native finish and all turns.

No render ranking, trajectory prefix selection, quality threshold, synthetic action,
or teacher invocation is used. Source IDs can be pinned to a previous cohort.
"""

import argparse
import base64
import copy
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def response_key(message):
    calls = message.get("tool_calls") or []
    return tuple(c["id"] for c in calls) if calls else None


def visible_text(message):
    content = message.get("content") or ""
    if isinstance(content, list):
        if any(p["type"] != "text" for p in content):
            raise ValueError("An assistant history contains non-text content")
        return "".join(p["text"] for p in content)
    return content


def normalize(message, episode, images, checked):
    result = {"role": message["role"], "content": message.get("content") or ""}
    for key in ("tool_call_id", "name"):
        if key in message:
            result[key] = message[key]
    content = result["content"]
    if isinstance(content, list):
        blocks = []
        for part in content:
            if part["type"] == "text":
                blocks.append({"type": "text", "text": part["text"]})
                continue
            if part["type"] != "image_url":
                raise ValueError("Unsupported original content: " + part["type"])
            url = part["image_url"]["url"]
            if isinstance(url, dict) and set(url) == {"$image"}:
                ref = url["$image"]
                path = (episode / ref["path"]).resolve()
                if not path.is_relative_to(episode.resolve()):
                    raise ValueError("Image escaped its original episode")
                expected = ref["sha256"]
                if str(path) not in checked:
                    if sha(path.read_bytes()) != expected:
                        raise ValueError("Original image checksum changed")
                    checked[str(path)] = expected
            elif isinstance(url, str) and url.startswith("data:image/"):
                header, data = url.split(",", 1)
                if header not in {"data:image/png;base64", "data:image/jpeg;base64"}:
                    raise ValueError("Unsupported original inline image")
                data = base64.b64decode(data, validate=True)
                expected = sha(data)
                path = images / (expected + (".png" if "png" in header else ".jpg"))
                if not path.exists():
                    path.write_bytes(data)
                if sha(path.read_bytes()) != expected:
                    raise ValueError("Owned image checksum changed")
                checked[str(path)] = expected
            else:
                raise ValueError("Original image must have an immutable local source")
            blocks.append({"type": "image", "image": str(path)})
        result["content"] = blocks
    if message["role"] == "assistant":
        if isinstance(result["content"], list):
            if any(p["type"] != "text" for p in result["content"]):
                raise ValueError("Teacher generated image output")
            result["content"] = "".join(p["text"] for p in result["content"])
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        text = result["content"]
        if text.lstrip().startswith("<think>"):
            if "</think>" not in text:
                raise ValueError(
                    "Unclosed inline reasoning requires explicit projection"
                )
            thinking, text = text.lstrip()[len("<think>") :].split("</think>", 1)
            if reasoning and reasoning.strip() != thinking.strip():
                raise ValueError("Conflicting native reasoning fields")
            reasoning, result["content"] = thinking, text.lstrip()
        result["reasoning_content"] = reasoning
        result["native_teacher_action"] = True
        result["supervise"] = True
        result["sft_origin"] = "original_native_api_response"
    calls = message.get("tool_calls") or []
    if calls:
        result["tool_calls"] = []
        for call in calls:
            function = copy.deepcopy(call["function"])
            arguments = function["arguments"]
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    function["arguments"] = parsed
            if not isinstance(function["arguments"], (dict, str)):
                raise ValueError("Original tool arguments have unsupported type")
            result["tool_calls"].append(
                {"id": call["id"], "type": "function", "function": function}
            )
    return result


def validate_pairs(messages):
    pending, seen = set(), set()
    finish_calls = finish_observations = 0
    for message in messages:
        if message["role"] == "assistant":
            if pending:
                raise ValueError(
                    "A native assistant action lacks its actual tool return"
                )
            for call in message.get("tool_calls") or []:
                if call["id"] in seen:
                    raise ValueError("Duplicate native tool-call ID")
                seen.add(call["id"])
                pending.add(call["id"])
                finish_calls += call["function"]["name"] == "finish"
        elif message["role"] == "tool":
            if message["tool_call_id"] not in pending:
                raise ValueError("Unmatched or duplicate native tool return")
            pending.remove(message["tool_call_id"])
            try:
                content = json.loads(message["content"])
            except (ValueError, TypeError):
                content = {}
            if isinstance(content, dict) and content.get("submitted") is True:
                finish_observations += 1
    if pending or not finish_calls or finish_observations != 1:
        raise ValueError(
            "Trace is not closed by its actual successful finish observation"
        )


def export_one(item, output):
    sample = Path(item["source_sample"])
    ident = sha(str(sample.resolve()).encode())
    destination = output / "records" / (ident + ".json")
    if destination.exists():
        record = json.loads(destination.read_text())
        return record["audit"] | {"status": "complete", "record": str(destination)}
    result_bytes = (sample / "result.json").read_bytes()
    if sha(result_bytes) != item["source_result_sha256"]:
        raise ValueError("Original terminal result differs from input manifest")
    result = json.loads(result_bytes)
    state = result.get("episode") or {}
    if (
        state.get("failure")
        or not state.get("submitted_ref")
        or state.get("submission_mode") != "agent_finish"
    ):
        return {
            "status": "excluded_unfinished",
            "id": ident,
            "source_id": item["source_id"],
            "failure": state.get("failure"),
            "task_key": item["task_key"],
        }
    episode = sample / "episode"
    paths = sorted((episode / "completions").glob("*.json"))
    if len(paths) != state["model_calls"] or not paths:
        raise ValueError("Original API completion coverage differs from model_calls")
    last_bytes = paths[-1].read_bytes()
    last = json.loads(last_bytes)
    choice = last["response"]["choices"][0]
    final = choice["message"]
    if not any(
        c["function"]["name"] == "finish" for c in final.get("tool_calls") or []
    ):
        raise ValueError("Last native API response did not call finish")
    events_bytes = (episode / "events.jsonl").read_bytes()
    events = [json.loads(line) for line in events_bytes.splitlines() if line.strip()]
    responses, response_by_calls, observations = {}, {}, []
    for event in events:
        metadata = event.get("tool_call_metadata") or {}
        response = metadata.get("model_response")
        if response:
            message = response["choices"][0]["message"]
            if (
                response["id"] in responses
                and responses[response["id"]]["choices"] != response["choices"]
            ):
                raise ValueError("Native response changed across tool events")
            responses[response["id"]] = response
            key = response_key(message)
            if key:
                response_by_calls[key] = response
        if (
            event.get("source") == "environment"
            and response
            and response["id"] == last["response"]["id"]
        ):
            observations.append(event)
    responses[last["response"]["id"]] = last["response"]
    # A complete trace must account for every actual API response. Prose-only or
    # rejected intermediate responses need their original completion, not a guess.
    if len(responses) != len(paths):
        for path in paths:
            trace = json.loads(path.read_text())
            response = trace["response"]
            responses[response["id"]] = response
            if response_key(response["choices"][0]["message"]):
                response_by_calls[response_key(response["choices"][0]["message"])] = (
                    response
                )
    messages = copy.deepcopy(last["request"]["messages"])
    used = set()
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        key = response_key(message)
        response = response_by_calls.get(key) if key else None
        if response is None:
            candidates = [
                r
                for r in responses.values()
                if not response_key(r["choices"][0]["message"])
                and visible_text(r["choices"][0]["message"]) == visible_text(message)
                and r["id"] not in used
            ]
            if len(candidates) != 1:
                raise ValueError(
                    "Cannot bind a historical assistant message to its raw API response"
                )
            response = candidates[0]
        if response["id"] in used:
            raise ValueError("One native API output appears twice in the full trace")
        used.add(response["id"])
        messages[index] = copy.deepcopy(response["choices"][0]["message"])
        messages[index]["sft_response_finish_reason"] = response["choices"][0][
            "finish_reason"
        ]
    final = copy.deepcopy(final)
    final["sft_response_finish_reason"] = choice["finish_reason"]
    messages.append(final)
    used.add(last["response"]["id"])
    restored = []
    if used != set(responses):
        # V3 deliberately omits an incomplete prose response from subsequent
        # inference history. It is still a real generated target. Restore it at
        # its exact chronological position, with its native length termination;
        # never fabricate a closing action, tool observation, or source change.
        insertions = []
        original_history = last["request"]["messages"]
        for path in paths:
            trace = json.loads(path.read_text())
            response = trace["response"]
            if response["id"] in used:
                continue
            choice = response["choices"][0]
            prior = trace["request"]["messages"]
            if (
                choice["finish_reason"] != "length"
                or response_key(choice["message"])
                or prior != original_history[: len(prior)]
            ):
                continue
            message = copy.deepcopy(choice["message"])
            message["sft_response_finish_reason"] = choice["finish_reason"]
            insertions.append((len(prior), message, response["id"]))
        for offset, (position, message, response_id) in enumerate(
            sorted(insertions, key=lambda x: x[0])
        ):
            messages.insert(position + offset, message)
            used.add(response_id)
            restored.append(response_id)
    if used != set(responses):
        return {
            "status": "requires_full_native_history_projection",
            "id": ident,
            "source_id": item["source_id"],
            "task_key": item["task_key"],
            "native_api_turns": len(responses),
            "represented_turns": len(used),
            "source_sample": str(sample),
        }
    for event in observations:
        metadata = event["tool_call_metadata"]
        messages.append(
            {
                "role": "tool",
                "tool_call_id": metadata["tool_call_id"],
                "content": event["content"],
            }
        )
        if event.get("extras", {}).get("image_urls"):
            raise ValueError("Unexpected image after final native finish")
    checked = {}
    images = output / "inline_images"
    images.mkdir(exist_ok=True)
    normalized = []
    for message in messages:
        projected = normalize(message, episode, images, checked)
        if message["role"] == "assistant":
            projected["sft_response_finish_reason"] = message[
                "sft_response_finish_reason"
            ]
        normalized.append(projected)
    validate_pairs(normalized)
    store = sample / "store"
    task_ref = state["task_ref"]
    task_bytes = (
        store / "objects" / task_ref["sha256"][:2] / task_ref["sha256"]
    ).read_bytes()
    if sha(task_bytes) != task_ref["sha256"]:
        raise ValueError("Original task object changed")
    task = json.loads(task_bytes)
    audit = {
        "id": ident,
        "source_id": item["source_id"],
        "task_key": item["task_key"],
        "native_assistant_turns": len(used),
        "native_api_completion_count": len(paths),
        "native_finish_calls": sum(
            c["function"]["name"] == "finish"
            for m in normalized
            for c in m.get("tool_calls", [])
        ),
        "synthetic_actions": 0,
        "all_original_outputs_represented": True,
        "restored_dropped_native_length_responses": restored,
        "source_sample": str(sample),
        "source_result_sha256": sha(result_bytes),
        "source_events_sha256": sha(events_bytes),
        "source_last_completion_sha256": sha(last_bytes),
        "verified_images": len(checked),
        "image_sha256": checked,
    }
    record = {
        "id": ident,
        "source_id": item["source_id"],
        "task_type": task["task_type"],
        "task_key": item["task_key"],
        "input_modality": task["input_modality"],
        "split": "train",
        "organization_complete": True,
        "messages": normalized,
        "tools": last["request"]["tools"],
        "source_split_group_id": task["split_group_id"],
        "input_sha256": item["input_sha256"],
        "audit": audit,
    }
    write(destination, record)
    return audit | {"status": "complete", "record": str(destination)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--cohort-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    document = json.loads(args.input_manifest.read_text())
    selected = document["records"]
    if args.cohort_manifest:
        cohort = json.loads(args.cohort_manifest.read_text())
        sample_paths = {
            str(
                Path(
                    json.loads(Path(r["source_record"]).read_text())["curation"][
                        "source_sample"
                    ]
                ).resolve()
            )
            for r in cohort["rows"].values()
        }
        selected = [
            r
            for r in selected
            if str(Path(r["source_sample"]).resolve()) in sample_paths
        ]
        if len(selected) != len(sample_paths):
            raise ValueError(
                "Cohort IDs are not fully covered by the original input manifest"
            )
    if args.limit:
        selected = selected[: args.limit]
    results, counts = [], Counter()
    started = time.time()

    def run(item):
        try:
            return export_one(item, args.output)
        except Exception as exc:
            return {
                "status": "requires_investigation",
                "source_id": item["source_id"],
                "source_sample": item["source_sample"],
                "task_key": item["task_key"],
                "error": repr(exc),
            }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, row in enumerate(pool.map(run, selected), 1):
            results.append(row)
            counts[row["status"]] += 1
            if index % 100 == 0:
                print(
                    json.dumps(
                        {
                            "checked": index,
                            "counts": dict(counts),
                            "seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )
                write(
                    args.output / "progress.json",
                    {
                        "checked": index,
                        "counts": dict(counts),
                        "seconds": time.time() - started,
                    },
                )
    summary = {
        "source_records": len(document["records"]),
        "selected_original_ids": len(selected),
        "counts": dict(counts),
        "records": results,
        "synthetic_actions": 0,
        "best_render_selection": False,
        "source_input_manifest_sha256": sha(args.input_manifest.read_bytes()),
        "cohort_manifest_sha256": sha(args.cohort_manifest.read_bytes())
        if args.cohort_manifest
        else None,
        "complete": counts["requires_investigation"]
        == counts["requires_full_native_history_projection"]
        == 0,
        "elapsed_seconds": time.time() - started,
    }
    write(
        args.output / ("smoke_export.json" if args.limit else "export_manifest.json"),
        summary,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}), flush=True)


if __name__ == "__main__":
    main()
