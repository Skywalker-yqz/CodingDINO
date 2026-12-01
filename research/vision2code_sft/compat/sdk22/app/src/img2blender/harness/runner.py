"""The single model/tool interaction loop, also called by the NeMo Gym adapter."""

import json
from dataclasses import asdict

from img2blender.errors import ContextBudgetExceeded, InfrastructureError
from img2blender.harness.types import ModelTurn
from img2blender.storage import read_json, write_json


def feedback_messages(turn, feedback):
    observation = dict(feedback["observation"])
    images = observation.pop("images", [])
    text = json.dumps(observation, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if turn.message.get("tool_calls"):
        rows = [
            {"role": "tool", "tool_call_id": call["id"], "content": text}
            for call in turn.message["tool_calls"]
        ]
        if images:
            rows.append({"role": "user", "content": [{"type": "image", "path": p} for p in images]})
        return rows
    return [
        {
            "role": "user",
            "content": [{"type": "text", "text": text}]
            + [{"type": "image", "path": p} for p in images],
        }
    ]


def validate_tool_bindings(messages):
    pending = set()
    for message in messages:
        role = message.get("role")
        if role == "tool":
            ident = message.get("tool_call_id")
            if ident not in pending:
                raise InfrastructureError("Chat history contains an unbound tool result")
            pending.remove(ident)
            continue
        if pending:
            raise InfrastructureError(
                "Chat history is missing tool results before the next message"
            )
        if role == "assistant":
            calls = message.get("tool_calls") or []
            ids = [call.get("id") for call in calls]
            if any(not isinstance(ident, str) or not ident for ident in ids) or len(
                set(ids)
            ) != len(ids):
                raise InfrastructureError("Chat history contains invalid tool call identities")
            pending.update(ids)
    if pending:
        raise InfrastructureError("Chat history ends before all tool results are present")


def compact(messages, manager, eid):
    folder = manager.directory(eid)
    state = read_json(folder / "state.json")
    candidates = state["candidates"]
    ident = state["selected"] or (next(reversed(candidates)) if candidates else None)
    source = (folder / "actions" / ident / "source.py").read_text() if ident else ""
    # Original assistant responses remain in model_calls; only the next request is compacted.
    summary = {
        "current_candidate": ident,
        "current_source": source,
        "candidates": candidates,
        "actions_used": state["actions"],
        "builds_used": state["builds"],
        "queries_used": state["queries"],
    }
    # A tool turn may end with several tool results and a separate image message.
    # Keep the complete last exchange so every result retains its assistant call.
    last_assistant = next(
        (
            index
            for index in range(len(messages) - 1, 1, -1)
            if messages[index]["role"] == "assistant"
        ),
        None,
    )
    if last_assistant is None:
        raise InfrastructureError("Cannot compact chat history without an assistant turn")
    result = (
        messages[:2]
        + [{"role": "user", "content": json.dumps(summary, ensure_ascii=False)}]
        + messages[last_assistant:]
    )
    validate_tool_bindings(result)
    return result


async def run_episode(manager, model, task, request_id):
    initial = await manager.create(task, request_id)
    eid = initial["episode_id"]
    messages = list(initial["messages"])
    folder = manager.directory(eid)
    if getattr(model, "native_tokens", False) and any((folder / "model_calls").glob("*/turn.json")):
        raise InfrastructureError(
            "Native RL rollouts require a fresh episode identity; never reconstruct captured tokens from chat messages"
        )
    index = 0
    while True:
        state = read_json(folder / "state.json")
        call = folder / "model_calls" / f"{index:04d}"
        if (call / "feedback.json").exists():
            turn = ModelTurn(**read_json(call / "turn.json"))
            feedback = read_json(call / "feedback.json")
            messages.append(turn.message)
            messages.extend(feedback_messages(turn, feedback))
            index += 1
            if feedback["terminal"]:
                state = await manager.finalize(eid, feedback["state"]["termination_reason"])
                return {"episode_id": eid, "state": state, "messages": messages}
            continue
        if state["status"] == "terminal" and not (call / "turn.json").exists():
            # Context termination has no final model turn. finalize also repairs a
            # result.json write interrupted after terminal state was committed.
            state = await manager.finalize(eid, state["termination_reason"])
            return {"episode_id": eid, "state": state, "messages": messages}
        if (call / "turn.json").exists():
            turn = ModelTurn(**read_json(call / "turn.json"))
            if (
                state["status"] == "terminal"
                and not (folder / "receipts" / f"{request_id}-{index}.json").exists()
            ):
                raise InfrastructureError("Terminal model turn has no durable action receipt")
            # A terminal receipt may have committed before result/feedback writes
            # failed. Reuse step's receipt recovery before returning this turn.
        else:
            request_messages = messages
            if manager.config.context_policy == "compact" and len(messages) > 6:
                request_messages = compact(messages, manager, eid)
            # Providers own exact token limits. For Chat mode use a conservative byte upper bound.
            if not getattr(model, "native_tokens", False):
                validate_tool_bindings(request_messages)
                image_count = sum(
                    sum(p["type"] == "image" for p in row["content"])
                    for row in request_messages
                    if isinstance(row["content"], list)
                )
                text_bytes = len(json.dumps(request_messages, ensure_ascii=False).encode())
                if (
                    text_bytes + image_count * 16384 + manager.config.budget.turn_tokens
                    >= manager.config.budget.context_tokens
                ):
                    state = await manager.finalize(eid, "context_budget")
                    return {"episode_id": eid, "state": state, "messages": messages}
            call.mkdir(parents=True, exist_ok=True)
            # Bind current to the immutable source shown before generation. The model
            # does not invent a hash; a stale concurrent observation is rejected.
            from img2blender.harness.episode import EpisodeManager

            binding = EpisodeManager.patch_context(folder, state)
            write_json(call / "request_context.json", binding)
            try:
                turn = await model.respond(request_messages, initial["tools"], call)
            except ContextBudgetExceeded:
                state = await manager.finalize(eid, "context_budget")
                return {"episode_id": eid, "state": state, "messages": messages}
            turn.generation["patch_context"] = {
                key: binding[key] for key in ("candidate", "source_sha256")
            }
            write_json(call / "turn.json", asdict(turn))
        feedback = await manager.step(eid, f"{request_id}-{index}", turn.action, turn.generation)
        write_json(call / "feedback.json", feedback)
        messages.append(turn.message)
        messages.extend(feedback_messages(turn, feedback))
        index += 1
        if feedback["terminal"]:
            return {"episode_id": eid, "state": feedback["state"], "messages": messages}
