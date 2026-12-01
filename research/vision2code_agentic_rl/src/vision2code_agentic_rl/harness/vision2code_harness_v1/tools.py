# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified eight-tool Vision2Code Harness v1 gateway with merged render & closeout."""

import copy
import json
import re
from pathlib import Path
from typing import Any

from vision2code.agents.gateway import AgentGateway
from vision2code.agents.video_input import manifest
from vision2code.core.async_io import run_io
from vision2code.core.types import Artifact, Blob, Result
from vision2code.harness import Harness

from .feedback import details_text, project_tool_feedback


class Vision2CodeTools(AgentGateway):
    """Isolated execution/render gateway with one public render budget and 8 tools."""

    VERSION = "vision2code_harness_v1"

    def __init__(
        self,
        harness: Harness,
        task_ref: Blob,
        artifact_ref: Blob,
        directory: Path,
        profile: str,
        limits: dict[str, Any],
    ) -> None:
        state_file = directory / "tool_state.json"
        if state_file.exists():
            state = json.loads(state_file.read_text())
            if state.get("harness_version") != self.VERSION:
                raise ValueError(
                    f"{self.VERSION} requires its own episode directory; another harness version cannot be resumed"
                )
        super().__init__(
            harness,
            task_ref,
            artifact_ref,
            directory,
            profile,
            {**limits, "candidate_visual_review": False},
        )
        self.closeout = False
        self.state["harness_version"] = self.VERSION
        self.save()

    @property
    def is_video2blender(self) -> bool:
        """Scope closeout policy to video inputs reconstructed as Blender scenes."""
        return self.task.input_modality == "video" and self.task.task_type == "blender"

    def complete_render(self, reference: Any) -> bool:
        if not reference:
            return False
        rendered = self.store.json(Blob.model_validate(reference), Result)
        return rendered.status == "ok" and {
            o.id for o in self.task.observations
        } == {i.observation_id for i in rendered.images}

    def verified_current_render(self) -> bool:
        """Require a complete successful render of this exact immutable source."""
        reference = self.state.get("last_render")
        if not self.complete_render(reference):
            return False
        rendered = self.store.json(Blob.model_validate(reference), Result)
        return rendered.artifact_ref == self.workspace.current

    def candidates_summary(self) -> list[dict[str, Any]]:
        """Do not advertise historical candidates."""
        return []

    def remaining_budget(self) -> dict[str, Any]:
        return {
            "renders": max(0, self.limits["max_renders"] - self.state["render_count"]),
            "instruction": (
                "Render includes execution. At zero renders, finish only the unchanged "
                "verified current code. Historical images cannot verify later edits."
            ),
        }

    def declarations(self) -> list[dict[str, Any]]:
        tools = copy.deepcopy(super().declarations())
        tools = [
            t
            for t in tools
            if t["function"]["name"]
            not in {"reward", "img_diff", "execute", "restore_candidate"}
        ]
        for tool in tools:
            function = tool["function"]
            function["description"] = function["description"].replace(
                "execute/render", "render"
            )
            if function["name"] == "render":
                function["description"] = (
                    "Execute the CURRENT artifact if necessary, then render it at the fixed task observations. "
                    "One call covers both stages and consumes one render allowance, including execution/render failures. "
                    "Returns execution errors or current rendered pixels with stable paths and revision. "
                    "Blender also returns execution diagnostics, camera projection and scene bounds. "
                    "After editing, render the new revision before finish."
                )
            elif function["name"] == "finish":
                function["description"] += (
                    " A successful submission ends the episode immediately. If validation fails, "
                    "the tool returns the error without submitting. Correct the arguments or source, "
                    "render any changed source, then call finish again within the remaining budgets."
                )
            elif function["name"] == "view_image":
                props = function["parameters"]["properties"]
                props.pop("include_diff", None)
                props.pop("observation_id", None)
                props["target_path"] = {
                    "type": "string",
                    "description": "Target frame path for compare_current, such as target.png or target_1.png. Defaults to the first target.",
                }
                function["description"] = (
                    "Inspect input or rendered images, labeled crops, or a side-by-side comparison. "
                    "Use path/paths, regions, or compare_current with a target_path. "
                    "bbox and compare_bboxes are [x0,y0,x1,y1] endpoints in original pixels, not [x,y,width,height]. "
                    "Returns pixels and provenance; no difference image or metric."
                )
        return tools

    async def call(
        self, call_id: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        allowed = {t["function"]["name"] for t in self.declarations()}
        if name not in allowed:
            raise ValueError(f"Tool is not available: {name}")
        if name == "view_image" and "include_diff" in arguments:
            raise ValueError("Image difference is not available")
        return await super().call(call_id, name, arguments)

    async def _call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if not self.limits.get("compact_tool_feedback") or name not in (
            "apply_patch",
            "shell_command",
        ):
            return await super()._call(name, args)
        before = (await run_io(self.store.json, self.workspace.current, Artifact)).files
        analysis = dict(self.state["analysis"])
        result = await super()._call(name, args)
        after = (await run_io(self.store.json, self.workspace.current, Artifact)).files
        result["changed_files"] = sorted(
            p for p in before.keys() | after.keys() if before.get(p) != after.get(p)
        )
        changed_analysis = sorted(
            p
            for p in analysis.keys() | self.state["analysis"].keys()
            if analysis.get(p) != self.state["analysis"].get(p)
        )
        if changed_analysis:
            result["changed_analysis_files"] = changed_analysis
        return result

    async def _base_dispatch(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if (
            name == "render"
            and self.task.input_modality == "video"
            and arguments.get("timestamps")
            and self.state["render_count"] >= self.limits["max_renders"] - 1
        ):
            timestamps = arguments["timestamps"]
            complete = (
                isinstance(timestamps, list)
                and all(
                    isinstance(t, (int, float)) and not isinstance(t, bool)
                    for t in timestamps
                )
                and len(timestamps) == len(self.task.observations)
                and all(
                    any(abs(t - o.time_seconds) < 1e-6 for t in timestamps)
                    for o in self.task.observations
                )
            )
            if not complete:
                return {
                    "status": "failed",
                    "code": "full_timeline_render_required",
                    "feedback": (
                        "The final render allowance must cover all declared observations. "
                        "Call render without timestamps, then inspect and explicitly finish. "
                        "No artifact has been submitted."
                    ),
                }
        result = await super()._dispatch(name, arguments)
        if name == "shell_command":
            from .shell_diagnostics import python_stdin_diagnostic

            diagnostic = python_stdin_diagnostic(arguments.get("command"), result)
            if diagnostic is not None:
                result["failure_location"] = diagnostic
        if name == "render" and result.get("status") == "ok":
            complete = self.complete_render(self.state.get("last_render"))
            result["complete_observations"] = complete
            if not complete:
                result["submission_instruction"] = (
                    "This is only a preview. Before finish, call render WITHOUT timestamps "
                    "to verify the complete declared timeline. Reserve one render allowance for this."
                )
            if self.task.input_modality == "image" and self.limits.get(
                "render_comparison"
            ):
                from vision2code.agents.observation_jobs import run_observation
                from vision2code.agents.observations import view

                comparison = await run_observation(
                    view, self, {"compare_current": True, "max_size": 2048}
                )
                result["visible_images"] = [
                    *result["visible_images"],
                    *comparison["visible_images"],
                ]
                result["visual_comparison"] = {
                    "panels": comparison["panels"],
                    "instruction": (
                        "The last image pairs Target (left) and Current render (right). "
                        "Check the actual pixels before deciding whether they match. "
                        "Correct mismatched backgrounds, fills, borders, proportions and missing content first. "
                        "For small details, use view_image with compare_current and compare_bboxes in "
                        "[x0,y0,x1,y1] source coordinates; x1/y1 are endpoints, not width/height. "
                        "No score or difference image is provided."
                    ),
                }
        return result

    async def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name in ("execute", "restore_candidate"):
            raise ValueError(f"Tool is not available in {self.VERSION}: {name}")
        closeout = self.closeout and self.is_video2blender
        if closeout and self.verified_current_render() and name != "finish":
            return {
                "status": "failed",
                "code": "closeout_finish_required",
                "feedback": (
                    "The current source has a successful complete render. "
                    "Closeout preserves this verified revision: call finish now. "
                    "No source has changed and nothing has been submitted."
                ),
            }
        if name == "view_image":
            arguments = self._view_arguments(arguments)
        before = self.state["render_count"]
        charge = name == "render" and before < self.limits["max_renders"]
        result = None
        try:
            result = await self._base_dispatch(name, arguments)
        except Exception:
            if charge:
                self._render_paths({})
            raise
        finally:
            rejected_preview = (
                result is not None
                and result.get("code") == "full_timeline_render_required"
            )
            if charge and not rejected_preview:
                self.state["render_count"] = max(self.state["render_count"], before + 1)
        if name == "render" and result.get("code") not in (
            "full_timeline_render_required",
            "search_execution_budget_exhausted",
        ):
            result = self._render_paths(result)
        result = self._feedback(await self._execution_failure_details(name, result))
        if closeout and name == "render" and result.get("status") == "ok":
            result = {
                **result,
                "visible_images": [],
                "closeout_instruction": (
                    "Inspect execution diagnostics above. If the complete "
                    "timeline is verified, call finish next. Pixels remain in immutable render "
                    "receipts; historical messages and images have not been removed."
                ),
            }
        return result

    def _feedback(self, result: dict[str, Any]) -> dict[str, Any]:
        value = dict(result)
        value.pop("candidates", None)
        if value.get("code") == "search_execution_budget_exhausted" or value.get(
            "feedback", ""
        ).startswith("Search limit reached."):
            if value.get("code") == "search_execution_budget_exhausted":
                value["code"] = "render_budget_exhausted"
            value["feedback"] = (
                "Render budget exhausted. Inspect the current version and explicitly finish "
                "only if its complete render is valid. Do not edit further."
            )
        value.pop("candidate_review", None)
        if "budget_remaining" in value:
            value["budget_remaining"] = self.remaining_budget()
        return value

    async def _execution_failure_details(
        self, name: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        if (
            name != "render"
            or result.get("status") == "ok"
            or not self.state.get("last_execute")
        ):
            return result
        reference = Blob.model_validate(self.state["last_execute"])
        execution = await run_io(self.store.json, reference, Result)
        if execution.status == "ok":
            return result
        path = f"_logs/execution_{reference.sha256[:16]}.json"
        self.state.setdefault("logs", {})[path] = reference.model_dump()
        files = {}
        for index, (art_name, blob) in enumerate(execution.artifacts.items()):
            if (
                blob.media_type.startswith("text/")
                or blob.media_type == "application/json"
            ):
                artifact_path = f"_logs/execution_{reference.sha256[:16]}_{index}.txt"
                self.state["logs"][artifact_path] = blob.model_dump()
                files[art_name] = artifact_path
        feedback = {**result.get("execution_feedback", {}), "details_file": path}
        if files:
            feedback["artifact_files"] = files
        return {**result, "execution_feedback": feedback}

    async def resume_pending(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | None:
        response = await super().resume_pending(name, arguments)
        if response is None:
            return None
        if name == "render":
            response = self._render_paths(response)
        return self._feedback(await self._execution_failure_details(name, response))

    def _targets(self) -> dict[str, str]:
        prepared = manifest(self)
        targets = {
            f["observation_id"]: f["file"]
            for f in (prepared or {}).get("reference_frames", [])
        }
        targets.update(
            {
                im.observation_id: "target.png" if n == 0 else f"target_{n}.png"
                for n, im in enumerate(self.task.images)
                if im.role == "target"
            }
        )
        return targets

    def _view_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        args = dict(arguments)
        if self.task.input_modality == "video":
            size = args.get("max_size", 2048)
            if type(size) is int and 128 <= size <= 2048:
                args["max_size"] = min(size, self.limits.get("video_input_max_edge", 768))
        target = args.pop("target_path", None)
        if "observation_id" in args:
            raise ValueError("Use target_path to select a frame")
        if args.get("compare_current"):
            targets = self._targets()
            if target is None:
                target = next(
                    (p for p in targets.values() if p.startswith("target")), None
                )
            matched = next(
                (key for key, path in targets.items() if path == target), None
            )
            if matched is None:
                raise ValueError(
                    "Unknown target_path; use a target_path from render matched_pairs"
                )
            args["observation_id"] = matched
        elif target is not None:
            raise ValueError("target_path requires compare_current=true")
        return args

    def _render_paths(self, result: dict[str, Any]) -> dict[str, Any]:
        targets = self._targets()
        images = self.state["images"]
        bindings = self.state.setdefault("image_bindings", {})
        aliases, new_images, new_bindings = {}, {}, {}
        reference = result.get("result_ref")
        for item in result.get("images", []):
            key = item["observation_id"]
            target = targets[key]
            path = (
                "render" + target[len("target") :]
                if target.startswith("target")
                else "render_frames/" + Path(target).name
            )
            old = next(
                (
                    p
                    for p, binding in reversed(list(bindings.items()))
                    if binding.get("render_ref") == reference
                    and binding.get("observation_id") == key
                ),
                None,
            )
            if old is None:
                raise ValueError("Rendered frame is missing its version binding")
            aliases[old] = path
            new_images[path] = item["blob"]
            new_bindings[path] = bindings[old]
        visible = [
            im
            for im in result.get("visible_images", [])
            if not im["path"].startswith("candidate_review_")
        ]
        for item in visible:
            old = item["path"]
            if old not in aliases:
                aliases[old] = "render_comparison.png"
                new_images["render_comparison.png"] = item["blob"]
        obsolete = set(self.state.get("active_render_paths", [])) | set(aliases)
        obsolete.update(
            p
            for p in images
            if re.fullmatch(
                r"(?:render_r\d+_\d+_\d+|video_comparison_r\d+_\d+|candidate_review_r\d+_\d+)\.png",
                p,
            )
        )
        for path in obsolete:
            images.pop(path, None)
            bindings.pop(path, None)
        images.update(new_images)
        bindings.update(new_bindings)
        self.state["active_render_paths"] = list(new_images)

        def replace(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: replace(item) for key, item in value.items()}
            if isinstance(value, list):
                return [replace(item) for item in value]
            return aliases.get(value, value) if isinstance(value, str) else value

        return replace({**result, "visible_images": visible})

    def model_feedback(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: self.model_feedback(item)
                for key, item in value.items()
                if key not in ("observation_id", "observation_ids", "candidate_review")
            }
        if isinstance(value, list):
            return [self.model_feedback(item) for item in value]
        return value

    async def actor_feedback(
        self, name: str, result: dict[str, Any], diagnostic_limit: int
    ) -> dict[str, Any]:
        async with self.lock:
            details_file = None
            artifact_files = {}
            if name == "render":
                for index, (filename, ref) in enumerate(
                    result.get("artifacts", {}).items()
                ):
                    blob = Blob.model_validate(ref)
                    if (
                        blob.media_type.startswith("text/")
                        or blob.media_type == "application/json"
                    ):
                        path = f'_logs/artifact_{self.state["actions"]}_{index}_{blob.sha256[:12]}.txt'
                        self.state.setdefault("logs", {})[path] = blob.model_dump()
                        artifact_files[filename] = path
                blob = await run_io(
                    self.store.put, details_text(result).encode(), "application/json"
                )
                details_file = (
                    f'_logs/{name}_{self.state["actions"]}_{blob.sha256[:12]}.json'
                )
                self.state.setdefault("logs", {})[details_file] = blob.model_dump()
                await run_io(self.save)
            feedback = project_tool_feedback(
                name,
                result,
                details_file=details_file,
                diagnostic_limit=diagnostic_limit,
            )
            if artifact_files:
                feedback["artifact_files"] = artifact_files
        return self.model_feedback(feedback)
