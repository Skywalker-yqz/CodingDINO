"""Durable task/tool state shared by offline and NeMo callers.

Receipts commit before state updates. A persisted tool result can finish evaluation
after a crash; an in-flight execution without that result is never blindly repeated.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from img2blender.blender.signatures import geometry_matches, model_evidence
from img2blender.config import RunConfig
from img2blender.errors import InfrastructureError, InterruptedAction, ProtocolError
from img2blender.storage import async_locked, digest, file_hash, read_json, source_hash, write_json
from img2blender.tasks import TaskSpec

from . import workflow
from .tools import apply_patch, declarations, parse_action, set_parameters, source_gate

BUILD_TOOLS = {"blender_build", "blender_patch", "blender_set_parameters"}


class EpisodeManager:
    def __init__(self, config: RunConfig, executor, evaluator):
        self.config = config
        self.executor = executor
        self.evaluator = evaluator
        self.root = config.output / "episodes"
        package = Path(__file__).parents[1]
        self.identity = digest(
            {
                "config": config.model_dump(mode="json"),
                "executor": executor.identity(),
                "sources": {
                    str(p.relative_to(package)): file_hash(p)
                    for p in package.rglob("*")
                    if p.suffix in (".py", ".txt")
                },
            }
        )

    def directory(self, episode_id):
        if not re.fullmatch(r"[a-f0-9]{32}", episode_id):
            raise ProtocolError("Invalid episode ID")
        return self.root / episode_id

    async def create(self, task: TaskSpec, request_id: str) -> dict:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id):
            raise ProtocolError("Invalid request ID")
        task.verify()
        eid = hashlib.sha256(request_id.encode()).hexdigest()[:32]
        folder = self.directory(eid)
        async with async_locked(folder / ".lock"):
            record = task.model_dump(mode="json")
            if (folder / "state.json").exists():
                state = read_json(folder / "state.json")
                if state["task_hash"] != digest(record) or state["runtime"] != self.identity:
                    raise ProtocolError("Existing episode belongs to another task or runtime")
                return self.initial(eid)
            if task.reference:
                with Image.open(task.reference) as im:
                    ImageOps.exif_transpose(im).convert("RGB").save(folder / "reference.png")
                write_json(
                    folder / "reference.json",
                    {
                        "source_sha256": task.reference_sha256,
                        "frozen_sha256": file_hash(folder / "reference.png"),
                    },
                )
            write_json(folder / "task.json", record)
            system = (Path(__file__).parents[1] / "prompts/system.txt").read_text()
            policy_review = self.config.workflow.self_review and task.reference is not None
            if task.reference and (self.config.evaluation.mode == "data" or policy_review):
                system += (
                    "\n" + (Path(__file__).parents[1] / "prompts/image_geometry.txt").read_text()
                )
                system += (
                    "\n"
                    + (Path(__file__).parents[1] / "prompts/manufactured_geometry.txt").read_text()
                )
            if policy_review:
                system += "\nSelf-review profile: base=current binds a patch to the exact source shown in the preceding observation.\n"
                system += "\n" + (Path(__file__).parents[1] / "prompts/self_review.txt").read_text()
                system += (
                    "\nREFERENCE ANALYSIS CONTRACT:\n"
                    + (Path(__file__).parents[1] / "prompts/describe.txt").read_text()
                )
                system += "\nGEOMETRY CONTRACT:\n" + workflow.geometry_spec.PROMPT
            if not self.config.blender.require_checks:
                system += "\nNumerical CHECKS are optional in this RL profile. No reviewer or metric feedback is supplied."
            system += "\nBudgets: " + json.dumps(self.config.budget.model_dump())
            content = [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "instruction": task.instruction,
                            "scope": task.scope,
                            "required_tools": task.required_tools,
                            "requirements": task.requirements,
                        },
                        ensure_ascii=False,
                    ),
                }
            ]
            if task.reference:
                content.append({"type": "image", "path": str(folder / "reference.png")})
            if task.seed_source:
                seed = task.seed_source.read_text()
                (folder / "seed.py").write_text(seed)
                content.append(
                    {
                        "type": "text",
                        "text": "Initial source for repair (not yet verified):\n" + seed,
                    }
                )
            write_json(
                folder / "messages.json",
                [{"role": "system", "content": system}, {"role": "user", "content": content}],
            )
            state = {
                "episode_id": eid,
                "task_hash": digest(record),
                "runtime": self.identity,
                "status": "active",
                "actions": 0,
                "builds": 0,
                "queries": 0,
                "generated_tokens": 0,
                "selected": None,
                "candidates": {},
                "pending": None,
                "pending_action": None,
                "termination_reason": None,
                "evaluation": None,
                "self_review": policy_review,
                "analysis": None,
                "pending_review": None,
                "preflight_failures": 0,
            }
            write_json(folder / "state.json", state)
            write_json(
                folder / "protocol.json",
                {
                    "version": 2 if policy_review else 1,
                    "tools": declarations(policy_review),
                    "runtime": self.identity,
                },
            )
        return self.initial(eid)

    def initial(self, eid):
        folder = self.directory(eid)
        state = read_json(folder / "state.json")
        self.validate_runtime(state)
        return {
            "episode_id": eid,
            "state": state,
            "messages": read_json(folder / "messages.json"),
            "tools": declarations(state.get("self_review", False)),
            "limits": self.config.budget.model_dump(),
        }

    def validate_runtime(self, state):
        if state["runtime"] != self.identity:
            raise InfrastructureError("Runtime changed during episode")

    async def evaluate(self, eid, ident):
        folder = self.directory(eid)
        async with async_locked(folder / ".lock"):
            state = read_json(folder / "state.json")
            self.validate_runtime(state)
            if state["pending"]:
                raise InterruptedAction("Resume the unresolved action before separate evaluation")
            candidate = self.candidate(folder, state, ident)
            return await self.evaluator.assess(
                self.evaluation_task(folder), candidate, read_json(candidate / "execution.json")
            )

    def candidate(self, folder, state, ident):
        if ident not in state["candidates"]:
            raise ProtocolError("Unknown candidate: " + str(ident))
        return folder / "actions" / ident

    async def step(self, eid, request_id, action, generation):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", request_id):
            raise ProtocolError("Invalid step request ID")
        folder = self.directory(eid)
        fingerprint = digest([action, generation])
        async with async_locked(folder / ".lock"):
            receipt = folder / "receipts" / (request_id + ".json")
            if receipt.exists():
                old = read_json(receipt)
                if old["fingerprint"] != fingerprint:
                    raise ProtocolError("Request ID reused with different content")
                state = read_json(folder / "state.json")
                if state["pending"] == request_id:
                    write_json(folder / "state.json", old["response"]["state"])
                if old["response"]["terminal"]:
                    self._save_result(folder, old["response"]["state"])
                return old["response"]
            state = read_json(folder / "state.json")
            self.validate_runtime(state)
            if state["status"] != "active":
                raise ProtocolError("Episode is terminal")
            attempt_index = state["pending_action"] if state["pending"] else state["actions"]
            attempt = folder / "actions" / f"{attempt_index:04d}"
            if state["pending"]:
                if state["pending"] != request_id:
                    raise InterruptedAction("An earlier action must be resolved first")
                if read_json(attempt / "request.json")["fingerprint"] != fingerprint:
                    raise ProtocolError("Pending request changed")
                if not (attempt / "tool_result.json").exists():
                    raise InterruptedAction(
                        f"Uncertain execution at {attempt}; manual reconciliation required"
                    )
                observation = read_json(attempt / "tool_result.json")
                state = read_json(attempt / "state_after_tool.json")
            else:
                tokens = generation.get("completion_tokens")
                if type(tokens) is not int or not 0 <= tokens <= self.config.budget.turn_tokens:
                    raise InfrastructureError(
                        "Measured completion_tokens missing or outside configured limit"
                    )
                attempt.mkdir(parents=True, exist_ok=True)
                write_json(
                    attempt / "request.json",
                    {"fingerprint": fingerprint, "action": action, "generation": generation},
                )
                state["pending"] = request_id
                state["pending_action"] = state["actions"]
                state["actions"] += 1
                state["generated_tokens"] += tokens
                write_json(folder / "state.json", state)
                try:
                    name, args = parse_action(action, state.get("self_review", False))
                    observation = await self._dispatch(folder, attempt, state, name, args)
                except ProtocolError as exc:
                    observation = {"status": "error", "error_kind": "protocol", "error": str(exc)}
                    if action.get("name") in BUILD_TOOLS:
                        state["preflight_failures"] = state.get("preflight_failures", 0) + 1
                        observation["build_consumed"] = False
                except ValueError as exc:
                    raise InfrastructureError("Trusted execution returned invalid data") from exc
                write_json(attempt / "state_after_tool.json", state)
                write_json(attempt / "tool_result.json", observation)
            task = self.evaluation_task(folder)
            candidate_id = observation.get("candidate")
            if observation.get("built") and candidate_id and not state.get("self_review"):
                candidate = self.candidate(folder, state, candidate_id)
                assessment = await self.evaluator.assess(
                    task, candidate, read_json(candidate / "execution.json")
                )
                observation["assessment"] = assessment
                state["candidates"][candidate_id]["assessment"] = assessment
                if self.config.evaluation.mode == "data":
                    usable = [
                        (value.get("assessment", {}).get("rank", []), key)
                        for key, value in state["candidates"].items()
                        if value["valid"] and value.get("assessment", {}).get("rank")
                    ]
                    if usable:
                        state["selected"] = max(usable)[1]
                    if assessment.get("accepted"):
                        state["selected"] = candidate_id
                        observation["finish"] = "accepted"
            truncated = generation.get("finish_reason") == "length"
            if truncated and observation.get("status") not in ("ok", "finished"):
                if self.config.workflow.recover_truncation:
                    observation.update(
                        generation_truncated=True,
                        repair_required=True,
                        truncated_output_trainable=False,
                        trainability_scope="complete_sft_target",
                        native_policy_tokens_preserved=True,
                    )
                else:
                    state["selected"] = None
                    observation["finish"] = "generation_truncated_tool_failure"
            reason = observation.get("finish")
            if state.get("self_review"):
                observation["workflow"] = self._workflow_observation(folder, state)
                if state["preflight_failures"] >= self.config.workflow.preflight_failures:
                    reason = "preflight_budget"
            if not reason and state["actions"] >= self.config.budget.actions:
                reason = "action_budget"
            if reason:
                await self._finalize(folder, state, task, reason)
            observation["remaining"] = {
                "actions": self.config.budget.actions - state["actions"],
                "builds": self.config.budget.builds - state["builds"],
                "queries": self.config.budget.queries - state["queries"],
            }
            observation["selected"] = state["selected"]
            if state.get("self_review"):
                observation["patch_context"] = self.patch_context(folder, state)
            if state.get("self_review") and (
                observation.get("built")
                or action.get("name") in {"blender_review_candidate", "blender_shape_challenge"}
                or observation.get("repair_required")
            ):
                ident = state["pending_review"] or state["selected"]
                if ident:
                    base = folder / "actions" / ident
                    roles = {str(folder / "reference.png"): "original_reference"}
                    roles.update(
                        {
                            str(base / n): role
                            for n, role in (
                                ("color.png", "current_main_color"),
                                ("alternate.png", "current_alternate_geometry"),
                                ("white.png", "current_same_camera_clay"),
                                ("reference_crop.png", "original_scope_crop"),
                                ("outline_overlay.jpg", "uniformly_aligned_diagnostic_overlay"),
                            )
                            if (base / n).is_file()
                        }
                    )
                    observation.update(images=list(roles), image_roles=roles, image_candidate=ident)
            observation["candidates"] = {
                k: {f: v[f] for f in ("source_sha256", "valid")}
                for k, v in state["candidates"].items()
            }
            state["pending"] = None
            state["pending_action"] = None
            response = {
                "observation": observation,
                "terminal": state["status"] == "terminal",
                "state": state,
            }
            write_json(attempt / "observation.json", observation)
            write_json(receipt, {"fingerprint": fingerprint, "response": response})
            write_json(folder / "state.json", state)
            if response["terminal"]:
                self._save_result(folder, state)
            return response

    async def _dispatch(self, folder, attempt, state, name, args):
        task = self.evaluation_task(folder)
        if name in (
            "blender_analyze_reference",
            "blender_review_candidate",
            "blender_shape_challenge",
        ):
            if not state.get("self_review"):
                raise ProtocolError("Policy-owned analysis/review is disabled")
            return await self._workflow_action(folder, attempt, state, task, name, args)
        if state.get("self_review"):
            if name in BUILD_TOOLS and state["analysis"] is None:
                raise ProtocolError("Analyze the original reference before the first build")
            if name in BUILD_TOOLS | {"blender_finish"} and state["pending_review"]:
                raise ProtocolError(
                    "Review the pending candidate's actual renders before editing or finishing"
                )
        worker_task = task.worker_task()
        if (folder / "reference.png").exists():
            with Image.open(folder / "reference.png") as image:
                worker_task["image_size"] = list(image.size)
        build_tools = BUILD_TOOLS
        if name in build_tools or name == "blender_probe":
            if name in ("blender_patch", "blender_set_parameters"):
                if args.base == "current":
                    if not state.get("self_review"):
                        raise ProtocolError(
                            "base=current belongs to the opt-in self-review profile"
                        )
                    binding = read_json(attempt / "request.json")["generation"].get("patch_context")
                    if not binding or not binding.get("candidate"):
                        raise ProtocolError(
                            "base=current requires the harness's recorded model-request binding"
                        )
                    current = self.patch_context(folder, state)
                    if any(
                        binding.get(k) != current.get(k) for k in ("candidate", "source_sha256")
                    ):
                        raise ProtocolError("Current patch base changed since the model request")
                    if (
                        args.source_sha256 is not None
                        and args.source_sha256 != binding["source_sha256"]
                    ):
                        raise ProtocolError("Patch base hash mismatch")
                    args = args.model_copy(
                        update={
                            "base": binding["candidate"],
                            "source_sha256": binding["source_sha256"],
                        }
                    )
                    write_json(attempt / "patch_binding.json", binding)
                elif args.source_sha256 is None:
                    raise ProtocolError(
                        "A named patch base requires source_sha256; use base=current to omit it"
                    )
                base = self.candidate(folder, state, args.base)
                source = (base / "source.py").read_text()
                source = (
                    apply_patch(source, args)
                    if name == "blender_patch"
                    else set_parameters(source, args)
                )
            else:
                source = args.code
            source_gate(source, self.config.blender.source_bytes)
            sha = source_hash(source)
            if name != "blender_probe":
                for ident, existing in state["candidates"].items():
                    if existing["source_sha256"] == sha and not existing.get("view"):
                        if (
                            existing["valid"]
                            and self.config.evaluation.mode != "data"
                            and not state.get("self_review")
                        ):
                            state["selected"] = ident
                        return {
                            "status": "ok" if existing["valid"] else "failed",
                            "candidate": ident,
                            "reused": True,
                            "source_sha256": sha,
                        }
                if state["builds"] >= self.config.budget.builds:
                    raise ProtocolError(
                        "Build budget exhausted; inspect or finish an existing candidate"
                    )
                state["builds"] += 1
            else:
                self._charge_query(state)
            (attempt / "source.py").write_text(source)
            # Reserve the charged build/query before any external execution.
            write_json(folder / "state.json", state)
            report = await self.executor.execute(
                worker_task, source, attempt, mode="probe" if name == "blender_probe" else "build"
            )
            if name == "blender_probe":
                return self._feedback(report)
            ident = attempt.name
            valid = report["status"] == "ok" and (attempt / "scene.blend").is_file()
            state["candidates"][ident] = {"source_sha256": sha, "valid": valid}
            if valid and not state.get("self_review"):
                state["selected"] = ident
            if state.get("self_review") and all(
                (attempt / n).is_file()
                for n in ("scene.blend", "color.png", "white.png", "alternate.png")
            ):
                state["pending_review"] = ident
                diagnostics = workflow.diagnose(task, attempt, report)
            else:
                diagnostics = None
            return {
                **self._feedback(report),
                "candidate": ident,
                "source_sha256": sha,
                "built": True,
                **({"geometry_diagnostics": diagnostics} if diagnostics else {}),
                "images": [
                    str(attempt / n)
                    for n in ("color.png", "white.png", "alternate.png", "outline_overlay.jpg")
                    if (attempt / n).exists()
                ],
            }
        if name == "blender_search_api":
            self._charge_query(state)
            from img2blender.blender.manual import search

            return {"status": "ok", "results": search(self.config.blender.manual, args.query)}
        if name == "blender_read_evidence":
            candidate = self.candidate(folder, state, args.candidate)
            return {
                "status": "ok",
                "evidence": model_evidence(read_json(candidate / "execution.json")),
            }
        if name == "blender_inspect_image":
            if args.image == "reference":
                path = folder / "reference.png"
            else:
                path = self.candidate(folder, state, args.candidate) / (args.image + ".png")
            if not path.is_file():
                raise ProtocolError("Requested image does not exist for this task/candidate")
            dest = attempt / "inspection.png"
            with Image.open(path) as im:
                im = im.convert("RGB")
                if args.box:
                    w, h = im.size
                    im = im.crop(
                        (
                            int(args.box[0] * w),
                            int(args.box[1] * h),
                            max(1, int(args.box[2] * w)),
                            max(1, int(args.box[3] * h)),
                        )
                    )
                im.thumbnail((1280, 1280))
                im.save(dest)
            return {"status": "ok", "images": [str(dest)]}
        if name == "blender_set_view":
            if state.get("self_review") and state["pending_review"] and args.commit:
                raise ProtocolError("Review the pending candidate before committing another camera")
            base = self.candidate(folder, state, args.base)
            if not state["candidates"][args.base]["valid"]:
                raise ProtocolError("View requires a successful scene")
            before = file_hash(base / "scene.blend")
            source = (base / "source.py").read_text()
            shutil.copyfile(base / "source.py", attempt / "source.py")
            write_json(attempt / "view.json", args.model_dump())
            report = await self.executor.execute(
                worker_task,
                source,
                attempt,
                mode="view",
                scene=base / "scene.blend",
                view=args.model_dump(),
            )
            if before != file_hash(base / "scene.blend"):
                raise InfrastructureError("View operation modified the original scene")
            if report["status"] == "ok" and not geometry_matches(
                report["geometry"], read_json(base / "execution.json")["geometry"]
            ):
                raise InfrastructureError("View operation changed geometry")
            if args.commit and report["status"] == "ok":
                state["candidates"][attempt.name] = {
                    "source_sha256": source_hash(source),
                    "valid": True,
                    "view": args.model_dump(),
                }
                if state.get("self_review"):
                    state["pending_review"] = attempt.name
                else:
                    state["selected"] = attempt.name
            return {
                **self._feedback(report),
                "candidate": attempt.name if args.commit and report["status"] == "ok" else None,
                "built": args.commit and report["status"] == "ok",
                "images": [str(attempt / "color.png")] if (attempt / "color.png").exists() else [],
            }
        if name == "blender_finish":
            ident = args.candidate if args.candidate is not None else state["selected"]
            if ident is not None:
                self.candidate(folder, state, ident)
                if not state["candidates"][ident]["valid"]:
                    raise ProtocolError("Cannot finish a failed candidate")
                if state.get("self_review") and not state["candidates"][ident].get("assessment"):
                    raise ProtocolError("Finish requires a reviewed candidate")
            state["selected"] = ident
            return {"status": "finished", "finish": "model_finish"}
        if name == "blender_give_up":
            state["selected"] = None
            return {"status": "finished", "finish": "model_gave_up", "reason": args.reason}
        raise ProtocolError("Unknown tool")

    def _charge_query(self, state):
        if state["queries"] >= self.config.budget.queries:
            raise ProtocolError("Query budget exhausted")
        state["queries"] += 1

    @staticmethod
    def evaluation_task(folder):
        task = TaskSpec.model_validate(read_json(folder / "task.json"))
        state = read_json(folder / "state.json")
        if state.get("analysis"):
            requirements = {**state["analysis"], **task.requirements}
            requirements["require_flat_print"] = task.requirements.get(
                "require_flat_print", False
            ) or state["analysis"].get("require_flat_print", False)
            task = task.model_copy(update={"requirements": requirements})
        if task.reference:
            reference = read_json(folder / "reference.json")
            task = task.model_copy(
                update={
                    "reference": folder / "reference.png",
                    "reference_sha256": reference["frozen_sha256"],
                }
            )
            task.verify()
        return task

    @staticmethod
    def _feedback(report):
        fields = (
            "status",
            "error",
            "error_kind",
            "returncode",
            "self_checks",
            "validation_errors",
            "independent_tool_validation",
            "probe_result",
            "parameters",
            "camera",
            "projected_geometry",
        )
        return model_evidence({key: report[key] for key in fields if key in report})

    @staticmethod
    def patch_context(folder, state):
        ident = state["selected"] or next(reversed(state["candidates"]), None)
        if ident is None:
            return {"candidate": None, "source_sha256": None, "source": ""}
        source = (folder / "actions" / ident / "source.py").read_text()
        sha = source_hash(source)
        if sha != state["candidates"][ident]["source_sha256"]:
            raise InfrastructureError("Candidate source changed outside the harness")
        return {"candidate": ident, "source_sha256": sha, "source": source}

    def _workflow_observation(self, folder, state):
        if state["analysis"] is None:
            return {
                "next": "blender_analyze_reference",
                "fixed_scope": workflow.fixed_scope(self.evaluation_task(folder)),
            }
        pending = state["pending_review"]
        if pending:
            row = state["candidates"][pending]
            stage = "blender_shape_challenge" if row.get("review") else "blender_review_candidate"
            prompt = "shape_challenge.txt" if row.get("review") else "image_review.txt"
            return {
                "next": stage,
                "candidate": pending,
                "instruction": (Path(__file__).parents[1] / "prompts" / prompt).read_text(),
                "render_identity": workflow.identity(folder / "actions" / pending),
            }
        return {
            "next": "build_or_finish",
            "selected": state["selected"],
            "analysis": state["analysis"],
            "best_selection_uses_terminal_reward": False,
        }

    async def _workflow_action(self, folder, attempt, state, task, name, args):
        if name == "blender_analyze_reference":
            if state["analysis"] is not None or state["builds"]:
                raise ProtocolError("Initial reference analysis is immutable after modeling starts")
            with Image.open(folder / "reference.png") as image:
                size = list(image.size)
            state["analysis"] = workflow.analyze(task, args, size)
            write_json(folder / "analysis.json", {"origin": "episode_policy", **state["analysis"]})
            write_json(folder / "state.json", state)
            return {"status": "ok", "analysis": state["analysis"], "model_calls_by_environment": 0}
        if args.candidate != state["pending_review"]:
            raise ProtocolError("Review must name the pending rendered candidate")
        candidate = self.candidate(folder, state, args.candidate)
        row = state["candidates"][args.candidate]
        artifacts = workflow.identity(candidate)
        if artifacts["source.py"] != row["source_sha256"]:
            raise InfrastructureError("Self-review source identity changed")
        try:
            if name == "blender_review_candidate":
                review = workflow.image_policy.validate_review(args.review)
                row["review"] = review
                row["review_artifacts"] = artifacts
                write_json(
                    candidate / "policy_review.json", {"artifacts": artifacts, "review": review}
                )
                if workflow.image_policy.gates(review)["gate_passed"]:
                    return {
                        "status": "ok",
                        "self_visual_passed": True,
                        "images": [
                            str(candidate / n) for n in ("color.png", "white.png", "alternate.png")
                        ],
                    }
                challenge = {"gate_passed": False, "reason": "Review requires repair"}
            else:
                if not row.get("review") or row.get("review_artifacts") != artifacts:
                    raise ProtocolError("Shape challenge requires an unchanged reviewed candidate")
                review = row["review"]
                challenge = workflow.image_policy.validate_challenge(args.challenge)
        except (ValueError, TypeError, KeyError) as exc:
            raise ProtocolError("Self-review schema: " + str(exc)) from exc
        assessment = await workflow.assess(
            self.executor,
            task,
            candidate,
            read_json(candidate / "execution.json"),
            review,
            challenge,
            self.identity,
        )
        row["assessment"] = assessment
        state["pending_review"] = None
        state["selected"] = workflow.best_candidate(state)
        return {
            "status": "ok",
            "assessment": assessment,
            "finish": "self_review_accepted" if assessment["accepted"] else None,
        }

    async def _finalize(self, folder, state, task, reason):
        if state.get("self_review"):
            # Even an imperfect self-reviewed deliverable must be technically replayable.
            # Reject failed QA and try the next self-ranked version; never query reward here.
            while state["selected"]:
                row = state["candidates"][state["selected"]]
                assessment = row["assessment"]
                candidate = self.candidate(folder, state, state["selected"])
                if workflow.identity(candidate) != assessment["artifacts"]:
                    raise InfrastructureError("Candidate artifacts changed after self-review")
                if not assessment.get("technical_checked"):
                    assessment["technical_passed"] = await workflow.verify_technical(
                        self.executor, task, candidate, read_json(candidate / "execution.json")
                    )
                    assessment["technical_checked"] = True
                    write_json(candidate / "assessment.json", assessment)
                if assessment["technical_passed"]:
                    break
                state["selected"] = workflow.best_candidate(state)
        candidate = self.candidate(folder, state, state["selected"]) if state["selected"] else None
        if state.get("self_review") and self.config.evaluation.mode == "data":
            evaluation = (
                state["candidates"][state["selected"]].get("assessment", {})
                if candidate
                else {"accepted": False, "status": "no_reviewed_asset"}
            )
        else:
            evaluation = await self.evaluator.terminal(task, candidate, state)
        state.update(status="terminal", termination_reason=reason, evaluation=evaluation)

    @staticmethod
    def _save_result(folder, state):
        task = read_json(folder / "task.json")
        write_json(folder / "result.json", {"task_id": task["id"], **state})

    async def finalize(self, eid, reason):
        folder = self.directory(eid)
        async with async_locked(folder / ".lock"):
            state = read_json(folder / "state.json")
            self.validate_runtime(state)
            if state["pending"]:
                raise InterruptedAction("Cannot finalize an unresolved action")
            if state["status"] != "terminal":
                task = self.evaluation_task(folder)
                await self._finalize(folder, state, task, reason)
                write_json(folder / "state.json", state)
            self._save_result(folder, state)
            return state
