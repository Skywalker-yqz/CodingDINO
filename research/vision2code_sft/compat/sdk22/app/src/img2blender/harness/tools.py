"""Single source of truth for model-visible tools and argument validation."""

import ast
import json
import math
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from img2blender.config import Config
from img2blender.errors import ProtocolError
from img2blender.storage import source_hash


class Build(Config):
    code: str = Field(min_length=1)
    diagnosis: str = Field(min_length=1)


class Replacement(Config):
    old: str = Field(min_length=1)
    new: str


class Patch(Config):
    base: str
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    replacements: list[Replacement] = Field(min_length=1)
    diagnosis: str = Field(min_length=1)


class Parameters(Config):
    base: str
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    values: dict[str, float | int | str | bool | list]
    diagnosis: str = Field(min_length=1)


class Search(Config):
    query: str = Field(min_length=1, max_length=400)


class Inspect(Config):
    candidate: str | None = None
    image: Literal["reference", "color", "white", "alternate", "silhouette"]
    box: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def valid_box(self):
        if self.box and (
            not all(math.isfinite(v) and 0 <= v <= 1 for v in self.box)
            or self.box[2] <= self.box[0]
            or self.box[3] <= self.box[1]
        ):
            raise ValueError("box must be normalized [left, top, right, bottom]")
        return self


class View(Config):
    base: str
    azimuth: float = Field(allow_inf_nan=False)
    elevation: float = Field(ge=-89, le=89, allow_inf_nan=False)
    zoom: float = Field(default=1, gt=0.1, le=10, allow_inf_nan=False)
    projection: Literal["ORTHO", "PERSP"] = "ORTHO"
    commit: bool = False


class Evidence(Config):
    candidate: str


class Finish(Config):
    candidate: str | None = None
    diagnosis: str = Field(min_length=1)


class GiveUp(Config):
    reason: str = Field(min_length=1)


class CurrentPatch(Patch):
    base: str = "current"
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class CurrentParameters(Parameters):
    base: str = "current"
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class Analyze(Config):
    image_specification: dict
    geometry_contract: dict
    diagnosis: str = Field(min_length=1)


class Review(Config):
    candidate: str
    review: dict
    diagnosis: str = Field(min_length=1)


class ShapeChallenge(Config):
    candidate: str
    challenge: dict
    diagnosis: str = Field(min_length=1)


# The same schemas produce native tool declarations and validate JSON-mode actions.
TOOL_TYPES = {
    "blender_build": (Build, "Build a complete Blender script from an empty scene."),
    "blender_patch": (
        Patch,
        "Apply exact unique replacements to a named source version and rebuild.",
    ),
    "blender_set_parameters": (Parameters, "Change existing literal PARAMS entries and rebuild."),
    "blender_search_api": (Search, "Search the pinned Blender API manual."),
    "blender_probe": (
        Build,
        "Run a bounded Blender probe; return RESULT. Does not select an asset.",
    ),
    "blender_inspect_image": (Inspect, "Inspect or crop an existing reference or candidate image."),
    "blender_set_view": (
        View,
        "Render another view of an existing scene without modifying geometry.",
    ),
    "blender_read_evidence": (
        Evidence,
        "Read the full archived execution evidence for a candidate.",
    ),
    "blender_finish": (Finish, "Select your best successful asset and finish."),
    "blender_give_up": (GiveUp, "Stop without delivering an asset."),
}

WORKFLOW_TOOLS = {
    "blender_analyze_reference": (
        Analyze,
        "Record image-specific analysis and geometry before modeling; preserve the fixed task scope.",
    ),
    "blender_review_candidate": (
        Review,
        "Compare the exact candidate's real RGB/clay views to the original; record structured self-review, not a success claim.",
    ),
    "blender_shape_challenge": (
        ShapeChallenge,
        "Recheck at least three defining shapes directly against the reference before technical qualification.",
    ),
}


def tool_types(self_review):
    tools = dict(TOOL_TYPES)
    if self_review:
        tools.update(WORKFLOW_TOOLS)
        for name, cls in (
            ("blender_patch", CurrentPatch),
            ("blender_set_parameters", CurrentParameters),
        ):
            tools[name] = cls, tools[name][1]
    return tools


def declarations(self_review=False) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": cls.model_json_schema(),
            },
        }
        for name, (cls, description) in tool_types(self_review).items()
    ]


def parse_action(action: dict, self_review=False):
    try:
        name = action["name"]
        cls = tool_types(self_review)[name][0]
        return name, cls.model_validate(action["arguments"])
    except (KeyError, TypeError, ValidationError) as exc:
        raise ProtocolError(str(exc)) from exc


def from_message(message: dict) -> dict:
    calls = message.get("tool_calls") or []
    if len(calls) == 1:
        call = calls[0]
        args = call["function"]["arguments"]
        return {
            "name": call["function"]["name"],
            "arguments": json.loads(args) if isinstance(args, str) else args,
            "call_id": call["id"],
        }
    if calls:
        raise ProtocolError("Exactly one tool call per turn is required")
    content = message.get("content", "").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    action = json.loads(content)
    if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
        raise ProtocolError("JSON mode requires {name, arguments}")
    return action


def source_gate(code: str, byte_limit: int) -> None:
    if len(code.encode()) > byte_limit:
        raise ProtocolError("Source byte limit exceeded")
    allowed = {
        "bpy",
        "bmesh",
        "math",
        "mathutils",
        "random",
        "json",
        "collections",
        "itertools",
        "functools",
        "statistics",
        "numpy",
    }
    forbidden = {"exec", "eval", "open", "compile", "__import__", "globals", "locals"}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ProtocolError(str(exc)) from exc
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            if any(m.split(".")[0] not in allowed for m in modules):
                raise ProtocolError("Import outside permitted modules")
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise ProtocolError("Disallowed host operation: " + node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ProtocolError("Dunder introspection is not permitted")


def apply_patch(source: str, action: Patch) -> str:
    if action.source_sha256 is not None and source_hash(source) != action.source_sha256:
        raise ProtocolError("Patch base hash mismatch")
    for replacement in action.replacements:
        if source.count(replacement.old) != 1:
            raise ProtocolError("Patch old text must match exactly once")
        source = source.replace(replacement.old, replacement.new, 1)
    return source


def set_parameters(source: str, action: Parameters) -> str:
    if action.source_sha256 is not None and source_hash(source) != action.source_sha256:
        raise ProtocolError("Parameter base hash mismatch")
    tree = ast.parse(source)
    assignments = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in n.targets)
    ]
    if len(assignments) != 1:
        raise ProtocolError("Require exactly one top-level literal PARAMS assignment")
    node = assignments[0]
    try:
        current = ast.literal_eval(node.value)
    except (ValueError, TypeError) as exc:
        raise ProtocolError("PARAMS must be literal") from exc
    if not isinstance(current, dict) or not set(action.values) <= current.keys():
        raise ProtocolError("Only existing PARAMS keys can be updated")
    current.update(action.values)
    lines = source.splitlines(keepends=True)
    start = sum(len(s.encode()) for s in lines[: node.value.lineno - 1]) + node.value.col_offset
    end = (
        sum(len(s.encode()) for s in lines[: node.value.end_lineno - 1]) + node.value.end_col_offset
    )
    raw = source.encode()
    return (raw[:start] + repr(current).encode() + raw[end:]).decode()
