from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TaskType = Literal["html", "svg", "threejs", "blender", "ascii", "chart"]
Status = Literal["ok", "failed", "unknown"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def safe_relative(value: str) -> str:
    p = PurePosixPath(value)
    if (not value or p.is_absolute() or ".." in p.parts or "\\" in value
            or "\x00" in value or str(p) != value or ":" in value):
        raise ValueError(f"Noncanonical workspace path: {value!r}")
    return value


class Blob(Strict):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size: int = Field(ge=0)
    media_type: str = "application/octet-stream"


class ImageInput(Strict):
    blob: Blob
    role: Literal["target", "candidate_render", "crop", "extra_view"]
    observation_id: str = "target"


class Artifact(Strict):
    task_type: TaskType
    entrypoint: str
    files: dict[str, Blob]
    assets: dict[str, Blob] = Field(default_factory=dict)
    dialect: str = "native"
    dependencies: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def paths(self):
        for p in [self.entrypoint, *self.files, *self.assets]:
            safe_relative(p)
        if self.entrypoint not in self.files:
            raise ValueError("Entrypoint is not in source files")
        if self.files.keys() & self.assets.keys():
            raise ValueError("Asset shadows source file")
        return self


class Observation(Strict):
    id: str = "target"
    width: int = Field(default=512, ge=64, le=4096)
    height: int = Field(default=512, ge=64, le=4096)
    background: str = "white"
    camera: dict[str, Any] | None = None
    time_seconds: float = Field(default=0, ge=0, le=3600)
    frame: int = Field(default=1, ge=0)
    actions: list[dict[str, Any]] = Field(default_factory=list)
    readiness: Literal["document", "webgl"] = "document"
    options: dict[str, Any] = Field(default_factory=dict)


class VideoInput(Strict):
    source_ref: Blob
    decode_manifest_ref: Blob
    duration_seconds: float = Field(gt=0, le=3600)
    stream_index: int = Field(default=0, ge=0)
    clip_start_seconds: float = Field(default=0, ge=0)
    audio_policy: Literal["ignored"] = "ignored"
    representation: Literal["timestamped_images"] = "timestamped_images"


class Task(Strict):
    schema_version: str = "vision2code.task.v1"
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")
    task_type: TaskType
    output_dialect: str = "native"
    task_variant: str = "native"
    pairing_policy: Literal["legacy", "provided_target", "self_render"] = "legacy"
    route: Literal["A", "B", "C"]
    query: str = Field(min_length=1)
    input_modality: Literal["image", "video"] = "image"
    video: VideoInput | None = None
    images: list[ImageInput] = Field(default_factory=list)
    reference_artifact: Blob | None = None
    allowed_assets: dict[str, Blob] = Field(default_factory=dict)
    observations: list[Observation] = Field(default_factory=lambda: [Observation()])
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    source: dict[str, Any] = Field(default_factory=dict)
    license: str | None = None
    family_id: str
    split_group_id: str
    split: Literal["train", "adaptation_dev", "clean_dev", "test"] = "train"
    parent_sample_id: str | None = None
    student_draft: Blob | None = None
    student_checkpoint: str | None = None
    student_model: str | None = None
    feedback_refs: list[Blob] = Field(default_factory=list)
    initial_execution_ref: Blob | None = None
    initial_render_ref: Blob | None = None

    @model_validator(mode="after")
    def inputs(self):
        if (self.initial_execution_ref is None) != (self.initial_render_ref is None):
            raise ValueError("Initial execution and render references must be supplied together")
        if self.initial_execution_ref is not None and self.route != 'C':
            raise ValueError("Only real student-edit tasks may carry initial execution evidence")
        if self.task_type == 'chart' and self.output_dialect not in ('python', 'tikz'):
            raise ValueError('Chart output_dialect must be python or tikz')
        if self.task_type == 'ascii' and (self.output_dialect not in ('native','ascii') or self.task_variant not in ('native','screenshot_recovery','image_abstraction')):
            raise ValueError('Invalid ASCII contract')
        if self.pairing_policy == 'provided_target' and not any(i.role == 'target' for i in self.images):
            raise ValueError('Provided-target pairing needs the original target image')
        if len({o.id for o in self.observations}) != len(self.observations):
            raise ValueError("Duplicate observation ID")
        if self.route == "A" and self.reference_artifact is None:
            raise ValueError("Route A needs a source artifact")
        if self.route in ("B", "C") and not any(x.role == "target" for x in self.images):
            raise ValueError("Reconstruction needs a target image")
        if self.input_modality == "video":
            if self.video is None or self.task_type not in ("html", "svg", "threejs", "blender", "chart"):
                raise ValueError("Video requires a supported temporal code task and metadata")
            targets = [im for im in self.images if im.role == "target"]
            if len(targets) < 2 or len({im.observation_id for im in targets}) != len(targets):
                raise ValueError("Video requires distinct, timestamped target frames")
            observations = {o.id: o for o in self.observations}
            if any(im.observation_id not in observations for im in targets):
                raise ValueError("Video target frame has no timestamped observation")
            times = [observations[im.observation_id].time_seconds for im in targets]
            if times != sorted(set(times)) or times[-1] > self.video.duration_seconds:
                raise ValueError("Video frame times must be ordered, distinct and within duration")
        elif self.video is not None:
            raise ValueError("Video metadata requires input_modality=video")
        if self.route == "C":
            if self.split not in ("train", "adaptation_dev"):
                raise ValueError("Student error mining cannot consume clean dev or test")
            if not self.student_draft or not self.student_checkpoint or not self.feedback_refs:
                raise ValueError("Route C requires a real, versioned student draft and feedback")
            if self.student_model != 'Qwen3.5-27B':
                raise ValueError("Student must be Qwen3.5")
        for p in self.allowed_assets:
            safe_relative(p)
        return self


class Diagnostic(Strict):
    code: str
    message: str = ""
    kind: Literal["input", "model", "infrastructure", "quality", "protocol"] = "infrastructure"
    evidence: list[Blob] = Field(default_factory=list)


class ExecutionParams(Strict):
    runtime_profile: str
    timeout_seconds: int = Field(default=120, ge=1, le=3600)
    mode: str = "build"


class RenderParams(Strict):
    execution_ref: Blob
    observations: list[Observation]
    settle_ms: int = Field(default=350, ge=0, le=10000)


class Result(Strict):
    schema_version: str = "vision2code.result.v1"
    operation: Literal["execute", "render", "reward"]
    task_type: TaskType
    status: Status
    artifact_ref: Blob
    runtime_identity: str
    params_hash: str
    images: list[ImageInput] = Field(default_factory=list)
    artifacts: dict[str, Blob] = Field(default_factory=dict)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    seconds: float = 0
    extensions: dict[str, Any] = Field(default_factory=dict)


class RewardParams(Strict):
    profile: str
    # These names are fixed by the recipe, never supplied by generated page/code.
    required_checks: list[str] = Field(default_factory=lambda: ["execution", "render", "content", "think_binding", "observation_quality", "requirements", "review_acceptance"])
    human_review_ref: Blob | None = None


class RewardResult(Result):
    decision: Literal["accept", "reject", "review"]
    score: float | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    checks: dict[str, Literal["pass", "fail", "unknown"]]
    feedback: list[str] = Field(default_factory=list)
    evidence_refs: list[Blob] = Field(default_factory=list)


class Think(Strict):
    text: str = Field(min_length=1)
    emission: Literal["native_reasoning", "explicit_analysis"]
    conditioning: Literal["image_query", "image_query_reference_code", "image_query_draft_feedback", "selected_trace"]
    purpose: Literal["direct", "repair", "tool_step"]
    raw_response_ref: Blob
    teacher_revision: str
    request_fingerprint: str
    alignment_fingerprint: str | None = None
    alignment_ref: Blob | None = None

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Blank think")
        return value


class Candidate(Strict):
    id: str
    task_ref: Blob
    artifact_ref: Blob
    supervision_type: Literal["direct", "repair", "trajectory"] = "direct"
    think: Think | None = None
    execution_ref: Blob | None = None
    render_ref: Blob | None = None
    reward_ref: Blob | None = None
    trajectory_ref: Blob | None = None
    model_review_ref: Blob | None = None
    parent_candidate_id: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    selection_reason: str | None = None


class ReviewParams(Strict):
    profile: str | None = None
    max_output_tokens: int = Field(default=8192, ge=1)


class ModelReviewResult(Strict):
    schema_version: str = 'vision2code.model_review.v1'
    task_type: TaskType
    subject_identity: str
    profile: str
    profile_identity: str
    status: Status
    decision: Literal['pass', 'fail', 'unknown']
    score: float | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, Literal['pass', 'fail', 'unknown']] = Field(default_factory=dict)
    evidence: dict[str, list[str]] = Field(default_factory=dict)
    feedback: list[str] = Field(default_factory=list)
    raw_response_ref: Blob | None = None
    teacher_revision: str | None = None
    requested_model: str | None = None
    reported_model: str | None = None
    request_fingerprint: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    completed: bool = False
    extensions: dict[str, Any] = Field(default_factory=dict)
