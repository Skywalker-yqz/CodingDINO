# SPDX-License-Identifier: Apache-2.0
"""Resolve Vision2Code input/output task prompts and prepare sandbox task workspaces."""

import hashlib
import io
import mimetypes
from pathlib import Path
from typing import Any

from PIL import Image
import yaml

from .images import rgb_on_white
from vision2code.core.types import ImageInput, Observation, Task
from vision2code.media.video import decode_video
from vision2code.task_registry import domain


def read_task_prompts(path: Path) -> dict[str, str]:
    prompts = yaml.safe_load(path.read_text())["prompts"]
    expected = {
        f"{mode}2{kind}"
        for mode in ("img", "video")
        for kind in ("html", "svg", "threejs", "blender", "pythoncode")
    }
    if set(prompts) != expected or any(
        not isinstance(p, str) or not p.strip() for p in prompts.values()
    ):
        raise ValueError(
            "Task prompts must define exactly the ten supported input/output classes"
        )
    return prompts


def resolve_task_prompt(
    prompts: dict[str, str],
    modality: str,
    output: str,
    task_instruction: str | None,
) -> dict[str, Any]:
    """Select canonical task prompt by modality and output target."""
    if modality not in ("image", "video"):
        raise ValueError(f"Unsupported input modality: {modality}")
    task_class = f"{'img' if modality == 'image' else 'video'}2{output}"
    template = prompts[task_class]
    prompt = template
    if task_instruction:
        prompt += "\nOriginal task instruction:\n" + task_instruction
    return dict(
        task_class=task_class,
        task_prompt_sha256=hashlib.sha256(template.encode()).hexdigest(),
        task_instruction=task_instruction,
        user_prompt=prompt,
        user_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    )


def prompt_and_notes(row: dict[str, Any], config: Any) -> tuple[str, str | None]:
    """Apply video instruction delivery policy."""
    instruction = row.get("task_instruction")
    if (
        row["modality"] != "video"
        or config.video_instruction_delivery == "inline"
        or not instruction
    ):
        return row["user_prompt"], None
    suffix = "\nOriginal task instruction:\n" + instruction
    if not row["user_prompt"].endswith(suffix):
        raise ValueError(
            "Original instruction does not match the resolved task prompt"
        )
    query = row["user_prompt"][: -len(suffix)]
    query += (
        "\nThe supplied video frames and timestamps define the complete reconstruction target. "
        "Original prose is preserved in read-only source_instruction.txt for optional background context; "
        "it may describe a longer video or a different task. Read it only if a visible subject is unclear, "
        "and do not add content or timing absent from the supplied clip."
    )
    return query, instruction


def prepare_task(row: dict[str, Any], root: Path, store: Any, config: Any):
    if (
        row.get("input_sha256") is not None
        and hashlib.sha256(Path(row["input_path"]).read_bytes()).hexdigest()
        != row["input_sha256"]
    ):
        raise ValueError("Input bytes changed after dataset manifest freeze")
    task_type = "chart" if row["output"] == "pythoncode" else row["output"]
    dialect = "python" if task_type == "chart" else "native"
    profile_key = ("video_" if row["modality"] == "video" else "") + task_type
    runtime = config.runtime_profiles[config.task_profiles[profile_key]]
    spec = domain(task_type, dialect=dialect, contract=runtime.get("contract"))
    if row["modality"] == "video":
        video, images, observations, _ = decode_video(
            Path(row["input_path"]),
            root / "decode",
            store,
            frame_count=config.video_frames,
            max_side=config.video_max_side,
            fps=config.video_fps,
            max_frames=config.video_max_frames,
        )
    else:
        p = Path(row["input_path"])
        with Image.open(p) as im:
            width, height = im.size
            visible = io.BytesIO()
            rgb_on_white(im).save(visible, format="PNG")
        scale = min(1, 4096 / max(width, height))
        observations = [
            Observation(
                width=max(64, round(width * scale)),
                height=max(64, round(height * scale)),
            )
        ]
        images = [
            ImageInput(
                blob=store.put(visible.getvalue(), "image/png"), role="target"
            )
        ]
        video = None
    if task_type == "threejs":
        for o in observations:
            o.readiness = "webgl"
    assets = {}
    for name, asset in row.get("allowed_assets", {}).items():
        content = Path(asset["path"]).read_bytes()
        if "sha256" in asset and hashlib.sha256(content).hexdigest() != asset["sha256"]:
            raise ValueError("Allowed input asset changed after dataset freeze")
        assets[name] = store.put(
            content, mimetypes.guess_type(name)[0] or "application/octet-stream"
        )
    query, notes = prompt_and_notes(row, config)
    if notes is not None:
        assets["source_instruction.txt"] = store.put(
            notes.encode("utf-8"), "text/plain"
        )
    if task_type in {"html", "threejs"} and config.threejs_asset is not None:
        assets["three.module.js"] = store.put(
            config.threejs_asset.read_bytes(), "text/javascript"
        )
    helper_guidance = ""
    if task_type == "blender" and config.use_geometry_helpers:
        helper = Path(__file__).parent / "assets/v2c_geometry.py"
        assets["v2c_geometry.py"] = store.put(helper.read_bytes(), "text/x-python")
        helper_guidance = (
            "\nOptional generic native Blender helpers are provided as v2c_geometry.py. "
            "Read it if needed; import v2c_geometry as g. API: g.material(name, rgb_or_rgba, roughness=.5, metallic=0); "
            "g.noise_material(name, color_a, color_b, scale=8, roughness=.7, bump=.08) for procedural texture; "
            "g.mesh(name, vertices, faces, mat=None, smooth=True); "
            "g.tube(name, points_xyz, radii, mat=None, smooth=True); "
            "g.ribbon(name, points_xyz, widths, mat=None, normal=(0,0,1), thickness=0); "
            "g.lathe(name, profile_radius_z, mat=None, segments=48, caps=True). "
            "Radii/widths are scalars or per-point lists; widths are full widths. Helpers return objects, "
            "use world coordinates and never change another object's transform or active selection. "
            "Set local object coordinates then transform the returned object once. These are primitives, "
            "not prebuilt subjects: choose the geometry and parameters from the visible target."
        )
    task = Task(
        id=row["sample_id"],
        task_type=task_type,
        output_dialect=dialect,
        route="B",
        pairing_policy="provided_target",
        input_modality=row["modality"],
        query=query
        + (
            "\nOriginal permitted assets are available under assets/ and contact sheets under stitched_assets/. Inspect and use relevant local assets; do not use any reference HTML."
            if row.get("allowed_assets")
            else ""
        )
        + "\n"
        + spec["guidance"]
        + helper_guidance
        + f"\nViewport: {observations[0].width} x {observations[0].height}. Entrypoint: {spec['entrypoint']}.",
        images=images,
        video=video,
        observations=observations,
        allowed_assets=assets,
        family_id=row.get("task_group", row.get("output", "vision2code")),
        split_group_id=row.get("source_split_group_id", row["sample_id"]),
        split=row.get("source_split", "test"),
    )
    artifact = store.artifact(
        task_type,
        spec["entrypoint"],
        {spec["entrypoint"]: spec["initial"]},
        assets=assets,
        dialect=dialect,
    )
    return store.put_json(task), artifact
