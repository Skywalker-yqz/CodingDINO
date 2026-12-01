"""One-way import boundary; runtime modules never import historical pipelines."""

import json
from pathlib import Path

from img2blender.storage import file_hash
from img2blender.tasks import TaskSpec


def convert(row: dict, source: Path) -> TaskSpec:
    ident = row.get("task_id", row.get("id"))
    reference = row.get("image") or row.get("reference_image")
    if reference is None and (source.parent / "inputs" / (ident + ".png")).is_file():
        reference = str(source.parent / "inputs" / (ident + ".png"))
    if reference:
        path = Path(reference)
        if not path.is_absolute():
            path = (source.parent / path).resolve()
    else:
        path = None
    instruction = (
        row.get("instruction") or row.get("prompt") or row.get("spec") or row.get("frozen_spec")
    )
    if not isinstance(instruction, str):
        instruction = json.dumps(instruction or row, ensure_ascii=False)
    requirements = {
        k: row[k]
        for k in (
            "frozen_spec",
            "selected_scope",
            "geometry_contract",
            "image_size",
            "require_flat_print",
            "image_specification",
            "critical_observations",
        )
        if k in row
    }
    if path is None and "frozen_spec" not in requirements:
        requirements["frozen_spec"] = row
    return TaskSpec(
        id=ident,
        name=row.get("name", ident),
        instruction=instruction,
        reference=path,
        reference_sha256=file_hash(path) if path else None,
        scope="scene"
        if row.get("task_mode") == "photo_scene"
        or row.get("selected_scope", {}).get("scope_mode") == "coherent_scene"
        else "object",
        required_tools=row.get("targets", row.get("required_tools", [])),
        requirements=requirements,
        split=row.get("split", "train_candidate"),
        provenance={"manifest": str(source), "manifest_sha256": file_hash(source)},
    )


def import_manifest(source: Path, output: Path):
    if source.suffix == ".jsonl":
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(source.read_text())
        if isinstance(rows, dict):
            rows = rows["tasks"]
    tasks = [convert(row, source) for row in rows]
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError(
            "Duplicate legacy task IDs; import unique environment tasks, not GRPO padding rows"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for task in tasks:
            stream.write(task.model_dump_json() + "\n")
    return len(tasks)
