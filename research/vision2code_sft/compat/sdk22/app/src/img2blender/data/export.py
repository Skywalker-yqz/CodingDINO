"""Export only explicitly qualified versions; human decisions bind source hashes."""

import json
import re
from pathlib import Path

from img2blender.storage import file_hash, read_json, write_json, write_text


def export(root: Path, output: Path, decisions: Path | None = None):
    humans = read_json(decisions) if decisions else {}
    humans = humans.get("decisions", humans)
    by_hash = {}
    for key, value in humans.items():
        if not isinstance(value, dict):
            raise ValueError("Human decisions must be normalized source-hash records")
        sha = value.get("source_sha256") or value.get("sha256")
        if sha is None and len(key) == 64:
            sha = key
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha) or "sides" in value:
            raise ValueError(
                "Import legacy human decisions before export; unbound decisions are not accepted"
            )
        if value.get("decision") not in ("accept", "reject", "pending"):
            raise ValueError("Unknown human decision")
        if sha in by_hash and by_hash[sha]["decision"] != value["decision"]:
            raise ValueError("Conflicting human decisions for one source hash")
        by_hash[sha] = value
    accepted, pending, excluded = [], [], []
    for folder in sorted((root / "episodes").glob("*")):
        if not (folder / "result.json").exists():
            continue
        state, task = read_json(folder / "result.json"), read_json(folder / "task.json")
        for ident, candidate in state["candidates"].items():
            directory = folder / "actions" / ident
            source = directory / "source.py"
            sha = file_hash(source)
            if sha != candidate["source_sha256"]:
                raise ValueError("Source hash changed: " + str(source))
            human = by_hash.get(sha)
            if human and human.get("decision") == "reject":
                excluded.append(
                    {"id": task["id"], "source_sha256": sha, "reason": "human_rejected"}
                )
                continue
            assessment = (
                read_json(directory / "assessment.json")
                if (directory / "assessment.json").exists()
                else {}
            )
            human_pass = bool(human and human.get("decision") == "accept")
            if not assessment.get("accepted") and not human_pass:
                continue
            technical = assessment.get("technical_passed") is True
            if technical:
                artifacts = assessment.get("artifacts", {})
                if (
                    not {"source.py", "scene.blend", "color.png", "white.png", "alternate.png"}
                    <= artifacts.keys()
                ):
                    raise ValueError("Qualified assessment lacks delivery hashes; evaluate again")
                for name, expected in artifacts.items():
                    if Path(name).name != name or file_hash(directory / name) != expected:
                        raise ValueError(
                            "Qualified artifact hash changed: " + str(directory / name)
                        )
            row = {
                "id": task["id"],
                "task": task,
                "bpy": source.read_text(),
                "source_sha256": sha,
                "view": candidate.get("view"),
                "reference": task["reference"],
                "human_review": human,
                "acceptance_level": "all_gates_passed"
                if technical and (assessment.get("accepted") or human_pass)
                else "technical_pending",
                "training_allowed": False,
                "split": task["split"],
                "paths": {
                    "artifact": str(directory),
                    "scene": str(directory / "scene.blend"),
                    "trajectory": str(folder / "model_calls"),
                    "assessment": str(directory / "assessment.json"),
                },
            }
            (accepted if row["acceptance_level"] == "all_gates_passed" else pending).append(row)
    # Preserve all approved versions while selecting one fully qualified version per task.
    selected = {}
    for row in accepted:
        key = row["task"].get("reference_sha256") or row["id"]
        if key in selected and selected[key]["split"] != row["split"]:
            raise ValueError("One reference appears in multiple data splits")
        selected[key] = row
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("passed_samples", list(selected.values())),
        ("accepted_versions", accepted),
        ("accepted_pending", pending),
    ]:
        write_text(
            output / (name + ".jsonl"),
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        )
    summary = {
        "passed": len(selected),
        "versions": len(accepted),
        "pending": len(pending),
        "excluded": excluded,
    }
    write_json(output / "summary.json", summary)
    return summary
