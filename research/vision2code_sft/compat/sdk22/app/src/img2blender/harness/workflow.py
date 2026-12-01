"""Policy-owned observation/critique stages; no model calls or reward access here."""

import math

from PIL import Image, ImageDraw

from img2blender.errors import ProtocolError
from img2blender.evaluation import image_policy
from img2blender.evaluation.data import verify_technical
from img2blender.storage import digest, file_hash, write_json
from img2blender.tasks import geometry_spec, image_spec


def fixed_scope(task):
    return task.requirements.get("selected_scope") or {
        "scope_mode": "coherent_scene" if task.scope == "scene" else "dominant_object",
        "target_scope": task.instruction,
        "target_bbox_xyxy": [0, 0, 1, 1],
        "included_objects": [],
        "excluded_objects": [],
    }


def analyze(task, args, size):
    try:
        scope = fixed_scope(task)
        spec = image_spec.validate_spec(args.image_specification, scope)
        spec["derived_projected_measurements"] = image_spec.projected_measurements(spec, *size)
        contract = geometry_spec.validate(args.geometry_contract)
    except (ValueError, KeyError, TypeError) as exc:
        raise ProtocolError("Reference analysis schema: " + str(exc)) from exc
    return {
        "image_specification": spec,
        "geometry_contract": contract,
        "selected_scope": scope,
        "image_size": size,
        "require_flat_print": task.requirements.get("require_flat_print", False)
        or any(f["kind"] == "flat_print" for f in spec["surface_features"]),
    }


def rank(value):
    """V9 ordering, driven by the policy's visible self-review, never terminal DINO."""
    review = value.get("review", {})
    flags = ("silhouette_proportions_ok", "spatial_relations_ok", "identity_features_ok")
    return [
        int(value.get("technical_passed") is True),
        sum(review.get(k) is True for k in flags),
        -sum(
            c.get("critical") is True and c.get("passed") is False
            for c in review.get("requirement_checks", [])
        ),
        review.get("geometry_quality_score", 0),
        review.get("task_match_score", 0),
    ]


def best_candidate(state):
    eligible = [
        (rank(row["assessment"]), key)
        for key, row in state["candidates"].items()
        if row["valid"]
        and row.get("assessment", {}).get("review")
        and not (
            row["assessment"].get("technical_checked")
            and not row["assessment"].get("technical_passed")
        )
    ]
    # Stable earlier winner on ties, as in V9 checkpoint.choose.
    return max(eligible, key=lambda item: item[0])[1] if eligible else None


def identity(candidate):
    return {
        name: file_hash(candidate / name)
        for name in ("source.py", "scene.blend", "color.png", "white.png", "alternate.png")
    }


async def assess(executor, task, candidate, report, review, challenge, runtime):
    visual = image_policy.gates(review)["gate_passed"] and challenge.get("gate_passed") is True
    missing = [
        target
        for target in task.required_tools
        if not any(
            p.get("target") == target and p.get("passed") is True
            for p in report.get("independent_tool_validation", [])
        )
    ]
    technical = False
    if visual and not missing and report["status"] == "ok":
        technical = await verify_technical(executor, task, candidate, report)
    value = {
        "identity": digest(
            {
                "artifacts": identity(candidate),
                "runtime": runtime,
                "task": task.model_dump(mode="json"),
                "review": review,
                "challenge": challenge,
            }
        ),
        "artifacts": identity(candidate),
        "review": review,
        "shape_challenge": challenge,
        "visual_passed": visual,
        "technical_passed": technical,
        "technical_checked": visual and not missing and report["status"] == "ok",
        "accepted": visual and technical and not missing,
        "missing_tool_evidence": missing,
        "status": "all_gates_passed"
        if visual and technical and not missing
        else "self_review_failed",
        "review_origin": "episode_policy",
        "independent_external_judge": False,
        "training_allowed": False,
    }
    value["rank"] = rank(value)
    write_json(candidate / "assessment.json", value)
    return value


def diagnose(task, candidate, report):
    """V9 projected measurements and uniformly aligned silhouette, not a reward."""
    contract = task.requirements.get("geometry_contract")
    mask = candidate / "silhouette.png"
    if not contract or not mask.is_file() or task.reference is None:
        return {"available": False, "reason": "Reference contract/silhouette unavailable"}
    with Image.open(mask) as im:
        alpha = im.getchannel("A") if im.mode == "RGBA" else im.convert("L")
        box = alpha.point(lambda x: 255 if x > 127 else 0).getbbox()
        w, h = im.size
    if box is None:
        return {"available": False, "reason": "Empty silhouette"}
    rb = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
    tb = contract["target_bbox"]
    with Image.open(task.reference) as im:
        ref = im.convert("RGB")
    rw, rh = ref.size
    ref.crop(
        (
            round(tb[0] * rw),
            round(tb[1] * rh),
            max(round(tb[0] * rw) + 1, round(tb[2] * rw)),
            max(round(tb[1] * rh) + 1, round(tb[3] * rh)),
        )
    ).save(candidate / "reference_crop.png")
    actual_ratio = (rb[2] - rb[0]) * w / ((rb[3] - rb[1]) * h)
    target_ratio = (tb[2] - tb[0]) * rw / ((tb[3] - tb[1]) * rh)
    projected = report.get("projected_geometry", {})
    measurements = []
    draw = ImageDraw.Draw(ref)

    def relative(b, parent):
        return [(b[i] - parent[i % 2]) / (parent[2 + i % 2] - parent[i % 2]) for i in range(4)]

    for part in contract["parts"]:
        current = projected.get("parts", {}).get(part["id"])
        if current:
            a, b = relative(current["bbox"], rb), relative(part["bbox"], tb)
            measurements.append(
                {
                    "id": part["id"],
                    "actual_projected_box": a,
                    "observed_target_box": b,
                    "confidence": part["confidence"],
                    "box_coordinate_mean_abs_error": sum(abs(x - y) for x, y in zip(a, b)) / 4,
                }
            )
        pts = [(x * rw, y * rh) for x, y in part["contour"]]
        if len(pts) >= 2:
            draw.line(pts + pts[:1], fill="#00b8e0", width=2)
    crop = alpha.crop(box)
    scale = min((tb[2] - tb[0]) * rw / crop.width, (tb[3] - tb[1]) * rh / crop.height)
    nw, nh = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
    layer = Image.new("RGBA", ref.size)
    ink = Image.new("RGBA", (nw, nh), (255, 40, 180, 0))
    ink.putalpha(crop.resize((nw, nh)).point(lambda x: round(x * 0.25)))
    layer.paste(
        ink, (round((tb[0] + tb[2]) * rw / 2 - nw / 2), round((tb[1] + tb[3]) * rh / 2 - nh / 2))
    )
    overlay = Image.alpha_composite(ref.convert("RGBA"), layer).convert("RGB")
    overlay.thumbnail((900, 900))
    overlay.save(candidate / "outline_overlay.jpg")
    result = {
        "available": True,
        "render_occupancy_bbox": rb,
        "render_projected_width_height": actual_ratio,
        "reference_projected_width_height": target_ratio,
        "aspect_log_error": abs(math.log(actual_ratio / target_ratio)),
        "parts": measurements,
        "missing_bindings": projected.get("missing_bindings", []),
        "interpretation": "Fallible projected observations; uniform overlay alignment only, not an acceptance threshold or reward.",
    }
    write_json(candidate / "geometry_diagnostics.json", result)
    return result
