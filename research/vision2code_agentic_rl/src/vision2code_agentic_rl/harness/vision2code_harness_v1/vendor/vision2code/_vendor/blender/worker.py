"""Isolated Blender entry point. This file is copied into a fresh per-job jail."""

import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def model_metadata(value, field, numeric_types=()):
    """Copy model evidence to JSON values before it can enter the worker report.

    Blender's numeric containers have meaningful array representations. Arbitrary
    objects do not: stringifying them can hide invalid evidence or object handles.
    """
    ancestors = set()

    def convert(item, path, depth):
        if depth > 100:
            raise ValueError(f"Invalid {field} metadata: nesting exceeds 100 levels")
        kind = type(item)
        if item is None or kind in (str, bool, int):
            return item
        if kind is float:
            if not math.isfinite(item):
                raise ValueError(f"Invalid {field} metadata at {path}: non-finite number")
            return item
        if kind not in (dict, list, tuple) and kind not in numeric_types:
            raise ValueError(f"Invalid {field} metadata at {path}: unsupported {kind.__name__}")
        identity = id(item)
        if identity in ancestors:
            raise ValueError(f"Invalid {field} metadata at {path}: circular reference")
        ancestors.add(identity)
        try:
            if kind is dict:
                result = {}
                for key, child in item.items():
                    if type(key) is str:
                        json_key = key
                    elif key is None or type(key) in (bool, int, float):
                        try:
                            json_key = json.dumps(key, allow_nan=False)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                f"Invalid {field} metadata at {path}: non-finite or invalid JSON key"
                            ) from exc
                    else:
                        raise ValueError(
                            f"Invalid {field} metadata at {path}: unsupported {type(key).__name__} key"
                        )
                    if json_key in result:
                        raise ValueError(
                            f"Invalid {field} metadata at {path}: duplicate key after JSON conversion: {json_key!r}"
                        )
                    result[json_key] = convert(child, f"{path}[{key!r}]", depth + 1)
                return result
            return [convert(child, f"{path}[{i}]", depth + 1) for i, child in enumerate(item)]
        finally:
            ancestors.remove(identity)

    result = convert(value, field, 0)
    try:
        # Also catches integers outside Python's JSON decimal conversion limit.
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field} metadata: cannot encode JSON") from exc
    return result


def main():
    # Blender executes --python scripts without adding their directory to sys.path.
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import bmesh
    import bpy
    import mathutils
    from camera import render
    from failures import ExecutionInfrastructureError, error_kind
    from inspector import Inspector
    from sandbox import seccomp
    from signatures import geometry_matches
    from tracing import Proxy

    request = json.loads((root / "request.json").read_text())
    report = {
        "status": "failed",
        "error_kind": "infrastructure",
        "trace": [],
        "blender_version": ".".join(map(str, bpy.app.version)),
        "blender_version_string": bpy.app.version_string,
        "blender_build_hash": bpy.app.build_hash.decode(),
        "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    namespace = {"__name__": "__main__", "__file__": str(root / "source.py")}
    stage = "bootstrap"
    inspector = Inspector(root, request, report, namespace)
    numeric_types = tuple(
        getattr(mathutils, name) for name in ("Vector", "Matrix", "Euler", "Quaternion", "Color")
    )

    def save():
        report["execution_stage"] = stage
        contents = json.dumps(report, ensure_ascii=False, allow_nan=False)
        try:
            temporary = root / "report.json.tmp"
            temporary.write_text(contents)
            temporary.replace(root / "report.json")
        except OSError as exc:
            raise ExecutionInfrastructureError("Cannot write Blender execution report") from exc

    try:
        if (
            report["blender_version"] != request["render"]["version"]
            or report["blender_build_hash"] != request["render"]["build_hash"]
        ):
            raise RuntimeError("Blender version differs from pinned configuration")
        seccomp(no_exec=True)
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        mode = request["mode"]
        if mode in ("reopen", "view"):
            bpy.ops.wm.open_mainfile(
                filepath=str(root / "input.blend"), load_ui=False, use_scripts=False
            )
            if mode == "view":
                scene = bpy.context.scene
                absolute_frame = request["task"].get("frame", 1) + request["task"].get("time_seconds", 0) * scene.render.fps / scene.render.fps_base
                scene.frame_set(math.floor(absolute_frame), subframe=absolute_frame % 1)
        else:
            stage = "source"
            report["error_kind"] = "model"
            save()
            original_ops, original_bmesh = bpy.ops, bmesh.ops
            bpy.ops = Proxy(original_ops, "bpy.ops", inspector)
            bmesh.ops = Proxy(original_bmesh, "bmesh.ops", inspector)
            begin = time.monotonic()
            original_cwd = Path.cwd()
            original_path = list(sys.path)
            try:
                entrypoint = request.get('workspace_entrypoint')
                if entrypoint:
                    # Trusted worker imports are loaded before adding model modules. All
                    # files are inside the same UID/chroot/seccomp job as the old entrypoint.
                    source_root = root / 'workspace'
                    source_path = source_root / entrypoint
                    namespace['__file__'] = str(source_path)
                    sys.dont_write_bytecode = True
                    sys.path.insert(0, str(source_root))
                    os.chdir(source_root)
                else:
                    source_path = root / 'source.py'
                exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
            finally:
                bpy.ops, bmesh.ops = original_ops, original_bmesh
                os.chdir(original_cwd)
                sys.path[:] = original_path
            report["build_seconds"] = time.monotonic() - begin
        if mode == "probe":
            stage = "probe"
            field = "RESULT" if "RESULT" in namespace else "PARAMS"
            report["probe_result"] = model_metadata(namespace.get(field, {}), field, numeric_types)
            report["status"] = "ok"
            report.pop("error_kind", None)
            save()
            return
        stage = "validation"
        save()
        if bpy.context.object and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        # Keyframe insertion can leave object properties at the last authored
        # key while frame_current still names the first frame. Reopening a blend
        # evaluates that frame, so audit and save the same evaluated state here.
        # Keep the authored frame/subframe and all strict round-trip checks.
        scene = bpy.context.scene
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
        if len(bpy.context.scene.objects) > request["render"]["max_objects"]:
            raise ValueError("Scene object budget exceeded")
        report["geometry"] = inspector.audit()
        report["texture_fingerprints"] = inspector.image_fingerprints()
        report["material_fingerprints"] = inspector.material_fingerprints()
        report["validation_errors"] = []
        report["parameters"] = model_metadata(namespace.get("PARAMS", {}), "PARAMS", numeric_types)
        report["self_checks"] = model_metadata(namespace.get("CHECKS", []), "CHECKS", numeric_types)
        if request.get('workspace_entrypoint'):
            # Pack only explicitly supplied local image assets, so the saved .blend
            # remains portable after its private build directory is removed.
            allowed = {(root / 'workspace' / name).resolve() for name in request.get('workspace_assets', [])}
            for image in bpy.data.images:
                if image.source == 'FILE' and image.filepath and not image.packed_file:
                    path = Path(image.filepath)
                    path = path if path.is_absolute() else root / 'workspace' / path
                    if path.resolve() in allowed:
                        image.pack()
        report["external_images"] = [
            image.filepath
            for image in bpy.data.images
            if image.source == "FILE" and image.filepath and not image.packed_file
        ]
        if report["external_images"] or len(bpy.data.libraries):
            raise ValueError("External input assets are prohibited")
        if mode not in ("reopen", "view"):
            checks = report["self_checks"]
            if request["render"]["require_checks"] and (
                not checks
                or not all(
                    isinstance(c, dict) and c.get("passed") is True and "evidence" in c
                    for c in checks
                )
            ):
                report["validation_errors"].append("Numerical CHECKS missing or failed")
            try:
                inspector.check_flat_print(namespace)
                inspector.validate(request["task"])
            except ValueError as exc:
                report["validation_errors"].append(str(exc))
            original_objects = set(bpy.context.scene.objects)
            original_camera = bpy.context.scene.camera
            inspector.collect_evidence()
            for obj in set(bpy.context.scene.objects) - original_objects:
                if obj.type in {"CAMERA", "LIGHT"}:
                    bpy.data.objects.remove(obj, do_unlink=True)
            bpy.context.scene.camera = original_camera
            if not geometry_matches(inspector.audit(), report["geometry"]):
                raise ExecutionInfrastructureError("Tool evidence probe changed delivered geometry")
            if inspector.material_fingerprints() != report["material_fingerprints"]:
                raise ExecutionInfrastructureError(
                    "Tool evidence probe changed delivered materials"
                )
            report["independent_geometry"] = inspector.independent_diagnostics()
            report["source_facts"] = inspector.source_facts()
        if mode in ("build", "view") or (mode == "source_replay" and request.get("view")):
            stage = "render"
            save()
            render(inspector)
        report["status"] = "diagnostic" if report["validation_errors"] else "ok"
        report.pop("error_kind", None)
        save()
    except Exception as exc:
        report["status"] = "failed"
        report["error_kind"] = error_kind(exc, stage)
        report["error_stage"] = stage
        report["error"] = traceback.format_exc()
        save()
        raise


if __name__ == "__main__":
    main()
