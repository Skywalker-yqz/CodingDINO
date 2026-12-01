"""Blender operator tracing with before/after effect measurements."""

import bmesh
from failures import record_evidence_error


class Proxy:
    def __init__(self, raw, path, inspector):
        self.raw = raw
        self.path = path
        self.inspector = inspector

    def __getattr__(self, n):
        v = getattr(self.raw, n)
        p = self.path + "." + n
        if callable(v):

            def call(*a, **kw):
                r = {"api": p, "kwargs": {k: self.inspector.safe(v) for (k, v) in kw.items()}}
                if p.startswith("bpy.ops.") and p in self.inspector.request.get("task", {}).get(
                    "targets", []
                ):
                    try:
                        r["operation_before"] = self.inspector.operation_state()
                    except Exception as e:
                        record_evidence_error([], e)
                        r["operation_measurement_error"] = str(e)
                bm = a[0] if a and isinstance(a[0], bmesh.types.BMesh) else None
                if bm:
                    r["before"] = [len(bm.verts), len(bm.edges), len(bm.faces)]
                    if (
                        p in self.inspector.request.get("task", {}).get("targets", [])
                        and len(bm.verts) <= 100000
                    ):
                        r["before_geometry"] = self.inspector.bm_signature(bm)
                try:
                    if len(self.inspector.report["trace"]) > 20000:
                        raise RuntimeError("Operation budget exceeded; simplify topology loop")
                    if bm and len(bm.verts) > 100000:
                        raise RuntimeError(
                            "Topology budget exceeded; simplify or fix repeated subdivision"
                        )
                    result = v(*a, **kw)
                    r["ok"] = not (isinstance(result, set) and "CANCELLED" in result)
                    r["return"] = (
                        self.inspector.safe(list(result))
                        if isinstance(result, set)
                        else self.inspector.safe(result)
                    )
                    if bm:
                        r["after"] = [len(bm.verts), len(bm.edges), len(bm.faces)]
                        if "before_geometry" in r:
                            r["after_geometry"] = self.inspector.bm_signature(bm)
                    if "operation_before" in r:
                        try:
                            r["operation_after"] = self.inspector.operation_state()
                        except Exception as e:
                            record_evidence_error([], e)
                            r["operation_measurement_error"] = str(e)
                    return result
                except Exception as e:
                    r["ok"] = False
                    r["error"] = str(e)
                    raise
                finally:
                    self.inspector.report["trace"].append(r)

            return call
        return Proxy(v, p, self.inspector)
