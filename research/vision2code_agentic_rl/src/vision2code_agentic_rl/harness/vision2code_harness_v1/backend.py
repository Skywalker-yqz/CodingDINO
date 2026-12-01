"""Time-conditioned Python rendering on the same isolated execution backend."""

import asyncio
from pathlib import Path
from vision2code.harness import Harness
from vision2code.core.store import digest
from vision2code.core.types import ExecutionParams, RenderParams


class UnifiedHarness(Harness):
    def runtime_identity(self, profile):
        return digest([super().runtime_identity(profile), Path(__file__).read_text()])

    async def _blender_render(self, a, ref, params, execution, profile, identity):
        """Render independent views concurrently without changing any view settings."""
        workers = self._blender_config(profile).workers
        if workers == 1 or len(params.observations) <= 1:
            return await super()._blender_render(a, ref, params, execution, profile, identity)
        slots = asyncio.Semaphore(workers)
        parent = super()._blender_render

        async def frame(observation):
            async with slots:
                return await parent(a, ref, params.model_copy(update={"observations": [observation]}),
                                    execution, profile, identity)

        results = await asyncio.gather(*(frame(o) for o in params.observations))
        for result in results:
            if result.status != "ok":
                return self._result("render", "blender", ref, identity, params, result.status,
                                    diagnostics=result.diagnostics, extensions=result.extensions)
        return self._result("render", "blender", ref, identity, params,
            images=[image for result in results for image in result.images],
            extensions={"metrics": {key: value for result in results
                                    for key, value in result.extensions["metrics"].items()},
                        "isolation": "chroot_uid_seccomp"})

    async def _figure(self, op, artifact, ref, params, profile, identity, execution=None):
        if op != "render" or artifact.task_type != "chart" or artifact.dialect != "python":
            return await super()._figure(op, artifact, ref, params, profile, identity, execution)
        if not any(o.time_seconds for o in params.observations):
            return await super()._figure(op, artifact, ref, params, profile, identity, execution)
        images, receipts = [], []
        for observation in params.observations:
            files = {p: self.store.read(b).decode() for p, b in artifact.files.items()}
            original = files[artifact.entrypoint]
            # exec with the original filename preserves future imports and traceback locations.
            files[artifact.entrypoint] = (
                f"VISION2CODE_TIME = {observation.time_seconds!r}\n"
                "import os\nos.environ['VISION2CODE_TIME'] = str(VISION2CODE_TIME)\n"
                f"exec(compile({original!r}, {artifact.entrypoint!r}, 'exec'), globals())\n"
            )
            conditioned_ref = self.store.artifact("chart", artifact.entrypoint, files,
                assets=artifact.assets, dialect="python", dependencies=artifact.dependencies)
            conditioned = self.store.verify_artifact(conditioned_ref)
            execution_params = ExecutionParams(runtime_profile=execution.extensions["runtime_profile"])
            compiled = await super()._figure("execute", conditioned, conditioned_ref,
                execution_params, profile, identity)
            if compiled.status != "ok":
                return self._result(op, "chart", ref, identity, params, compiled.status,
                    diagnostics=compiled.diagnostics, extensions={"time_seconds": observation.time_seconds})
            frame_params = RenderParams(execution_ref=self.store.put_json(compiled), observations=[observation])
            frame = await super()._figure("render", conditioned, conditioned_ref, frame_params, profile, identity, compiled)
            if frame.status != "ok":
                return self._result(op, "chart", ref, identity, params, frame.status, diagnostics=frame.diagnostics)
            images.extend(frame.images)
            receipts.append({"time_seconds":observation.time_seconds,"conditioned_ref":conditioned_ref.model_dump(),
                             "execution_ref":self.store.put_json(compiled).model_dump()})
        return self._result(op, "chart", ref, identity, params, images=images,
                            extensions={"time_conditioned_execution": receipts})
