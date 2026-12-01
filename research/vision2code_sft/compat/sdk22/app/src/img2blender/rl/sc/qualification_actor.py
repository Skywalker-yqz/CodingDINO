"""Diagnostic-only natural sampling across the production partial-refit lifecycle.

Uses the production kernels and unmodified sampling probabilities. The bounded
continuation is a transaction test, not a replacement for full-budget training.
"""
import asyncio
import json
import time
from pathlib import Path

import ray

from img2blender.rl.sc.actor import PartialHttpActorImpl


class QualificationActorImpl(PartialHttpActorImpl):
    async def qualification_generate(self, archive, request_id, turn, key, output):
        import torch
        from transformers import AutoProcessor
        from vllm import SamplingParams
        from nemo_rl.environments.nemo_gym_multimodal import _index_per_turn_images

        if not hasattr(self, "_qualification"):
            self._qualification = {}
        if key in self._qualification or self._sc_published is None:
            raise RuntimeError("Duplicate request or unpublished weights")
        record = json.loads((Path(archive) / (request_id + ".json")).read_text())
        capture = [r for r in record["response"]["output"] if r.get("generation_token_ids")][turn]
        indexed = _index_per_turn_images(record["response"]["output"], record["initial_input"])
        images = [image for group in indexed[:turn + 1] for image in group]
        processor = AutoProcessor.from_pretrained(self.cfg["model_name"], max_pixels=262144)
        prompt = capture["prompt_token_ids"]
        compact = [token for i, token in enumerate(prompt)
                   if token != processor.image_token_id or i == 0 or prompt[i - 1] != token]
        mm = processor.image_processor(images=images, return_tensors="pt")
        state = dict(tokens=[], logprobs=[], versions=[], finished=False, prompt=prompt,
                     mm=mm, output=output)
        self._qualification[key] = state
        params = SamplingParams(max_tokens=256, temperature=1., top_p=1., top_k=-1,
                                ignore_eos=True, logprobs=0, seed=1701 + int(key))
        started = time.monotonic()
        state["started"] = started
        async for result in self.llm.generate(
                {"prompt_token_ids": compact, "multi_modal_data": {"image": images}},
                params, request_id="partial-qualification-" + key):
            sample = result.outputs[0]
            ids = list(sample.token_ids)
            lp = [entry[token].logprob for entry, token in zip(sample.logprobs, ids, strict=True)]
            previous = len(state["tokens"])
            if ids[:previous] != state["tokens"] or lp[:previous] != state["logprobs"]:
                raise RuntimeError("Retained generated prefix changed during partial resume")
            state["versions"].extend([self._rollout_weight_version] * (len(ids) - previous))
            state.update(tokens=ids, logprobs=lp, finished=result.finished)
            if result.prompt_token_ids != prompt:
                raise RuntimeError("Multimodal token expansion differs from historical input")
            if result.finished:
                self._save_qualification(state, mm, output, started)
        if not state["finished"] or len(state["tokens"]) != 256:
            raise RuntimeError("Partial request did not finish its diagnostic continuation")
        return dict(path=output, tokens=len(state["tokens"]), seconds=time.monotonic() - started)

    @staticmethod
    def _save_qualification(state, mm, output, started):
        import torch
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pending")
        torch.save(dict(input_ids=torch.tensor(state["prompt"] + state["tokens"]),
                        prompt_length=len(state["prompt"]),
                        logprobs=torch.tensor(state["logprobs"]), versions=state["versions"],
                        pixel_values=mm["pixel_values"], image_grid_thw=mm["image_grid_thw"],
                        finished=state["finished"], seconds=time.monotonic() - started), tmp)
        tmp.replace(path)

    async def qualification_snapshot(self):
        return {key: dict(tokens=len(value["tokens"]), finished=value["finished"],
                          versions=list(value["versions"]))
                for key, value in getattr(self, "_qualification", {}).items()}

    async def qualification_drain_outputs(self):
        # Native pause has already stopped GPU execution; let already emitted
        # outputs reach the independent generation coroutine before measuring.
        previous = await self.qualification_snapshot()
        for _ in range(20):
            await asyncio.sleep(.1)
            current = await self.qualification_snapshot()
            if current == previous:
                for value in getattr(self, "_qualification", {}).values():
                    self._save_qualification(value, value["mm"], value["output"], value["started"])
                return current
            previous = current
        raise RuntimeError("Output stream did not settle after native pause")


@ray.remote  # pragma: no cover
class QualificationActor(QualificationActorImpl):
    pass
