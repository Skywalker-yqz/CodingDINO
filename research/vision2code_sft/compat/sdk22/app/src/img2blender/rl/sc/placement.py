"""Stage half-GPU reservations to prevent Ray 2.31 fractional rank packing.

No GPU IDs are fabricated and no resources outside the placement group are
used. A temporary pair fills each GPU; one half is released for generation,
the other for the learner only after every generation worker is initialized.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy


@ray.remote(num_cpus=0, num_gpus=.5)  # pragma: no cover
class HalfSlot:
    def identity(self):
        return dict(node=ray.get_runtime_context().get_node_id(), ids=ray.get_gpu_ids())


class Reservation:
    def __init__(self, cluster):
        self.held = []
        self.rows = []
        if cluster.max_colocated_worker_groups != 2:
            raise ValueError("This placement contract requires exactly two colocated groups")
        groups = cluster.get_placement_groups()

        def fill(pg):
            keep, release, rows, seen = [], [], [], set()
            try:
                for i in range(len(pg.bundle_specs)):
                    strategy = PlacementGroupSchedulingStrategy(placement_group=pg,
                        placement_group_bundle_index=i)
                    a = HalfSlot.options(scheduling_strategy=strategy).remote()
                    keep.append(a)
                    first = ray.get(a.identity.remote())
                    b = HalfSlot.options(scheduling_strategy=strategy).remote()
                    release.append(b)
                    second = ray.get(b.identity.remote())
                    if first != second or len(first["ids"]) != 1:
                        raise RuntimeError("Half-pair did not share exactly one physical GPU")
                    ident = (first["node"], first["ids"][0])
                    if ident in seen:
                        raise RuntimeError("Two reservation pairs share one GPU")
                    seen.add(ident)
                    rows.append(dict(bundle=i, **first))
                for actor in release:
                    ray.kill(actor, no_restart=True)
                return keep, rows
            except BaseException:
                for actor in keep + release:
                    ray.kill(actor, no_restart=True)
                raise

        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = [pool.submit(fill, pg) for pg in groups]
            errors = []
            for future in futures:
                try:
                    keep, rows = future.result()
                    self.held.extend(keep)
                    self.rows.extend(rows)
                except BaseException as error:
                    errors.append(error)
            if errors:
                self.release()
                raise errors[0]
        from img2blender.storage import write_json
        write_json(Path(os.environ["BLENDER_RUN_ROOT"]) / "colocated_reservation.json",
                   dict(physical_gpus=len(self.rows), rows=self.rows, phase="generation_half_released"))

    def release(self):
        for actor in self.held:
            ray.kill(actor, no_restart=True)
        self.held.clear()


def install():
    from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration
    from nemo_rl.models.policy.lm_policy import Policy
    if getattr(VllmGeneration, "_blender_half_slot_contract", False):
        return
    original_gen, original_policy = VllmGeneration.__init__, Policy.__init__
    reservations = {}

    def generation(self, *args, **kwargs):
        cfg = kwargs["config"]
        cluster = kwargs["cluster"]
        if not cfg["colocated"]["enabled"]:
            return original_gen(self, *args, **kwargs)
        if cluster in reservations:
            raise RuntimeError("Duplicate generation allocation for this shared cluster")
        reservation = Reservation(cluster)
        reservations[cluster] = reservation
        try:
            return original_gen(self, *args, **kwargs)
        except BaseException:
            reservation.release()
            del reservations[cluster]
            raise

    def policy(self, *args, **kwargs):
        cluster = kwargs["cluster"]
        reservation = reservations.pop(cluster, None)
        if reservation is not None:
            reservation.release()
        return original_policy(self, *args, **kwargs)

    VllmGeneration.__init__ = generation
    Policy.__init__ = policy
    VllmGeneration._blender_half_slot_contract = True
