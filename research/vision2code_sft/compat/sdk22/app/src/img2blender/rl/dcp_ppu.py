"""Route only DCP's Python-object collectives through a matching CPU group."""

import hashlib
from datetime import timedelta


def _metadata_group(dist, ranks):
    # Torch 2.9 hashes len(pg_names) into locally synchronized group names.
    # Megatron registers different subgroup counts on different pipeline ranks,
    # so new_group(use_local_synchronization=True) cannot rendezvous here.
    # Use a dedicated deterministic namespace in the *same* default Store.
    # Keep this version-pinned integration local; never change torch's global
    # naming algorithm or create nonmember groups during checkpoint collectives.
    from torch.distributed import distributed_c10d as c10d

    world = c10d._world
    default = c10d._get_default_group()
    _, store = world.pg_map[default]
    name = "blender_dcp_gloo_v2_" + hashlib.sha256(",".join(map(str, ranks)).encode()).hexdigest()
    group, _ = c10d._new_process_group_helper(
        len(ranks),
        ranks.index(dist.get_rank()),
        list(ranks),
        c10d.Backend.GLOO,
        store,
        name,
        timeout=timedelta(minutes=5),
        group_desc="blender DCP metadata",
    )
    world.pg_group_ranks[group] = {
        global_rank: local_rank for local_rank, global_rank in enumerate(ranks)
    }
    return group


def install():
    import torch.distributed as dist
    from torch.distributed.checkpoint.utils import _DistWrapper

    if getattr(_DistWrapper.__init__, "_blender_ppu_gloo", False):
        return
    original = _DistWrapper.__init__
    groups = {}

    def initialize(self, group, use_dist, coordinator_rank):
        if use_dist and dist.is_initialized() and dist.get_backend(group) == "nccl":
            ranks = tuple(dist.get_process_group_ranks(group or dist.group.WORLD))
            if ranks not in groups:
                groups[ranks] = _metadata_group(dist, ranks)
            group = groups[ranks]
        original(self, group, use_dist, coordinator_rank)

    initialize._blender_ppu_gloo = True
    _DistWrapper.__init__ = initialize
