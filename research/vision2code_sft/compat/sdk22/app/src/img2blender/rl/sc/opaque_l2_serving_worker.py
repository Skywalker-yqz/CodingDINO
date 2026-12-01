"""Opt-in opaque L2 with the same partial/refit/cache implementation."""
from img2blender.rl.sc.worker import PartialRefitWorker
from img2blender.rl.sdk22.shared.opaque_gdn_l2 import install_rollout

CONTRACT=install_rollout()


class PartialOpaqueL2RefitWorker(PartialRefitWorker):
    def alignment_runtime_contract(self):
        return dict(super().alignment_runtime_contract(),opaque_gdn_l2=CONTRACT)
