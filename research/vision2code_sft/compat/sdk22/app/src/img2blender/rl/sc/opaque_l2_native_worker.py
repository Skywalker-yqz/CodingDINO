"""Isolated opt-in native worker; production default remains unchanged."""
import ray
from img2blender.rl.sdk22.sdk22_worker import NativeFixedL2CPWorkerImpl
from nemo_rl.models.policy.workers.megatron_policy_worker import get_runtime_env_for_policy_worker


class NativeOpaqueL2Impl(NativeFixedL2CPWorkerImpl):
    def install_layer_trace(self,selected):
        contract=super().install_layer_trace(selected)
        if 'opaque_gdn_l2' not in contract:
            from img2blender.rl.sdk22.shared.opaque_gdn_l2 import install_native
            contract['opaque_gdn_l2']=install_native()
        return contract


@ray.remote(runtime_env=get_runtime_env_for_policy_worker('megatron_policy_worker'))
class NativeOpaqueL2Worker(NativeOpaqueL2Impl):  # pragma: no cover
    pass
