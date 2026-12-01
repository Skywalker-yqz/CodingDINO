"""Record the boundaries of real CLI runs without starting Ray, a model or a jail."""
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock, patch


def record(name, **values):
    file = Path(os.environ["PROBE_RECEIPTS"]) / (name + ".json")
    file.write_text(json.dumps(values))


def module(name, **members):
    replacement = ModuleType(name)
    vars(replacement).update(members)
    sys.modules[name] = replacement


def probe_infer():
    # Only the OpenHands episode and Gym registration need external runtimes.
    async def episode(*, harness, task_ref, profile, call, model, config, prompt_path, seed, **kwargs):
        task = harness.store.json(task_ref)
        await call({"model": model, "seed": seed})
        record("episode-" + task["id"], task=task, profile=profile, model=model,
               seed=seed, prompt=prompt_path.read_text(), config=config.model_dump(mode="json"))
        return {"model_calls": 0, "tool_counts": {}, "failure": None}

    module("vision2code_agentic_rl.harness.vision2code_harness_v1.agent", run_episode=episode)
    module("nemo_gym.global_config", GlobalConfigDictParserConfig=Mock(), set_global_config_dict=Mock())
    from vision2code_agentic_rl.inference import run_inference

    async def transport(session, endpoint, payload, **kwargs):
        record("http", endpoint=endpoint, payload=payload, **kwargs)
        return {}

    with patch.object(run_inference, "request_completion", transport):
        run_inference.main()


def probe_reward_workers():
    from vision2code_agentic_rl.rewards.dino import DinoServiceConfig
    config_file = Path(os.environ["V2C_DINO_SERVICE_CONFIG"])
    config = DinoServiceConfig.model_validate_json(config_file.read_text())
    module("ray", remote=lambda cls: cls)
    module("torch", cuda=Mock(current_device=lambda: 3, mem_get_info=lambda dev: (40 * 1024**3, 80 * 1024**3)))
    module("nemo_rl.models.policy.workers.megatron_policy_worker", MegatronPolicyWorkerImpl=object)
    module("vision2code_agentic_rl.training.fp32_reduction", install_fp32_tp_reduction=Mock())
    from vision2code_agentic_rl.training import worker

    def rank_only(instance, rank):
        instance.rank = rank

    with patch.object(worker.AlignedMegatronWorkerImpl, "__init__", rank_only), \
         patch.object(worker.LearnerWorker, "dino_service_status", return_value={}):
        for rank in (*config.dino_ranks[:2], *config.depth_ranks):
            with patch.object(worker.subprocess, "Popen") as child:
                learner = worker.LearnerWorker(rank)
                argv = child.call_args.args[0]
                record(f"reward-{rank}", argv=argv, rank=rank, pid=os.getpid())
                learner.dino_service_log.close()


def probe_driver(args):
    from vision2code_agentic_rl.training import rl_driver
    # Exercise the real driver through Gym, the actor registry and effective_config.json.
    # Replace installed framework registries. Stop immediately before importing Ray.
    actor_registry = {}
    module("nemo_rl.distributed.actor_environments", ACTOR_ENVIRONMENTS={})
    module("nemo_rl.distributed.ray_actor_environment_registry", ACTOR_ENVIRONMENT_REGISTRY=actor_registry)
    module("nemo_rl.algorithms.single_controller_utils", MasterConfig=dict)
    module("nemo_rl.algorithms.single_controller_utils.config", validate_single_controller_config=lambda x: None)
    module("nemo_gym", PARENT_DIR=Path(os.environ["V2C_RL_DEPENDENCIES"]) / "Gym-workspace/Gym")
    class StopAtRay(Exception):
        pass
    import builtins
    actual_import = builtins.__import__

    def stop_at_ray(name, *args, **kwargs):
        if name == "ray":
            raise StopAtRay
        return actual_import(name, *args, **kwargs)

    with patch.object(sys, "argv", args), patch.object(builtins, "__import__", stop_at_ray), \
         patch.object(rl_driver.subprocess, "run") as make:
        try:
            rl_driver.main()
        except StopAtRay:
            # The parent driver already exported the sidecar configuration.
            with patch.object(builtins, "__import__", actual_import):
                probe_reward_workers()
            record("driver", argv=args, registry=actor_registry, make=make.call_args.args[0],
                   gym_pythonpath=os.environ["PYTHONPATH"], model=os.environ["QWEN27B_MODEL_PATH"],
                   service=os.environ["V2C_DINO_SERVICE_CONFIG"])
            return 0
    raise AssertionError("The driver did not reach the expected boundary")


def probe_train():
    from vision2code_agentic_rl.training import rl_launch
    from vision2code_agentic_rl.harness.vision2code_harness_v1.vendor.vision2code.media import video
    import subprocess
    # Save the real spawn functions for the two synthetic decoder binaries.
    # All supervisor subprocesses will be intercepted independently below.
    from subprocess import run as spawn, Popen as real_popen
    def ray(argv):
        with patch.object(subprocess, "Popen", real_popen), patch.object(subprocess, "run", spawn):
            versions = [video.run_media_command([video.media_executable(name), "-version"], [], text=True).stdout.strip()
                        for name in ("ffmpeg", "ffprobe")]
        record("ray-" + os.environ["NODE_RANK"], argv=argv, cwd=os.getcwd(),
               decoded_versions=versions, deps=os.environ["V2C_RL_DEPENDENCIES"],
               reward_python=os.environ["V2C_REWARD_PYTHON"], pythonpath=os.environ["PYTHONPATH"],
               identity=os.environ["NEMO_RL_UID_GID_POOL_CONFIG"])
        return Mock(poll=lambda: None)
    def driver(argv):
        return probe_driver(argv[argv.index("-m") + 1:])
    with patch.object(rl_launch.subprocess, "Popen", ray), patch.object(rl_launch.subprocess, "call", driver), \
         patch.object(rl_launch.subprocess, "run"):
        rl_launch.main()


if __name__ == "__main__":
    mod = sys.argv[sys.argv.index("-m") + 1]
    sys.argv = sys.argv[sys.argv.index("-m") + 1:]
    if mod.endswith("rl_launch"):
        probe_train()
    elif mod.endswith("run_inference"):
        probe_infer()
    else:
        raise ValueError(mod)
