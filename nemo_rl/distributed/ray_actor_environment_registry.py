# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import tomllib
from dataclasses import dataclass
from pathlib import Path

from nemo_rl.distributed.actor_environments import ACTOR_ENVIRONMENTS
from nemo_rl.distributed.virtual_cluster import (
    PY_EXECUTABLES,
    git_root,
    uv_py_executable,
)

# Actor FQN -> the py_executable its workers launch under. The extras come from
# nemo_rl.distributed.actor_environments, which docker/Dockerfile also reads to
# pre-build one venv per actor into the image.
#
# NEMO_RL_PY_EXECUTABLES_SYSTEM=1 is not checked here. PY_EXECUTABLES and
# uv_py_executable both already return the driver's interpreter when it is set,
# so there is one place that knows about the flag rather than two.
ACTOR_ENVIRONMENT_REGISTRY: dict[str, str] = {
    actor_fqn: PY_EXECUTABLES.SYSTEM if extras is None else uv_py_executable(extras)
    for actor_fqn, extras in ACTOR_ENVIRONMENTS.items()
}


@dataclass(frozen=True)
class ActorRuntimeSettings:
    """Optional process settings registered by a recipe before creating actors."""

    env_vars: dict[str, str]
    worker_process_setup_hook: str


ACTOR_RUNTIME_SETTINGS: dict[str, ActorRuntimeSettings] = {}


def get_actor_runtime_env(actor_class_fqn: str) -> dict:
    """Return fresh Ray options; unregistered actors keep their existing behavior."""
    settings = ACTOR_RUNTIME_SETTINGS.get(actor_class_fqn)
    if settings is None:
        return {}
    return {
        "env_vars": dict(settings.env_vars),
        "worker_process_setup_hook": settings.worker_process_setup_hook,
    }



def prepare_actor_runtime_env(runtime_env: dict) -> dict:
    """Export hooks for audited Ray versions that only export them in ray.init."""
    import ray
    from copy import deepcopy

    hook = runtime_env.get("worker_process_setup_hook")
    if ray.__version__ not in {"2.53.0", "2.58.0"} or hook is None:
        return runtime_env
    from ray._private.ray_constants import WORKER_PROCESS_SETUP_HOOK_ENV_VAR
    from ray._private.runtime_env.setup_hook import export_setup_func_module

    result = deepcopy(runtime_env)
    result.pop("worker_process_setup_hook")
    result.setdefault("env_vars", {}).pop(WORKER_PROCESS_SETUP_HOOK_ENV_VAR, None)
    # Omit the descriptive hook field after export: child ray.init must not
    # export it a second time while the reserved marker is already present.
    return export_setup_func_module(result, hook)


def _reject_undeclared_extras() -> None:
    """Fail at import if an actor names an extra that does not exist.

    Without this a typo like "mcore2" builds a valid-looking
    ``uv run --locked --extra mcore2 ...`` and only fails when that actor first
    launches -- and during an image build not even then, because
    nemo_rl/utils/prefetch_venvs.py catches the per-actor error and exits 0.
    The check lives here rather than in actor_environments.py because that module
    must stay dependency-free: docker/Dockerfile runs it from a layer where the
    rest of the source tree does not exist.
    """
    with open(Path(git_root) / "pyproject.toml", "rb") as f:
        declared = set(tomllib.load(f)["project"]["optional-dependencies"])
    for actor_fqn, extras in ACTOR_ENVIRONMENTS.items():
        unknown = set(extras or ()) - declared
        if unknown:
            raise ValueError(
                f"{actor_fqn!r} in nemo_rl/distributed/actor_environments.py names "
                f"extras {sorted(unknown)} that are not in "
                "[project.optional-dependencies] of pyproject.toml"
            )


_reject_undeclared_extras()


def get_actor_python_env(actor_class_fqn: str) -> str:
    if actor_class_fqn in ACTOR_ENVIRONMENT_REGISTRY:
        return ACTOR_ENVIRONMENT_REGISTRY[actor_class_fqn]
    else:
        raise ValueError(
            f"No actor environment registered for {actor_class_fqn}. "
            f"You're attempting to create an actor ({actor_class_fqn}) "
            "without specifying a python environment for it. Please either "
            "add the actor to ACTOR_ENVIRONMENTS in nemo_rl/distributed/actor_environments.py, "
            "register it at runtime with ACTOR_ENVIRONMENT_REGISTRY[fqn] = <py_executable> "
            "(the path for workers defined outside this repo), "
            "or pass a py_executable to the RayWorkerBuilder. If you're unsure about which "
            "environment to use, a good default is PY_EXECUTABLES.SYSTEM for ray actors that "
            "don't have special dependencies. If you do have special dependencies (say, you're "
            "adding a new generation framework or training backend), you'll need to specify the "
            "appropriate environment. See uv.md for more details."
        )
