# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve Vision2CodeV1GymAgent or the standard NeMo Gym vLLM model proxy."""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--role", choices=("model", "agent"), required=True)
    args = parser.parse_args()
    raw = json.loads(args.config.read_text())
    os.environ["NEMO_GYM_CONFIG_DICT"] = json.dumps(raw)
    import uvicorn
    from nemo_gym.config_types import BaseServerConfig
    from nemo_gym.global_config import get_first_server_config_dict
    from nemo_gym.server_utils import ServerClient
    from omegaconf import OmegaConf

    config = OmegaConf.create(raw)
    client = ServerClient(
        head_server_config=BaseServerConfig.model_validate(raw["head_server"]),
        global_config_dict=config,
    )
    if args.role == "model":
        from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig

        instance = VLLMModel(
            config=VLLMModelConfig.model_validate(
                get_first_server_config_dict(config, "policy_model")
            ),
            server_client=client,
        )
    else:
        from vision2code_agentic_rl.gym.vision2code_harness_v1 import (
            Vision2CodeV1GymAgent,
            Vision2CodeV1GymConfig,
        )

        instance = Vision2CodeV1GymAgent(
            config=Vision2CodeV1GymConfig.model_validate(
                get_first_server_config_dict(config, "vision2code_agent")
            ),
            server_client=client,
        )
    app = instance.setup_webserver()
    instance.setup_liveness(app)
    instance.setup_exception_middleware(app)
    instance.setup_cancellation_middleware(app)
    uvicorn.run(
        app, host=instance.config.host, port=instance.config.port, access_log=False
    )


if __name__ == "__main__":
    main()
