# SPDX-License-Identifier: Apache-2.0
"""Opt-in Gym component entrypoint; native OpenHands SVGAgent is unchanged."""

from nemo_gym.server_utils import is_nemo_gym_fastapi_entrypoint
from vision2code_agentic_rl.inference.server import AdaptiveVLLMModel


if __name__ == "__main__":
    AdaptiveVLLMModel.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AdaptiveVLLMModel.run_webserver()
