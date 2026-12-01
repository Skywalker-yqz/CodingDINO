# SPDX-License-Identifier: Apache-2.0
"""Keep CPU image payloads available for recomputation after an in-flight refit."""

import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec

G_PLUGIN_DIRECTORY: Path | None = None
G_PLUGIN_NAME = "nemo_rl_refit_mm_inputs"


def retain_mm_inputs(
    mm_features: list["MultiModalFeatureSpec"],
    num_computed_tokens: int,
    uses_mrope: bool = False,
    uses_xdrope: bool = False,
) -> list["MultiModalFeatureSpec"]:
    """Preserve pixels even when their image tokens hit the prefix cache.

    The v1 runner keeps request state across preemption without receiving its
    multimodal features again. Dropping pixels on the initial prefix hit makes
    those requests impossible to recompute after the model weights change.
    GPU encoder outputs and KV caches are still invalidated before each refit.
    """
    return mm_features


def enable_refit_mm_inputs() -> None:
    """Install the in-memory hook in the API, engine and spawned worker processes."""
    # vLLM is an optional inference dependency.
    from vllm.v1.core.sched import output

    if output.strip_covered_mm_data is retain_mm_inputs:
        return
    output.strip_covered_mm_data = retain_mm_inputs
    logging.getLogger(__name__).info("Retaining CPU multimodal payloads for refit")


def install_refit_mm_inputs() -> None:
    """Register a process-local vLLM plugin without changing shared site-packages."""
    global G_PLUGIN_DIRECTORY
    if G_PLUGIN_DIRECTORY is None:
        G_PLUGIN_DIRECTORY = Path(tempfile.mkdtemp(prefix="nemo-refit-mm-"))
        metadata = G_PLUGIN_DIRECTORY / "nemo_rl_refit_mm_inputs-0.0.0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: nemo-rl-refit-mm-inputs\nVersion: 0.0.0\n"
        )
        (metadata / "entry_points.txt").write_text(
            "[vllm.general_plugins]\n"
            f"{G_PLUGIN_NAME} = {__name__}:enable_refit_mm_inputs\n"
        )
        sys.path.insert(0, str(G_PLUGIN_DIRECTORY))
        paths = [
            str(G_PLUGIN_DIRECTORY),
            *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)),
        ]
        os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
        if "VLLM_PLUGINS" in os.environ:
            names = [
                *filter(None, os.environ["VLLM_PLUGINS"].split(",")),
                G_PLUGIN_NAME,
            ]
            os.environ["VLLM_PLUGINS"] = ",".join(dict.fromkeys(names))
    # Forked engines inherit this hook; spawned engines discover the plugin.
    enable_refit_mm_inputs()
