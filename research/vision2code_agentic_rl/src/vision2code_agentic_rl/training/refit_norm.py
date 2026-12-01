# SPDX-License-Identifier: Apache-2.0
"""Keep zero-centered GDN weights lossless in the aligned refit protocol."""

from copy import copy
from dataclasses import replace
from types import MethodType


def preserve_gdn_norm_refit(tasks: list) -> list:
    """Copy refit tasks only; ordinary HF import/export keeps its standard mapping.

    PrecisionWorker consumes the raw BF16 delta with zero-centered TE RMSNorm.
    Adding one in BF16 during refit would round small optimizer updates away.
    """
    # Bridge is only installed in the learner runtime.
    from megatron.bridge.models.conversion.param_mapping import (
        AutoMapping,
        RMSNorm2ZeroCenteredRMSNormMapping,
    )

    result = []
    for task in tasks:
        if isinstance(task.mapping, RMSNorm2ZeroCenteredRMSNormMapping):
            if not task.mapping.hf_param.endswith(".linear_attn.norm.weight"):
                raise ValueError("Unexpected zero-centered norm refit mapping")
            mapping = copy(task.mapping)
            mapping.megatron_to_hf = MethodType(AutoMapping.megatron_to_hf, mapping)
            task = replace(task, mapping=mapping)
        result.append(task)
    return result
