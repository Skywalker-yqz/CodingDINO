# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""Keep empty visual CP shards connected to distributed gradient reduction."""

import torch


def connect_empty_vision(
    embeddings: torch.Tensor, vision_model: torch.nn.Module | None
) -> torch.Tensor:
    """Fire zero-gradient parameter hooks without inventing visual input tokens."""
    if embeddings.numel():
        raise ValueError("Expected an empty visual shard")
    if vision_model is None or not torch.is_grad_enabled():
        return embeddings
    for parameter in vision_model.parameters():
        if parameter.requires_grad:
            embeddings = embeddings + parameter.reshape(-1)[:1].sum() * 0
    return embeddings
