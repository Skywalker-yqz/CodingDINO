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

"""Run-local Qwen self-packing MTP mask compatibility, with source guards."""

import functools
import hashlib
import inspect
import linecache
import textwrap

CONTRACT = None


def compile_visible(source, filename):
    """Keep run-local source inspectable by the subsequent learner adapter."""
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    return compile(source, filename, "exec")


def pack_loss_mask(mask, keep, pg_collection):
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
        preprocess_packed_seqs,
    )

    if mask.ndim != 2 or mask.shape != keep.shape:
        raise ValueError(
            "MTP supervision and token keep masks must share padded B/S coordinates"
        )
    # Identical routine and process groups as tokens, positions and embeddings:
    # remove padding, independently align each row, then causal zigzag CP slice.
    return preprocess_packed_seqs(
        mask, keep, pre_process=True, pg_collection=pg_collection
    )[0]


def install():
    global CONTRACT
    if CONTRACT is not None:
        return CONTRACT
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.multi_token_prediction import (
        MultiTokenPredictionLayer,
    )

    original = Qwen3VLModel.forward
    source = textwrap.dedent(inspect.getsource(original))
    needle = """    if packed_seq_params is not None:
        if legacy_packed_bshd:
            position_ids = ("""
    assert source.count(needle) == 1, "Qwen forward changed; re-qualify mask packing"
    replacement = """    if packed_seq_params is not None:
        if legacy_packed_bshd:
            if loss_mask is not None:
                loss_mask = _v2c_pack_mtp_mask(loss_mask, attention_mask, self.pg_collection)
            if labels is not None:
                labels = _v2c_pack_mtp_mask(labels, attention_mask, self.pg_collection)
            position_ids = ("""
    patched = source.replace(needle, replacement)
    assert patched.count("    return_sliced_loss_mask = False") == 1
    patched = patched.replace(
        "    return_sliced_loss_mask = False",
        "    return_sliced_loss_mask = bool(legacy_packed_bshd and loss_mask is not None)",
    )
    scope = dict(original.__globals__, _v2c_pack_mtp_mask=pack_loss_mask)
    exec(compile_visible(patched, __file__ + ":Qwen3VLModel.forward"), scope)
    Qwen3VLModel.forward = scope["forward"]
    Qwen3VLModel.model_owns_mtp_loss_mask_packing = True

    postprocess = GPTModel._postprocess
    signature = inspect.signature(postprocess)

    @functools.wraps(postprocess)
    def with_media_mask(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        ids = bound.arguments.get("input_ids")
        if (
            getattr(self.config, "mtp_num_layers", 0)
            and ids is not None
            and bound.arguments.get("mtp_input_mask") is None
        ):
            # Already in the model's CP-local token order. The native MTP block
            # and loss both use this to exclude invalid future media conditioning.
            image = getattr(self.config, "image_token_id", 248056)
            video = getattr(self.config, "video_token_id", 248057)
            bound.arguments["mtp_input_mask"] = (ids != image) & (ids != video)
        return postprocess(*bound.args, **bound.kwargs)

    GPTModel._postprocess = with_media_mask
    original_embeddings = MultiTokenPredictionLayer._get_embeddings
    embeddings_source = textwrap.dedent(inspect.getsource(original_embeddings))
    needle = (
        "        valid_decoder_input = mtp_input_mask.transpose(0, 1).unsqueeze(-1)"
    )
    assert embeddings_source.count(needle) == 1
    embeddings_patched = embeddings_source.replace(
        needle,
        needle
        + """
        if valid_decoder_input.shape[0] != decoder_input.shape[0]:
            if not self.config.sequence_parallel or valid_decoder_input.shape[0] != decoder_input.shape[0] * self.tp_group.size():
                raise ValueError('MTP embedding and validity mask have incompatible token layouts')
            valid_decoder_input = scatter_to_sequence_parallel_region(valid_decoder_input, group=self.tp_group)""",
    )
    scope = dict(original_embeddings.__globals__)
    exec(
        compile_visible(
            embeddings_patched, __file__ + ":MultiTokenPredictionLayer._get_embeddings"
        ),
        scope,
    )
    MultiTokenPredictionLayer._get_embeddings = scope["_get_embeddings"]
    CONTRACT = dict(
        qwen_forward_sha256=hashlib.sha256(source.encode()).hexdigest(),
        gpt_postprocess_sha256=hashlib.sha256(
            inspect.getsource(postprocess).encode()
        ).hexdigest(),
        mtp_embeddings_sha256=hashlib.sha256(embeddings_source.encode()).hexdigest(),
        supervision_packing="native token packing with identical keep mask and TP/CP groups",
        media_conditioning="derive from CP-local input IDs before native MTP block and loss",
        embedding_validity_layout="match actual embedding SP/full token coordinates before masking gradients",
    )
    return CONTRACT
