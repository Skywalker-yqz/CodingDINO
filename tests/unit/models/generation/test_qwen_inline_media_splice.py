"""Image positions survive native token history with different XML whitespace."""

from dataclasses import dataclass

import pytest

from nemo_rl.models.generation.openai_server_utils import (
    PrefixSplice,
    remap_inline_qwen_image_placeholders,
)


@dataclass(frozen=True)
class Span:
    offset: int
    length: int


def test_retained_and_new_images_follow_the_native_prefix():
    # Two retained images have identical pad runs. Extra XML whitespace in the
    # rendered history shifts the second one, so a single global offset fails.
    native = [1, 17, 18, 18, 19, 2, 51, 2, 17, 18, 18, 19, 2, 61, 2]
    template_prefix = [
        1,
        17,
        18,
        18,
        19,
        2,
        51,
        52,
        53,
        2,
        17,
        18,
        18,
        19,
        2,
        61,
        62,
        2,
    ]
    suffix = [3, 17, 18, 18, 18, 19, 4]
    prompt = {
        "prompt_token_ids": template_prefix + suffix,
        "mm_placeholders": {"image": [Span(1, 4), Span(10, 4), Span(19, 5)]},
        "mm_kwargs": {"image": [object(), object(), object()]},
    }
    pixels = prompt["mm_kwargs"]
    splice = PrefixSplice(native + suffix, len(native), len(template_prefix))
    remap_inline_qwen_image_placeholders(
        prompt,
        splice,
        image_token_id=18,
        vision_start_token_id=17,
        vision_end_token_id=19,
    )
    assert [span.offset for span in prompt["mm_placeholders"]["image"]] == [1, 8, 16]
    assert prompt["mm_kwargs"] is pixels
    assert splice.token_ids == native + suffix


@pytest.mark.parametrize("native", [[17, 18, 19, 2], [17, 18, 18, 19, 2, 17, 18, 19]])
def test_changed_native_image_runs_fail_before_generation(native):
    prompt = {
        "prompt_token_ids": [17, 18, 18, 19, 2, 3],
        "mm_placeholders": {"image": [Span(0, 4)]},
    }
    splice = PrefixSplice(native + [3], len(native), 5)
    with pytest.raises(ValueError, match="embedding"):
        remap_inline_qwen_image_placeholders(
            prompt,
            splice,
            image_token_id=18,
            vision_start_token_id=17,
            vision_end_token_id=19,
        )


def test_image_cannot_cross_the_token_splice_boundary():
    prompt = {
        "prompt_token_ids": [17, 18, 18, 19, 2],
        "mm_placeholders": {"image": [Span(0, 4)]},
    }
    with pytest.raises(ValueError, match="crosses"):
        remap_inline_qwen_image_placeholders(
            prompt,
            PrefixSplice([17, 18, 18, 19, 2], 2, 2),
            image_token_id=18,
            vision_start_token_id=17,
            vision_end_token_id=19,
        )


@pytest.mark.parametrize("sampled", [[18], [18, 18], [17, 18], [18, 19]])
def test_sampled_unframed_image_tokens_are_preserved(sampled):
    # A generated pad before another real image must not shift feature matching.
    native = [17, 18, 18, 19, 2] + sampled + [2, 17, 18, 18, 19, 2]
    template = [17, 18, 18, 19, 2, 51, 2, 17, 18, 18, 19, 2]
    prompt = {
        "prompt_token_ids": template + [3],
        "mm_placeholders": {"image": [Span(0, 4), Span(7, 4)]},
    }
    original = native + [3]
    splice = PrefixSplice(original.copy(), len(native), len(template))
    remap_inline_qwen_image_placeholders(
        prompt,
        splice,
        image_token_id=18,
        vision_start_token_id=17,
        vision_end_token_id=19,
    )
    assert splice.token_ids == original
    assert [s.offset for s in prompt["mm_placeholders"]["image"]] == [
        0,
        len(sampled) + 6,
    ]
