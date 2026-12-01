from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from nemo_rl.data.multimodal_utils import attach_image_model_inputs_to_message


class Qwen3VLProcessor:
    image_token = "<|image_pad|>"
    video_token = "<|video_pad|>"

    def __init__(self):
        self.tokenizer = SimpleNamespace(
            convert_tokens_to_ids=lambda token: 99 if token == self.image_token else 100
        )
        self.image_processor = self.ImageProcessor()

    class ImageProcessor:
        merge_size = 2

        def __call__(self, *, images, return_tensors):
            grids = torch.tensor(
                [[1, image.height // 16, image.width // 16] for image in images]
            )
            pixels = torch.arange(int(grids.prod(-1).sum()) * 3).reshape(-1, 3)
            return {"image_grid_thw": grids, "pixel_values": pixels}


def test_qwen_captured_tokens_and_image_order_are_preserved():
    processor = Qwen3VLProcessor()
    tokens = torch.tensor([1] + [99] * 64 + [2, 3] + [99] * 128 + [4])
    message = {"token_ids": tokens}
    attach_image_model_inputs_to_message(
        message,
        images=[Image.new("RGB", (256, 256)), Image.new("RGB", (512, 256))],
        processor=processor,
    )
    assert message["token_ids"] is tokens
    assert message["mm_token_type_ids"].shape == tokens.shape
    assert message["mm_token_type_ids"].sum() == 192
    assert message["image_grid_thw"].as_tensor().tolist() == [[1, 16, 16], [1, 16, 32]]
    assert message["pixel_values"].as_tensor().shape == (768, 3)


def test_qwen_alignment_mismatch_fails_before_policy_update():
    processor = Qwen3VLProcessor()
    with pytest.raises(ValueError, match="image/token mismatch"):
        attach_image_model_inputs_to_message(
            {"token_ids": torch.tensor([1, 99, 2])},
            images=[Image.new("RGB", (256, 256))],
            processor=processor,
        )


def test_qwen_text_only_turn_has_full_length_type_map():
    message = {"token_ids": torch.tensor([1, 2, 3])}
    attach_image_model_inputs_to_message(
        message, images=[], processor=Qwen3VLProcessor()
    )
    assert message["mm_token_type_ids"].tolist() == [0, 0, 0]
