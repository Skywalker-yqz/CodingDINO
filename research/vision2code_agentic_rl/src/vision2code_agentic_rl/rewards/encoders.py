# SPDX-License-Identifier: Apache-2.0
"""DINO encoder without renderer imports; usable from isolated scoring runtimes."""

import json
from pathlib import Path

from PIL import Image


class DinoScorer:
    """Frozen float32 DINO CLS embeddings with the stored full-frame preprocessor."""

    def __init__(self, model_path: Path, device: str, preprocessor_path: Path) -> None:
        # Heavy dependencies are optional for CPU-only tools and harness tests.
        import torch
        from transformers import AutoModel, BitImageProcessor

        self.torch = torch
        self.device = device
        preprocessing = json.loads(preprocessor_path.read_text())
        if preprocessing["image_processor_type"] != "BitImageProcessor":
            raise ValueError(
                "Expected the frozen DINOv2 BitImageProcessor configuration"
            )
        self.processor = BitImageProcessor.from_dict(preprocessing)
        self.model = AutoModel.from_pretrained(
            str(model_path), local_files_only=True, dtype=torch.float32
        ).to(device)
        self.model.eval().requires_grad_(False)

    def similarities(self, pairs: list[tuple[Image.Image, Image.Image]]) -> list[float]:
        """Batch actual image pairs; errors invalidate the measurement/run."""
        if not pairs:
            raise ValueError("DINO similarities require at least one image pair")
        # The target appears in both final and first-render comparisons. Encode
        # identical RGB pixels once within this batch, retaining every pair.
        images = []
        positions = []
        unique = {}
        for pair in pairs:
            for original in pair:
                image = original.convert("RGB")
                key = (image.size, image.tobytes())
                if key not in unique:
                    unique[key] = len(images)
                    images.append(image)
                positions.append(unique[key])
        # Encode bounded batches: a video contributes many reference/render frames.
        # CLS features are independent across images; retain the same pair ordering.
        encoded = []
        with self.torch.inference_mode():
            for start in range(0, len(images), 8):
                inputs = self.processor(
                    images=images[start : start + 8], return_tensors="pt"
                ).to(self.device)
                encoded.append(self.model(**inputs).last_hidden_state[:, 0, :].clone())
            embeddings = self.torch.cat(encoded, dim=0)
            embeddings = self.torch.nn.functional.normalize(embeddings, dim=-1)
            features = embeddings[positions].reshape(len(pairs), 2, -1)
            similarities = (features[:, 0] * features[:, 1]).sum(dim=-1).clamp(-1, 1)
        return similarities.cpu().tolist()
