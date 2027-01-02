"""Frozen, checkpoint-specific image encoders shared by gallery and query paths."""

import json
from dataclasses import dataclass

import torch
import torchvision
import transformers
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
    SiglipImageProcessor,
    SiglipVisionModel,
)


@dataclass(frozen=True)
class Checkpoint:
    """Pin the image processor and model weights to one immutable snapshot."""

    repo: str
    revision: str
    size: int
    dimension: int
    pooling: str


CHECKPOINTS = {
    "siglip2": Checkpoint(
        "google/siglip2-large-patch16-384",
        "1b426889ea62b5a72bf9839009a1b184bfc9c178",
        384,
        1024,
        "attention",
    ),
    "streetclip": Checkpoint(
        "geolocal/StreetCLIP",
        "e3561ba2ad9bf14c9efd6b0092607b8497efbfea",
        336,
        768,
        "projected_cls",
    ),
}


@dataclass(frozen=True)
class ImageTransform:
    """Keep only the processor in loader workers, leaving weights on the main device."""

    processor: CLIPImageProcessor | SiglipImageProcessor
    size: int

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            raise ValueError("Expected decoded RGB pixels")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"]
        if pixels.shape != (1, 3, self.size, self.size):
            raise ValueError(f"Unexpected processor output {pixels.shape}")
        return pixels[0]


class FrozenEncoder:
    """Produce FP32 unit vectors, accepting only preprocessed image tensors."""

    def __init__(
        self, name: str, device: str = "cpu", *, offline: bool = False
    ) -> None:
        self.checkpoint = spec = CHECKPOINTS[name]
        self.device = torch.device(device)
        # The fixed-resolution SigLIP 2 checkpoint uses the Siglip architecture.
        if spec.pooling == "attention":
            processor_type, model_type = SiglipImageProcessor, SiglipVisionModel
        elif spec.pooling == "projected_cls":
            processor_type, model_type = (
                CLIPImageProcessor,
                CLIPVisionModelWithProjection,
            )
        else:
            raise ValueError(f"Unsupported pooling {spec.pooling}")
        options = {"revision": spec.revision, "local_files_only": offline}
        processor = processor_type.from_pretrained(spec.repo, **options)
        self.transform = ImageTransform(processor, spec.size)
        model, info = model_type.from_pretrained(
            spec.repo, **options, output_loading_info=True, dtype=torch.float32
        )
        # Text weights from dual encoders are unused. Missing visual weights
        # would silently initialize random parameters in an otherwise frozen model.
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete vision checkpoint for {spec.repo}")
        self.model = model.requires_grad_(False).eval().to(self.device)

    def cache_config(self, dtype: str) -> dict:
        """Record the effective preprocessing and feature definition."""
        spec = self.checkpoint
        return {
            "encoder": spec.repo,
            "revision": spec.revision,
            "transform": json.loads(self.transform.processor.to_json_string()),
            "pooling": spec.pooling,
            "dimension": spec.dimension,
            "dtype": dtype,
            "versions": {
                "torch": str(torch.__version__),
                "torchvision": torchvision.__version__,
                "transformers": transformers.__version__,
            },
        }

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pool, check and L2-normalize one batch on the selected device."""
        spec = self.checkpoint
        if pixels.ndim != 4 or pixels.shape[1:] != (3, spec.size, spec.size):
            raise ValueError(f"Unexpected image tensor shape {pixels.shape}")
        outputs = self.model(pixel_values=pixels.to(self.device, non_blocking=True))
        features = (
            outputs.pooler_output
            if spec.pooling == "attention"
            else outputs.image_embeds
        )
        if features is None or features.shape != (len(pixels), spec.dimension):
            raise ValueError(f"Expected {spec.dimension}-dimensional pooled features")
        features = features.float()
        norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise ValueError("Zero or nonfinite embedding")
        return features / norms
