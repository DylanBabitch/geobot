"""Offline checks using tiny dual encoders, never remote weights."""

import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from PIL import Image
from transformers import (
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    SiglipConfig,
    SiglipImageProcessor,
    SiglipModel,
)

from ml.models.encoders import CHECKPOINTS, FrozenEncoder
from ml.retrieval.extract import extract


@pytest.fixture(params=["siglip2", "streetclip"])
def tiny_encoder(tmp_path: Path, monkeypatch, request):
    name = request.param
    torch.manual_seed(42)
    folder = tmp_path / name
    settings = {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
    }
    text = dict(**settings, vocab_size=32, max_position_embeddings=8)
    vision = dict(**settings, image_size=16, patch_size=4)
    if name == "streetclip":
        dim = 8
        config = CLIPConfig(
            vision_config=dict(**vision, projection_dim=dim),
            text_config=text,
            projection_dim=dim,
        )
        reference = CLIPModel(config)
        processor = CLIPImageProcessor(size=16, crop_size=16)
    else:
        dim = 16
        reference = SiglipModel(SiglipConfig(vision_config=vision, text_config=text))
        processor = SiglipImageProcessor(size={"height": 16, "width": 16})
    reference.eval().save_pretrained(folder)
    processor.save_pretrained(folder)
    monkeypatch.setitem(
        CHECKPOINTS,
        name,
        replace(CHECKPOINTS[name], repo=str(folder), size=16, dimension=dim),
    )
    return FrozenEncoder(name, offline=True), reference, processor


def test_checkpoint_parity(tiny_encoder):
    encoder, reference, processor = tiny_encoder
    image = Image.new("RGB", (25, 20), (12, 135, 179))
    pixels = encoder.transform(image).unsqueeze(0)
    assert torch.equal(
        pixels, processor(images=image, return_tensors="pt")["pixel_values"]
    )
    with torch.inference_mode():
        pooled = reference.get_image_features(pixel_values=pixels).pooler_output
    features = encoder.encode(pixels)
    torch.testing.assert_close(features, torch.nn.functional.normalize(pooled))
    assert not encoder.model.training and not features.requires_grad
    assert all(not p.requires_grad for p in encoder.model.parameters())
    assert encoder.cache_config("float32")["dimension"] == features.shape[1]
    with pytest.raises(ValueError, match="shape"):
        encoder.encode(pixels[:, :, :, :-1])
    with pytest.raises(ValueError, match="nonfinite"):
        encoder.encode(pixels * float("nan"))


def test_extract_prefix(tiny_encoder, images, tmp_path):
    encoder, _, _ = tiny_encoder
    paths = [tmp_path / rel for rel in images["image_path"]]
    source = images.with_columns(
        source_split=pl.lit("train"),
        internal_split=pl.lit("fitting"),
        crc32=pl.Series([zlib.crc32(p.read_bytes()) for p in paths]),
        source_revision=pl.lit("fixture"),
        file_size=pl.Series([p.stat().st_size for p in paths]),
    )
    folder = tmp_path / "vectors"
    first = extract(source.head(2), tmp_path, encoder, folder, batch_size=2)
    _, initial = next(first.iter_shards())
    # Expansion must reuse the first prefix, even when those JPEGs are offline.
    paths[0].unlink()
    cache = extract(source, tmp_path, encoder, folder, batch_size=3, shard_size=2)
    mapping, vectors = zip(*cache.iter_shards())
    assert pl.concat(mapping)["id"].equals(images["id"])
    matrix = np.concatenate(vectors)
    np.testing.assert_array_equal(matrix[:2], initial)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="single validated"):
        extract(
            source.with_columns(source_split=pl.lit("test")), tmp_path, encoder, folder
        )
    with pytest.raises(ValueError, match="single validated"):
        extract(
            source.with_columns(internal_split=pl.lit("ranking")),
            tmp_path,
            encoder,
            folder,
        )
