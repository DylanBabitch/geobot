import io
import zlib
from collections.abc import Callable
from pathlib import Path

import polars as pl
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .transforms import create_eval_transforms


class OSV5MDataset(Dataset):
    """Decode one validated image per request."""

    def __init__(
        self,
        manifest: pl.DataFrame,
        image_root: Path,
        transform: Callable[[Image.Image], Tensor] | None = None,
        *,
        include_labels: bool = True,
        verify_crc: bool = False,
    ) -> None:
        keys = ["id", "image_path", "is_image_valid"]
        if include_labels:
            keys.extend(["latitude", "longitude", "country"])
        if verify_crc:
            keys.append("crc32")
        if (
            set(keys) - set(manifest.columns)
            or any(manifest.select(keys).null_count().row(0))
            or not manifest["is_image_valid"].all()
            or manifest["id"].n_unique() != manifest.height
        ):
            raise ValueError("Expected unique complete valid image records")
        self.rows = manifest.select(keys).drop("is_image_valid")
        self.root = image_root
        self.transform = transform or create_eval_transforms()

    def __len__(self) -> int:
        return self.rows.height

    def __getitem__(self, idx: int) -> dict:
        row = self.rows.row(idx, named=True)
        key, rel = row.pop("id"), row.pop("image_path")
        crc = row.pop("crc32", None)
        path = self.root / rel
        try:
            if (
                Path(rel).is_absolute()
                or ".." in Path(rel).parts
                or path.stem != str(key)
            ):
                raise ValueError("Incorrect mapping")
            # Verify the same bytes fed to Pillow when producing long-lived features.
            source: Path | io.BytesIO = path
            if crc is not None:
                encoded = path.read_bytes()
                if zlib.crc32(encoded) != crc:
                    raise ValueError("Image CRC mismatch")
                source = io.BytesIO(encoded)
            with Image.open(source) as image:
                image.load()
                tensor = self.transform(
                    image if image.mode == "RGB" else image.convert("RGB")
                )
        except Exception as exc:
            raise RuntimeError(f"Cannot load {key} at {path}") from exc
        return dict(image=tensor, image_id=key, **row)
