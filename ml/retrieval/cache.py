"""Append-only cache of ordered L2-normalized features for nested image samples."""

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _lock(folder: Path) -> Iterator[None]:
    """Serialize local publications and reject stale concurrent writers."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


class EmbeddingCache:
    """Resume from a committed prefix. Only the atomic manifest publishes shards.

    Pass the ordered image availability frame. Its IDs and image fingerprints
    must match previously committed rows, even when the sample grows. Label
    changes alone need no new visual features. Inference batches may cross
    shard boundaries. Unflushed rows are recomputed after an interruption.
    """

    @classmethod
    def open(cls, folder: Path, source: pl.DataFrame) -> EmbeddingCache:
        """Read a complete cache or a shorter prefix without publishing anything."""
        manifest = json.loads((folder / "manifest.json").read_text())
        cache = cls(folder, source, manifest["config"], _readonly=True)
        cache._require_complete()
        return cache

    def __init__(
        self,
        folder: Path,
        source: pl.DataFrame,
        config: dict,
        shard_size: int = 8192,
        *,
        _readonly: bool = False,
    ):
        required = {"encoder", "revision", "transform", "pooling", "dimension", "dtype"}
        if not required <= config.keys() or any(
            not config[k] for k in required - {"transform"}
        ):
            raise ValueError("Missing encoder provenance")
        if config["transform"] is None or config["dtype"] not in ("float16", "float32"):
            raise ValueError("Expected transform and float16/float32 storage")
        if any(type(n) is not int or n <= 0 for n in (config["dimension"], shard_size)):
            raise ValueError("Expected positive dimension and shard size")
        ids = source["id"]
        if (
            not len(ids)
            or ids.dtype != pl.String
            or ids.null_count()
            or ids.n_unique() != len(ids)
            or (ids.str.strip_chars() == "").any()
        ):
            raise ValueError("Expected unique nonempty string IDs")
        keys = ["id"] + [
            k for k in ("source_revision", "crc32", "file_size") if k in source.columns
        ]
        self.source = source.select(keys)
        if any(self.source.null_count().row(0)):
            raise ValueError("Incomplete source fingerprints")
        self.folder = folder
        self.path = folder / "manifest.json"
        self.shard_size = shard_size
        self._readonly = _readonly
        self._meta = {
            "version": 1,
            "config": json.loads(json.dumps(config, allow_nan=False)),
            "normalization": "l2",
            "identity": keys,
            "shards": [],
        }
        self._buffer = []
        self._pending = 0
        self.completed = 0
        if not _readonly:
            folder.mkdir(parents=True, exist_ok=True)
            with _lock(folder):
                if not self.path.exists():
                    if any(
                        p != self.path.with_suffix(".part") for p in folder.iterdir()
                    ):
                        raise ValueError(
                            "Refusing to initialize a nonempty cache without provenance"
                        )
                    self._publish(self._meta)
        saved = json.loads(self.path.read_text())
        if {**saved, "shards": []} != self._meta:
            raise ValueError("Incompatible cache metadata")
        self._meta = saved
        for shard in saved["shards"]:
            if self.completed == len(source):
                break
            if shard["start"] != self.completed or shard["rows"] <= 0:
                raise ValueError("Invalid shard order")
            table, array = self._paths(shard["start"])
            if (
                _checksum(table) != shard["mapping"]
                or _checksum(array) != shard["vectors"]
            ):
                raise ValueError("Shard checksum mismatch")
            mapping = pl.read_parquet(table)
            take = min(len(source) - self.completed, shard["rows"])
            if len(mapping) != shard["rows"] or not mapping.head(take).equals(
                self._mapping(take)
            ):
                raise ValueError("Source identity or order changed")
            if _digest(mapping["id"].to_list()) != shard["id_digest"]:
                raise ValueError("Invalid ID digest")
            self.completed += take

    @property
    def config(self) -> dict:
        """Return independent JSON metadata for this encoder and processor."""
        return json.loads(json.dumps(self._meta["config"]))

    def _paths(self, start: int) -> tuple[Path, Path]:
        base = self.folder / "shards" / f"{start:010d}"
        return base.with_suffix(".parquet"), base.with_suffix(".npy")

    def _mapping(self, rows: int) -> pl.DataFrame:
        return self.source.slice(self.completed, rows).with_columns(
            vector_id=pl.int_range(self.completed, self.completed + rows)
        )

    def _publish(self, metadata: dict) -> None:
        temp = self.path.with_suffix(".part")
        temp.write_text(json.dumps(metadata, indent=2, allow_nan=False))
        temp.replace(self.path)

    def append(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        """Validate, normalize and store one inference batch in source order."""
        if self._readonly:
            raise ValueError("Read-only cache")
        n = len(ids)
        start = self.completed + self._pending
        if not n or self.source["id"].slice(start, n).to_list() != list(ids):
            raise ValueError("Duplicate, unexpected or out-of-order IDs")
        values = np.asarray(vectors, dtype=np.float32)
        config = self._meta["config"]
        if values.shape != (n, config["dimension"]):
            raise ValueError("Wrong embedding shape")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Zero or nonfinite embedding")
        stored = (values / norms).astype(config["dtype"], copy=False)
        if not np.allclose(
            np.linalg.norm(stored.astype(np.float32), axis=1), 1, atol=1e-3
        ):
            raise ValueError("Normalization lost during storage conversion")
        while len(stored):
            take = min(len(stored), self.shard_size - self._pending)
            self._buffer.append(stored[:take])
            self._pending += take
            stored = stored[take:]
            if self._pending == self.shard_size:
                self.flush()

    def flush(self) -> None:
        """Commit pending rows, preserving earlier shard files unmodified."""
        if not self._pending:
            return
        mapping = self._mapping(self._pending)
        table, array = self._paths(self.completed)
        table.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=table.parent) as staging:
            parquet, npy = Path(staging) / table.name, Path(staging) / array.name
            mapping.write_parquet(parquet)
            np.save(npy, np.concatenate(self._buffer), allow_pickle=False)
            entry = {
                "start": self.completed,
                "rows": self._pending,
                "id_digest": _digest(mapping["id"].to_list()),
                "mapping": _checksum(parquet),
                "vectors": _checksum(npy),
            }
            updated = {**self._meta, "shards": [*self._meta["shards"], entry]}
            with _lock(self.folder):
                if json.loads(self.path.read_text()) != self._meta:
                    raise ValueError(
                        "Cache advanced concurrently. Reopen before continuing"
                    )
                parquet.replace(table)
                npy.replace(array)
                self._publish(updated)
        self._meta = updated
        self.completed += self._pending
        self._pending = 0
        self._buffer.clear()

    def _require_complete(self) -> None:
        if self.completed != len(self.source):
            raise ValueError(f"Missing {len(self.source) - self.completed} embeddings")

    def finish(self) -> None:
        """Flush the final partial shard and assert full coverage."""
        self.flush()
        self._require_complete()

    @property
    def digest(self) -> str:
        """Identify exactly this requested prefix even after cache growth."""
        self._require_complete()
        shards = [s for s in self._meta["shards"] if s["start"] < self.completed]
        return _digest({**self._meta, "shards": shards, "rows": self.completed})

    def id_map(self) -> pl.DataFrame:
        """Return verified vector positions without materializing vectors."""
        self._require_complete()
        return self.source.select(vector_id=pl.int_range(0, pl.len()), id="id")

    def iter_shards(self) -> Iterator[tuple[pl.DataFrame, np.ndarray]]:
        """Yield the selected prefix as ID tables and read-only memory maps."""
        self._require_complete()
        for shard in self._meta["shards"]:
            start = shard["start"]
            if start >= self.completed:
                break
            table, array = self._paths(start)
            take = min(shard["rows"], self.completed - start)
            values = np.load(array, mmap_mode="r", allow_pickle=False)
            if (
                values.shape != (shard["rows"], self.config["dimension"])
                or values.dtype != self.config["dtype"]
            ):
                raise ValueError("Invalid stored embedding matrix")
            yield (
                pl.read_parquet(table, columns=["vector_id", "id"], n_rows=take),
                values[:take],
            )
