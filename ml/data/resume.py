"""Single-writer atomic Parquet batches. Final shards are the source of truth."""

import json
from pathlib import Path
import polars as pl
from .sampling import _sha256


class Results:
    """Recover ID coverage without reading prediction columns."""

    def __init__(self, folder: Path, source: Path, config: dict):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.path = folder / "checkpoint.json"
        self.meta = dict(input_sha256=_sha256(source), config=config)
        ids = pl.read_parquet(source, columns=["id"])["id"]
        self.expected = set(ids)
        if None in self.expected or len(self.expected) != len(ids):
            raise ValueError("Invalid source IDs")
        self.done = set()
        self.files = {}
        previous = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data["metadata"] != json.loads(json.dumps(self.meta)):
                raise ValueError("Incompatible checkpoint")
            previous = data["files"]
        elif any(folder.glob("*.parquet")):
            raise ValueError("Missing provenance")
        for file in sorted(folder.glob("*.parquet")):
            self.files[file.name] = _sha256(file)
            self.done.update(self._check(pl.read_parquet(file, columns=["id"])))
        if not previous.items() <= self.files.items():
            raise ValueError("Lost or changed completed shards")
        self._save()

    def _check(self, df: pl.DataFrame) -> set:
        ids = set(df["id"])
        if (
            not ids
            or len(ids) != df.height
            or ids & self.done
            or not ids <= self.expected
        ):
            raise ValueError("Duplicate or unexpected output")
        return ids

    def _save(self) -> None:
        tmp = self.path.with_suffix(".part")
        tmp.write_text(
            json.dumps(dict(metadata=self.meta, files=self.files, count=len(self.done)))
        )
        tmp.replace(self.path)

    def append(self, df: pl.DataFrame) -> None:
        """Publish before advancing the checkpoint."""
        ids = self._check(df)
        path = self.folder / f"{len(self.files):06}.parquet"
        if path.exists():
            raise FileExistsError(path)
        tmp = path.with_suffix(".part")
        df.write_parquet(tmp)
        tmp.rename(path)
        self.files[path.name] = _sha256(path)
        self.done.update(ids)
        self._save()

    def finish(self) -> None:
        """Require complete coverage."""
        if self.done != self.expected:
            raise ValueError(f"Missing {len(self.expected - self.done)} outputs")
