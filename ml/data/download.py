"""Select OSV5M members by verified ZIP directory entries."""

import argparse
import io
import json
import re
import shutil
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import polars as pl
import requests
from huggingface_hub import hf_hub_download, hf_hub_url

from .sampling import _sha256

DATA = Path(__file__).resolve().parents[2] / "data"
REV = "cff33609b56b54d8743b7ee7a416eb8433e9a681"
REPO = "osv5m/osv5m"
INDEX = DATA / "archives" / REV
SAMPLES = DATA / "samples/v1_h3_6"
PILOTS = ("sample_500", "sample_10000", "validation_2000")
CHUNK = 8 * 1024**2
FIELDS = [
    "id",
    "archive_path",
    "image_path",
    "member_path",
    "crc32",
    "offset",
    "compressed_size",
    "uncompressed_size",
    "method",
]

_local = threading.local()


def fetch(path: str, start: int, end: int | None = None) -> tuple[bytes, int]:
    """Require an exact HTTP range, retrying from the stable revision URL."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    url = hf_hub_url(REPO, path, repo_type="dataset", revision=REV)
    spec = str(start) if end is None else f"{start}-{end}"
    for attempt in range(5):
        try:
            with _local.session.get(
                url,
                headers={"Range": "bytes=" + spec, "Accept-Encoding": "identity"},
                stream=True,
                timeout=(10, 45),
            ) as response:
                if response.status_code == 429 and attempt < 4:
                    delay = int(response.headers.get("Retry-After", "60")) + 2
                    print(f"Rate limited, waiting {delay}s", flush=True)
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)",
                    response.headers.get("Content-Range", ""),
                )
                if response.status_code != 206 or not match:
                    raise ValueError(f"{path}: unsupported byte range")
                a, b, total = map(int, match.groups())
                if b < a or (a, b) != (
                    (max(total + start, 0), total - 1)
                    if end is None
                    else (start, min(end, total - 1))
                ):
                    raise ValueError(f"{path}: incorrect byte range {a}-{b} for {spec}")
                blob = response.content
                if len(blob) != b - a + 1:
                    raise OSError("short response")
                return blob, total
        except OSError as exc:
            if attempt == 4:
                raise OSError(f"{path} range {spec}: {type(exc).__name__}") from None
            time.sleep(2**attempt)


def entries(blob: bytes, path: str, base: int = 0) -> pl.DataFrame:
    """Read member offsets relative to the full archive."""
    records = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for item in archive.infolist():
            if item.is_dir() or re.fullmatch(r"96/archive_[0-9]+[.]tar", item.filename):
                continue
            if not re.fullmatch(
                r"(?:[\w-]+/)*[\w-]+\.jpe?g", item.filename, re.IGNORECASE
            ):
                raise ValueError(f"Unsafe member {item.filename}")
            records.append(
                (
                    Path(item.filename).stem,
                    "train",
                    path,
                    item.filename,
                    item.compress_size,
                    item.file_size,
                    item.CRC,
                    REV,
                    item.header_offset + base,
                    item.compress_type,
                )
            )
    return pl.DataFrame(
        records,
        orient="row",
        schema=[
            "id",
            "source_split",
            "archive_path",
            "member_path",
            "compressed_size",
            "uncompressed_size",
            "crc32",
            "source_revision",
            "offset",
            "method",
        ],
    )


def build_archive_index(i: int) -> Path:
    """Atomically publish one complete directory at a time."""
    path = f"images/train/{i:02}.zip"
    target = INDEX / f"{i:02}.parquet"
    if not target.exists():
        INDEX.mkdir(parents=True, exist_ok=True)
        tail, total = fetch(path, -65536)
        if tail[-22:-18] != b"PK\x05\x06":
            raise zipfile.BadZipFile(path)
        count, size, base = struct.unpack_from("<HII", tail, len(tail) - 12)
        if base + size + 22 != total or size > 16000000:
            raise zipfile.BadZipFile(path)
        directory, _ = fetch(path, base, total - 1)
        frame = entries(directory, path, base)
        if not 0 < frame.height <= count or frame["id"].n_unique() != frame.height:
            raise ValueError(path)
        temp = target.with_suffix(".part")
        frame.write_parquet(temp)
        temp.replace(target)
    print(target.name, flush=True)
    return target


def sample_names(samples: Path) -> list[str]:
    """Only permit versioned fitting and validation samples from the checksum manifest."""
    return [
        Path(k).stem
        for k in json.loads((samples / "checksums.json").read_text())
        if re.fullmatch(r"(sample|validation)_[1-9][0-9]*[.]parquet", k)
    ]


def get_required_archives(
    name: str, samples: Path = SAMPLES, *, narrow: bool = False
) -> pl.DataFrame:
    """Keep every expected row even if absent from the ZIP index."""
    if name not in sample_names(samples):
        raise ValueError(name)
    path = samples / f"{name}.parquet"
    if _sha256(path) != json.loads((samples / "checksums.json").read_text())[path.name]:
        raise ValueError(f"Sample checksum mismatch: {name}")
    columns = ["id", "source_split", "internal_split"] if narrow else None
    sample = pl.read_parquet(path, columns=columns)
    if (
        sample.height != int(name.split("_")[1])
        or sample["id"].null_count()
        or sample["id"].n_unique() != sample.height
    ):
        raise ValueError("Sample size or ID mismatch")
    label = "validation" if name.startswith("validation") else "fitting"
    if (
        not ((sample["source_split"] == "train") & (sample["internal_split"] == label))
        .fill_null(False)
        .all()
    ):
        raise ValueError("Ineligible sample")
    index = pl.scan_parquet([INDEX / f"{i:02}.parquet" for i in range(98)])
    subset = index.join(sample.select("id").lazy(), on="id", how="semi").collect()
    return (
        sample.join(
            subset,
            on=["id", "source_split"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .with_columns(shard_id=pl.col("archive_path").str.extract(r"/(\d+)\.zip$"))
        .with_columns(
            image_path=pl.concat_str(
                pl.lit("train/"), "shard_id", pl.lit("/"), "id", pl.lit(".jpg")
            )
        )
    )


def _destination(root: Path, row: dict) -> Path:
    relative = Path(row["image_path"])
    if relative.is_absolute() or ".." in relative.parts or relative.stem != row["id"]:
        raise ValueError("Unsafe image destination")
    return root / relative


def _valid(row: dict, data: bytes) -> bool:
    return len(data) == row["uncompressed_size"] and zlib.crc32(data) == row["crc32"]


def extract_selected_image(row: dict, root: Path, *, data: bytes | None = None) -> str:
    """Check member name, size and CRC before publishing the original bytes."""
    if not row["image_path"]:
        return "unmapped"
    path = _destination(root, row)
    if path.exists():
        return "cached" if _valid(row, path.read_bytes()) else "existing CRC mismatch"
    size = row["compressed_size"]
    if data is None:
        start = row["offset"]
        data, _ = fetch(row["archive_path"], start, start + size + 159)
    n, x = struct.unpack_from("<HH", data, 26)
    if data[:4] != b"PK\x03\x04" or data[30 : 30 + n].decode() != row["member_path"]:
        raise ValueError("Wrong member")
    if 30 + n + x + size > len(data):
        raise ValueError("Unexpected ZIP header length for pinned OSV5M revision")
    payload = data[30 + n + x : 30 + n + x + size]
    if row["method"] == 8:
        payload = zlib.decompress(payload, -15)
    if not _valid(row, payload):
        raise ValueError("CRC mismatch")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return "saved"


@dataclass
class ArchivePlan:
    """Each span stores a half-open byte interval and the corresponding row slice."""

    path: str
    rows: pl.DataFrame
    spans: list[tuple[int, int, int, int]]
    full_limit: int = 0

    @property
    def transfer(self) -> int:
        return self.full_limit or sum(end - start for start, end, _, _ in self.spans)


def plan_acquisition(
    frame: pl.DataFrame,
    root: Path,
    max_gap_bytes: int = 4096,
    archive_limits: dict[str, int] | None = None,
) -> list[ArchivePlan]:
    """Skip verified originals, merge nearby member ranges, optionally plan dense ZIPs."""
    if (
        max_gap_bytes < 0
        or frame["id"].n_unique() != len(frame)
        or frame["image_path"].null_count()
    ):
        raise ValueError("Invalid gap, duplicate or unmapped image")
    plans = []
    rows = frame.select(FIELDS).sort("archive_path", "offset")
    for archive in rows.partition_by("archive_path", maintain_order=True):
        pending = []
        for i, row in enumerate(archive.iter_rows(named=True)):
            dest = _destination(root, row)
            if not dest.exists():
                pending.append(i)
            elif not _valid(row, dest.read_bytes()):
                raise ValueError(f"Existing CRC mismatch: {dest}")
        if not pending:
            continue
        archive = archive[pending, :]
        path = archive["archive_path"][0]
        spans = []
        for i, (start, size) in enumerate(
            archive.select("offset", "compressed_size").iter_rows()
        ):
            end = start + size + 160
            if (
                spans
                and start - spans[-1][1] <= max_gap_bytes
                and end - spans[-1][0] <= CHUNK
            ):
                start0, end0, first, _ = spans[-1]
                spans[-1] = (start0, max(end, end0), first, i + 1)
            else:
                spans.append((start, end, i, i + 1))
        plan = ArchivePlan(path, archive, spans)
        limit = (archive_limits or {}).get(path)
        if (
            limit
            and plan.transfer >= 0.8 * limit
            and len(spans) > 1 + (limit + CHUNK - 1) // CHUNK
        ):
            plan.full_limit = limit
        plans.append(plan)
    return plans


def _run_plan(plan: ArchivePlan, root: Path) -> int:
    def save(row: dict, data: bytes) -> None:
        if extract_selected_image(row, root, data=data) not in {"saved", "cached"}:
            raise ValueError(f"Image conflict: {row['id']}")

    if plan.full_limit:
        # Probe the exact length before transfer. Never retain a complete ZIP.
        _, total = fetch(plan.path, -1)
        if total + 1 > plan.full_limit:
            raise ValueError("Archive exceeded planned size")
        with TemporaryFile(dir=DATA) as stream:
            for start in range(0, total, CHUNK):
                chunk, _ = fetch(plan.path, start, min(start + CHUNK, total) - 1)
                stream.write(chunk)
            for row in plan.rows.iter_rows(named=True):
                stream.seek(row["offset"])
                save(row, stream.read(row["compressed_size"] + 160))
    else:
        for start, end, first, stop in plan.spans:
            blob, _ = fetch(plan.path, start, end - 1)
            for row in plan.rows.slice(first, stop - first).iter_rows(named=True):
                offset = row["offset"] - start
                save(row, blob[offset : offset + row["compressed_size"] + 160])
    return plan.rows.height


def download_sample(
    frame: pl.DataFrame,
    workers: int,
    *,
    max_gap_bytes: int = 4096,
    allow_full_archives: bool = False,
    max_transfer_bytes: int | None = None,
    estimate: bool = False,
) -> None:
    """Plan transfers offline, then execute within a pre-retry payload budget."""
    limits = {}
    if allow_full_archives:
        # Existing indexes lack total ZIP size. Allow for 16 MiB central directory,
        # local headers and the end record. Reject oversize responses at execution.
        sizes = (
            pl.scan_parquet(INDEX / "*.parquet")
            .group_by("archive_path")
            .agg((pl.col("offset") + pl.col("compressed_size")).max() + 17 * 1024**2)
            .collect()
        )
        limits = dict(sizes.iter_rows())
    root = DATA / "images"
    plans = plan_acquisition(frame, root, max_gap_bytes, limits)
    transfer = sum(p.transfer for p in plans)
    storage = sum(p.rows["uncompressed_size"].sum() for p in plans)
    scratch = sum(sorted((p.full_limit for p in plans), reverse=True)[:workers])
    requests_count = sum(
        (1 + (p.full_limit + CHUNK - 1) // CHUNK) if p.full_limit else len(p.spans)
        for p in plans
    )
    disk = shutil.disk_usage(DATA).free
    print(
        {
            "images": len(frame),
            "cached": len(frame) - sum(len(p.rows) for p in plans),
            "archives": len(plans),
            "full_archives": sum(bool(p.full_limit) for p in plans),
            "requests_before_retries": requests_count,
            "planned_bytes": transfer,
            "storage_bytes": storage,
            "temporary_bytes": scratch,
            "free_bytes": disk,
        },
        flush=True,
    )
    if estimate:
        return
    if max_transfer_bytes is None and (allow_full_archives or len(frame) > 10000):
        raise ValueError("Specify --max-transfer-bytes after reviewing the estimate")
    if transfer > (max_transfer_bytes if max_transfer_bytes is not None else 1024**3):
        raise ValueError("Transfer exceeds --max-transfer-bytes")
    if storage + scratch > disk:
        raise OSError("Insufficient disk")
    with ThreadPoolExecutor(workers) as pool:
        completed = 0
        for count in pool.map(
            lambda p: _run_plan(p, root), plans, buffersize=workers * 2
        ):
            completed += count
            print(f"Verified {completed} additional images", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["metadata", "index", "estimate", "images"])
    parser.add_argument("name", nargs="?", default=PILOTS[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLES)
    parser.add_argument("--allow-full-archives", action="store_true")
    parser.add_argument("--max-transfer-bytes", type=int)
    parser.add_argument("--max-gap-bytes", type=int, default=4096)
    args = parser.parse_args()
    if args.action == "metadata":
        folder = DATA / "raw/metadata"
        for file in ("train.csv", "test.csv"):
            if not (folder / file).exists():
                hf_hub_download(
                    REPO, file, repo_type="dataset", revision=REV, local_dir=folder
                )
    elif args.action == "index":
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(build_archive_index, range(98)))
    else:
        if (
            args.action == "images"
            and args.name not in PILOTS
            and args.max_transfer_bytes is None
        ):
            parser.error("Nonpilot downloads require --max-transfer-bytes")
        frame = get_required_archives(args.name, args.sample_dir, narrow=True)
        download_sample(
            frame,
            args.workers,
            max_gap_bytes=args.max_gap_bytes,
            allow_full_archives=args.allow_full_archives,
            max_transfer_bytes=args.max_transfer_bytes,
            estimate=args.action == "estimate",
        )


if __name__ == "__main__":
    main()
