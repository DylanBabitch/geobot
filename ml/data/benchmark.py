"""Compare warmed image pipelines on a fixed ordered population."""

import argparse
import io
import json
import time
from pathlib import Path
import numpy as np
import polars as pl
import psutil
import torch
from PIL import Image
from .smoke_test import STORE, DEVICE, model, memory, process_rss
from .dataset import OSV5MDataset
from .loader import create_dataloader
from .download import DATA
from .transforms import create_eval_transforms


def stamp() -> float:
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def measure(
    ds: OSV5MDataset, batch: int, workers: int, prefetch: int, warmup: int
) -> dict:
    """Measure loading, device transfer and forward pass separately."""
    net = model().eval()
    loader = create_dataloader(ds, batch, workers, prefetch_factor=prefetch)
    times = []
    count = 0
    peak=0
    start = stamp()
    for i, row in enumerate(loader):
        loaded = stamp()
        x = row["image"].to(DEVICE)
        moved = stamp()
        net(x)
        done = stamp()
        if i >= warmup:
            times.append((loaded - start, moved - loaded, done - moved))
            count += len(x)
        if i%10==0:
            peak=max(peak,process_rss())
        start = done
    if not count:
        raise ValueError("No measured batches")
    lat, transfer, forward = np.array(times).T * 1000
    result = dict(
        batch=batch,
        workers=workers,
        prefetch=prefetch if workers else None,
        measured=count,
        sampled_peak_tree_rss_bytes=peak,
        ips=count / np.sum(times),
        load_mean_ms=lat.mean(),
        load_median_ms=np.median(lat),
        load_p95_ms=np.percentile(lat, 95),
        forward_ms=forward.mean(),
        **memory(),
    )
    if DEVICE == "cuda":
        result.update(transfer_ms=transfer.mean())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=STORE / "sample_10000/images.parquet"
    )
    parser.add_argument(
        "--configs", nargs="+", default="32/0 32/2 32/4 32/8 64/4 64/8 128/8".split()
    )
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output", type=Path, default=DATA.parent / "reports/loader_benchmark.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    df = pl.read_parquet(args.manifest, n_rows=args.limit)
    ds = OSV5MDataset(
        df, DATA / "images", create_eval_transforms((args.size, args.size))
    )
    stages = []
    for rel in df["image_path"].head(256):
        t = stamp()
        blob = (ds.root / rel).read_bytes()
        read = stamp()
        with Image.open(io.BytesIO(blob)) as im:
            im.load()
            rgb = im.convert("RGB")
        decoded = stamp()
        ds.transform(rgb)
        stages.append([read - t, decoded - read, stamp() - decoded])
    if len(stages)<=5:
        raise ValueError("Need more than five images for warm-up")
    read, decode, prep = np.mean(stages[5:], axis=0) * 1000
    info = dict(
        cpu=Path("/proc/cpuinfo")
        .read_text()
        .split("model name")[1]
        .splitlines()[0]
        .strip(),
        available_ram=psutil.virtual_memory().available,
        torch=torch.__version__,
        polars=pl.__version__,
        resolution=args.size,
        images=len(ds),
        invalid_rate=1 - df["is_image_valid"].mean(),
        read_ms=read,
        decode_ms=decode,
        preprocess_ms=prep,
        warmup=args.warmup,
        runs=[],
    )
    if DEVICE == "cuda":
        info.update(
            gpu=torch.cuda.get_device_name(),
            vram_free=torch.cuda.mem_get_info()[0],
            cuda=torch.version.cuda,
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    for config in args.configs:
        batch, workers = map(int, config.split("/"))
        result = measure(ds, batch, workers, args.prefetch, args.warmup)
        info["runs"].append(result)
        print(config, result["ips"], flush=True)
        info["fastest"] = max(info["runs"], key=lambda r: r["ips"])
        tmp=args.output.with_suffix(".part")
        tmp.write_text(json.dumps(info,indent=2))
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
