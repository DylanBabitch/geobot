"""Disposable image-only CNN and fitting-derived constant prediction."""

import argparse
import json
import time
import resource
import psutil
import polars as pl
import torch
from torch import nn
from .dataset import OSV5MDataset
from .download import DATA, SAMPLES
from .loader import create_dataloader
from .resume import Results
from ..eval.scoring import Coordinate, calculate_geo_score, calculate_haversine

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STORE = DATA / "availability/v1_h3_6"
OUT = DATA / "checkpoints/v1_h3_6"


def process_rss()->int:
    """Sample resident bytes across this process and its workers, including shared pages."""
    parent=psutil.Process()
    total=parent.memory_info().rss
    for child in parent.children(recursive=True):
        try:
            total+=child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total


def memory()->dict:
    """Report Linux process high water marks."""
    stats=dict(peak_parent_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if DEVICE=="cuda":
        stats.update(peak_cuda_bytes=torch.cuda.max_memory_allocated())
    return stats


def model(classes: int = 8) -> nn.Module:
    """Small temporary network for pipeline checks only."""
    torch.manual_seed(42)
    return nn.Sequential(
        nn.AvgPool2d(4),
        nn.Conv2d(3, 16, 5, 2),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(8),
        nn.Flatten(),
        nn.Linear(2048, classes),
    ).to(DEVICE)


def memorize(df: pl.DataFrame, root: Path, steps: int = 200) -> dict:
    """Check associations and learn one fixed batch."""
    ds = OSV5MDataset(df, root)
    batch = next(iter(create_dataloader(ds)))
    for i, key in enumerate(batch["image_id"]):
        row = df.row(i, named=True)
        if (
            key != row["id"]
            or any(batch[k][i] != row[k] for k in ["latitude", "longitude", "country"])
            or not torch.equal(ds[i]["image"], batch["image"][i])
        ):
            raise ValueError("Association or preprocessing mismatch")
    x = batch["image"].to(DEVICE)
    labels = sorted(set(batch["country"]))
    if len(labels) < 2 or x.shape[1:] != (3, 224, 224) or not torch.isfinite(x).all():
        raise ValueError("Invalid batch")
    y = torch.tensor([labels.index(c) for c in batch["country"]], device=DEVICE)
    net = model(len(labels))
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    history = []
    for _ in range(steps):
        logits = net(x)
        loss = nn.functional.cross_entropy(logits, y)
        accuracy = (logits.argmax(1) == y).float().mean().item()
        history.append([loss.item(), accuracy])
        if accuracy == 1:
            return dict(labels=len(labels), history=history)
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise RuntimeError(f"Memorization failed {history[-1:]}")


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["memorize", "full", "interrupt", "resume", "evaluate"]
    )
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    action = args.action
    OUT.mkdir(exist_ok=True, parents=True)
    name = {"memorize": "sample_500", "evaluate": "validation_2000"}.get(
        action, "sample_10000"
    )
    source = STORE / name / "images.parquet"
    df = pl.read_parquet(source)
    if not df.select(
        pl.read_parquet_schema(SAMPLES / f"{name}.parquet").names()
    ).equals(pl.read_parquet(SAMPLES / f"{name}.parquet")):
        raise ValueError("Source mismatch")
    if action == "memorize":
        result = memorize(df, DATA / "images", args.steps)
    else:


        folder = OUT / ("recovery" if action in ("resume", "interrupt") else action)
        state = Results(
            folder,
            source,
            dict(
                sample=name,
                version=STORE.name,
                model="cnn-v1",
                seed=42,
                transform="stretch224-half",
                device=DEVICE,
                batch=32,
            ),
        )
        initial = len(state.done)
        pending = df.filter(~pl.col("id").is_in(list(state.done)))
        net = model().eval()
        start = time.perf_counter()
        loader = create_dataloader(OSV5MDataset(pending, DATA / "images"), 32, 2)
        peak=0
        with torch.inference_mode():
            for batch in loader:
                if len(state.done)%320==0:
                    peak=max(peak,process_rss())
                output = net(batch["image"].to(DEVICE)).cpu().numpy()
                state.append(pl.DataFrame(dict(id=batch["image_id"], output=output)))
                if len(state.done) % 1024 == 0:
                    print(len(state.done), flush=True)
                if action == "interrupt" and len(state.done) >= 3000:
                    break
        result = dict(
            initial=initial,
            sampled_peak_tree_rss_bytes=peak,
            count=len(state.done),
            ips=(len(state.done) - initial) / (time.perf_counter() - start),
            **memory(),
        )
        if action != "interrupt":
            state.finish()
        if action == "resume":
            for filename in state.files:
                left, right = [
                    pl.read_parquet(OUT / run / filename)
                    for run in ("full", "recovery")
                ]
                if not left["id"].equals(right["id"]) or not torch.allclose(
                    *(torch.tensor(d["output"].to_numpy()) for d in (left, right)),
                    atol=1e-5,
                ):
                    raise ValueError(filename)
            result["equivalent"] = True
        if action == "evaluate":
            coords = ["latitude", "longitude"]
            train = pl.read_parquet(SAMPLES / "sample_10000.parquet")
            if set(train["internal_split"]) != {"fitting"} or set(
                df["internal_split"]
            ) != {"validation"}:
                raise ValueError("Split leakage")
            guess = Coordinate(*train.select(coords).mean().row(0))
            distances = [
                calculate_haversine(guess, Coordinate(*r))
                for r in df.select(coords).iter_rows()
            ]
            result.update(
                mean_km=sum(distances) / len(df),
                mean_score=sum(map(calculate_geo_score, distances)) / len(df),
            )
    summary=OUT/f"{action}.json"
    if summary.exists():
        summary=OUT/f"{action}-{time.time_ns()}.json"
    summary.write_text(json.dumps(result, indent=2))
    print(str(result)[-250:])


if __name__ == "__main__":
    main()
