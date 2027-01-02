ML Model trained to play GeoGuessr

sources:
evaluation data: https://huggingface.co/datasets/everettshen/StreetView360AtoZ
training data: https://osv5m.github.io/
PIGEON (inspired various design decisions and used to benchmark against): https://lukashaas.github.io/PIGEON-CVPR24/

See [Image acquisition](docs/acquisition.md) for download planning and
[Frozen image encoders and reusable embedding caches](docs/encoders.md)
for extraction, restart and gallery metadata commands after image validation.

## Step 2 — OSV5M data pipeline

Run from the checkout root on Linux with uv and Python 3.14. The lock uses
CPU PyTorch wheels for this host. Keep the locked Polars version because
sampling uses its seeded hash. The reports describe the measured host.
The optional CUDA branches require compatible GPU wheels and drivers.

```bash
uv sync --locked
source .venv/bin/activate
python -m pytest -q
```

### Metadata and splits

For a fresh checkout only, fetch train.csv and test.csv through the Hub,
convert them to Parquet and quarantine invalid rows. Existing artifacts
are reused. Inspect data/validated/*_validation.json before splitting.
Missing optional labels are allowed. Split construction needs complete
IDs, country, sequence, and coordinates.

```bash
python -m ml.data.download metadata
python -m ml.data.ingest
python -m ml.data.validate_metadata
python -m ml.data.splits --resolution 6 --seed 42 --radius-km 1
```

Split creation refuses an existing output. Use --output with a new name
for experiments. The optional resolution comparison uses these additional
commands only if their assignments are absent.

```bash
python -m ml.data.splits --resolution 5
python -m ml.data.splits --resolution 7
```

For existing data, start with the audit. It compares the official manifests,
checks counts and hashes, reconstructs H3 blocks and assignments, verifies
sequence conflicts and measures the minimum distance using unit sphere
coordinates. The primary split targets 80/10/5/5 percent before exclusions.
The contributor diagnostic removes unknown creators and all known holdout
creators from fitting, inheriting the geographic separation. It can shrink
fitting substantially. Use it only for stress tests.

```bash
python -m ml.data.audit
python -m ml.data.sampling --seed 42 --sizes 500 10000 100000 500000
```

Sampling refuses to replace an existing version. Use --split-dir and
--output to build another version. A single ordered fitting population
provides all prefixes. Within a country, priority uses population raised to
0.75 with a seeded block offset and distinct sequences first. Country
weights are linear. Fixed validation uses linear weights at both levels.
Reuse validation_2000.parquet for every comparison. The image commands
target the default v1_h3_6 version. The statistics report gives coverage,
diversity, TV distance and the fraction of images from each source block
population band.

### Pilot acquisition and validation

```bash
python -m ml.data.download index --workers 6
python -m ml.data.download estimate sample_500
python -m ml.data.download images sample_500 --workers 16
python -m ml.data.validate sample_500
python -m ml.data.smoke_test memorize --steps 200
python -m ml.data.download estimate sample_10000
python -m ml.data.download estimate validation_2000
python -m ml.data.download images sample_10000 --workers 24
python -m ml.data.download images validation_2000 --workers 24
python -m ml.data.validate sample_10000
python -m ml.data.validate validation_2000
python -m ml.data.inspect_images
python -m pytest -q -m integration
```

The [OSV5M repository](https://huggingface.co/datasets/osv5m/osv5m)
revision is pinned in download.py. The index uses 98 remote ZIP directories
(roughly 450 MB over the network). A request must return an exact 206
range. Each image is fetched with its local ZIP header and checked by
name, size and CRC. Archive 96 also contains non-image TAR content.
This reader targets the pinned ZIP layout with ordinary end records.
It never falls back to a full snapshot. Repeat the index or images command
after interruption. Completed shards and matching JPEGs are reused.
Rate limits can add several minutes. Budget around 600 MB for original
pilot JPEGs plus filesystem overhead and several GB for the metadata,
index, temporary files, manifests and outputs. The two largest samples
contain metadata only.

Review each validation report before using its images. Invalid records
stay in the sample and quarantine. Preserve any damaged file separately
before retrying the download. Use --version with a fresh directory name
on validation reruns. Pass a corresponding --manifest to inspection or
benchmarking. The smoke CLI uses the default availability version.
Review the five inspection grids for semantic errors. Repeated sequences
and blocks can contain fewer than 25 sampled images.

### Loading and processing

```python
import polars as pl
from ml.data.dataset import OSV5MDataset
from ml.data.loader import create_dataloader
from ml.data.transforms import create_eval_transforms

from pathlib import Path
root = Path("data")
frame = pl.read_parquet(root / "availability/v1_h3_6/sample_500/images.parquet")
dataset = OSV5MDataset(frame, root / "images", create_eval_transforms(size=(224, 224)))
batch = next(iter(create_dataloader(dataset, batch_size=32, num_workers=0)))
```

Use only batch["image"] for the CNN. Transforms support stretch or cover
with center crop, interpolation, channel means and standard deviations.
create_train_transforms(augment=True) adds mild color jitter. Loader
options include seed, shuffle, pin_memory, persistent_workers,
prefetch_factor and drop_last. Keep drop_last disabled for evaluation.

```bash
python -m ml.data.benchmark --limit 3000 --output reports/benchmark_repeat.json
python -m ml.data.smoke_test full
python -m ml.data.smoke_test evaluate
python -m ml.data.smoke_test interrupt
python -m ml.data.smoke_test resume
```

Benchmark overrides include --configs 32/0 32/2, --prefetch 2, --size 224,
--warmup 2, --limit and --output. Use a fresh output path. Stage timings
use up to 256 individual images. Batch timings exclude warm-up and worker
startup, so prefer large populations. Linux RSS reports the parent process
high water mark and sampled process tree RSS (including shared pages). Hardware utilization is unavailable on this CPU.

The full run persists temporary CNN outputs. Evaluation uses the arithmetic
mean of fitting coordinates as a constant prediction with the Step 1
evaluator. The anticipated geographic error is large. Interrupt exits
after 94 batches of 32. Resume verifies earlier hashes, completes missing
IDs and compares with the full run. Repeating full or evaluate also
recovers that run. Results is a single-writer store. Final Parquet shards
are authoritative, .part files are ignored and the JSON checkpoint is
rebuilt on restart. Keep model, transform, version and source provenance
fixed. Use a separate output directory for a new experiment.

### Artifacts under the checkout

- data/raw/metadata, manifests and validated hold CSV inputs, Parquet
  conversions, quarantines and validation reports.
- data/splits/v1_h3_* holds assignments, country counts and audits.
  data/diagnostics/v1_h3_6_replay holds the contributor split and recheck.
- data/samples/v1_h3_6 holds the five ordered samples, statistics,
  validation, config and SHA-256 checksums.
- data/archives holds revision-specific index shards. data/images/train
  groups originals by archive. data/availability/v1_h3_6 contains per-sample
  images.parquet, quarantine.parquet and validation.json.
- data/checkpoints/v1_h3_6 contains run summaries, checkpoints and shards.
  reports contains benchmark JSON and inspection JPEGs.
