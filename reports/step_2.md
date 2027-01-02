# Step 2 verification

Use the [repository runbook](../README.md) for exact shell commands, module
usage, versioning, recovery and disk requirements. All observations below
refer to the local OSV5M data, except tests explicitly labeled synthetic.

## Population and isolation

The two official manifests contain 4,894,684 train and 210,122 test records.
All passed validation and no ID appeared in both. There are 4,894,684 unique
training coordinates and 1,391,425 sequences. Optional labels were preserved.
The H3-6 audit matched all IDs, reproduced block assignments, and verified
both exclusion reasons. No active splits shared blocks or sequences. The
minimum fitting to holdout separation was 1.000001515 km using a spherical
Earth radius of 6371.0088 km. A second check using Euclidean chords on
the unit sphere agreed with the haversine distance calculation.

|H3-6 population|Images|Countries|Sequences|Blocks|Country TV vs all train|Images/block|
|---|---:|---:|---:|---:|---:|---:|
|Fitting|3,660,919|222|1,063,813|159,003|0.00323|23.02|
|Validation|402,789|197|134,237|17,427|0.02459|23.11|
|Calibration|207,593|190|71,478|8,942|0.02252|23.22|
|Ranking|200,113|169|66,799|8,643|0.03098|23.15|
|Excluded by proximity|170,624|181|92,124|24,664| | |
|Excluded by sequence|252,646|195|89,665|49,907| | |

The 423,270 exclusions represent 8.648% of train. Combined country TV for
excluded records is 0.04947. Each split has its own denominator for
density. Country TV is half the sum of absolute proportion differences.

|Resolution|Occupied blocks|Median size|Sequences crossing blocks|Retained|Validation countries|
|---|---:|---:|---:|---:|---:|
|5|62,947|30|7.946%|4,710,619|169|
|6|202,736|12|16.596%|4,471,414|197|
|7|594,951|5|28.449%|4,005,639|210|

Retained counts for 5 and 7 come from checksum-verified prior audits.
H3-6 remains the default because finer blocks cost another 465,775 images
for 13 additional validation countries. The separate contributor diagnostic
retains 143,101 fitting, 402,780 validation, 207,589 calibration and 200,103
ranking images. It removes unknown contributors and gives holdout priority
for shared creators. This explains the much smaller fitting population.
See data/diagnostics/v1_h3_6_replay/audit.json.

## Sampling

|Sample|Countries|Blocks|Sequences|Contributors|Country TV vs eligible|
|---|---:|---:|---:|---:|---:|
|500|101|500|500|335|0.053298|
|10,000|172|9,983|9,947|2,433|0.003433|
|100,000|204|78,448|95,339|7,210|0.000360|
|500,000|215|141,405|407,263|12,572|0.000070|
|Validation 2,000|138|1,862|1,998|887|0.016402|

All prefixes, source columns and checksums matched. Reversing the input
preserved both orders. Validation has no training overlap. Coverage,
diversity, image means and density bands are in
data/samples/v1_h3_6/statistics.json. Only pilot IDs were materialized.
The pinned ZIP index covered every official training ID exactly once.

## Implementation inventory

Created ml/data/__init__.py, audit.py, ingest.py, download.py,
inspect_images.py, dataset.py, transforms.py, loader.py, resume.py,
benchmark.py and smoke_test.py. Extended the existing untracked sampling.py.
Created tests/conftest.py and test_validation.py, test_spatial.py,
test_splits.py, test_sampling.py, test_download.py, test_dataset.py,
test_loader.py, test_transforms.py, test_resume.py, test_smoke.py and
test_integration.py under tests. Added this report and benchmark JSON
files under reports. Generated data and inspection grids are ignored.

Modified .gitignore, README.md, pyproject.toml, uv.lock, ml/data/spatial.py,
splits.py, validate.py, validate_metadata.py and ml/eval/scoring.py.
The previous sampling CLI passed sizes and seed in reverse order and
defined create_sample twice. The split audit missed null keys and invalid
labels. H3 rejected integral coordinates. The evaluator converted latitude
differences to radians twice, which understated north-south distances.
A one-degree regression test now checks for a distance near 111 km.
The original download and ingest modules were absent. Existing split
versions and metadata were reused.

## Image checks

The pinned revision cff33609b56b54d8743b7ee7a416eb8433e9a681 supported
HTTP 206 reads. The directory probe returned exactly 65,536 requested bytes.
The downloader resumed after a rate limit, reusing all 3,500 cached images
at restart. All 500, 10,000 and 2,000 expected images passed name, CRC,
size, full decode and RGB checks. The larger fitting and validation samples
occupy 497,004,623 and 101,476,265 bytes respectively. The first 500 files
are shared. There were zero missing, corrupt, unexpected or duplicate images.

I reviewed the five [contact sheets](inspection/). Several high-latitude
frames have text overlays or camera mounts. The antimeridian sheet includes
an upside-down New Zealand image (1275627692856584) without an EXIF
orientation tag. The two images in one H3 cell have different country
labels near the Poland–Ukraine border. Geographic cells can span borders.
This is a spot check. No samples were altered or replaced.

## Execution

The offline suite passed 35 tests. The real fixed batch contained 32
images and 23 countries. Cross entropy fell from 3.1391 to 0.0820 and
training accuracy reached 100%. The CNN was temporary and received only
image tensors.

The [smoke results](smoke_test.json) record 10,000 unique outputs
in 313 shards at 274.59 images/s with batch 32 and two workers,
including persistence. Restart retained all 94 original shards (3,008
images), completed 6,992 more at 247.51 images/s and matched the full
run in order and within floating point tolerance. There were zero extra,
missing or duplicate IDs. The 2,000-image validation pass produced
63 shards. The constant fitting-coordinate mean scored 500.56 points
with 6,315.92 km mean error. This exercises the scoring code and provides
no estimate of an encoder's quality.

### CPU performance

|Batch|Workers|Images/s on first 3,000|
|---:|---:|---:|
|32|0|191.0|
|32|2|298.8|
|32|4|392.3|
|32|8|509.3|
|64|4|430.8|
|64|8|728.2|
|128|8|1,009.1|

The initial full sweep terminated before reporting. The
[seven-way comparison](loader_benchmark.json) used two warm-up batches.
The [500-image measurements](benchmark_500.json) are especially sensitive
to prefetching. Only the fastest configuration from the 3,000-image
comparison received a [10,000-image run](benchmark_10000.json).
Use 590.46 images/s as its sustained estimate, with 7,952 images timed
after 16 warm-up batches. Mean, median and P95 batch waits were 59.83,
2.54 and 364.02 ms. Mean forward time was 90.79 ms per batch.
The separate per-image probe measured 0.151 ms reading, 2.068 ms decoding
and 3.063 ms preprocessing. Sampled peak process tree RSS was 4.79 GB,
including shared pages. RSS sampling may miss transient peaks.
The host has a Ryzen AI 7 PRO 350, 16 logical CPUs, about 15 GiB RAM,
and no available CUDA device. The benchmark used CPU PyTorch 2.16.0,
Polars 2.2.0, 224 by 224 RGB and prefetch factor 2 with workers.
No GPU measurements were made.

### Reproduce benchmark variants

Run in the activated project environment. Use unused output paths.

```bash
python -m ml.data.benchmark --manifest data/availability/v1_h3_6/sample_500/images.parquet --output reports/repeat_500.json
python -m ml.data.benchmark --limit 3000 --output reports/repeat_3000.json
python -m ml.data.benchmark --configs 128/8 --warmup 16 --output reports/repeat_10000.json
```

## Acceptance checklist

All five integration tests passed across two invocations. Two checked
metadata and archives, and three repeated multiworker passes on the real
manifests. Step 3 pilot work can start. CUDA and production encoder
performance remain untested. The 100,000 and 500,000 samples intentionally
contain metadata only.

- [x] Both metadata validations passed.
- [x] Official train and test IDs are disjoint.
- [x] Internal geographic assignments reproduced.
- [x] Zero shared active sequences.
- [x] Zero shared active blocks.
- [x] Minimum fitting to holdout distance at least 1 km.
- [x] Versioned split assignments and checksums verified.
- [x] Nested training selection reproduced.
- [x] Fixed validation sample saved.
- [x] Sample membership and nesting verified.
- [x] Real acquisition resumed.
- [x] Image mappings verified against ZIP entries and metadata.
- [x] Pilot images fully decoded.
- [x] Missing and corrupt files accounted for, with synthetic failures tested.
- [x] Dataset image and label associations checked.
- [x] Finite RGB transforms verified.
- [x] Batching, parallel loading and repeated ordered passes verified.
- [x] Fixed batch memorized.
- [x] 10,000 fitting images processed.
- [x] Geographic evaluator exercised on validation.
- [x] CPU performance measurements recorded.
- [x] Interrupted run recovered completely and matched uninterrupted outputs.
- [x] Offline and integration tests passed.
- [x] Commands, artifacts and limitations documented.
