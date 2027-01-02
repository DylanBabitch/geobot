# Acquisition and gallery metadata

The estimate command reads local index files and verifies existing JPEGs by
size and CRC. It makes no network requests. To increase the sample, first
inspect planned payload, requests, output bytes, temporary space and free space.

```bash
python -m ml.data.download estimate sample_100000
python -m ml.data.download estimate sample_100000 --max-gap-bytes 65536 --allow-full-archives
```

The sample directory defaults to data/samples/v1_h3_6. Use --sample-dir for
a different version on both download and validation. Only sample_N and
validation_N files listed in checksums.json with matching hashes, sizes,
unique IDs and correct train membership are eligible. The default remains
sample_500. With the current 10,000 fitting images on disk, the default
100,000-image estimate is about 4.48 GB before retries. A 5 GB example
budget for that plan follows.

```bash
python -m ml.data.download images sample_100000 --max-transfer-bytes 5000000000
python -m ml.data.validate sample_100000
```

The budget applies to planned payload bytes before retries, excluding HTTP
overhead. The three original pilots default to 1 GiB. Other downloads
require an explicit budget. Retrying reuses verified JPEGs and stops on any
existing CRC mismatch. Use --version with a new name for validation reruns.
Keep the same planning flags when moving from estimate to images.

- Adjacent members of the same ZIP are coalesced up to 8 MiB, allowing
  up to 4,096 intervening bytes by default. Larger gaps trade more transferred
  bytes for fewer requests.
- Whole archives require --allow-full-archives and --max-transfer-bytes.
  The planner chooses a full ZIP only if selective ranges cover at least
  80% of its estimated upper size and loading all 8 MiB chunks uses fewer
  requests. It probes the exact size before transfer. The temporary ZIP
  disappears on close. No archive is added to the image store.
- A 200 response to a byte range is rejected. Downloads remain pinned
  to the indexed revision. Only selected JPEGs are kept at the existing
  data/images/train/<shard>/<id>.jpg paths.

## Freeze a gallery

After feature extraction, publish a new version for the selected fitting
prefix. The cache may contain additional rows. Source fingerprints, vector
order and split membership must agree. Use --assignments for a different
split version.

```bash
python -m ml.retrieval.gallery --manifest data/availability/v1_h3_6/sample_10000/images.parquet --cache data/embeddings/siglip2/fitting --output data/galleries/siglip2/v1_h3_6_10000
```

gallery.parquet maps zero-based signed 64-bit vector_id to the original
string id, coordinates, country, sequence, optional creator_id, H3 block
and sampling rank. config.json records source, assignment and table hashes,
the cache prefix digest and encoder configuration. Existing versions are
never replaced. This publishes the lookup table only. No FAISS index or
model is trained.
