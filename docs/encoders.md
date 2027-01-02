# Frozen image encoders and reusable embedding caches

Run from the repository root after [Step 2 image validation](../README.md).
Activate the project environment with `source .venv/bin/activate`. The first
extraction downloads model files into the Hugging Face cache. Use `--offline`
to require a previously cached checkpoint. The current lock uses CPU PyTorch.

| CLI name | Pinned checkpoint | Processor | Image feature |
| --- | --- | --- | --- |
| `siglip2` | [SigLIP 2 Large](https://huggingface.co/google/siglip2-large-patch16-384/tree/1b426889ea62b5a72bf9839009a1b184bfc9c178) | 384 × 384 resize | 1,024 dimensions, attention pooling |
| `streetclip` | [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP/tree/e3561ba2ad9bf14c9efd6b0092607b8497efbfea) | Short edge 336, center crop 336 × 336 | 768 dimensions, projected CLS |

The encoder supplies its own image processor directly to the Dataset. The
Dataset checks the JPEG CRC before decoding and returns pixels and IDs only.
Only image tensors reach the model. To encode a new RGB query, reuse
`encoder.encode(encoder.transform(image).unsqueeze(0))` from the exact
gallery checkpoint. Mixing retrieval encoders invalidates comparisons.

## Build and expand a fitting cache

Start with 500 fitting images, then extend the same cache to 10,000.
Repeat either command to recover committed progress. The cache verifies
the ordered ID prefix, source revision, CRC, file size and shard checksums.
Only the uncommitted suffix reaches the encoder. Reordering a sample or
changing a checkpoint, processor or storage precision requires a new cache.

```bash
python -m ml.retrieval.extract --encoder siglip2 --manifest data/availability/v1_h3_6/sample_500/images.parquet --output data/embeddings/siglip2/fitting --shard-size 256
python -m ml.retrieval.extract --encoder siglip2 --manifest data/availability/v1_h3_6/sample_10000/images.parquet --output data/embeddings/siglip2/fitting --batch-size 8 --workers 2 --shard-size 1024
python -m ml.retrieval.extract --encoder siglip2 --manifest data/availability/v1_h3_6/validation_2000/images.parquet --output data/embeddings/siglip2/validation
```

Use `streetclip` for both the encoder name and output path to repeat the
comparison. Keep the validation cache separate. Extraction accepts a single
internal fitting or validation sample from official training data.

The model runs in FP32 and produces L2-normalized vectors. The default
`--dtype float32` stores them in FP32. To experiment with `--dtype float16`,
use a separate directory and compare cosine neighbors against the FP32
reference before adopting it. A larger batch uses more device memory.
Larger shards reduce file count but increase the work lost if interrupted.
Default shard size is 8,192 rows. The final partial shard is committed on
success. A single writer publishes NumPy matrices and Parquet mappings
through `manifest.json`. The cache stores features independently of labels.

## Publish the lookup table

```bash
python -m ml.retrieval.gallery --manifest data/availability/v1_h3_6/sample_10000/images.parquet --cache data/embeddings/siglip2/fitting --output data/galleries/siglip2_10000_v1
```

This creates `gallery.parquet` and `config.json` in a new output directory.
The gallery checks eligibility against split assignments and associates
each integer vector row with the original string ID, coordinates and
capture metadata. It provides the mapping needed for a future FAISS index.
