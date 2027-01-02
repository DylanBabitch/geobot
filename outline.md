# GeoGuessr Bot | Coding agent handoff

## Start here

Build a model that takes one 360° Google Street View panorama and places one pin on Earth. Train on OSV5M. Optimize mean GeoGuessr points under a fixed no-movement, no-extra-zoom protocol. Deliver a reproducible Python implementation, independent evaluation and a Rust inference service.

**Current assignment — finish Phase 2.** The owner has worked on the benchmark and OSV5M sampling. A Polars sampling implementation exists in the project materials. Its presence in the working tree, its execution on real data and the status of every milestone are unverified. Read the repository before editing. Use the rest of this document as the project plan. When given a narrower task, follow that scope.

1. Read the repository instructions, dependency locks, README, configuration, tests and working-tree status. Locate the existing distance functions, panorama renderer, metadata validation, split builder, sampling module, image storage and loaders. Preserve user edits.
2. Trace one sample ID from raw metadata to a decoded image and label. Identify every path, schema, coordinate unit, seed and derived artifact involved. Check existing outputs and their hashes before regenerating anything.
3. Classify each Phase 2 item below as verified, incomplete or blocked, with a command or file as evidence. Implement the first missing dependency and continue through the remaining Phase 2 checks. Keep working code and existing CLI conventions.
4. Run fast tests on synthetic data first. Then use available real data. If the dataset, credentials or GPU are missing, finish independent work and record exactly which checks remain unverified. Never report synthetic results as model performance.
5. For a Phase 2 assignment, stop at the Phase 2 acceptance criteria. Leave a reproducible handoff to Phase 3. For a full-project assignment, continue in phase order as resources permit. Keep the locked tests closed until Phase 8.

**Implementation choices.** Use Python, Polars and Parquet for data processing, PyTorch for training, FAISS for retrieval and Rust with ONNX Runtime for deployment. Keep experiments configurable. Treat the numeric defaults below as starting hypotheses unless they define the evaluation protocol. Avoid unrelated rewrites, committed data files, secrets and silent changes to existing split versions.

## Success criteria

PIGEON reported 4,525 mean points, 44.35 km median error, 91.96% country accuracy and 40.36% within 25 km on 5,000 held-out locations. Its public code release omits the trained weights and evaluation data. Track two separate claims.

- **Historical target.** Exceed 4,525 on the declared Street View distribution. Different maps and imagery can change difficulty.
- **Controlled improvement.** Train a PIGEON-style reference using the same eligible OSV5M pool. Give both systems identical test panoramas, headings and scoring rules. Report the paired point difference and its 95% confidence interval. An interval entirely above zero supports a win over that local reference.

The owner handles provider permissions, imagery use and redistribution. Google Maps Platform’s standard terms restrict using its content for model improvement, including testing and validation. This plan assumes appropriate rights for the intended use.

## System design

A panorama becomes four perspective views. Each branch processes all four views independently with shared weights within that branch. The two branches may use different checkpoints.

| Stage | Input | Output and purpose |
| --- | --- | --- |
| Project | One 2:1 equirectangular image | Four square RGB views separated by 90° |
| Classify | Four views, one fine-tuned encoder | Region scores and bounded coordinate offsets for each view |
| Retrieve | The same views, a frozen encoder | Similar OSV5M fitting images with known coordinates |
| Combine | Cell predictions and geographically grouped matches | Candidate pins with calibrated weights and evidence |
| Decide | Weighted candidate set | One pin maximizing approximate expected points |
| Evaluate | Saved prediction and separately held truth | Great-circle error, points, accuracy and failure breakdown |

OSV5M training photographs are individual views. Nearby photos may depict the same direction along a road. Do not treat them as four orthogonal views taken at one camera position. Use fixed view aggregation until genuine multi-view supervision is available. Keep the retrieval encoder frozen while fine-tuning the classifier. A changed retrieval encoder requires rebuilding its gallery.

## Schedule and dependencies

Budget about 300 engineering hours for one developer at 15 hours per week. GPU runtime, data acquisition, study and failed runs can extend this. Verify each phase before using its outputs.

| Week | Hours | Work | Evidence of completion |
| --- | --- | --- | --- |
| 1 | 15 | Benchmark and repository | Reproducible scorer and four-view renderer |
| 2 | 15 | OSV5M data pipeline | Split audit and a working 10,000-image sample |
| 3-4 | 30 | Frozen retrieval | First panorama-to-pin prediction and error report |
| 5-6 | 30 | Geographic classifier | PIGEON-style baseline and local offset comparison |
| 7-9 | 45 | Fine-tuning | Selected encoder and measured transfer gap |
| 10-11 | 30 | Candidate fusion | Combined predictor and expected-score decoder |
| 12-13 | 30 | Scale and ranking | Full training run and frozen model candidates |
| 14-15 | 30 | Evaluation | Paired score differences and confidence intervals |
| 16-18 | 45 | Rust inference | Verified service running the selected predictor |
| 19-20 | 30 | Load tests and release | Reproducible benchmark, demo and technical report |

## Phase 1 — Verify the benchmark

- [ ] Define the target map distribution, sampling weights, excluded cases, capture years, fallback behavior and country boundary dataset. Keep a separate country-balanced diagnostic report.
- [ ] Use 50 engineering fixtures, 500–1,000 development panoramas and a planned 5,000 locked test locations. Deduplicate by panorama ID and camera location. Group nearby captures and common routes into one split. Store actual camera coordinates separately from requested coordinates.
- [ ] Pick a reproducible initial yaw per location, then add 0°, 90°, 180° and 270°. Use pitch 0° and horizontal field of view 90°. Save projection settings. Test seams, orientation and interpolation on a synthetic compass panorama.
- [ ] Give the predictor pixels only. Keep GPS, EXIF, filenames, source IDs, labels and route metadata outside model inputs. Allow only the fixed OSV5M reference gallery for search. The evaluation harness joins predictions with labels after inference.
- [ ] Store latitude and longitude in named degree fields. Convert to radians inside the great-circle calculation. Test identical points, poles and the antimeridian. With distance `d` in km, compute `5000 * exp(-d / 1492.7)` per round, then average. Expect about 5,000, 4,917 and 1,839 points at 0, 25 and 1,492.7 km.
- [ ] Run a constant-pin baseline. Changing labels must never change predictions. Reordering inputs must preserve results by ID. Emit one record per location, including failures.

**Exit evidence.** Renderer tests, scorer tests, versioned sampling protocol, fixture predictions and a reproducible summary. Never use locked labels to debug.

## Phase 2 — Complete the OSV5M pipeline

### 2.1 Establish the data contract

The published dataset contains 4,894,685 training and 210,122 test images. Treat these as source reference counts. Record the actual local revision, counts and exclusions. Keep the official test split outside all fitting, sampling, tuning and index construction.

| Field or artifact | Required behavior |
| --- | --- |
| `id` | Unique, non-null, stable across joins and output files. Preserve source type and precision. |
| `source_split` | Original source membership. Sampling accepts only `train`. |
| `internal_split` | Exactly one of `fitting`, `validation`, `calibration`, `ranking`, `excluded` for each validated training ID. |
| `country`, `sequence`, `spatial_block_id` | Non-null for sampled rows. Document how missing values are resolved or excluded. |
| Coordinates | Verify actual column names, finite values, latitude in [-90, 90] and longitude in [-180, 180]. Maintain an explicit mapping. |
| Image locator | Resolve each sampled ID to a local image or shard member. Avoid relying on row position. |
| Optional fields | Preserve `creator_id`, region, available auxiliary labels and validation flags. Keep audit metadata out of model features. |
| Provenance | Record source digest, split digest, seed, schema, library versions, configuration and output checksums. |

- [ ] Use Polars lazy scans, early filtering and column projection. Sort only narrow keys, then join wide metadata back for selected IDs. Materialize where required by the algorithm.
- [ ] Check duplicate IDs, conflicting metadata, invalid coordinates, null keys, missing files, corrupt decodes and unexpected formats. Quarantine failures with reasons and summarize by country. Avoid silently picking the first conflicting row.
- [ ] Inspect representative images and extreme coordinates. Distinguish metadata validation from actual image decoding. State how many files were physically checked.
- [ ] Reconcile row counts across stages. Verify every join is one-to-one where expected. Report orphan IDs in both directions.

### 2.2 Audit splits before sampling

1. Locate the existing split configuration. The saved sampler defaults to `data/splits/v1_h3_6/`. Verify the actual geographic indexing scheme, resolution, fractions, precedence and seed in the repository. Preserve existing assignments when valid.
2. Derive internal folds from official training rows. Use geographic blocks and check coverage across countries and density levels. Reserve validation for model choice, calibration for fitting confidence parameters and an independent ranking fold if training a reranker.
3. Keep conflicting sequences out of fitting. Enforce a 1 km exclusion buffer between fitting images and internal held-out queries. Audit across neighboring block boundaries. Use a spatial index to generate possible violations and exact great-circle distance to verify them. Avoid all-pairs comparisons at full scale.
4. Report shared IDs, blocks intended to be disjoint, shared sequences, distance violations, exclusions and per-fold counts. Check held-out folds for unintended overlap. Add a contributor-separated stress test when identifiers permit. Keep Street View test coordinates out of split construction.
5. Version changed assignments and invalidate dependent samples, features, indexes and model artifacts. Geographic split blocks prevent leakage. Classifier geocells are separate labels learned later from the fitting set.

### 2.3 Verify the existing Polars sampler

The reference implementation is `sampling.py`. The earlier `generate_sampling_order.py` contains the ordering helper. Prefer one authoritative implementation. Inspect the repository for `ml/data/sampling.py` before adding anything.

- [ ] Preserve `generate_sampling_order`, `create_sample`, `create_nested_samples`, `validate_sample_nesting`, `compute_sample_statistics` and `main` where present. Use the exact column name `internal_split`.
- [ ] Generate one deterministic ordering of fitting IDs with seed 42 by default. Within each country and block, rotate through sequences before repeating one. Interleave blocks by population raised to 0.75 and countries in proportion to population. Break hash ties by ID. Record the Polars version and persist selected ranks.
- [ ] Take ordered prefixes of 500, 10,000, 100,000 and 500,000. For tiny fixtures, provide smaller distinct positive sizes. Fail clearly on oversize requests. Keep validation and calibration fixed across sample sizes.
- [ ] Verify both nested ID membership and exact prefix order after writing and reloading. The reference membership audit alone does not verify order. Re-run with shuffled input rows and the same seed. Assert identical ordered IDs.
- [ ] Report exact sizes, duplicate counts, country/block/sequence coverage, contributors when present, images per group, density bands and country total variation distance against the fitting pool. Investigate unexpected skew. A small sample need not cover every country.
- [ ] Verify source and assignment hashes when available. Write outputs in a staging directory, validate, then publish atomically. Never overwrite an existing run.

Expected reference invocation from the repository root, subject to the actual local CLI and available paths.

```bash
python -m ml.data.sampling --help
python -m ml.data.sampling --input data/validated/train_validated.parquet --split-dir data/splits/v1_h3_6 --output data/samples/v1_h3_6_seed42_run01 --seed 42 --sizes 500 10000 100000 500000
```

Use a fresh output directory. The reference CLI reads `assignments.parquet` from the split directory and checks `config.json` and `checksums.json` when present. Expect `sample_500.parquet`, `sample_10000.parquet`, `sample_100000.parquet`, `sample_500000.parquet`, `config.json`, `statistics.json`, `validation.json` and `checksums.json`. Verify persisted `sampling_rank` starts at zero. Run only sizes supported by the actual fixture or fitting population.

### 2.4 Resolve and load images

- [ ] Implement or reuse an ID-based image resolver. Verify archive member names and extensions against real files. Fetch or extract only the needed shards for the pilot when possible. Track completion and validate files before marking a shard complete.
- [ ] Provide a map-style PyTorch dataset or the repository equivalent. Decode RGB, apply an injected checkpoint-specific transform exactly once and return the image tensor plus separate ID and label fields. Keep feature inputs, targets and audit metadata distinct.
- [ ] Use deterministic evaluation transforms. Seed training workers and samplers. Avoid horizontal flips because they reverse text and driving orientation. Handle invalid files explicitly and preserve the audit trail.
- [ ] Benchmark a 10,000-image pass after warm-up. Record batch size, workers, prefetching, pinning, device, decode time, preprocessing time, transfer time, throughput, memory and failures. Measure encoder time separately when available. Synchronize GPU timings appropriately.
- [ ] Interrupt a deterministic pass, resume from completed IDs or shard boundaries and compare with uninterrupted output. Require no duplicates or lost IDs. Test shuffled training resume separately when the training loop exists.

### 2.5 Acceptance tests for the current assignment

| Test | Pass condition |
| --- | --- |
| Metadata and assignment integrity | No unexplained missing, duplicate or mismatched IDs. Invalid rows have reasons. |
| Leakage audit | Zero prohibited overlap or buffer violations. Include a synthetic cross-block violation that the audit catches. |
| Sampling | Exact sizes and prefixes, fitting only, repeatable across input permutations. Bad sizes, missing assignments and corrupted checksums fail. |
| Image loading | Correct RGB, tensor dimensions, finite values, ID-label pairing and deterministic evaluation. Include grayscale, corrupt and missing-file fixtures. |
| Recovery | Restart gives the same ordered output IDs as uninterrupted processing. Existing output directories remain unchanged. |
| Real pilot | Report the actual 10,000-image outcome, throughput and failure counts. Mark pending if real files are unavailable. |
| Handoff | Document the exact commands, paths, revisions, audit results and remaining limitations. Small tests run without downloading OSV5M. |

**Phase 2 is complete when** a clean run reproduces the selected IDs, split checks pass, the pilot loader is verified and restart behavior is demonstrated. A classifier memorization test on 100–500 fixed examples is the first supervised sanity check once a head exists.

## Phase 3 — Build the first panorama-to-pin predictor

**Goal.** Measure how much location information frozen visual features provide before supervised training.

1. Implement a common encoder interface. Start with SigLIP 2 Large patch-16 at 384 pixels and compare StreetCLIP at 336 pixels. Use each checkpoint’s own processor, pooling and evaluation mode. Confirm tensor shapes with a real batch. Preserve image-to-row mappings and reject nonfinite or zero-norm features.
2. L2-normalize pooled embeddings. Cache them per shard using the source ID digest, checkpoint revision, transform, pooling, dimension and precision. Validate FP16 storage against FP32. Keep the first exact FAISS inner-product index in FP32. Index fitting images only.
3. Start with 10,000 images. Verify self-retrieval on known vectors and agreement with brute-force cosine search. Expand to 100,000 and compare both encoders on identical queries. The query and gallery must use the same retrieval encoder.
4. Query each heading independently. Compare one fixed heading with four on real development panoramas. Sweep 10, 50 and 100 neighbors per view. Deduplicate hits and downweight repeated sequences. Compare the top match with a similarity-weighted geographic medoid, the observed point minimizing weighted distance to other matches in its cluster.
5. Save neighbor IDs, similarities, contributing headings, final pin and timings. Review 25 large errors and 25 successes. Tag missing geographic coverage, visual confusion, duplicate captures and provider-specific artifacts.

**Exit evidence.** One reproducible Python entry point handles a single OSV5M photo or a panorama and beats or explains its difference from the constant baseline. Keep an OSV5M-selected reference independent of Street View development feedback.

## Phase 4 — Train a geographic classifier

- [ ] Fit an adaptive quadtree using fitting coordinates only. Start with 500–1,500 occupied leaves on the 500,000-image pilot and test about 11,000 at full scale. Tune minimum counts and maximum depth. Save boundaries, parent links, stable IDs, counts and training centroids. Define behavior for empty cells and boundary coordinates.
- [ ] Train a linear leaf classifier on frozen features. Compare hard cross-entropy and targets proportional to `exp(-distance_km / scale_km)` over cell centers. Try 25 and 100 km scales. Preserve the distance-smoothed classifier with four-view mean pooling and centroid decoding as the simplified PIGEON-style reference. List differences from PIGEON in every report.
- [ ] Sum leaf probabilities by ancestor to get coarser distributions. Carry shallow leaves forward at deeper levels. Add parent cross-entropy separately. Verify each level sums to one. Use optional country supervision without removing other countries from consideration.
- [ ] Predict two bounded offsets per leaf. Zero means the fitting centroid. Scale positive and negative displacements toward their respective cell edges. Apply Smooth L1 only to the true leaf. Test round trips, degenerate axes, longitude wrapping, boundary clipping and gradient masking.
- [ ] Start with leaf loss alone. Test adding `0.3 * mean_parent_loss` and then `1.0 * offset_loss`. Log component magnitudes. Average four view logits before softmax. For each retained leaf, average offsets weighted by per-view probability of that leaf. Compare 5, 20 and 50 retained leaves.

**Exit evidence.** Report top-1 and top-20 cell recall, centroid versus offset error on all queries and on correct-cell queries. Confirm the small fixed-batch overfit test. Preserve a runnable baseline.

## Phase 5 — Adapt the encoder

Use the 500,000-image pilot and keep retrieval weights frozen. Compare heads only, last transformer block, last four blocks and, if justified, LoRA or full fine-tuning. Hold image counts, validation IDs and evaluation settings fixed. Re-run finalists with different seeds.

| Parameter | First trial |
| --- | --- |
| Optimizer | AdamW with separate head and encoder parameter groups |
| Head / encoder learning rates | 1e-3 / 1e-5 |
| Weight decay | 0.01 |
| Schedule | 5% warm-up followed by cosine decay |
| Effective batch | 128 images using accumulation if needed |
| Precision | Mixed precision where supported, checked against FP32 |

- [ ] Train from images when updating the encoder. Freeze unused layers explicitly. Track gradients, losses, memory, throughput, learning rate, validation points and median distance. Save model, optimizer, scheduler, precision scaler, RNG states, sampler position and configuration. Verify mid-epoch recovery.
- [ ] Test exposure, compression, field-of-view variation and dashboard masking independently. Try a regional contrastive loss with cross-sequence positives and eligible negatives. Test climate, country or driving-side supervision individually and mask missing targets.
- [ ] Compare OSV5M validation and Street View development trends separately. Investigate camera style, geography and provider shifts when they disagree. Select by mean points, median distance and then inference cost within the declared selection track.

**Exit evidence.** Quantify the gain and GPU-hours for each tuning depth. Keep the simpler checkpoint if additional training provides no reproducible benefit.

## Phase 6 — Fuse candidates and choose the final pin

1. Begin with 20 classifier candidates and up to 100 retrieval hits per view. Cluster retrieved locations with geographic distances. Evaluate radii of 5, 25 and 75 km. Preserve cluster medoids, local offset predictions, source branches, similarity, geographic spread, repeated sequences and distinct heading counts.
2. Fit a similarity temperature on calibration examples. Normalize per-view retrieval contributions, aggregate clusters, renormalize retained cell mass and mix both distributions. Test retrieval weights 0, 0.25, 0.5, 0.75 and 1 on development data. Merge coincident proposals without losing probability mass. Fall back to the classifier if search fails.
3. Measure retained probability, candidate recall within 25 and 200 km and the score of the closest proposal to truth. That last value is an offline upper bound for selecting among these pins. Never give ground truth to inference.
4. Compare the highest-probability candidate with the candidate maximizing expected points under the same calibrated candidate distribution.

```text
expected_points(a) = sum_j p[j] * 5000 * exp(-distance_km(a, candidate[j]) / 1492.7)
prediction = argmax_a expected_points(a)
```

Test a toy distribution with masses 0.40, 0.32 and 0.28 for A, B and C, with AB = 3,000 km, AC = 3,100 km and BC = 100 km. B wins with about 3,177 expected points. A earns about 2,390. Also test ties, a single candidate, duplicate coordinates and the antimeridian.

**Exit evidence.** Save classification-only, retrieval-only, fixed-blend and expected-score results. The Python predictor emits one coordinate pair, candidates, evidence and stage timings. Low candidate recall calls for better coverage or representation. High recall with weak selections calls for better calibration or ranking.

## Phase 7 — Scale and rerank

- [ ] Scale only a baseline and a challenger after measuring cost and testing recovery. Refit the full partition and retrain affected heads when class IDs change. Begin with one full pass and extend based on development learning curves.
- [ ] Build gallery shards with stable ID mappings. Hold the classifier fixed while increasing gallery size, then hold the gallery fixed while increasing classifier training data. Isolate each gain.
- [ ] Compare HNSW with exact search on the same gallery. Start at graph degree 32. Sweep search effort and measure top-100 overlap, resident memory, p95 latency and geographic accuracy. Treat 95% mean overlap as an initial target.
- [ ] Only train a reranker if the candidate quality analysis supports it. Generate out-of-sample predictions on a ranking fold excluded from classifier fitting, geocell construction and gallery indexing. Train a small shared MLP to score candidates within each query using distance-weighted targets. Report queries with no good candidate separately.
- [ ] Single-image supervision cannot teach cross-heading agreement. Use fixed aggregation for those features unless a separately documented multi-view training set exists. Keep independent data for final calibration.

**Exit evidence.** Reload the selected models, index, ID map, transform, cell partition and decoder from a versioned bundle and reproduce development predictions.

## Phase 8 — Evaluate once on locked data

| Track | Permitted model selection | Report |
| --- | --- | --- |
| OSV5M single image | Internal OSV5M validation | Performance on the official OSV5M test |
| Strict transfer | All choices made using OSV5M alone | Fixed model on four Street View headings |
| Target development | Street View development scores inform selection or calibration | Same test panoramas with tuning disclosed |

- [ ] Predeclare the primary comparison, sample weights, failure fallback, projection, checkpoint, search settings, calibration, scoring code and versions. Disclose encoder pretraining. Any selection using Street View scores belongs to the target-development track.
- [ ] Save predictions before scoring. Use identical panorama IDs and headings for all models. Include failure and fallback counts. Score country from the final pin using frozen boundaries and a declared offshore policy.
- [ ] Report mean points, mean and median km, country accuracy, percentages within 1, 25, 200, 750 and 2,500 km and errors over 1,000 km. Include urban/rural and country breakdowns and a separate subset at least 1 km from every training or gallery image.
- [ ] Compute paired score differences per panorama. Bootstrap geographic blocks 10,000 times within sampling strata, respecting weights. Report the mean difference, 95% interval and sample counts. Four headings count as one observation.
- [ ] Rebuild the score table from saved predictions. Label exploratory findings. Reserve fixes discovered during final evaluation for a future independent test.

## Phase 9 — Port the frozen predictor to Rust

- [ ] Export evaluation-mode encoders and heads to ONNX. Flatten B panoramas to 4B views and restore grouping explicitly. Support dynamic batch size with fixed image dimensions per checkpoint.
- [ ] Bundle model hashes, preprocessing, normalization, cells, index, ID mapping and calibration. Reject incompatible combinations at startup. Budget for two encoders when their weights differ.
- [ ] Save 100 development fixtures. Compare PyTorch, Python ONNX Runtime and Rust `ort` using CPU FP32 first. Inspect projection, interpolation, RGB order, normalized tensors, embeddings, logits, neighbors and final coordinates. Begin with absolute tolerance 1e-4 and relative tolerance 1e-3 on matched intermediate tensors. Explain every changed pin.
- [ ] Use the same retrieval index where feasible. Verify neighbor overlap and points if changing libraries. Implement Axum `POST /predict`, `GET /health`, `GET /ready` and `GET /metrics`. Return latitude, longitude, version, request ID and timing. Include confidence only with a documented calibration target.
- [ ] Use bounded Tokio channels, an inference worker, request deadlines and per-request replies. Test batch sizes 1, 2, 4, 8 panoramas and windows 0, 5, 10 ms. Test malformed inputs, size limits, overload, cancellation, timeout and graceful shutdown. Verify concurrent replies cannot cross requests.

**Exit evidence.** A versioned service passes fixture parity and concurrency tests. Consider Burn only after proving the ONNX Runtime path.

## Phase 10 — Load test and release

Compare Python/PyTorch, Python/ONNX Runtime and Rust/ONNX Runtime on identical development inputs, hardware, precision, indexes and batch settings. Test concurrency 1, 4, 16 and 32. Warm up for 60 seconds, measure for five minutes, repeat important comparisons three times and record cold start separately. Run a 30-minute sustained test and an overload burst.

Report panoramas per second, client p50/p95/p99 latency, queue delay, stage timings, error and drop rates, host/GPU memory and recovery. Identify the limiting stage before optimizing.

Release a clean-environment smoke test, local panorama replay demo, versioned bundle with rollback instructions, model card, training cost summary, quality report and reproducible load-test scripts. Show three development successes and three failures with explanations. Reveal ground truth only after prediction.

## Experiment register

| ID | Experiment | What to measure |
| --- | --- | --- |
| E00 | Constant pin from training data | Scoring pipeline and prior-only reference |
| E01 | Frozen SigLIP 2 retrieval | First valid geographic predictions |
| E02 | StreetCLIP versus SigLIP 2 retrieval | Which encoder retrieves nearby places |
| E03 | One versus four headings | Improvement from panorama coverage |
| E04 | Frozen classifier and cell centers | Accuracy gained from supervised learning |
| E05 | Distance smoothing and mean pooling | PIGEON-style reference using matched data |
| E06 | Parent supervision, then local offsets | Cell recall and within-cell error separately |
| E07 | Last block, then four blocks | Transfer gain per GPU-hour |
| E08 | Augmentation and contrastive variants | Large errors and cross-provider performance |
| E09 | Classifier, retrieval and their union | Candidate recall and achievable score |
| E10 | Highest probability versus expected score | Paired points on identical candidates |
| E11 | Larger gallery, then larger training pool | Marginal gains from each source of scale |
| E12 | Fixed blend versus learned reranking | Remaining gap to best available candidate |
| E13 | Uncalibrated versus calibrated | Points and reliability on unseen locations |
| E14 | PyTorch, ONNX Runtime and Rust | Parity, latency and throughput |

For each run record the commit, configuration, seed, manifest and model hashes, encoder revision, training budget, trainable layers, loss weights, hardware, wall time, GPU-hours, memory, metrics and keep/drop decision. Change one factor at a time. Report negative results.

## Repository guide and compute budget

Follow the current repository layout. The following paths are defaults for missing components.

| Module | Responsibility |
| --- | --- |
| `ml/data/` | Metadata ingestion, split audit, image loading and transforms |
| `ml/geo/` | Distances, projection, cell fitting and offset encoding |
| `ml/models/` | Image encoders, prediction heads and training losses |
| `ml/train/` | Training, evaluation hooks, checkpointing and resume |
| `ml/retrieval/` | Vector extraction, indexing, clustering and reranking |
| `ml/eval/` | Score calculations, paired intervals and failure analysis |
| `ml/export/` | ONNX graphs, model manifests and parity fixtures |
| `inference-rs/` | Preprocessing, runtime, search, batching and HTTP service |
| `configs/` and `tests/` | Versioned experiment definitions and regression cases |
| `bench/` and `reports/` | Load generation, raw results, summaries and demo inputs |

Plan for approximately 750 GB–1 TB of working disk and about 64 GB of host RAM for full-scale experiments. A 24 GB GPU is a pilot candidate. Profile the actual batch size and precision. At 4,894,685 rows and 1,024 dimensions, pooled FP16 vectors take about 10 GB per encoder and FP32 vectors about 20 GB, before indexing overhead. Avoid caching all patch tokens.

Estimate wall hours as `images * passes / (aggregate_images_per_second * 3600)`. Multiply by GPU count for GPU-hours. At an illustrative 200 images/s, one full pass takes about 6.8 hours. Profile extraction and training separately. When compute is limited, prioritize frozen features, exact pilot retrieval, a trained classifier head and expected-score decoding.

## Learning and reference map

Use the resources for the task at hand. The concepts below are also the reasoning the agent should be able to explain in implementation notes.

| Phase | Concepts | Resource |
| --- | --- | --- |
| 1 | Spherical geometry, unit vectors, camera rotation, projection and interpolation | [Geographic calculations](https://www.movable-type.co.uk/scripts/latlong.html), [py360convert](https://github.com/sunset1995/py360convert) |
| 2 | Lazy scans, Parquet, spatial autocorrelation, grouped splits, worker seeding and I/O | [Polars](https://docs.pola.rs/user-guide/), [Grouped CV](https://scikit-learn.org/stable/modules/cross_validation.html), [PyTorch datasets](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) |
| 3 | Tensor shapes, cosine similarity, attention, patch embeddings, contrastive learning and top-k retrieval | [Vision Transformers](https://d2l.ai/chapter_transformers/vision-transformer.html), [SigLIP 2](https://arxiv.org/abs/2502.14786), [FAISS](https://github.com/facebookresearch/faiss/wiki/Getting-started) |
| 4–5 | Gradients, softmax, cross-entropy, regression, multitask losses, optimization and transfer | [CS231n](https://cs231n.github.io/), [PyTorch transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), [Training recipe](https://karpathy.github.io/2019/04/25/recipe/) |
| 6–8 | Geographic clustering, calibration, expected utility, out-of-fold ranking and paired uncertainty | [Clustering](https://scikit-learn.org/stable/modules/clustering.html), [Calibration](https://proceedings.mlr.press/v70/guo17a.html), [Probabilistic ML](https://probml.github.io/pml-book/), [Bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) |
| 9–10 | Graph export, numerical tolerances, batching, backpressure and profiling | [Rust book](https://doc.rust-lang.org/book/), [ONNX Runtime tuning](https://onnxruntime.ai/docs/performance/tune-performance/), [Full Stack Deep Learning](https://fullstackdeeplearning.com/) |

Defer DINOv3, learned multi-view attention, eight-component spherical mixtures, OCR and high-resolution patch processing until error analysis identifies a specific weakness. Evaluate each against the same baseline and compute budget.

### Primary technical references

1. [PIGEON project and results](https://lukashaas.github.io/PIGEON-CVPR24/) and [paper](https://arxiv.org/abs/2307.05845)
2. [PIGEON supplement, score and refinement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Haas_PIGEON_Predicting_Image_CVPR_2024_supplemental.pdf)
3. [PIGEON code and release scope](https://github.com/LukasHaas/PIGEON)
4. [OSV5M paper, Tables 3-7 and split construction](https://osv5m.github.io/cvpr-static.pdf)
5. [OSV5M images and metadata](https://huggingface.co/datasets/osv5m/osv5m/tree/main) and [training code](https://github.com/gastruc/osv5m)
6. [SigLIP 2 Large model card](https://huggingface.co/google/siglip2-large-patch16-384)
7. [StreetCLIP model card](https://huggingface.co/geolocal/StreetCLIP)
8. [Google Maps Platform terms](https://cloud.google.com/maps-platform/terms)
9. [Street View Static API policies](https://developers.google.com/maps/documentation/streetview/policies)
10. [FAISS index types and storage](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
11. [PyTorch ONNX export](https://docs.pytorch.org/docs/stable/onnx.html) and [Rust ONNX Runtime bindings](https://docs.rs/ort/latest/ort/)
12. [Axum HTTP service](https://docs.rs/axum/latest/axum/) and [Tokio channels](https://docs.rs/tokio/latest/tokio/sync/mpsc/)
13. [Burn ONNX import](https://burn.dev/books/burn/onnx-import.html)

## Required agent handoff after each assignment

1. State the phase, what was verified before editing, what changed and which files changed.
2. Give exact commands run, test counts, observed metrics, artifact locations and reproducible configuration identifiers.
3. Distinguish fixture tests, real-data results and unexecuted checks. Explain blockers without extrapolating performance.
4. State which acceptance criteria passed, which remain open and the next executable step. Do not claim a completed phase based solely on code being present.
