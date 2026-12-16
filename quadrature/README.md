# Is a faster greedy Vendi selector worth pursuing?

**Decision for a high-impact research program — stop here.** The new numerical method could support a specialist methods paper if its novelty and performance hold up. The present evidence shows a faster way to reproduce particular greedy decisions on some inputs. The benefit of those exact decisions remains uncertain. The simpler single-shift baseline reaches nearly the same final diversity score, and coverage-based selection wins the two small classification probes on average.

## What changed

The [mathematical note](Derivation.md) derives a computable interval for each candidate's change in unnormalized spectral entropy. We maintain 29 shifted Cholesky factorizations sharing the selected items, then use dense eigensolves when intervals overlap. A positive integral representation also explains when a single shifted log determinant approximates the entropy penalty well and provides an explicit counterexample to identical rankings.

The new method matched the entire sequence of our blocked, lazy, rank-one reference in all 26 runs across eight data and budget combinations. Of 3,074 choices after the fixed first items, 30 required a dense comparison and none changed the provisional winner. These decisions are correlated within each run and some runs share prefixes. No statistical independence is implied. We selected the quadrature grid after exploratory sweeps on related inputs. These results are exploratory.

A separate check used dense eigendecomposition on 94,198 candidate penalties from reviews, digits and wine. All satisfied the interval test with an absolute tolerance of 1e−10. See results/verification.txt. This is a finite test. Arithmetic rounding could affect near ties.

## Timing and the cheaper alternative

All entries except the last column are median CPU milliseconds over starting indices, with one timed selection per start, one BLAS thread, float64, excluding feature preparation and final rescoring. The baseline implementations are local. The old screen uses a 16-interval Jensen bound. The one-shift baseline greedily maximizes log det(I + K) using Cholesky updates. The last column divides its mean order-one Vendi score by the 29-shift method's mean for the same inputs. Each row has the same number of selected items for all methods.

| Input | Picks | Starts | Lazy rank-one | Old screen | 29 shifts | One shift | Score ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reviews, 767 × 1536 | 100 | 5 | 222.17 | 122.50 | 57.19 | 17.36 | 99.71% |
| Reviews, 767 × 1536 | 250 | 3 | 1981.23 | 1271.79 | 326.60 | 44.64 | 99.11% |
| Digits, 1797 × 64 | 50 | 5 | 104.68 | 35.65 | 23.28 | 1.73 | 99.06% |
| Gaussian, 1000 × 1024 | 250 | 3 | 3033.07 | 1238.47 | 389.97 | 37.49 | 99.997% |
| Wine, 178 × 13 | 50 | 3 | 24.52 | 28.95 | 3.76 | 0.40 | 100.00% |
| Gaussian, 3000 × 8 | 150 | 3 | 255.90 | 233.60 | 373.30 | 7.49 | 99.998% |
| Patches from two images, 4000 × 768 | 50 | 3 | 132.80 | 105.37 | 122.00 | 32.75 | 99.66% |
| Synthetic clusters, 20000 × 512 | 100 | 1 | 3006.45 | 1682.40 | 1674.91 | 441.86 | 99.98% |

Across individual runs the ratio ranged from 98.375% to 100.039%. One shift took 3.29 to 49.84 times less time by the ratio of group medians. The algorithms may choose very different subsets. The eight-dimensional Gaussian case had only 24.44% mean set overlap despite almost equal Vendi scores. Ratios close to one can reflect saturation or a narrow range of scores. Absolute scores, overlaps, order-two comparators and ordered item IDs are in results/measurements.csv. Benchmarks on these small inputs do not establish superiority over a published implementation. At 20,000 items the 29-shift method stores 459 MB just for the history array. Its timing was comparable to the earlier screen in that single run.

## Task utility

We independently checked that the 29-shift selector gave the same picks as the older screen on these splits. Here the first number in each cell is the mean balanced accuracy and the second is the descriptive standard deviation across ten overlapping stratified splits. Each method uses a common first example and picks 50 training items without labels. Test size is 25%. A cosine nearest-neighbor classifier uses the labels of the selected items. Reviews exclude three-star entries, leaving 711 examples of which 105 have one or two stars. Facility location greedily maximizes the sum of similarities of each training point to its best representative.

| Method | Reviews | Digits |
|---|---:|---:|
| Greedy order-one Vendi | 75.95 ± 4.82% | 82.57 ± 1.67% |
| One shift | 75.34 ± 2.51% | 81.71 ± 1.39% |
| Order two | 76.54 ± 2.16% | 72.12 ± 3.48% |
| Facility location | 76.97 ± 3.68% | 92.93 ± 0.65% |
| Random | 76.07 ± 9.49% | 82.44 ± 3.24% |

The two tasks test a narrow use case. A small gap on reviews is inconclusive. Facility location used a dense similarity matrix in this test. The task results compare classification quality only. These experiments do not establish that Vendi is ineffective in other domains.

## Closest literature

- [Jozsa and Mitchison, Eq. 13](https://arxiv.org/pdf/1404.7694) supply the entropy integral. Subtract evaluations at consecutive prefixes to obtain the determinant ratio.
- [Li, Sra and Jegelka, ICML 2016](https://proceedings.mlr.press/v48/lig16.html) use quadrature bounds to accelerate optimization decisions. [Hemmi et al., NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/127179162bfe4c422325ee7d05ad9cd8-Abstract-Conference.html) treat Cholesky and lazy updates in DPP selection.
- [Bilmes, Bhatt and Das, 2026, Appendices H and I](https://arxiv.org/abs/2605.29448) accelerate greedy selection using secular equations. Our reference uses a shared small SVD and blocked lazy ordering. We have no timings from running the authors' implementation. Their large reported speedups are relative to recomputing the spectrum from scratch.
- [Vendi-RAG](https://aclanthology.org/2026.findings-emnlp.1499.pdf) reports small retrieval-stage selection costs with a quality-aware objective. [Vendi information gain in ecology](https://doi.org/10.1111/2041-210X.70412) does report a spectral bottleneck. Its hypothetical labels lead to regenerated posterior samples, so the shared rank-one update assumed here would need a separate justification.
- [Ma et al., 2026](https://arxiv.org/abs/2609.32484) test leverage-based diversification at pretraining scale. The one-shift control here is a simple fixed-shift greedy log determinant. It does not reproduce that full pipeline.

## Reproduce the checks

Use Python 3.12 from the extracted directory. The summary of the saved CSV needs only the standard library. The full experiments require NumPy, SciPy, scikit-learn, g++ and a Linux LP64 LAPACK. The previous pilot and audit modules provide the baselines. Only the following entry points are needed.

```sh
python summarize.py
python -m pip install -r requirements.txt
g++ -O3 -shared -fPIC secular.cpp -l:liblapack.so.3 -o secular.so
```

Download the [public Cookbook CSV](https://github.com/openai/openai-cookbook/blob/main/examples/data/fine_food_reviews_with_embeddings_1k.csv) into this directory. The Git blob SHA-1 at measurement was 15bffdb1d1b5662bdf1632b36755ee709de881b3. The review data is excluded. The preparation script verifies the float32 feature digest. All other datasets are bundled with scikit-learn or generated with fixed random seeds. Duplicated review embeddings are removed before normalization, retaining the first occurrence.

```sh
python prepare.py fine_food_reviews_with_embeddings_1k.csv
python testq.py vectors.f32
python summarize.py measurements.csv
python verify.py vectors.f32
python task_comparison.py vectors.f32 stars.txt
```

The new CSVs appear in the working directory, separate from the archived results. In results/measurements.csv, the fallback fields are populated for the quadrature method. In results/task_results.csv, screen denotes the screened order-one implementation whose choices were checked against the quadrature method on every split. Timings will vary with hardware and load.

