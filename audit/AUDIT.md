# Greedy Vendi selection | novelty and usefulness check

## Findings

The 16-interval Jensen screen consistently produced the same ordered picks as a local lazy secular-equation solver in these runs. It accelerated that solver, but a one-term lower bound sometimes ran faster. The best choice depends on how many points are requested and on the data. The numerical core remains experimental. The method preserves the greedy rule in exact arithmetic with consistent tie handling. It has no guaranteed speedup and no rigorous machine-precision certificate.

A motivation for preserving the order-1 objective is reproducibility in a pipeline already committed to greedy order-1 Vendi. If small changes in the selected items are acceptable, the much cheaper order-2 selector was competitive in the review example. Maximizing diversity alone is not a reliable way to choose useful training examples.

## What prior work establishes

- [Bilmes, Bhatt and Das, 2026](https://arxiv.org/abs/2605.29448), Sections 3.3, H and I, use rank-one secular equations, exploit low rank, and test priority-queue acceleration. The paper's reported speedup uses repeated full eigendecomposition as the denominator. We did not obtain the authors' implementation. The local comparison uses the same general acceleration ideas but different code, a blocked stale-score ordering and a shared small SVD each round.
- [Li, Sra and Jegelka, ICML 2016](https://proceedings.mlr.press/v48/lig16.html) use progressively tighter numerical bounds to accelerate decisions in submodular optimization. The candidate contribution is the specific use of the order-1 Vendi integral and Jensen lower bound. This is not evidence of priority for the broader strategy.
- [Pasarkar and Dieng, AISTATS 2024](https://arxiv.org/abs/2310.12952) describe generalized Vendi orders. For unit vectors, maximizing the order-2 score at a fixed size minimizes the sum of squared inner products between the new vector and the existing selection. This is the fast alternative tested here. It uses a different objective.
- [Mirzasoleiman et al.](https://arxiv.org/abs/1409.7938) give a stochastic greedy algorithm. The implementation below uses a sampled pool of size ceil(N log(10) / k) or all remaining candidates if fewer. No approximation guarantee is assumed here.

The literature and repository search did not locate a direct implementation or proof of the specific interval screen already applied to greedy Vendi. This is a provisional novelty assessment. We cannot infer state-of-the-art performance from a comparison with local implementations.

## Reproducibility

Start with the dependencies and Linux compile command in README.md. For the extra benchmarks run from this directory. Use the LP64 LAPACK compiled path, required for the timing comparison. The original README describes the earlier pilot. The new numbers are under audit_results/.

Download [the public Cookbook CSV](https://github.com/openai/openai-cookbook/blob/main/examples/data/fine_food_reviews_with_embeddings_1k.csv) as fine_food_reviews_with_embeddings_1k.csv. The source CSV had Git blob SHA-1 15bffdb1d1b5662bdf1632b36755ee709de881b3. The input is not redistributed. The first command extracts numeric data and checks the float32 embedding digest. Star file SHA-256 was 81f9b14a825906e2220fa7be61130517468078b0a8452b894e800773a66e80ac.

```sh
python prepare.py fine_food_reviews_with_embeddings_1k.csv
python audit.py vectors.f32
python ranges.py
python utility.py vectors.f32 stars.txt
python replicate.py vectors.f32 extra.csv gauss.csv
```

The checks on archived measurements can be run without repeating the timing runs.

```sh
python replicate.py vectors.f32 audit_results/extra.csv audit_results/gauss.csv
```

### Fixed-objective baselines

The input had 1,000 vectors of dimension 1,536, of which 767 were distinct at float32 precision. We retained the first copy of each and normalized in float64. Exact duplicate vectors agreed on ratings. Reviews and digits use five starting indices and three timing repetitions per start. The separate Gaussian test uses 1,000 row-normalized vectors of dimension 1,024 and three starts, one run per start. This is a related workload to the paper's Appendix I, not a reproduction of their implementation, all problem sizes or hardware.

Reported timings are medians over all starts and runs in each cell. They include the selection loop and exclude input preparation and final rescoring. For reviews at k=50, the blocked reference took 52.81 ms, the Jensen screen 31.68 ms and the simple linear screen 27.51 ms. All three returned identical ordered choices on every real and synthetic case in this audit. For the first review start, we independently checked all 36,358 candidate positions against dense Gram eigendecomposition, including skipped positions. This verifies one run empirically.

The linear control comes directly from −log(1−u) ≥ u. In the notation of Derivation.md use the bound
L = Σ wⱼ λⱼ log(λⱼ)/(λⱼ−1), taking the coefficient to be 1 at λⱼ=1. This weaker bound is cheaper and sometimes sufficient. It is an ablation of the pilot and is not presented as an outside published method.

The CSV field "calls" counts full rank-one spectral updates. Zero for order2 and random means these rules perform no spectral updates. Every selected subset, including order2, is scored using the same order-1 objective. Ratio of median scores does not indicate fraction of items retained. Starting indices refer to the deduplicated input. The data and SVD thresholds do not cover worst-case ties. See the original pilot for a near-tie test.

### Usefulness probe

Ten overlapping stratified splits per dataset, 25% test, 50 training examples selected without labels from the remaining 75%. Classify held-out points by cosine nearest neighbour. Reviews exclude 3 stars, using 1–2 versus 4–5 stars. The resulting 711 examples include 105 negative reviews. All methods share the same first training item and splits. The random method includes that first item then samples uniformly without replacement. Facility location maximizes the sum of best similarities to a selected point. It uses a dense Gram matrix in this small test. The reported balanced accuracy is the mean across splits of the mean class recall.

| Method | Review balanced accuracy | Digit balanced accuracy |
|---|---:|---:|
| Screened order-1 greedy | 75.95% | 82.57% |
| Order-2 greedy | 76.54% | 72.12% |
| Facility location | 76.97% | 92.93% |
| Random | 76.07% | 82.44% |

These comparisons are exploratory. The splits overlap and are not independent. The exercise evaluates one fixed downstream rule, with no full neural training or inference on new domains. See utility.csv for individual scores and ordinary accuracy.
