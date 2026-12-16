# Faster greedy selection with the Vendi Score

Greedy selection evaluates the spectral diversity of many candidate subsets. Can bounds on the effect of a rank-one update eliminate most of the expensive spectral calculations while preserving the order of the selected items?

## What the experiments showed

The quadrature method reproduced the reference sequence in all 26 stored runs. In 30 of the 3,074 decisions after the initial selections, it needed a dense fallback. The tests include near ties. The numerical intervals have no general floating-point guarantee.

The [final comparison](quadrature/README.md) also tested a cheaper one-shift objective. It often selected different items with a similar final diversity score. Preserving the exact greedy sequence was of limited value in the downstream tests.

## Explore the three stages

| Stage | What to inspect |
|---|---|
| [Pilot](pilot/README.md) | Rank-one updates, incremental QR, pruning and the C++ secular-equation solver |
| [Audit](audit/AUDIT.md) | Baseline choices, sensitivity to the selected subset size, and utility checks |
| [Quadrature](quadrature/Derivation.md) | Shifted Cholesky factors, entropy bounds, fallback and the [recorded results](quadrature/results/measurements.csv) |

To check stored selections and summarize the existing timings, run the following with Python.

```sh
cd quadrature
python summarize.py
```

For a fresh timing experiment, follow the setup in each stage's README. The review embeddings require a separate input file. Each folder preserves its own versions of the supporting routines.
