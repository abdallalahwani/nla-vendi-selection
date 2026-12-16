# Faster greedy selection with the Vendi Score

This is a pilot for a numerical linear algebra project. The question is whether a lower bound on the cost of adding an item lets us skip most rank-one spectral solves while keeping the sequence chosen by full greedy search. The derivation and its assumptions are in [Derivation.md](Derivation.md).

## What was measured

All features were normalized by row. Each method used the same starting item per trial, cosine similarity, order-1 Vendi, a single CPU process and a double-precision LAPACK scorer. Timings include the entire selection loop, including the incremental QR basis, the small SVD, sorting, all bounds and fallback evaluations. They exclude loading, feature preparation, compilation and verification. The numbers below are medians across all starts and repeats. Speed is the faster of the two lazy median timings divided by the screened median timing. Timing ratios on small inputs can be noisy.

| Data | Rows × features | Select | Starts | Exact calls, lazy → screened | Best lazy, ms | Screened, ms | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Digits, raw pixels | 1,797 × 64 | 50 | 10 | 11,891 → 140 | 100.26 | 33.96 | 2.95× |
| Patches from two photos | 4,000 × 768 | 50 | 3 | 11,920 → 79 | 115.16 | 100.05 | 1.15× |
| Wine, raw attributes | 178 × 13 | 50 | 3 | 7,497 → 6,738 | 22.57 | 27.08 | 0.83× |
| Isotropic Gaussian | 3,000 × 512 | 50 | 3 | 12,695 → 50 | 139.96 | 56.04 | 2.50× |
| Decaying scales, synthetic | 4,096 × 128 | 100 | 3 | 28,683 → 268 | 820.37 | 241.95 | 3.39× |
| Low dimension, synthetic | 3,000 × 8 | 150 | 3 | 111,966 → 76,609 | 231.38 | 213.50 | 1.08× |

Three repeats per start. Calls count candidates whose updated spectra were evaluated, not individual eigenvalues or the shared SVD. All three implementations returned the same ordered list in all 25 data/start combinations. Full candidate-by-candidate Gram eigendecomposition also matched on digit starts 0 and 410. The check compared all 173,656 candidate penalties against the bounds, including candidates eliminated by the fast version. No bound exceeded the reference penalty. See results/experiment.log. This validates two finite runs empirically.

An exploratory test used 20,000 synthetic 512-dimensional items from 75 clusters, selecting 100. The blocked baseline took 2.94 seconds and screening took 1.58 seconds. This was one start and one timing per method. See results/scale.csv.

The controlled two-item comparison in edge_cases.py uses an initial unit vector e1. The analytic reference ranks the intended unit vectors by their absolute first coordinate. At an adjacent cosine spacing of 1e−14 both versions selected the intended winner in all 100 trials. At 1e−16 they agreed with each other but missed that winner in all 100. The near-tie failure includes floating-point representation and solver effects. Comparisons against a shared solver alone cannot certify correctness. See results/edge.csv.

## Reproduce

Use Python 3.12 with NumPy, SciPy and scikit-learn. All real inputs come with scikit-learn. The two photos supply overlapping patches, not 4,000 independent scenes. No trained embeddings or model training are involved. The reference environment was Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, g++ 14.2 and LP64 LAPACK 3.12.1.

Run these commands from the extracted directory. The compile command is for Linux with the system LP64 LAPACK library. Other systems may use the slower NumPy fallback by omitting compilation. The shipped timings use the compiled path. Binaries are excluded.

```sh
python -m pip install -r requirements.txt
g++ -O3 -shared -fPIC secular.cpp -l:liblapack.so.3 -o secular.so
python pilot.py --quick --check
python pilot.py --repeat 3 --check
python scaling.py
python edge_cases.py
```

The scripts write new outputs in the working directory. Published pilot outputs live separately in results/. Ordered IDs use zero-based source rows. Repeated measurements rotate the method order. The --uncached flag recomputes feature projections from scratch each step for an ablation. The quick check runs one digit start. The pilot code is experimental and assumes the exact data layouts it constructs.

## Comparators

- **lazy** reuses previous exact penalties and projects the full remaining pool each round.
- **block** uses the same stale penalties but only projects blocks of 128 candidates on demand.
- **screen** combines the stale penalty with a fresh Jensen lower bound for every remaining item, then orders candidates by that bound.

All three share a twice-reorthogonalized incremental basis, an SVD in that basis and the same rank-one eigenvalue update implementation. All are local implementations. These measurements do not compare against another research team's code or a GPU implementation.
