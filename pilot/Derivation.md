# Bounding the cost of a greedy Vendi update

## The penalty to minimize

Let the selected rows and the candidate x be unit vectors. Write A for the sum of selected outer products, k for the current set size, and h(s) = s log s, with h(0) = 0. Use natural logarithms. Let tr h(A) mean the sum of h over the eigenvalues, not elementwise application.

At a fixed round the log of the order-1 Vendi Score after adding x is

$$
\log(k+1)-\frac{\operatorname{tr} h(A+xx^T)}{k+1}.
$$

This follows because the normalized Gram matrix and the normalized feature-space scatter matrix share their nonzero eigenvalues. The next greedy choice therefore minimizes

$$
D_A(x)=\operatorname{tr}h(A+xx^T)-\operatorname{tr}h(A).
$$

The first item is fixed because all unit-vector singletons tie. A greedy sequence need not maximize the score globally.

## An integral identity

Let B = A + xxᵀ. For two positive semidefinite matrices with the same size and trace, integrating the difference of their log determinants after adding tI gives the difference of their spectral entropies with opposite sign. In this case use A augmented by the scalar 1 and B augmented by the scalar 0. In detail,

$$
D_A(x)=\int_0^\infty \log
\frac{(t+1)\det(A+tI)}{t\det(B+tI)}\,dt.
$$

To verify this, integrate each log(t + a) between zero and a common R using the primitive (t+a) log(t+a) − (t+a). The upper terms cancel in the limit because the numbers and sums of eigenvalues agree. The lower terms yield D. Zero eigenvalues cause only integrable logarithmic singularities.

The matrix determinant lemma reduces the determinant ratio to (1 + 1/t)/(1 + xᵀ(A+tI)⁻¹x). For positive eigenpairs (λⱼ,qⱼ) of A, set wⱼ = (qⱼᵀx)². Include null-space mass 1 − Σ wⱼ in the resolvent. Then

$$
D_A(x)=\int_0^\infty -\log(1-u_x(t))\,dt,
\qquad u_x(t)=\sum_j w_j\frac{\lambda_j}{(t+1)(t+\lambda_j)}.
$$

For t > 0, 0 ≤ u < 1. This also explains ordinary lazy evaluation. Growing A in the positive semidefinite order reduces the resolvent quadratic form and increases D, so each previously computed exact penalty is a lower bound at all later rounds.

## A bound that uses no candidate-specific eigenvalue solve

For an interval [a,b], let m be the average of u over the interval. Convexity of −log(1−u) gives a lower bound of −(b−a) log(1−m) on its integral. Compute m from weighted differences of the following scalar tails, tabulated once per round.

$$
T_\lambda(a)=\int_a^\infty \frac{\lambda}{(1+t)(\lambda+t)}dt
=\frac{\lambda}{\lambda-1}\log\frac{\lambda+a}{1+a}.
$$

At λ = 1 the limit is 1/(1+a). The implementation uses log1p and a local series near 1. The average m is Σ wⱼ [Tⱼ(a)−Tⱼ(b)]/(b−a). For the proof, any finite partition of a finite positive interval works. We used 16 logarithmically spaced intervals from 1e−5 to 1e4. Omit the nonnegative left tail and bound the right tail using −log(1−u) ≥ u. Refining a nested partition cannot weaken the Jensen portion in exact arithmetic.

Take the maximum of this bound and the previous exact penalty for each candidate. Visit candidates in ascending bound order, updating the best exact penalty found. Once the next lower bound is strictly greater than the best exact penalty, all remaining candidates can be skipped. With consistent tie-breaking and exact arithmetic this preserves the full greedy decision. The implementation compares with a 1e−9 guard, uses thresholds for numerical rank and deflation, and makes no formal finite-precision guarantee. A machine-level certificate would need conservative rounding and stable tie handling.

## Expense and limits

An incremental orthogonal basis stores coordinates of every candidate in the span of the selected rows. At each step, a small SVD yields the shared spectrum and rotation. With N available candidates, feature dimension d, selected rank r and b intervals, updating coordinates for a newly independent direction costs O(Nd), a dense basis rotation up to O(Nr²) and a full screening pass O(Nrb). Candidate-specific secular root solves are typically O(r²) each. Storage for coordinates grows as O(Nr). The implementation also pays for a small SVD and sorting. Lazy evaluation can rotate just a prefix. A large reduction in solves need not yield a proportionate runtime gain. Worst-case screening may discard nothing.

A useful follow-up is to test adaptive screening on actual pretrained embeddings, record how the best-versus-runner-up gap affects runtime, and compare against both a well-tuned lazy implementation and stochastic search at matched quality. The evidence concerns the cost of a search rule. It says nothing about downstream model quality.

## Selected reading

- Friedman and Dieng, [The Vendi Score](https://arxiv.org/abs/2210.02410).
- Bilmes, Bhatt and Das, [How Much Is a Dataset Worth?](https://arxiv.org/abs/2605.29448), especially Section 3.3 on secular updates.
- Li, Sra and Jegelka, [Gaussian quadrature for matrix inverse forms with applications](https://proceedings.mlr.press/v48/lig16.html).
- [LAPACK DLAED4](https://www.netlib.org/lapack/explore-html/d7/dcd/group__laed4_ga8ecf391435afba887781b874d4acbf53.html) for single updated eigenvalues.
