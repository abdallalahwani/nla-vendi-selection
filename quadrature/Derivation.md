# Greedy Vendi selection using shifted Cholesky factors

This note gives a candidate algorithm and derives its error bound in real arithmetic. The spectral integral itself follows from Jozsa and Mitchison (2014), [Eq. 13](https://arxiv.org/pdf/1404.7694). The possible contribution is the use of a common set of pivots across shifts together with a computable interval for each greedy choice. Priority for the combination is unverified.

## 1. The quantity to minimize

Let all features be unit vectors, let $A=\sum_{i\in S}x_i x_i^\top$, and write $B=A+xx^\top$ for a candidate $x$. A unit-diagonal positive semidefinite kernel admits such a representation. Put $g(s)=s\log s$ with $g(0)=0$ and let $k=|S|$. The next log Vendi score of order one is

$$
\log(k+1)-\frac{\operatorname{tr}g(B)}{k+1}.
$$

Thus the greedy step minimizes $D=\operatorname{tr}g(B)-\operatorname{tr}g(A)$. The statement concerns one-step rankings. Even a perfect ranking at every step need not maximize the final subset objective.

Let $\lambda_j,\mu_j$ be the eigenvalues of $A,B$ in increasing order. Interlacing implies $\xi(s)=\sum_j\mathbf1_{[\lambda_j,\mu_j)}(s)$ lies between zero and one almost everywhere and has integral one. Define

$$
W(s)=\int_0^s(\mathbf1_{[0,1]}(v)-\xi(v))\,dv .
$$

Then $0\le W(s)\le\min(s,1)$, with support in $[0,k+1]$. This follows since the integral of $\xi$ to $s$ is at most both $s$ and one. Integrating $g'$ and using $g(1)-g(0)=0$ gives, by parts,

$$
D=\int_0^\infty W(s)\frac{ds}{s}.
$$

At zero the boundary term vanishes because $s\log s\to0$. The same argument applied to $g(s)=s^2/2$ yields $\int W(s)\,ds=x^\top Ax$.

For $t>0$, the determinant lemma, integration of $1/(s+t)$ and integration by parts give

$$
f(t)=\log\frac{1+1/t}{1+x^\top(A+tI)^{-1}x}
=\int_0^\infty \frac{\mathbf1_{[0,1]}(s)-\xi(s)}{s+t}\,ds
=\int_0^\infty \frac{W(s)}{(s+t)^2}\,ds.
$$

Hence $D=\int_0^\infty f(t)\,dt$ by nonnegativity. All logarithms are natural.

## 2. Why a single shifted determinant can work

For a Gram matrix $K$, set $R(t)=K_{xS}(K_{SS}+tI)^{-1}K_{Sx}$. The Schur complement gives $f(t)=-\log(1-R(t)/(1+t))$. At one fixed $t$, minimizing $f(t)$ is exactly greedy maximization of $\log\det(K_{SS}+tI)$. At $t=1$ we obtain a useful identity,

$$
D-4f(1)=\int_0^\infty \frac{W(s)}{s}
\left(\frac{s-1}{s+1}\right)^2\,ds \ge 0 .
$$

Consequently the single-shift penalty is a lower bound after scaling by four. It is close when the weight $W(s)/s$ concentrates near one. This is a sufficient condition and does not explain every empirical near-match. Equal or similar final scores do not imply the same selected items.

For a counterexample let $A=\operatorname{diag}(1.9,0.1,0)$, obtained from two unit vectors $(\sqrt{0.95},\pm\sqrt{0.05},0)$. Given this prefix, candidates $(0,1,0)$ and $(\sqrt{0.18},0,\sqrt{0.82})$ have $D$ about 0.33510 and 0.25170. Their $4f(1)$ values are 0.18608 and 0.24310. The two criteria prefer opposite candidates. This example concerns a fixed prefix.

## 3. A finite quadrature interval

Put $t=e^y$ and $\phi(z)=e^z/(1+e^z)^2$. The transformed integrand is a positive mixture,

$$
e^y f(e^y)=\int_{s>0}\phi(y-\log s)\,W(s)\frac{ds}{s}.
$$

The mixture has mass $D$. In the angular frequency convention the Fourier transform of $\phi$ is $\pi\omega/\sinh(\pi\omega)$, with value one at zero. This follows by substituting $u=e^z$ in the Fourier integral to get $\Gamma(1-i\omega)\Gamma(1+i\omega)$ and applying the reflection formula. Poisson summation applies to each translate of this smooth exponentially decaying function. At spacing $h>0$ its infinite trapezoid sum differs from one by at most

$$
2\sum_{j\ge1}\frac{cj}{\sinh(cj)}
\le E=\frac{4c e^{-c}}{(1-e^{-2c})(1-e^{-c})^2},\qquad c=2\pi^2/h.
$$

The upper bound uses $1-e^{-2cj}\ge1-e^{-2c}$ and the differentiated geometric series. Integrating against the positive mixture gives an infinite-grid absolute error at most $ED$, including the case $D=0$.

Now truncate with nonnegative integers $M,P$ and put $r=e^{-h}$,

$$
Q=h\sum_{j=-M}^{P} e^{jh}f(e^{jh}).
$$

For $t\le1$, $f(t)\le\log(1+1/t)\le\log 2-\log t$. For all $t>0$, $f(t)\le x^\top Ax/t^2$. Summing the two missing tails of the infinite grid gives upper bounds

$$
L=hr^{M+1}\left(\frac{\log 2+(M+1)h}{1-r}+\frac{hr}{(1-r)^2}\right),\qquad
U= \frac{hr^{P+1}}{1-r}\,x^\top Ax .
$$

Both tails are nonnegative. For $E<1$ the interval is

$$
\boxed{\frac{Q}{1+E}\le D\le \frac{Q+L+U}{1-E}.}
$$

For $h=1.2$ and $M=P=14$ the coefficients are approximately $E=4.72445\cdot10^{-6}$, $L=5.02412\cdot10^{-7}$ and $U/(x^\top Ax)=2.61532\cdot10^{-8}$ when the denominator is positive. In general $D\le1+\log(k+1)$ and $x^\top Ax\le k$. Choosing $h$ on the order of the reciprocal of $\log((k+2)/\epsilon)$ and $M,P$ sufficiently large multiples of $\log^2((k+2)/\epsilon)$ suffices for absolute error $\epsilon$ for $0<\epsilon<1/2$. The resolution needed to separate close candidates depends on their gap.

## 4. Common pivots and fallback

Maintain a pivoted Cholesky factor at every shift $t=e^{jh}$. All shifts use the same pivot chosen by the combined score. For the newly chosen pivot $p$, update each remaining row $i$ using

$$
\ell_i=\frac{K_{ip}-\langle L_i,L_p\rangle}{\sqrt{1+t-\lVert L_p\rVert^2}},\qquad
L_i\leftarrow[L_i,\ell_i].
$$

Here $L_i$ is the previously filled part of row $i$ at this shift. Its updated squared norm equals the new $R_i(t)$. The implementation also computes entries for the pivot and retired rows for vectorization. Those entries are excluded from all future choices. A single new kernel column suffices for all shifts, and its elementwise square updates every $x_i^\top Ax_i$.

The implementation takes the smallest $Q$, computes that candidate's upper endpoint and reevaluates every competitor whose lower endpoint is no larger, including the candidate. If it is alone, the minimizer is determined. Otherwise a dense symmetric eigensolve for each remaining contender resolves the choice. The extra $10^{-11}$ guard in the code widens the comparison conservatively. In real arithmetic an exact fallback and consistent tie handling recover the greedy order. The implementation uses float64 throughout and has no interval bound on roundoff, so this is not a machine-precision certificate.

With $n$ items, feature width $d$, target size $k$ and $b$ shifts, the main pass requires $O(ndk+bnk^2)$ arithmetic operations and $O(bnk)$ additional storage. A dense fallback for $a$ contenders at prefix length $j$ adds $O(j^2d+a(jd+j^3))$ in this implementation. In the worst case many contenders can overlap. The prototype materializes all $b$ histories. For $n=20{,}000$, $k=100$ and $b=29$ the history array alone takes about 459 MB in decimal units. This limits large-scale use.

