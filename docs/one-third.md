# The one-third inequality fails

This note disproves the conjecture that was stated in §4.2 of the README, and answers Question G in the negative. The proof has two parts: a short counting lemma, and a numerical certificate checked by [`tools/one_third_counterexample.py`](../tools/one_third_counterexample.py) with the Python standard library alone.

Nothing here is formalized in Lean. No priority is claimed and no literature search has been made.

## Summary

- There is a triangle system $T$ with $Z_{1/3}(T)$ greater than $(abd)^{2/3}$. The systems are large: rows, witnesses and columns are words of length $n$ over alphabets of sizes 4, 2 and 4, and the certified violation starts at $n=14{,}800$.
- Along this sequence $\log Z_{1/3}/\log(abd)$ tends to at least $2/3+0.00109$. A larger alphabet gives at least $2/3+0.0037$.
- Question G has a negative answer: the row–column graph of $T$ carries no distribution that passes every induced test.
- Small systems do satisfy the inequality. Every triangle system with at most $3\times3\times3$, $3\times4\times3$ or $4\times2\times4$ indices was enumerated and solved numerically; only complete systems reach equality.

## 1. Setting

A triangle system is the set $T$ of all triangles $(i,k,j)$ of a tripartite graph on row, witness and column sets of sizes $a$, $b$, $d$. The slice $G_k$ is the bipartite graph of pairs $(i,j)$ with $(i,k,j)\in T$. An anchor $(r,c)$ covers $(i,k,j)$ when $(i,c)$, $(r,j)$ and $(r,c)$ all lie in $G_k$. Repeated indices are allowed. A packing $w\ge0$ on $T$ is feasible when every anchor covers total weight at most one, and

```math
Z_{1/3}(T)=\max_{w\ \text{feasible}}\ \sum_{e\in T}w_e^{1/3}.
```

The conjecture was $Z_{1/3}(T)\le(abd)^{2/3}$. For the tight triples of a square min-plus product this reads $Z_{1/3}\le n^2$.

## 2. A single-letter quantity

Let $Q$ be a probability distribution on $A\times B\times D$ with coordinates $(i,k,j)$. Entropies are in nats. Define

```math
\Phi(Q)=3H(Q)+H(Q_{AD})-H_{\max}(Q)-2\bigl(H(Q_A)+H(Q_B)+H(Q_D)\bigr),
```

where $H_{\max}(Q)$ is the largest entropy of a distribution $\Omega$ on tuples $(i,r,k,j,c)\in A\times A\times B\times D\times D$ whose marginals satisfy

```math
(i,k,j)\sim Q,\quad (r,k)\sim Q_{AB},\quad (k,c)\sim Q_{BD},\quad (i,c)\sim Q_{AD},\quad (r,j)\sim Q_{AD},\quad (r,c)\sim Q_{AD}.
```

$\Phi$ vanishes at every product distribution.

## 3. Lemma: a positive value gives a counterexample

**Lemma.** Let $Q$ have rational entries with common denominator $N$ and let $n$ be a multiple of $N$. There is a triangle system $T_n$ with

```math
\log\frac{Z_{1/3}(T_n)}{(abd)^{2/3}}\ \ge\ \frac{n\,\Phi(Q)}{3}-K\log(n+1),\qquad K=|A||B||D|+\tfrac13|A|^2|B||D|^2 .
```

*Construction.* Rows are the words in $A^n$ whose letter frequencies are $Q_A$. Witnesses and columns are defined the same way from $Q_B$ and $Q_D$. A row $x$ and a witness $z$ are adjacent when the joint letter-pair frequencies of $(x,z)$ are exactly $Q_{AB}$. The other two relations use $Q_{BD}$ and $Q_{AD}$. $T_n$ is the set of all triangles of this tripartite graph.

*Packing.* Let $M$ be the largest number of triangles of joint type exactly $Q$ that a single anchor covers. Put weight $1/M$ on each triangle of joint type $Q$ and zero on every other triangle. The anchor $(i,j)$ covers $(i,k,j)$, so $M\ge1$, and the packing is feasible. Its value is a lower bound on $Z_{1/3}(T_n)$.

*Counting.*

1. The number of triangles of joint type $Q$ is at least $(n+1)^{-|A||B||D|}e^{nH(Q)}$.
2. Fix an anchor $(r,c)$. It covers nothing unless its pair type is $Q_{AD}$. If it covers $(i,k,j)$, then $(i,c)$ and $(r,j)$ have pair type $Q_{AD}$, $(r,k)$ has pair type $Q_{AB}$ and $(k,c)$ has pair type $Q_{BD}$. So the joint type $\Omega$ of the five words is feasible for $H_{\max}(Q)$. There are at most $(n+1)^{|A|^2|B||D|^2}$ joint types. For each one the number of $(i,k,j)$ is at most $e^{nH_\Omega(IKJ\mid RC)}$, and $H_\Omega(IKJ\mid RC)=H(\Omega)-H(Q_{AD})$. Hence

```math
M\le(n+1)^{|A|^2|B||D|^2}\,e^{\,n\,(H_{\max}(Q)-H(Q_{AD}))}.
```

3. The numbers of rows, witnesses and columns are at most $e^{nH(Q_A)}$, $e^{nH(Q_B)}$ and $e^{nH(Q_D)}$.

Dividing the packing value by $(abd)^{2/3}$ gives the claim. ∎

Since $\log(abd)\le n\,(H(Q_A)+H(Q_B)+H(Q_D))$, the exponent $\log Z_{1/3}/\log(abd)$ is at least $2/3+\eta-o(1)$ with

```math
\eta=\frac{\Phi(Q)}{3\,\bigl(H(Q_A)+H(Q_B)+H(Q_D)\bigr)} .
```

**Sharper count.** The polynomial factor on $M$ can be removed. Take any potentials $\theta$ on the six constraint sets, let $s(x)$ be their sum at a tuple $x$, and let $U=\log\sum_xe^{s(x)}-\sum\langle\text{target marginal},\theta\rangle$, the bound of §4. For a covered triangle the sum of $s$ over the $n$ positions equals $n$ times the linear term, so the indicator of coverage is at most the exponential of the difference. Summing over all words $(i,k,j)$ factorizes over positions, and Jensen's inequality on the anchor's pair type gives

```math
M\le e^{\,n\,(U-H(Q_{AD}))}.
```

With exact multinomial counts in steps 1 and 3 this yields the explicit word lengths below.

## 4. The certificate

$Q_0(i,k,j)=N_{ikj}/400$ on $\lbrace0,\dots,3\rbrace\times\lbrace0,1\rbrace\times\lbrace0,\dots,3\rbrace$, with rows $i$ and columns $j$:

```text
witness k = 0            witness k = 1
 0  5  0  2              27  0 34  0
 0  0  0  5              22 27 39  0
 5  2  2  1               0  0 40  0
 0  0  0  2              39 34 74 40
```

The script proves

```math
3H(Q_0)+H(Q_{0,AD})-2\bigl(H_A+H_B+H_D\bigr)=4.3050941\ldots,\qquad H_{\max}(Q_0)\le4.2961125,\qquad \Phi(Q_0)\ge0.00898 .
```

The upper bound on $H_{\max}$ is weak duality. For any potentials on the six constraint sets, with $s(x)$ their sum and $S=\sum_xe^{s(x)}$, every feasible $\Omega$ satisfies

```math
H(\Omega)\le-\mathbb E_\Omega\log\frac{e^{s}}{S}=\log S-\mathbb E_\Omega[s],
```

and $\mathbb E_\Omega[s]$ is fixed by the constrained marginals. Tuples at which some target marginal is zero carry no mass in any feasible $\Omega$ and are left out of $S$. The potentials in the script are plain numbers; the bound is valid whatever they are, so nothing depends on how they were found. The true value is $\Phi(Q_0)=0.0090131$; the certificate is $3\times10^{-5}$ short of it because many tuples are forced to zero and the dual optimum is not attained.

Explicit sizes for $Q_0$, from the same script:

| Word length $n$ | Certified lower bound on $\log\bigl(Z_{1/3}/(abd)^{2/3}\bigr)$ |
| --- | --- |
| 14,800 | 1.0 (first multiple of 400 with a positive bound) |
| 40,000 | 70.3 |
| 1,000,000 | 2924.6 |

The Lemma's cruder constants give $K=202.7$ and a positive bound from about $n=930{,}000$. The limiting exponent gain is $\eta\ge0.00109$.

```sh
python3 tools/one_third_counterexample.py
```

## 5. Consequences

**Question G.** Let $G$ be the row–column graph of $T_n$. Each slice $F_k$ is the induced subgraph of $G$ on the rows and columns adjacent to $k$, and the quantity $Q_{F_k}(i,j)$ of Question G is the probability that an anchor drawn from $\pi$ covers $(i,k,j)$. By Hölder, $Z_{1/3}^{3/2}\le\sum_eq_e^{-1/2}$ for every $\pi$. So for every $\pi$ the left sides of Question G, summed over the $b$ slices, exceed $abd$, and some induced subgraph exceeds $ad$.

**Tight tensors.** The author's notes realize any list of induced subgraphs of a bipartite graph as the ordinary slices of a square min-plus tight tensor, by duplicating witnesses and adding one dummy witness per row. Under that reduction the inequality $Z_{1/3}\le n^2$ fails for some square tight tensor. This step is a working proof: it was read and not re-derived for this note.

**The cover exponent.** The same notes show that one square instance with $Z_{1/3}$ above $n^2$ puts the worst-case exponent of the fixed-anchor model at charge $n^{9/4}$ strictly above $11/4$. The upper bound $45/16$ is unchanged. How far above $11/4$ the exponent lies is not determined here. This is also a working proof.

**Unaffected.** The reciprocal completion inequality of §3.5 and the two spectral bounds that follow from it concern uniform weights on restricted classes of graphs. They remain true.

## 6. The family behind the example

After sorting rows and columns, $Q_0$ has a simple shape. With $m$ row letters and $m$ column letters, the common witness letter is supported on the half graph $i+j\le m-1$ and the other witness letter on the complementary half graph $i+j\ge m-1$. Numerical optimization inside this family gives:

| $m$ | $\Phi$, optimizer | $\Phi$, certified | $\eta$ | Mass of the second witness letter |
| --- | --- | --- | --- | --- |
| 3 | 0.00169 | 0.00168 | 0.0003 | 0.012 |
| 4 | 0.00917 | 0.00898 | 0.0011 | 0.059 |
| 5 | 0.02092 | not certified | 0.0020 | 0.142 |
| 6 | 0.03483 | 0.03158 | 0.0028 (certified 0.0025) | 0.272 |
| 8 | 0.06083 | 0.05398 | 0.0042 (certified 0.0037) | 0.459 |
| 12 | 0.09132 | not certified | 0.0054 | 0.491 |

Certified entries use the weak-duality bound of §4 in 60-digit arithmetic on rational versions with denominator $10^6$. Only the $m=4$ certificate is included in this repository. The two witness letters become equally likely as $m$ grows. Whether $\Phi$ converges is not settled by these runs. No positive value was found on alphabets with two row letters or two column letters.

## 7. What does hold

These are working proofs or numerical findings from the same investigation.

- **An entropy formula.** For every triangle system, $\log Z_{1/3}(T)=\max_Q\bigl[H(Q)-\tfrac13K_{\max}(Q)\bigr]$, where $Q$ ranges over distributions on $T$ and $K_{\max}(Q)$ is the largest conditional entropy of a triple given an anchor, over couplings in which the anchor covers the triple. It follows from the dual identity $Z_{1/3}^{3/2}=\min_\pi\sum_eq_e^{-1/2}$ by a minimax exchange. It was checked numerically on 40 systems.
- **Two sufficient conditions.** Write $C(Q)=H(Q_A)+H(Q_B)+H(Q_D)-H(Q)$. Taking the anchor equal to the triple's own row and column gives $\Phi(Q)\le H(Q_{AD})-2C(Q)$. Running the four-cycle coupling inside each witness gives $\Phi(Q)\le I(B;AD)-2I(A;B)-2I(B;D)$. The inequality therefore holds for systems whose maximizing $Q$ makes either right side nonpositive. A single witness, or identical slices, is the second case.
- **Product distributions are local maxima** of $\Phi$. To second order $\Phi$ equals $-\tfrac12\bigl(\lVert f_{AB}\rVert^2+\lVert f_{BD}\rVert^2+2\lVert f_{ABD}\rVert^2\bigr)$ in the interaction components of a perturbation $f$, and in the remaining row–column direction the fourth-order term is the four-cycle deficit. A numerical Hessian agrees on alphabets up to $3\times3\times3$. The counterexample is not a perturbation of the equality case.
- **Small systems.** Exhaustive enumeration up to the sizes listed in the summary found no violation. The closest non-complete systems are $K_{n,n}$ minus a perfect matching with every witness adjacent to everything.

## 8. How this was checked

- The certificate script uses exact rationals for $Q_0$ and 50-digit decimals for logarithms and exponentials. Its margin is $0.009$.
- $\Phi(Q_0)$ was recomputed from the definition by three separately written programs, using iterative proportional fitting, an exponential-cone solver, and a Newton method on the dual restricted to the feasible support with a primal point feasible to $10^{-16}$.
- The Lemma's coverage conditions were compared with literal coverage by brute force on about 80 small type-class systems, binary and ternary, with word lengths 4 to 10. The five pair conditions are necessary and sufficient in every case.
- The reductions to tight tensors and to the cover exponent in §5 were not re-derived.

## 9. Open

- The value of $\sup_Q\eta(Q)$. The best found is 0.0054.
- A counterexample small enough to write down as a graph.
- Whether $Z_{1/3}\le(abd)^{2/3+\eta}$ holds for some small explicit $\eta$, and what the fixed-anchor exponent at charge $n^{9/4}$ then is.
