# Tropical Kit

Exact min-plus and max-plus matrix products with deterministic witnesses, in safe, dependency-free Rust. This repository holds the library and a summary of the mathematics behind it: the certificates its kernels rely on, and results from a research project on the exponent of min-plus matrix multiplication.

```math
C_{ij}=\min_k\,(A_{ik}+B_{kj}),\qquad k_{ij}=\text{the least }k\text{ attaining the minimum.}
```

## What is and is not claimed

- **The min-plus exponent is not determined here.** No superquadratic lower bound is proved for unrestricted algorithms, and no known upper bound is improved. Whether the exponent equals two is open.
- **Machine-checked** means the statement is proved in Lean 4 with Mathlib in [`lean/`](lean), with no `sorry` and only Lean's standard axioms. The [table below](#machine-checked-proofs) lists exactly which statements those are.
- **Proved here** means the full argument is in [docs/search.md](docs/search.md) or in this file, and the library's tests exercise the code that depends on it.
- **The one-third conjecture is false.** Earlier versions of this file listed it as open in §4.2. A counterexample is given in [docs/one-third.md](docs/one-third.md) with a certificate that runs on the Python standard library. It is computer-assisted and is not formalized in Lean. No machine-checked statement depended on the conjecture.
- **Working proof** means a proof is written in the author's research notes and has not been independently reviewed. This file gives the statement and, where it is short, the argument. The full notes are not part of this repository.
- **No priority is claimed for anything.** No literature search has established that any result below is new. The notes single out four items as candidates for independent review: the reciprocal completion inequality (§3.5, now machine-checked), the crossing-tree parameter (§3.7), the uniform adaptive-rank guarantee (§3.10) and the implicit-generator descent (§3.11).
- Every kernel returns the exact answer on every valid input. Structure affects running time only.

## Using the library

Rust 1.85 or newer. No dependencies, no unsafe code.

```toml
[dependencies]
tropical-kit = { git = "https://github.com/corykiser/tropical-kit" }
```

Each output cell carries its best score and the smallest source index that attains it.

```rust
use tropical_kit::{Error, Matrix, Objective};

fn main() -> Result<(), Error> {
    let a = Matrix::try_from([[0_i64, 2, 3], [5, 1, 2]])?;
    let b = Matrix::try_from([[3, 1], [1, 3], [0, 4]])?;
    let product = a.product(&b, Objective::Min)?;
    assert_eq!(product.values.as_slice(), &[3, 1, 2, 4]);
    assert_eq!(product.witnesses.as_slice(), &[0, 0, 1, 1]);
    Ok(())
}
```

When the right-hand table stays fixed, build a plan once and query it many times. A temporary edit changes one query and leaves the plan untouched.

```rust
use tropical_kit::{Edit, Error, Matrix, Objective, Plan};

fn main() -> Result<(), Error> {
    let costs = Matrix::try_from([[3, 1, 7], [4, 9, 0], [1, 5, 5]])?;
    let plan = Plan::new(costs, Objective::Min)?;
    let x = [0_i64, 3, -1];
    let result = plan.step(&x)?;
    assert_eq!(result.values, [0, 1, 3]);
    assert_eq!(result.witnesses, [2, 0, 1]);

    let outage = Edit { source: 2, destination: 0, value: None };
    assert_eq!(plan.step_edited(&x, &[outage])?.values, [3, 1, 3]);
    Ok(())
}
```

| Input or workload | Starting point |
| --- | --- |
| General matrix | `Plan::new` picks a kernel from the table's shape and costs |
| Sparse graph | `Plan::from_edges` |
| Convex cost of displacement | `Plan::toeplitz` |
| Two known tropical factors | `Plan::factorized` |
| Closely grouped source scores | `Method::Shortlist` |
| Most edges equal to their row's worst value | `Method::Exceptions` |
| Square integer table with row offsets | `Plan::ranked` |
| Optimal path through a sequence | `Plan::decode`, `Plan::stream`, `Plan::decode_checkpointed` |

Integers are `i64` and floats `f64` by default. The `precision32` feature adds `i32` and `f32`. The `experimental` feature enables the generator search of §3.11. Run `cargo doc --no-deps --all-features --open` for the API guide, and see the [kernel guide](docs/kernels.md) for costs, selection rules and the correctness argument of each kernel.

## The mathematics

### 1. Setting

Take integer matrices of order $n$ with entries bounded in magnitude by $n^c$. Charge all preprocessing, computation and output on a deterministic logarithmic-word RAM, and write $\tau$ for the resulting time exponent of the product, taking the supremum over the fixed range $c$. Writing the output gives $\tau\ge2$ and a direct scan gives $\tau\le3$. Randomized, distributional and real-input claims are kept separate throughout.

A recurring theme: adding $u_i-w_k$ to $A_{ik}$ and $w_k+v_j$ to $B_{kj}$ shifts every path for output $(i,j)$ by the same $u_i+v_j$. The problem is invariant, yet the cost of a search can change enormously. A useful theory has to price the presentation and the work of finding a good one.

For a vector of source scores $x$ and a table $B$ with $m$ sources and $n$ destinations, a *query* computes $y_j=\min_k(x_k+B_{kj})$ with the least minimizing $k$. This is the transition step of Viterbi decoding and the row-at-a-time form of the product.

### 2. Certificates used by the library (proved here)

Full proofs, rounding conditions and complexity accounting are in [docs/search.md](docs/search.md). `python3 tools/check_bounds.py` checks the finite cases with exact rational arithmetic.

#### 2.1 Four incoming edges settle a column for a whole range of queries

In one column let $b_1\le b_2\le\dots$ be the edge costs in ascending order. Keep the first four with their sources, and $b_5$ as a lower bound on the rest.

**Theorem.** Let the table be finite with $m\ge5$ and exact sums. Disable any $h\lt 4$ sources and take any live scores whose range $u-l$ is at most $R$. If

```math
b_5-b_{h+1}>R
```

then the column's winner is among the four listed edges for every such query.

*Proof.* At least one of the first $h+1$ listed sources is live, and its score is at most $u+b_{h+1}$. Every unlisted source scores at least $l+b_5$, which is strictly larger. ∎

Machine-checked as `shortlist_winner_listed`, for any score map that is monotone in both arguments, which includes rounded floating-point addition.

The condition holds simultaneously for all choices of disabled sources and all queries in the range, including queries chosen after seeing the table. Strictness is necessary: with edges $[1,0,0,0,0]$ and scores $[0,1,1,1,1]$ all five sources tie at one and the omitted source 0 wins by index. If $H_R$ columns fail the condition, a query costs $O(m+n+mH_R)$.

#### 2.2 A distributional bound that survives ties

**Theorem.** Suppose the $m$ costs in each column are independent draws from one distribution for that column. Columns may differ and may depend on each other. Let $\rho$ bound the probability of every closed interval of width $R$, and put $d=4-h$. Then

```math
\mathbb E\,H_R\le n\,\Pr\lbrace\mathrm{Bin}(m,\rho)\ge d\rbrace\le n\min\lbrace 1,\tbinom{m}{d}\rho^{d}\rbrace .
```

*Sketch.* Generate a column by applying the inverse distribution function to $m$ independent uniforms. A gap of at most $R$ forces the ordered uniforms at positions $h+1$ and $5$ into an interval of length at most $\rho$. That gap is a sum of $d$ adjacent uniform spacings, and spacings are exchangeable, so it is distributed as the $d$-th smallest uniform. It is at most $\rho$ exactly when at least $d$ uniforms land in $[0,\rho]$. ∎

So for $\rho=O(m^{-1-1/d})$ the expected worst query over the whole class costs $O(m+n)$. A constant column makes every gap vanish, and the bound says nothing about the unrestricted worst case.

#### 2.3 The exact set of sources that can win anywhere in a batch

Record the interval $[l_k,u_k]$ of scores each source takes across a batch. For one destination with costs $b_k$, define

```math
U=\min_h\,(u_h+b_h),\qquad S=\lbrace k: l_k+b_k\le U\rbrace .
```

**Theorem.** $S$ is exactly the set of sources that minimize, ties included, for some vector in the box $\prod_k[l_k,u_k]$.

*Proof.* Every query's minimum is at most $U$, so a source outside $S$ never wins. For $k\in S$, take its own lower endpoint and every other source's upper endpoint: its score is at most $U$ and all others are at least $U$. ∎

Machine-checked as `box_winners`.

The argument uses only monotonicity of addition, so it holds for rounded floating-point sums. Fix the box independently of the costs. If the costs within a column are independent and each puts mass at most $\rho$ on any interval as wide as the widest score range, then $\mathbb E\lvert S\rvert\le1+m\rho$, and the expected work for $q$ queries is $O(qm+mn+qn(1+m\rho))$.

#### 2.4 A convex displacement filter

For costs $x_k+D(j-k)$ with $D$ convex, group adjacent sources in sixteens. Let $p$ and $q$ be least-score live sources in the groups before and after that of $k$. If either is missing, keep $k$. Convexity bounds $D(j-p)-D(j-k)$ by $D(k-p)-D(0)$ for $j\le k$, and symmetrically for $q$. Hence $k$ loses at every destination whenever

```math
x_k+D(0)>\max\bigl(x_p+\max(D(0),D(31)),\;x_q+\max(D(0),D(-31))\bigr).
```

Survivors go to SMAWK on every sixteenth column, and monotone winners bracket the columns in between. Total work stays $O(m+n)$.

#### 2.5 Dominance in two orders

Choose any prices $p_k$. Sort queries by $x_k+p_k$ and each column by $B_{kj}-p_k$, with the same tie order.

**Lemma.** A source that precedes another in both orders is at least as good at that destination, since the two keys add up to the true score $x_k+B_{kj}$. Machine-checked as `dominance`.

So after processing a prefix of sources, a later source can only matter in columns where it outranks everything processed. `Plan::ranked` builds on this. The lemma gives exactness for every price vector. Speed depends on the table, and §3.10 states when it is provably fast.

### 3. Toward the exponent (working proofs)

#### 3.1 One-lap entropy: one bit of optimization carries the whole exponent

Fix requested output pairs $P$ and a lower bound $H\le C$ on them. A path through $k$ has slack $D_{ikj}=A_{ik}+B_{kj}-H_{ij}$, and $d_{ij}=\min_kD_{ikj}$. For a probability distribution $\pi$ on triples with output marginal $x_{ij}=\sum_k\pi_{ikj}$, define, with base-two logarithms,

```math
\mathcal F(\pi)=\mathsf H(x)-\mathbb E_\pi D,\qquad Z=\sum_{(i,j)\in P}2^{-d_{ij}} .
```

Entropy is measured on the output pair, so a second witness for the same output earns nothing.

**Proposition.** $\max_\pi\mathcal F(\pi)=\log_2Z$, and for every $\pi$

```math
\log_2Z-\mathcal F(\pi)=D_{\mathrm{KL}}(x\,\Vert\,x^*)+\mathbb E_\pi\bigl[D_{ikj}-d_{ij}\bigr],\qquad x^*_{ij}=2^{-d_{ij}}/Z .
```

*Proof.* Write $D_{ikj}=d_{ij}+(D_{ikj}-d_{ij})$. Then $\mathsf H(x)-\sum x_{ij}d_{ij}=\sum x_{ij}\log_2(2^{-d_{ij}}/x_{ij})=\log_2Z-D_{\mathrm{KL}}(x\Vert x^*)$. ∎

Machine-checked as `gap_identity` and `objective_isGreatest`. The two terms separate coverage error from path error. $Z$ adds under disjoint union, multiplies under synchronized products, and is unchanged by potentials.

**Theorem.** Consider the task: output an explicit distribution on at most $\lvert P\rvert$ actual paths, with $O(\log n)$-bit integer weights, satisfying $\mathcal F(\pi)\ge\log_2Z-1$. For $\lvert P\rvert=O(n^\sigma)$ with $1\le\sigma\le2$ its exponent equals that of computing the requested entries of an unrestricted product. At $\sigma=2$ it equals $\tau$. This holds even when every $d_{ij}=O(\log n)$.

*Sketch.* **Product to plan.** One product of $(n+1)A_{ik}+k$ and $(n+1)B_{kj}$ returns each minimum and a witness by quotient and remainder. Give the cheapest path at each cell weight $2^{L-(d_{ij}-d_0)}$ with $L=4\lceil\log_2(n+1)\rceil$, dropping cells more than $L$ above the least gap $d_0$. The dropped mass is below one half of what is kept.
**Plan to equality.** Scale all tables by $L$. If $s$ cells are tight then $Z\ge s$. A plan showing zero-slack paths at only $t$ distinct cells has $\mathcal F\le\log_2(t+n^22^{-L})$, so a one-bit plan must show $t\ge\lceil s/2\rceil$ of them. Verify, remove them and repeat for $O(\log n)$ rounds.
**Equality to values.** Reveal one more binary digit of every entry. The new product lies cellwise in $[2C,2C+2]$, so two equality tests starting from $H=2C$ determine it. In total, $O(\log^2n)$ plan calls and $O(n^2\log^2n)$ other work. ∎

A constant-factor estimate of the scalar $Z$ is a different and weaker task. The requirement is a set of actual paths.

#### 3.2 An operational minimax formula

A *challenge* $z$ is an input together with one marked output cell that has a tight candidate. A program sees only the matrices. Let $h_P(z)$ be the first step at which program $P$ emits a valid witness at the marked cell, and $T_P=\min(n^3,n^2+h_P)$.

Observables are computable, positive, polynomially bounded functions of a challenge, ordered by eventual pointwise dominance. A *character* $\chi$ is an order-preserving map to the reals with $\chi(n)=1$, $\chi(fg)=\chi(f)+\chi(g)$ and $\chi(f+g)=\chi(\max(f,g))=\max(\chi(f),\chi(g))$. The spectrum $\Sigma_c$ is the set of characters at range $c$. It is compact, and each character is a limit of $\log_nf(z_r)$ along some sequence of challenges of growing size.

**Theorem.**

```math
\tau=\sup_c\,\max_{\chi\in\Sigma_c}\,\inf_P\,\chi(T_P).
```

Compactness gives finite portfolios of programs that jointly cover all challenges at any exponent above the optimum, and a universal schedule verifies and merges their proposals. This is an equality about computable observations, and programs still appear inside it.

#### 3.3 A cycle spectrum, and what it cannot see

Take a layered weighted graph with $r$ edge types, so that one lap is $r$ steps. For the product these are $i\to k\to j$ and a return edge $j\to i$ of cost $-H_{ij}$. A normalized circulation $p$ puts a distribution $p_\ell$ on each type with matching marginals, and has deficit $\delta(p)=-\sum c_e p_\ell(e)$. The largest deficit $\gamma$ is minus $r$ times the minimum cycle mean. For a probability vector $\theta$ on a set $L$ of repairable types and $\beta\ge0$, put

```math
F_{\theta,\beta}=\exp\max_p\Bigl(\sum_\ell\theta_\ell\,\mathsf H(p_\ell)+\beta\,\delta(p)\Bigr).
```

Each $F_{\theta,\beta}$ is additive, multiplicative, monotone and invariant under potentials.

**Theorem.** With budget $W$ added once per lap, let $d_W$ be the fewest edges of types in $L$ whose deletion leaves no strictly negative cycle, and $\nu_W$ the largest family of negative cycles sharing no edge of a type in $L$. For $W\lt \gamma$,

```math
\lim_{m\to\infty}\nu_{mW}(G^{\otimes m})^{1/m}=\lim_{m\to\infty}d_{mW}(G^{\otimes m})^{1/m}=\inf_{\theta,\,\beta\ge0}e^{-\beta W}F_{\theta,\beta}(G),
```

and both limits are zero for $W\ge\gamma$.

The limitation is exact: there are two dense lifts of one instance that agree on every one of these functionals yet differ in which paths are tight after a single lap. The quantity $Z$ of §3.1 separates them.

#### 3.4 Fixed covers of tight triples

Once $C$ is known, call a triple tight when $A_{ik}+B_{kj}=C_{ij}$. An anchor $(r,c)$ certifies the tight triples $(i,k,j)$ for which $(i,k,c)$, $(r,k,j)$ and $(r,k,c)$ are also tight. For packings $w\ge0$ with total weight at most one on every anchor set, put

```math
Z_\theta=\max_w\sum_e w_e^{\theta}\quad(0<\theta\le1),\qquad Z_0=\#\lbrace\text{tight triples}\rbrace .
```

**Theorem.** Each $Z_\theta$ is additive under disjoint union, multiplicative under products and monotone under embeddings. If a full product anchor on the $m$-th power costs $c^m$ and a single triple costs one, the cheapest integral cover $K_m$ satisfies

```math
\lim_{m\to\infty}K_m^{1/m}=\min_{0\le\theta\le1}c^{\theta}Z_\theta .
```

At $c=n^{9/4}$ the worst-case exponent of this model lies between $11/4$ and $45/16$. By §4.2 it is strictly above $11/4$. This prices a precomputed cover. It excludes discovery, adaptivity and any algorithm built from other primitives, so no bound for unrestricted multiplication follows.

#### 3.5 A reciprocal completion inequality

**Theorem.** For every nonnegative matrix $F$,

```math
\sum_{F_{ij}>0}\frac{F_{ij}^{3}}{(FF^{\top}F)_{ij}}\le\operatorname{rank}(F),
```

with equality for disjoint unions of complete rectangles.

*Proof.* Write $D=FF^\top F$. For $X$ supported where $F\gt 0$, apply Cauchy–Schwarz to $\sum_jX_{ij}F_{rj}$ after splitting each term as $\sqrt{F_{ij}F_{rj}}\cdot X_{ij}\sqrt{F_{rj}/F_{ij}}$, then sum over $i$ and $r$:

```math
\lVert XF^{\top}\rVert_F^{2}\le\sum_{F_{ij}>0}\frac{X_{ij}^{2}}{F_{ij}}\,D_{ij}.
```

Take $X_{ij}=F_{ij}^2/D_{ij}$. The right side becomes $t=\sum F_{ij}^3/D_{ij}=\operatorname{tr}(XF^\top)$. Since $\operatorname{tr}Y\le\sqrt{\operatorname{rank}Y}\cdot\lVert Y\rVert_F$, we get $t\le\sqrt{t\operatorname{rank}(F)}$. ∎

Machine-checked as `reciprocal_completion`. The Lean proof replaces the last step: with $P$ the orthogonal projector onto the column space of $F$, expanding $0\le\lVert XF^\top-P\rVert_F^2$ gives $2t\le\lVert XF^\top\rVert_F^2+\operatorname{rank}(F)\le t+\operatorname{rank}(F)$. The equality case and the two bounds below are not formalized.

For a binary matrix $G$ with $a$ rows, $d$ columns, density $p$ and $N=\max(a,d)$, this feeds two bounds on the quantity $B_u(G)$ of §4.2 under uniform edge weights. With $\lambda=\lVert G-pJ\rVert_{\mathrm{op}}$ and singular values $\sigma_i$,

```math
\frac{B_u(G)}{ad}\le2\sqrt2+\frac{16\lambda}{\sqrt{pN}},\qquad
\frac{B_u(G)}{ad}\le p\sqrt r+\sqrt{p/N}\,\Bigl(\sum_{i>r}\sigma_i^{2}\Bigr)^{1/2}\ \text{ for every }r .
```

These bound the uniform-weight quantity of §4.2 by $ad$, up to a constant or a subpolynomial factor, for spectrally regular graphs and for low-rank graphs. The bound fails for general graphs (§4.2). A four-block example defeats the shortcut of keeping a fixed number of singular modes and bounding the rest in operator norm.

#### 3.6 Two improvements already make the problem fully hard

Scan the candidates $k$ for an output in a fixed order and call a *drop* any strict improvement of the running minimum. Let $b$ be the Boolean matrix multiplication exponent in the same model.

**Theorem.** If the only possible change is one unit drop from the first candidate, the problem has exponent exactly $b$. If one drop occurs at a publicly scheduled time and is followed by at most one unit drop, the exponent is already $\tau$. A single arbitrary drop lies between $b$ and $\min\lbrace\tau,(3+b)/2\rbrace$.

The scheduled drop installs an arbitrary dense table $H$ as the incumbent, and the last unit drop then decides tightness against it. A small number of incumbent changes is therefore no evidence that a search is easy.

#### 3.7 A crossing-tree parameter

For repeated queries $\min_k(A_{ik}+x_k)$, fix a binary tree over the candidates. At a node with child leaf sets $L$ and $R$ and increments $v_{ik}=A_{i+1,k}-A_{ik}$, the difference of the two child minima is nondecreasing across transition $i$ **for every $x$** exactly when $\min_{k\in L}v_{ik}\ge\max_{\ell\in R}v_{i\ell}$. Call an interval of transitions bad when neither direction holds throughout.

**Theorem.** The minimum number of monotone pieces at a node is one plus the maximum number of disjoint bad intervals (Gallai). With $S$ the total over all nodes, a query costs $O(n+S\log(2n))$ after $O(n^2)$ preparation for a supplied tree. If $s$ counts adjacent Monge violations in the same leaf order and the tree has height $h$, then $S\le n-1+hs$.

An explicit full-rank family of order $2m$ has $S=3m-2$ while its best global violation count is $(m-1)^2$. The ideas of envelope crossings, persistent maps and interval packing all have precedents (Russo; Kaplan, Mozes, Nussbaum and Sharir; Chen). The locally certified piece count is the point to compare. This algorithm is not part of the library.

#### 3.8 Normalizing an unknown product

Let $N_W(C)$ be the fewest entries of $C$ lying more than $W$ above some additive minorant $u_i+v_j$.

**Theorem.** Assignment and flow computations on the factors alone produce one table $\hat S\le C$ such that at most $2N_W(C)$ entries of $C-\hat S$ exceed $2W$, for all widths $W$ simultaneously. Under the promise $N_{O(n^\lambda)}(C)=O(n^\sigma)$ the exponent is $\max\lbrace p(\lambda),q(\sigma)\rbrace$, where $p$ is the exponent for weights bounded by $n^\lambda$ and $q$ the exponent for $n^\sigma$ requested outputs.

Composition does not preserve this geometry: one cheap middle state can turn linearly many input exceptions into $n^2/4$ output exceptions.

#### 3.9 Structured cases where a one-bit plan can be built

Here $\chi=T/Z$ is the weighted multiplicity of paths, with $T=\sum2^{-D_{ikj}}$ over all triples.

| Hypothesis | Guarantee |
| --- | --- |
| One factor is additive offsets plus binary noise at $E$ cells | Deterministic plan in $\widetilde O(n^2+nE)$ |
| $-H$ Monge, with $b_P$ requested column runs across rows | Deterministic plan in $\widetilde O(n^2+nb_P+\lvert P\rvert\chi)$ |
| Small summed rank-one tail of the square-root slices, bounded concentration $\bar\mu$ and multiplicity $\bar\chi$ | High-probability plan in $\widetilde O(n^2\bar\mu\bar\chi)$ |
| $F_t$ state–rectangle pairs pass a lower test despite a costlier active pair | Threshold search in $\widetilde O(n^2+F_t)$, with no tie penalty |
| In some ordering $(D^C)^{1/\alpha}$ is $L$-Lipschitz with at most $Gn^2(t+1)$ entries at most $t$ | Exact product with witnesses in $O_\alpha((1+L)Gn^2\log 2n)$ |

$D^C$ is the excess over the true optimum. A uniform near-quadratic solver for the promise $\chi\le1+1/\lceil\log_2(2n)\rceil$ alone would give the general exponent by a randomized isolation reduction.

#### 3.10 One random draw controls every adaptive query

This is the rank index of §2.5 with a search that doubles the processed prefix and splits each phase between the new sources' rank lists and deep column scans.

**Theorem.** Let the column rankings be independent uniform permutations, each entry then moved by at most $b$ positions. With probability at least $1-n^{-a}$ over that one draw, every query costs

```math
O_a\bigl(n\log^{2}n+nd\log n+nb\bigr)
```

after $O(n^2\log n)$ setup, with at most $d$ edits per row or per column. Queries, prices and edits may be chosen adaptively, after seeing the table and all earlier answers.

For a fixed index the worst query is characterized up to a logarithm: $n+\max_mW_m\le R_{\mathrm{worst}}\le n+2\sum_mW_m$, where $W_m$ is a bottleneck quantity computed from the rankings. Under a hidden-offset model with uniform noise, alternating quantile estimates recover prices with displacement $O(\log^3n)$. The compiled kernel adds value-sensitive exits and repairs edits differently, so these bounds describe the research algorithm and not `Plan::ranked` line for line.

#### 3.11 Recovering a product from a few of its own rows

Suppose $g$ actual rows of the unknown product $C$ generate it by shifted maxima up to one-sided error $\delta$:

```math
0\le C_{ij}-\max_{h\in G}\,(u_{ih}+C_{hj})\le\delta .
```

The algorithm sees only $A$ and $B$. From one computed row $v$ it forms the tightest lower bound $p_i+v_j$, under which every path's reduced cost splits into two nonnegative parts. Listing paths within a band of that bound certifies exact answers wherever the bound is close, and a descent on directly computed columns finds the next useful row.

**Theorem.** Let $Q(w)$ count the triples $(i,k,j)$ with $A_{ik}+B_{kj}-C_{ij}\le w$. With $\delta=0$, the deterministic cost is $O(g^2n^2+gQ(0))$, which is $O(g^2n^2)$ when optimal paths are unique. With integer error and band $b\ge4g(g+1)\delta$, fresh random cuts give expected $O(g^2n^2+gn^2\log n+gQ(4b))$. Returned values are exact in all cases.

A small factorization through arbitrary latent rows is a weaker hypothesis and is not covered. The `experimental` feature implements this search.

### 4. Conjectures and open problems

#### 4.1 The exponent

Is $\tau=2$? Open. By §3.1 it is equivalent to building a one-bit plan in $n^{2+o(1)}$ deterministic time on every input, and by §3.9 the low-multiplicity promise would already suffice for a randomized version.

#### 4.2 The one-third conjecture is false

**Former conjecture.** $Z_{1/3}\le n^2$ for every square tight tensor that arises from a min-plus product. For the triangles of a tripartite graph on $a$, $b$ and $d$ vertices the same statement reads $Z_{1/3}\le(abd)^{2/3}$.

It was equivalent to the fixed-anchor exponent of §3.4 being exactly $11/4$, and to the following graph question. For a distribution $\pi$ on anchors with $q_e$ the probability that triple $e$ is covered, $Z_{1/3}^{3/2}=\min_\pi\sum_eq_e^{-1/2}$ by Hölder and a first-order condition.

**Question G.** Does every bipartite graph $G\subseteq[a]\times[d]$ carry a single distribution $\pi$ on its edges such that for every induced subgraph $F$

```math
\sum_{ij\in F}Q_F(i,j)^{-1/2}\le ad,\qquad Q_F(i,j)=\sum_{rc\in F:\ ic,\,rj\in F}\pi_{rc}\ ?
```

The same $\pi$ must serve all row and column restrictions without renormalizing. $B(G)$ denotes the least achievable maximum of the left side, and $B_u(G)$ its value for uniform $\pi$.

**Answer: no.** [docs/one-third.md](docs/one-third.md) gives the proof. In outline:

- For a distribution $Q$ on a finite alphabet $A\times B\times D$, a quantity $\Phi(Q)$ is defined from entropies of $Q$ and one maximum-entropy problem. It vanishes at product distributions.
- **Lemma.** If $\Phi(Q)$ is positive, the triangle system whose vertices are words of length $n$ with the letter frequencies of $Q$, and whose edges are pairs of words with the pair frequencies of $Q$, has $Z_{1/3}$ above $(abd)^{2/3}$ for large $n$. The exponent $\log Z_{1/3}/\log(abd)$ tends to at least $2/3+\Phi(Q)/\bigl(3(H(Q_A)+H(Q_B)+H(Q_D))\bigr)$.
- **Certificate.** An explicit $Q_0$ with entries in multiples of $1/400$ on a $4\times2\times4$ alphabet has $\Phi(Q_0)\ge0.00898$. `tools/one_third_counterexample.py` proves this by weak duality in 50-digit arithmetic. The violation is certified from word length $n=14{,}800$, and the exponent tends to at least $2/3+0.00109$.

The example is a pair of complementary half graphs, one for each witness letter. Larger alphabets of the same shape give larger values, with a certified exponent of at least $2/3+0.0037$.

What survives:

- Every small triangle system satisfies the inequality. All systems with at most $3\times3\times3$, $3\times4\times3$ or $4\times2\times4$ indices were enumerated and solved numerically, and only complete systems reach equality.
- A single slice, or identical slices, satisfy it by the four-cycle argument. Four-cycle-free graphs pass Question G with uniform weights. §3.5 bounds the uniform-weight quantity for two spectral classes up to constant factors.
- Uniform weights and weights proportional to an inverse power of coverage fail on explicit families, as before.

By the reductions in the author's notes, which were read and not re-derived, some square tight tensor has $Z_{1/3}$ above $n^2$ and the fixed-anchor exponent at charge $n^{9/4}$ is strictly above $11/4$. Neither statement yields a bound for unrestricted multiplication.

#### 4.3 Further open questions

- **The cover exponent.** Find the worst-case fixed-anchor exponent at charge $n^{9/4}$, now known to be strictly above $11/4$ and at most $45/16$. A related question is the least $\eta$ with $Z_{1/3}\le(abd)^{2/3+\eta}$ for all triangle systems. The examples of §4.2 give $\eta\ge0.0037$.
- **A small counterexample.** The systems of §4.2 have astronomically many vertices. Find one that can be written down as a graph.
- **A program-free spectrum.** Remove the reference to programs in §3.2 while keeping the equality.
- **Pricing a change of presentation.** Find a computable certificate on the three input faces that bounds the cost of locating useful terms, and say how it behaves under products, composition, restriction, potentials and relabeling.
- **Rank reporting.** Enumerate all batch candidates ahead of the previous fronts in $O(n\log n)$ total after near-quadratic preprocessing, for all query orders at once. One cutoff per phase cannot do it: independent uniform rankings give $\Theta(n\log n)$ candidates and $\Theta(n\log^2n)$ probes.
- **Generators.** Remove the tie cost $Q(0)$ in §3.11, or replace the random cuts by deterministic ones.

### 5. Counterexamples worth knowing

| Tempting inference | What actually holds |
| --- | --- |
| Normalized four-cycle density is a monotone search cost | It can rise under restriction: keeping one triple of a full order-two tight tensor moves it from 1 to 1/32 |
| Small cases decide the one-third inequality | Every system up to $4\times2\times4$ satisfies it, yet it fails on type-class systems of word length 14,800 (§4.2) |
| A violation on some binary support refutes the one-third inequality | A four-by-four modular support violates it and is not a realizable tight tensor; the counterexample of §4.2 needed triangle systems |
| Asymptotic tensor rank accounts for finding tight terms | The filtered tensor can have the ordinary static exponent |
| Few incumbent changes mean an easy search | §3.6: two improvements suffice for full hardness |
| Many adjacent Monge violations make every algorithm slow | A two-group family has a fast tree and a faster split into three Monge rectangles |
| Circulation entropy detects every tight triangle | §3.3: two lifts agree on all circulation functionals |
| Near-unique witnesses or stable rank near one imply easy discovery | A padded block hides a hard residual |
| One shared graph or one global ordering suffices | A two-population construction forces $\Omega(n^3/\log n)$ work for the three searches tested |
| A bank of global price vectors handles correlated ranks | A line family forces $\Omega(n^2/r^2)$ probes for each of $r=n^{o(1)}$ prebuilt indexes, though a lower envelope solves it in linear time |

### 6. Related work

Online min-plus matrix-vector products and Viterbi: [Cairo, Farina and Rizzi](https://arxiv.org/abs/1512.00077); conditional limits: [Backurs and Tzamos](https://arxiv.org/abs/1607.04229). Totally monotone search: Aggarwal, Klawe, Moran, Shor and Wilber (SMAWK). Asymptotic spectra of tensors: [Christandl, Vrana and Zuiddam](https://arxiv.org/abs/1709.07851). Magnitude and distance algebras: [Leinster and Shulman](https://arxiv.org/abs/1711.00802). Fredman's trick and dominance: [Chan, Vassilevska Williams and Xu](https://arxiv.org/abs/2303.14572). Max-plus generators: [Butkovič, Schneider and Sergeev](https://arxiv.org/abs/math/0604454). Uniform spacings: [Biau and Devroye, Theorem 1.2](https://luc.devroye.org/Biau%2BDevroye-LecturesontheNearestNeighborMethod-2015.pdf#page=13).

## Machine-checked proofs

The [`lean/`](lean) folder is a Lean 4 project against Mathlib v4.37.0. Every theorem below compiles without `sorry` and depends only on the axioms `propext`, `Classical.choice` and `Quot.sound`.

| Statement | Lean theorem | File |
| --- | --- | --- |
| §2.1 A live source among the first $h+1$ strictly beats every live source outside the first four | `shortlist_beaten` | `Certificates.lean` |
| §2.1 Every live minimizer is among the first four | `shortlist_winner_listed`, `shortlist_winner_listed_add` | `Certificates.lean` |
| §2.3 The sources passing the box test are exactly the possible winners | `box_winners`, `box_winners_add` | `Certificates.lean` |
| §2.5 Dominance in two orders | `dominance`, `dominance_strict` | `Certificates.lean` |
| §3.1 Gap identity for the one-lap objective | `gap_identity` | `OneLapEntropy.lean` |
| §3.1 $\log_2Z$ is the maximum of the objective | `objective_isGreatest` | `OneLapEntropy.lean` |
| §3.5 Reciprocal completion inequality | `reciprocal_completion`, `reciprocal_completion_support` | `ReciprocalCompletion.lean` |
| §3.5 A symmetric idempotent $P$ with $PF=F$ and trace $\operatorname{rank}F$ exists | `exists_range_projector` | `ReciprocalCompletion.lean` |

How the formal statements are set up:

- **§2.1 and §2.3** take an abstract score map $f(\text{source score},\text{edge cost})$ and assume only that it is monotone. The `_add` versions specialize to exact addition in any linearly ordered commutative group. In §2.1 the sources of a column are indexed in ascending cost order.
- **§3.1** treats the requested pairs as a finite nonempty type and the slacks as real numbers. Terms with zero marginal contribute zero to the entropy.
- **§3.5** is for real matrices with nonnegative entries over finite index types.

Not formalized: the counterexample of §4.2, which rests on a numerical certificate; the distributional bounds (§2.2 and the expectation in §2.3), the convex displacement filter (§2.4), every running-time claim, the exponent equivalence of §3.1, and everything else in §3. The Lean proofs are about the mathematical statements. They do not verify the Rust code.

```sh
cd lean
lake exe cache get   # downloads prebuilt Mathlib, several GB
lake build
```

## Layout

| Path | Contents |
| --- | --- |
| `src/` | The library |
| `tests/`, `examples/`, `benches/` | Integration tests, four worked examples, a timing harness |
| `docs/search.md` | Proofs for §2 |
| `docs/kernels.md` | Costs, selection rules and correctness of each kernel |
| `docs/one-third.md` | Disproof of the one-third conjecture |
| `tools/check_bounds.py` | Exact finite checks of the §2 inequalities |
| `tools/one_third_counterexample.py` | Certificate for §4.2, standard library only |
| `lean/` | Lean 4 proofs of the statements listed above |

```sh
cargo test --all-features
cargo run --release --example plant_schedule
python3 tools/check_bounds.py
python3 tools/one_third_counterexample.py
```

## License

[MIT](LICENSE)
