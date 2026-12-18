# Exact bounds for tropical transitions

For a fixed table, repeated min-plus matrix-vector multiplication is the transition step of Viterbi decoding. [Cairo, Farina and Rizzi](https://arxiv.org/abs/1512.00077) study this online formulation. [Backurs and Tzamos](https://arxiv.org/abs/1607.04229) give conditional limits for general Viterbi improvements. The analysis here concerns a narrower, observable property of the costs. It bounds the work for returning one least-index winner per destination. Reporting all competitive pairs or handling unbounded offsets requires a separate analysis.

## When four incoming edges suffice

Normalize the objective to minimum. Let there be $m$ sources and $n$ destinations. In a fixed column let $b_1, b_2, \ldots$ be the finite edge costs in ascending order, breaking ties by source ID. Retain the first four costs and IDs, plus the fifth cost as a lower bound on the rest. A row-major insertion pass costs $O(mn)$ time. The extra storage beyond the original table and the row minima is $O(n)$.

For a query, let $l$ be the least finite source score and $u$ the greatest. An empty live set has no winners. Otherwise the lower bound for each unlisted path is $l+b_5$. If the best live listed score is **strictly smaller**, it wins along with its least attaining source. If the list is complete there is nothing left to check. The implementation can finish after the first listed edge using $b_2$ in place of $b_5$.

Strictness matters. With edges $[1,0,0,0,0]$ and source scores $[0,1,1,1,1]$, the four retained sources all cost one. Source zero also costs one and wins the tie even though its edge was omitted.

After searching the four entries, scan uncertain columns directly. If the number exceeds $2+\lfloor n/128\rfloor$, discard the tentative results and switch to row bounds for the entire vector. This limits the cost of widely scattered table accesses.

## One condition covers all queries in a range

Suppose the base table is finite, $m\ge5$, and sums are exact. Allow any $h\lt 4$ sources to be disabled and any live scores with $u-l\le R$. A column is settled for **every** such query if

$$b_5-b_{h+1}>R.$$

At least one of the first $h+1$ entries is live. Its score is at most $u+b_{h+1}$, which is strictly below the lower bound $l+b_5$. This argument holds simultaneously over choices of disabled sources, ties, and query order, including queries selected after seeing the table. For floating-point weights use the sufficient condition $\operatorname{fl}(u+b_{h+1})\lt \operatorname{fl}(l+b_5)$ with each addition rounded once. A rounded subtraction can lose the strict inequality.

Let $H_R$ count columns failing the gap condition for this $h$. The query takes

$$O(m+n+m H_R).$$

Each unresolved column costs at most $O(m)$. On a full fallback, $n\lt 128H_R$, so the same expression pays for the whole scan. Missing edges are supported by the implementation. The gap count above assumes a finite base table. Temporary edits add the ordinary repair cost.

## A distributional bound that includes ties

Assume the $m$ costs within each column are independent draws from a common distribution for that column. Different columns may have different distributions and may depend on each other. Let $\rho$ be an upper bound across columns on the probability of **any closed interval of width $R$**, including its endpoint masses. Put $d=4-h$. Then

$$\mathbb E H_R \le n\Pr\{\operatorname{Bin}(m,\rho)\ge d\}
\le n\min\{1,\tbinom{m}{d}\rho^d\}.$$

To see this, generate a column by applying its inverse distribution function to $m$ independent uniform samples. If its gap is at most $R$, the ordered uniforms at positions $h+1$ and 5 lie in a preimage interval of length at most $\rho$. Ties can rearrange the IDs within a mass point, while the ordered values and gap are unchanged.

The gap between these two uniforms sums $d$ adjacent spacings. The spacings, including the boundary intervals, are exchangeable by the uniform-simplex law in [Biau and Devroye, Theorem 1.2](https://luc.devroye.org/Biau%2BDevroye-LecturesontheNearestNeighborMethod-2015.pdf#page=13). Hence the gap has the same distribution as the $d$-th smallest uniform. It is at most $\rho$ precisely when at least $d$ uniforms fall in $[0,\rho]$. A union bound over sets of $d$ positions gives the last inequality. Sum over columns by linearity of expectation.

Consequently, for $\rho=O(m^{-1-1/d})$, the expected maximum query work over this entire class is $O(m+n)$ after preprocessing. This is an expectation over the draw of the table. At larger interval mass the estimate can be weak. For example, with a constant column all gaps vanish, and a fixed-width list can force the full fallback. The result gives no improvement to the unrestricted worst case.

## Which edges could win anywhere in a batch?

The batch routine in `src/columns.rs` uses a different certificate. It works with an entire range for each source and needs no sorted lists. Take $q$ finite queries and form the intervals $[l_k,u_k]$ of observed scores at each source $k$. Their Cartesian product contains every query, and may include unobserved combinations. Fix a destination $j$, suppress $j$ in the notation, and write $b_k$ for the cost from source $k$. In this section the subscript is the source ID.

Define the common upper bound and the set of eligible sources by

$$U=\min_h (u_h+b_h),\qquad S=\{k : l_k+b_k\le U\}.$$

**Claim.** $S$ is exactly the union of all minimizing sources, including ties, over all vectors in the box.

For any query the minimum is at most $U$, so a source outside $S$ cannot win. Conversely, for a source $k\in S$, choose its own lower endpoint and every other upper endpoint. Its score is at most $U$ and all other scores are at least $U$. This proves both inclusions. With lexicographic comparisons, the same argument shows that the set of possible **least-index** winners is exactly

$$\{k : (l_k+b_k,k)\le_{\rm lex}\min_h (u_h+b_h,h)\}.$$

The implementation keeps the inclusive score test and visits the eligible sources in ascending ID order. It preserves the first winner on equality. Both facts about possible winners hold for rounded floating-point addition when each endpoint sum is rounded in the working precision. The proof needs monotonicity in each argument and finite sums. It does not subtract nearly equal floats.

Transposing the queries costs $O(qm)$. Building and checking all column bounds takes $O(mn)$, and writing scores and witnesses takes $O(qn)$. For the set $S_j$ at column $j$ the kernel evaluates a whole strip of $q$ scores per eligible edge. Its total cost per panel is

$$O(qm+mn+qn+q\sum_j |S_j|).$$

This charges for reading the entire base matrix, including the edges rejected by the bounds. The scratch space is $O(qm+q+m+n)$. The batch driver limits $q$ to 512 per worker. The formula describes one panel. Splitting a larger batch repeats the $mn$ term.

### A bound that allows different edge distributions

Consider exact addition and a fixed box chosen independently of the costs. Its largest interval width is $R$. Within each column assume independent costs, with arbitrary source-specific distributions. Dependence between columns is allowed. Let $\rho$ bound the probability mass of every closed interval of width $R$ for every cost. Then for one destination and $1\le t\lt m$,

$$\mathbb E|S|\le 1+m\rho,\qquad
\Pr(|S|\ge 1+t)\le \min(1,\tbinom mt\rho^t).$$

Set $a_k=l_k+b_k$, and designate the least-index minimizer of $a$ as the first source. This source belongs to $S$. For any set $I$ of $t$ additional eligible sources excluding the first, let $M=\min_{h\notin I}a_h$. We have

$$M\le a_k\le U\le M+R\qquad(k\in I).$$

The first inequality uses that a minimizer remains outside $I$. For the last inequality, use the upper endpoint of that minimizer. For a **fixed** set $I$, condition only on the costs outside it. The event that all of $I$ are additional eligible sources implies that all of their $a_k$ fall in the now fixed interval $[M,M+R]$. Its conditional probability is at most $\rho^t$ by independence and translation. Summing over $t$-subsets proves the tail bound. Summing the single-source probabilities for being an additional source gives the expectation.

Thus the expected panel work is $O(qm+mn+qn(1+m\rho))$. Every sub-box has a subset of the eligible sources, so the same bound covers a batch of queries selected after observing the matrix if all remain inside the fixed box. This includes arbitrary correlations between queries. A fixed enclosing box is essential to this argument. The deterministic certificate remains valid for ranges measured directly on any batch. When all costs tie, the inclusive test may visit every edge.

## Why the convex displacement filter works

For the ordered kernel write the cost as $x_k+D(j-k)$, where $D$ has nondecreasing first differences. Partition adjacent sources into groups of 16. For a source $k$ in an interior group, choose a least-score live source $p$ in the preceding group and $q$ in the following group. If either is absent, keep $k$.

For $j\le k$ the difference $D(j-p)-D(j-k)$ is at most $D(k-p)-D(0)$ by convexity. The latter displacement $k-p$ is between 1 and 31, so the upper bound is at most $\max(D(0),D(31))-D(0)$. Similarly $q$ covers $j\ge k$ with $D(-31)$ replacing $D(31)$. Thus we may discard $k$ whenever

$$x_k+D(0)>
\max\left(x_p+\max(D(0),D(31)),\ x_q+\max(D(0),D(-31))\right).$$

The program compares actual sums, avoiding the subtraction. Each discarded source strictly loses at every column, even if its two competitors are themselves later discarded. This comparison uses only displacements present in the table. Short tables use ordinary SMAWK.

When few rows survive, the search first computes winners every 16th column. Monotonicity brackets the winners of each intervening block between consecutive sampled winners. Scan the bracket and evaluate the block together. The brackets overlap only at endpoints, so this adds $O(m+n)$ work for constant block width. The final partial block is checked through the last surviving row.

## Reproduce the small checks

Run `python3 tools/check_bounds.py` from the source checkout. The script checks 244,944 labelled column-query combinations, 192 discrete gap inequalities, 11,664 query boxes, 108 panel expectation and tail inequalities, and 82,225 convex displacement comparisons. Probability checks use exact rational arithmetic. The library's `tests/lanes.rs` and `tests/structured.rs` compare executed kernels to direct answers, including disabled sources, irregular dimensions, rounding and edits. The checks supplement the arguments above.
