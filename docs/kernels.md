# Kernel guide

Each row of an m × n transition table is a source and each column is a destination. A query consumes m source scores and produces n destination scores. Min-plus chooses the lexicographically smallest pair of score and source ID. Max-plus negates valid inputs and restores the score sign on exit. Source IDs keep their original ordering.

## Costs

The table covers one unedited query. E counts finite edges after resolving parallel edges. D counts entries that differ from the worst value of their row. Scratch space is O(m+n) per worker in addition to the index and output. Batch processing has a larger constant because it groups queries.

| Plan | Setup | Per vector | Index storage |
| --- | --- | --- | --- |
| Dense | O(mn) | O(mn) | O(mn) |
| Sparse from edges | O(E₀ log E₀ + m + n) for E₀ supplied edges | O(m+n+E) | O(m+n+E) |
| Exceptions | O(mn) | O(m+n+D) | O(m+D) |
| Bounded | O(mn) | O(mn) worst case | O(mn) |
| Shortlist | O(mn) | O(m+n+mH) for H uncertain columns | O(mn) |
| Monge from a table | O(mn) | O(m+n) | O(mn), or O(m+n) with constant diagonals |
| Toeplitz from diagonals | O(m+n) | O(m+n) | O(m+n) |
| Supplied factors of width r | O((m+n)r) | O((m+n)r) | O((m+n)r) |
| Rank, m = n | O(n² log n) | O(n²) worst case | O(n²) |

### Automatic selection

After validation and counting finite entries, `Plan::new` uses these rules in order.

1. At up to 15% density it builds a sparse plan.
2. On finite integer tables with both dimensions at least 16 it checks the Monge inequalities. A passing matrix uses an ordered plan.
3. On other finite tables of at least 48 × 48, a sample of equal adjacent pairs can trigger a check for repeated row defaults. The exceptions index is accepted only if the full count of exceptions is at most one fifth of the cells.
4. At 64 × 64 or larger, all-finite integer tables and floating-point tables use row bounds. Floats may contain missing edges.
5. Remaining tables use dense evaluation.

These cutoffs are performance heuristics. The implementation verifies every structural condition used for correctness. A dense input requires O(mn) setup even when converted to a smaller index. `Plan::method` reports the selected method. Use `Plan::with_method` to run a particular method, including shortlist or rank.

## Dense arithmetic and one-shot products

A source-order scan replaces the winner only on strict improvement. Dense kernels process rows or strips of destinations together and use equal-width lanes for scores and intermediate source IDs. The batch API validates incoming vectors. With more than one worker, the caller handles the first group of whole queries and launches scoped threads for the rest. Every query retains its original tie ordering.

For `i64` tables, dense and bounded plans pack normalized integer weights into four bytes when every finite weight lies in [−2³¹, 2³¹−2]. The remaining high value represents a missing edge. The table extrema and zero give an interval of source costs that keeps every sum inside the packed range. Queries outside it widen the operands before addition. A packed bounded plan uses a full search in that case. The optional `i32` score type reserves both signs of its maximum magnitude and has its own symmetric finite range.

Validation computes extrema in parallel lanes. Float bits are mapped to ordered signed integer keys with NaNs outside the interval between the infinities. A second validation pass handles missing or invalid values. Floating-point addition stays in the input precision, including in the pruning tests. Integer-only structure checks avoid identities that could fail under rounding. A query can fail the conservative range check even if all winning sums would fit. Emissions are checked separately on actual reachable scores.

`Matrix::product` and `Matrix::product_scores` borrow both inputs. For at most four query rows, a fast check certifies that every input magnitude is at most half the type maximum. This suffices for every pair sum to stay finite and clear of the integer sentinels. Other inputs go through the ordinary plan checks, including missing values and wide sums.

## Sparse traversal and repeated values

The sparse constructor retains the best parallel edge at each coordinate. A general graph has incoming and outgoing compressed lists. A fully live query reduces incoming arcs in source order. With disabled sources, the outgoing traversal skips their entire lists. An edgeless graph is valid.

Some sparse integer graphs consist of small complete bipartite blocks. If each nonempty source row reaches one contiguous interval of at most 32 destinations, and these intervals are identical or disjoint, the builder can group equal intervals into compact dense tables. It verifies every interval. A small reduction returns local winners, which map back to the ordered original source IDs. The implementation widens whenever the narrow sum check fails.

For `Method::Exceptions` let d[k] be the largest normalized edge in row k, possibly missing. Using d[k] everywhere first gives the common upper bound minₖ(x[k]+d[k]). Replace the synthetic edges by checking all exceptional entries. Every omitted edge equals its default. If a source attaining the shared bound has an exception at a destination, the actual edge can only improve its result or tie it. The search also checks equality against the same source to retain its actual rounded value. A row is skipped only when its minimum possible cost strictly exceeds the shared bound. This representation is useful for smoothed count tables where many successors have the same probability.

## Temporary edits

A step with e edits sorts them by destination and source in O(e log e). Duplicate coordinates are an error. After the base query, a losing edge can matter only if its replacement improves the answer, including by winning a tie. If the old winner still offers its original score or better, testing the replacements suffices. If it worsens or disappears, repair scans the untouched incoming edges and then the replacements.

Beyond O(e) list processing, a rescanned column costs O(m) for ordinary dense, ordered, rank or shortlist tables. Supplied factors require O(mr). General sparse tables visit their incoming arcs, and compact blocks also locate the block by binary search. For exceptions, each row uses binary search in its sorted list of changed entries, giving O(m log(n+1)) worst case per rescanned column. The base range guard runs before repair. Edits never modify a shared plan.

## Row and column bounds

For a live source k with at least one edge, the lower bound L[k] is its source score plus its least outgoing cost. The search evaluates a pilot set with L[k] at or below a cutoff. It estimates that cutoff from the interval between the smallest and second-largest bounds, ignoring a single expensive outlier. The usual fraction of this interval is about 3/√m. A poor estimate can increase work without changing the answer.

The largest tentative destination score U is an upper bound on every destination optimum. A row with L[k] > U cannot help. A missing destination leaves U infinite. If a few destinations still exceed the cutoff, later rows need visit only those destinations. Late offers compare source IDs on equality. For s pilot rows and r surviving later rows that visit c destinations each, this takes O(m+n+sn+rc). A tiled full scan can be preferable when most rows survive.

For batches, each worker processes at most 512 queries together and can choose one of three additional paths.

- With tightly grouped offsets, a temporary best edge and runner-up bound often certify a destination immediately. Ambiguous destinations get a direct scan. Too many ambiguities trigger a fresh evaluation of the whole panel.
- For a wider band of offsets, the kernel transposes the query panel and computes a common upper bound per destination from the greatest score for each source. It skips an edge only if even the smallest query score for that source would lose. This can eliminate the same edge for a whole batch.
- For finite panels of suitable width, the first query suggests a shared cutoff. Every query independently collects all sources with L[k] at or below it. For more than 256 sources the interval fraction is about 4/√m to reduce scattered rescans. An output at or below the cutoff is final. Higher outputs are rescanned against all sources. When too many need repair, the full strip is recomputed in source order. Unaligned or wider tables can use the ordinary row traversal.

## Four-edge shortlist

`Method::Shortlist` keeps the four best incoming edges for each destination and the fifth cost as a lower bound on the rest. The least live source score plus that fifth cost bounds every unlisted candidate. A strict win suffices, and ties require further checking. A shorter certificate uses the first two entries when possible. If H columns would still be uncertain after four edges, their rescans cost O(mH). The method falls back to bounded search after more than 2 + ⌊n/128⌋ uncertain columns. Then n < 128H and even a full scan satisfies the stated bound. The original matrix remains available for rescans and edits.

The [search note](search.md) proves these column certificates, derives expected work under explicit distributional assumptions and explains the convex displacement filter below.

## Ordered states

For normalized integer costs, verify every adjacent inequality

```text
B[i,j] + B[i+1,j+1] ≤ B[i,j+1] + B[i+1,j]
```

The comparison uses signed 128-bit intermediates. Summing adjacent inequalities gives the inequality for every rectangle. Adding a source score cancels on the two sides, and deleting disabled rows preserves the property. Hence optimal source indices are nondecreasing across destinations in every submatrix. SMAWK reduces the candidate list, recursively solves alternating destinations, and fills each gap between the neighboring winners. It keeps the earlier candidate on equality. Candidate reduction and interpolation cost linear work at each geometrically shrinking level.

For a Toeplitz matrix, all entries on one diagonal coincide and B[k,j] = d[m−1−k+j]. Convexity of d is exactly the adjacent inequality when both dimensions exceed one. The direct diagonal constructor requires that convexity even for one-dimensional shapes. In max mode the input must be concave. The explicit Monge constructor detects constant diagonals and compresses them after verification.

For larger convex displacement tables, two neighboring groups can rule out a source before the ordered search. When few sources remain, SMAWK finds winners at the ends of 16-column blocks. Nondecreasing winners then bracket all intermediate answers. This preserves the O(m+n) bound.

## Known factors

For B[k,j] = min_h (U[k,h] + V[h,j]), first minimize x[k] + U[k,h] for each component h. Propagate the winning **original source** through V. Comparing the original sources at the second reduction preserves ties even if two components are permuted. The first reduction uses 128-bit keys. The final score is evaluated as x[k] + (U[k,h] + V[h,j]) after checking all reachable component extrema. The conservative guard covers even paths that would lose the minimum. Supplying factors avoids constructing B. Discovering factors from an arbitrary table is outside this API.

## Rank search and pricing

Each finite integer column is sorted by (B[k,j] − p[k], k). Queries use the order (x[k] + p[k], k). The offsets cancel in the true score, which is always calculated from original weights. Zero prices require no fitting. Explicit prices use the caller's objective. Quantile pricing alternates order statistics on disjoint row and column panels to estimate hidden offsets. Pricing affects the number of candidates examined.

The index caches each column's cheapest edge and the second reduced cost. A live first edge is certified if its score beats the minimum live adjusted source plus the second reduced cost. A short, budgeted scan tries unresolved columns before building the full source order. Equal bounds stay open.

In the full search, double the processed source prefix at each phase. A later source behind the best processed column rank cannot win, because an earlier source is at least as good in both orders. Rank ties use the same source order in both lists. The algorithm partitions work between shallow inverse lists and deep column scans by binary searching the crossing of their estimated costs. It preserves the pre-phase frontier for deep scans, since a deep source may precede a shallow offer in query order. A strict lower bound can close a destination altogether.

Rank records use 16-bit indices up to 65,535 states and 32-bit indices thereafter. Including the original weights, the dominant storage is approximately 16 or 24 bytes per cell, respectively. Setup scratch and linear arrays are extra. Rank search has no general subquadratic guarantee.

## Decoding and tuning

For L frames the online decoder stores L × n predecessor indices of four bytes each. Each successful frame updates the scores and appends its parents. An invalid edit, shape error or overflow leaves both unchanged. A missing emission blocks the arrival. The initial vector supplies time zero, so an observation already made at that time belongs in the initial scores.

Checkpointed decoding retains one score vector per block of K frames and replays one block at a time in reverse block order. The same transition and tie rules reproduce the original decisions. Beyond input and output, its storage is O(n(K + L/K)) for 1 ≤ K ≤ L. Forward evaluation alone uses O(n) space.

The tuner times dense, the automatically selected method, bounded, shortlist and optionally rank. It skips duplicate resolved methods and validates scores and witnesses against dense evaluation on the supplied samples. It estimates setup plus the expected number of queries times median warm latency over five sample passes. It does not charge the calibration itself to that projection. Use a separate validation set and sample a representative workload.

## Experimental generator search

Enable with `--features experimental`. The module accepts two finite square integer matrices. For one selected output row v, it derives lower bounds p[i] + v[j] from the minimum residuals on the two factors. A path within the search band certifies that every optimal path for the same cell must also be in that band. The search enumerates all such candidates, including equal winners. Selecting a still-uncovered row repairs a round that made no progress. The work cap is checked only between rounds. It can trigger direct completion of the remaining cells. Ties can make this substantially more expensive than a dense product.
