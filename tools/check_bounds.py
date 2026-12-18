"""Small exact checks for the column and displacement certificates in docs/search.md."""

from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb, factorial
from collections import Counter


def column_checks():
    # Exhaust labelled columns and adversarial vectors, including holes.
    m, keep = 5, 4
    checked = certified = 0
    for b in product(range(3), repeat=m):
        order = sorted(range(m), key=lambda k: (b[k], k))
        for x in product((None, 0, 1, 2), repeat=m):
            live = [k for k in order if x[k] is not None]
            holes = m - len(live)
            if holes >= keep:
                continue
            checked += 1
            lo, hi = min(x[k] for k in live), max(x[k] for k in live)
            prefix = min((b[k] + x[k], k) for k in order[:keep] if x[k] is not None)
            full = min((b[k] + x[k], k) for k in live)
            if b[order[keep]] - b[order[holes]] > hi - lo:
                assert prefix[0] < lo + b[order[keep]]
            if prefix[0] < lo + b[order[keep]]:
                assert prefix == full
                certified += 1
    # Strictness is essential. The omitted source can win a score tie.
    assert min((b + x, k) for k, (b, x) in enumerate([(1, 0)] + [(0, 1)] * 4)) == (1, 0)
    return checked, certified


def mass_checks():
    # Enumerate sorted samples with multinomial multiplicity using exact
    # rational probabilities. Check both grid and atomic distributions.
    checks = 0
    for weights in [(1, 1, 1, 1, 1, 1), (2, 1, 4, 0, 1), (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)]:
        for m in range(5, 9):
            mass = Counter()
            for sample in combinations_with_replacement(range(len(weights)), m):
                count = factorial(m)
                for v, occurrences in Counter(sample).items():
                    count = count // factorial(occurrences) * weights[v] ** occurrences
                for h in range(4):
                    mass[h, sample[4] - sample[h]] += count
            for width in range(4):
                rho = Fraction(max(sum(weights[i:i + width + 1])
                                   for i in range(len(weights))), sum(weights))
                for h in range(4):
                    d = 4 - h
                    bad = Fraction(sum(mass[h, gap] for gap in range(width + 1)),
                                   sum(weights) ** m)
                    tail = sum(comb(m, r) * rho ** r * (1 - rho) ** (m - r)
                               for r in range(d, m + 1))
                    assert bad <= tail <= comb(m, d) * rho ** d
                    checks += 1
    return checks


def panel_checks():
    # Exact characterization for possible winners, then for the least ID.
    # Include binary64 columns whose distinct costs round to equal sums.
    boxes = list(combinations_with_replacement(range(3), 2))
    checked = 0
    for support in ((-1, 0, 1), (-(2.0**55), 2.0**54, 2.0**55)):
        for b, box in product(product(support, repeat=3), product(boxes, repeat=3)):
            ceiling = min((hi + b[k], k) for k, (_, hi) in enumerate(box))
            eligible = {k for k, (lo, _) in enumerate(box) if lo + b[k] <= ceiling[0]}
            first = {k for k, (lo, _) in enumerate(box) if (lo + b[k], k) <= ceiling}
            ties, winners = set(), set()
            for x in product(*(range(lo, hi + 1) for lo, hi in box)):
                scores = [u + v for u, v in zip(x, b)]
                best = min(scores)
                winners.add(scores.index(best))
                ties.update(k for k, v in enumerate(scores) if v == best)
            assert eligible == ties and first == winners
            checked += 1
    return checked


def panel_mass_checks():
    from math import prod

    # Unequal, atomic distributions and non-identical query intervals.
    checks = 0
    for m in (4, 5):
        for base in ((1, 1, 1, 1, 1, 1), (1, 3, 2, 0, 2, 1)):
            laws = [base[k:] + base[:k] for k in range(m)]
            denominator = prod(sum(law) for law in laws)
            for width in (0, 1, 2):
                rho = max(Fraction(sum(law[i:i+width+1]), sum(law))
                          for law in laws for i in range(len(law)))
                for common in (True, False):
                    lo = [0 if common else k % 3 - 1 for k in range(m)]
                    hi = [v + (width if common else k % (width + 1)) for k, v in enumerate(lo)]
                    counts = Counter()
                    for b in product(range(len(base)), repeat=m):
                        ceiling = min(v + d for v, d in zip(hi, b))
                        s = sum(v + d <= ceiling for v, d in zip(lo, b))
                        counts[s] += prod(law[d] for law, d in zip(laws, b))
                    assert sum(counts.values()) == denominator
                    assert Fraction(sum(s * v for s, v in counts.items()), denominator) <= 1 + m*rho
                    checks += 1
                    for t in range(1, m):
                        tail = Fraction(sum(v for s, v in counts.items() if s > t), denominator)
                        assert tail <= comb(m, t) * rho**t
                        checks += 1
    return checks


def displacement_checks():
    # Two-source dominance in both directions over every legal destination.
    checked = 0
    m, n = 6, 5
    for slopes in combinations_with_replacement(range(-2, 3), m + n - 2):
        costs = [0]
        for diff in slopes:
            costs.append(costs[-1] + diff)
        mid = m - 1
        for k, j in product(range(m), range(n)):
            for r in range(m):
                if (r < k and j <= k) or (r > k and j >= k):
                    if mid + k - r >= len(costs):
                        continue
                    assert (costs[mid + j - r] - costs[mid + j - k]
                            <= costs[mid + k - r] - costs[mid])
                    checked += 1
    return checked


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertion checks are enabled.")
    print("Labelled columns and queries, certified cases", *column_checks())
    print("Exact discrete probability inequalities", mass_checks())
    print("Query boxes and possible winners", panel_checks())
    print("Exact panel expectation and tail inequalities", panel_mass_checks())
    print("Convex displacement comparisons", displacement_checks())
