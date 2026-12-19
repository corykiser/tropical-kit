"""Certificate that the one-third inequality fails (see docs/one-third.md).

Standard library only; 50-digit decimal arithmetic.  Run:  python3 tools/one_third_counterexample.py

Q0 is the probability distribution on {0..3} x {0,1} x {0..3} (row i, witness k, column j) with Q0[i][k][j] = N[i][k][j]/400.

  Phi(Q) = 3 H(Q) + H(Q_AD) - Hmax(Q) - 2 (H(Q_A) + H(Q_B) + H(Q_D)),

where Hmax(Q) is the largest entropy of a distribution Omega on (i, r, k, j, c) whose marginals satisfy
  (i,k,j) ~ Q,  (r,k) ~ Q_AB,  (k,c) ~ Q_BD,  (i,c) ~ Q_AD,  (r,j) ~ Q_AD,  (r,c) ~ Q_AD.

Part 1 proves Phi(Q0) > 0.008.  The upper bound on Hmax is weak duality and needs nothing from the numbers TH below,
which are just some potentials: for every feasible Omega and every W(x) = exp(s(x))/S, with s(x) the sum of the six
potentials at x and S = sum_x exp(s(x)),
  H(Omega) <= -E_Omega[log W] = log S - E_Omega[s] = log S - sum over the six constraints of <target marginal, potential>,
because E_Omega[s] depends on Omega only through the six constrained marginals.  Cells where a target marginal is zero
carry no mass in any feasible Omega and are left out of S.

Part 2 evaluates the resulting lower bound on log( Z / (abd)^(2/3) ) for the type-class triangle system of word
length n, using exact multinomial counts (docs/one-third.md, "Sharper count").
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction
from itertools import product
getcontext().prec = 50

DEN = 400
N = [[[0, 5, 0, 2], [27, 0, 34, 0]], [[0, 0, 0, 5], [22, 27, 39, 0]], [[5, 2, 2, 1], [0, 0, 40, 0]], [[0, 0, 0, 2], [39, 34, 74, 40]]]
TH = [[[[0.0, 14.247083, 0.0, 28.760208], [-7.240283, 0.0, -5.391354, 0.0]], [[0.0, 0.0, 0.0, 10.973397], [-6.541562, -7.831172, -4.350093, 0.0]], [[13.476258, 28.451196, 4.544193, 43.263511], [0.0, 0.0, -9.434777, 0.0]], [[0.0, 0.0, 0.0, -0.640798], [-5.85894, -7.491088, -3.599979, -9.802821]]], [[0.785798, -2.431692], [-29.434541, 1.54302], [26.70122, -10.837961], [-49.748752, 2.744507]], [[-33.652226, -1.471495, -51.319644, 32.106339], [-0.369373, -4.197027, 3.580979, -7.842454]], [[1.444967, -7.64693, -0.265258, -26.271116], [0.025304, 1.927136, -1.342397, -6.97557], [-4.941707, -23.434506, 4.439326, -41.759681], [-0.224681, 1.334626, -1.52489, 3.722408]], [[1.829833, -6.208048, -0.271502, -22.304243], [-0.780239, 1.230287, -2.539075, -6.412791], [-1.818935, -18.302319, 6.197034, -34.099863], [-0.547502, 1.120524, -2.238845, 4.093405]], [[2.584165, -4.472472, 0.091666, -21.008778], [0.498673, 3.145382, -1.651342, -5.172077], [-4.679915, -19.875885, 2.690523, -36.113731], [-0.502918, 1.801303, -2.58544, 3.720085]]]   # potentials for (i,k,j), (r,k), (k,c), (i,c), (r,j), (r,c)

A, B, Dd = 4, 2, 4
assert sum(N[i][k][j] for i in range(A) for k in range(B) for j in range(Dd)) == DEN

def frac(c): return Fraction(c, DEN)
Q   = {(i, k, j): frac(N[i][k][j]) for i in range(A) for k in range(B) for j in range(Dd)}
QAB = {(i, k): sum(Q[i, k, j] for j in range(Dd)) for i in range(A) for k in range(B)}
QBD = {(k, j): sum(Q[i, k, j] for i in range(A)) for k in range(B) for j in range(Dd)}
QAD = {(i, j): sum(Q[i, k, j] for k in range(B)) for i in range(A) for j in range(Dd)}
QA  = {i: sum(QAB[i, k] for k in range(B)) for i in range(A)}
QB  = {k: sum(QAB[i, k] for i in range(A)) for k in range(B)}
QD  = {j: sum(QBD[k, j] for k in range(B)) for j in range(Dd)}

def dec(fr): return D(fr.numerator) / D(fr.denominator)
def H(p): return -sum(dec(v) * dec(v).ln() for v in p.values() if v > 0)

target = 3*H(Q) + H(QAD) - 2*(H(QA) + H(QB) + H(QD))

t0 = lambda i, k, j: D(str(TH[0][i][k][j]))
t1 = lambda r, k: D(str(TH[1][r][k]))
t2 = lambda k, c: D(str(TH[2][k][c]))
t3 = lambda i, c: D(str(TH[3][i][c]))
t4 = lambda r, j: D(str(TH[4][r][j]))
t5 = lambda r, c: D(str(TH[5][r][c]))

S = D(0)
for i, r, k, j, c in product(range(A), range(A), range(B), range(Dd), range(Dd)):
    if Q[i, k, j] > 0 and QAB[r, k] > 0 and QBD[k, c] > 0 and QAD[i, c] > 0 and QAD[r, j] > 0 and QAD[r, c] > 0:
        S += (t0(i, k, j) + t1(r, k) + t2(k, c) + t3(i, c) + t4(r, j) + t5(r, c)).exp()
lin = (sum(dec(Q[i, k, j]) * t0(i, k, j) for (i, k, j) in Q if Q[i, k, j] > 0)
       + sum(dec(QAB[r, k]) * t1(r, k) for (r, k) in QAB if QAB[r, k] > 0)
       + sum(dec(QBD[k, c]) * t2(k, c) for (k, c) in QBD if QBD[k, c] > 0)
       + sum(dec(QAD[i, c]) * (t3(i, c) + t4(i, c) + t5(i, c)) for (i, c) in QAD if QAD[i, c] > 0))
upper = S.ln() - lin

print('3H(Q)+H(Q_AD)-2(H_A+H_B+H_D) =', +target.quantize(D('1e-20')))
print('upper bound on Hmax(Q0)      =', +upper.quantize(D('1e-20')))
print('Phi(Q0) >=', (target - upper).quantize(D('1e-12')))
sumH = H(QA) + H(QB) + H(QD)
print('H_A + H_B + H_D =', sumH.quantize(D('1e-10')), '  exponent gain eta = Phi/(3 sum H) >=', ((target - upper) / (3*sumH)).quantize(D('1e-8')))
assert target - upper > D('0.008')
print('OK: Phi(Q0) > 0.008 > 0')

# ---- Part 2: explicit word lengths ----------------------------------------------------------------------------
# For words of length n (a multiple of 400):
#   weighted triangles  = n! / prod (n Q0[i,k,j])!          (exact)
#   rows, witnesses, columns = multinomial counts            (exact)
#   max cover M        <= exp(n (upper - H(Q0_AD)))          (docs/one-third.md)
# so  log Z - (2/3) log(abd) >= log(#triangles) - (n/3)(upper - H_AD) - (2/3)(log a + log b + log d).
from math import lgamma

def log_multinomial(n, probs):
    return lgamma(n + 1) - sum(lgamma(float(n * p) + 1) for p in probs if p > 0)

def log_ratio(n):
    assert n % DEN == 0
    rate = float(upper - H(QAD)) / 3
    return (log_multinomial(n, Q.values()) - n * rate
            - (2 / 3) * (log_multinomial(n, QA.values()) + log_multinomial(n, QB.values()) + log_multinomial(n, QD.values())))

first = next(n for n in range(DEN, 10**6, DEN) if log_ratio(n) > 0)
print('first word length (multiple of 400) with a certified violation: n =', first)
for n in (first, 40000, 10**6):
    print('n = %7d   log( Z / (abd)^(2/3) ) >= %.1f' % (n, log_ratio(n)))
