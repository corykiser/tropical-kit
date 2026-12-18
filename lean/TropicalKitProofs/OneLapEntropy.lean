module

public import Mathlib

/-!
The one-lap entropy identity (README §3.1, Proposition).

Outputs `o : O` stand for the requested pairs `(i, j)` and `k : K` for the middle
index. `D o k` is the slack of the path through `k`, and `d o` its minimum. A plan
is a probability distribution `π` on pairs `(o, k)`. With base-two logarithms,

  F(π) = H(x) - E_π D,   Z = ∑ₒ 2^(-d o),   x o = ∑ₖ π o k,

the gap `log₂ Z - F(π)` is a relative entropy plus the expected excess slack, so
`F(π) ≤ log₂ Z`, with equality for the Gibbs plan on cheapest paths.
-/

@[expose] public section

open Finset Real

namespace TropicalKit

variable {O K : Type*} [Fintype O] [Fintype K] [Nonempty O] [Nonempty K]

/-- Least slack at an output. -/
noncomputable def minSlack (D : O → K → ℝ) (o : O) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (D o)

/-- The mass of distinct outputs, `Z = ∑ₒ 2^(-d o)`. -/
noncomputable def outputMass (D : O → K → ℝ) : ℝ :=
  ∑ o, (2 : ℝ) ^ (-minSlack D o)

/-- Output marginal of a plan. -/
def marginal (p : O → K → ℝ) (o : O) : ℝ := ∑ k, p o k

/-- The objective: entropy of the output marginal minus expected slack. -/
noncomputable def objective (D : O → K → ℝ) (p : O → K → ℝ) : ℝ :=
  -(∑ o, marginal p o * logb 2 (marginal p o)) - ∑ o, ∑ k, p o k * D o k

/-- The optimal output distribution, proportional to `2^(-d o)`. -/
noncomputable def gibbs (D : O → K → ℝ) (o : O) : ℝ :=
  (2 : ℝ) ^ (-minSlack D o) / outputMass D

/-- Relative entropy in bits of a marginal `x` from the Gibbs distribution. -/
noncomputable def klGibbs (D : O → K → ℝ) (x : O → ℝ) : ℝ :=
  ∑ o, x o * logb 2 (x o / gibbs D o)

theorem outputMass_pos (D : O → K → ℝ) : 0 < outputMass D :=
  Finset.sum_pos (fun _ _ => Real.rpow_pos_of_pos two_pos _) Finset.univ_nonempty

theorem gibbs_pos (D : O → K → ℝ) (o : O) : 0 < gibbs D o :=
  div_pos (Real.rpow_pos_of_pos two_pos _) (outputMass_pos D)

theorem gibbs_sum (D : O → K → ℝ) : ∑ o, gibbs D o = 1 := by
  unfold gibbs
  rw [← Finset.sum_div]
  exact div_self (outputMass_pos D).ne'

omit [Fintype O] [Nonempty O] in
theorem minSlack_le (D : O → K → ℝ) (o : O) (k : K) : minSlack D o ≤ D o k :=
  Finset.inf'_le _ (Finset.mem_univ k)

/-- **Gap identity.** `log₂ Z - F(p) = KL(x ‖ x*) + E_p (D - d)`. -/
theorem gap_identity (D : O → K → ℝ) (p : O → K → ℝ) (hsum : ∑ o, ∑ k, p o k = 1) :
    logb 2 (outputMass D) - objective D p
      = klGibbs D (marginal p) + ∑ o, ∑ k, p o k * (D o k - minSlack D o) := by
  have hZ := outputMass_pos D
  have key : ∀ o, marginal p o * logb 2 (marginal p o / gibbs D o)
      = marginal p o * logb 2 (marginal p o) + marginal p o * minSlack D o
        + marginal p o * logb 2 (outputMass D) := by
    intro o
    by_cases h : marginal p o = 0
    · simp [h]
    · rw [Real.logb_div h (gibbs_pos D o).ne']
      unfold gibbs
      rw [Real.logb_div (Real.rpow_pos_of_pos two_pos _).ne' hZ.ne',
        Real.logb_rpow two_pos (by norm_num)]
      ring
  have hA : ∑ o, marginal p o * logb 2 (outputMass D) = logb 2 (outputMass D) := by
    rw [← Finset.sum_mul]
    have : ∑ o, marginal p o = 1 := hsum
    rw [this, one_mul]
  have hB : ∑ o, ∑ k, p o k * (D o k - minSlack D o)
      = (∑ o, ∑ k, p o k * D o k) - ∑ o, marginal p o * minSlack D o := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun o _ => ?_
    unfold marginal
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  unfold klGibbs objective
  simp only [key, Finset.sum_add_distrib]
  rw [hA, hB]
  ring

omit [Nonempty O] in
/-- **Gibbs' inequality** for a nonnegative `x` summing to one against a positive
`y` summing to one. -/
theorem kl_nonneg (x y : O → ℝ) (hx : ∀ o, 0 ≤ x o) (hy : ∀ o, 0 < y o)
    (hxs : ∑ o, x o = 1) (hys : ∑ o, y o = 1) :
    0 ≤ ∑ o, x o * logb 2 (x o / y o) := by
  have hterm : ∀ o, x o - y o ≤ x o * Real.log (x o / y o) := by
    intro o
    rcases (hx o).eq_or_lt with h | h
    · rw [← h]
      simpa using (hy o).le
    · have hpos : 0 < x o / y o := div_pos h (hy o)
      have hlog := Real.one_sub_inv_le_log_of_pos hpos
      have hmul := mul_le_mul_of_nonneg_left hlog h.le
      have e : x o * (1 - (x o / y o)⁻¹) = x o - y o := by
        field_simp
      rwa [e] at hmul
  have hnat : 0 ≤ ∑ o, x o * Real.log (x o / y o) := by
    have h := Finset.sum_le_sum fun o (_ : o ∈ Finset.univ) => hterm o
    rw [Finset.sum_sub_distrib, hxs, hys, sub_self] at h
    exact h
  have hlog2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have e : ∑ o, x o * logb 2 (x o / y o) = (∑ o, x o * Real.log (x o / y o)) / Real.log 2 := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun o _ => ?_
    rw [Real.logb, mul_div_assoc]
  rw [e]
  exact div_nonneg hnat hlog2.le

/-- **Upper bound.** Every plan has `F(p) ≤ log₂ Z`. -/
theorem objective_le (D : O → K → ℝ) (p : O → K → ℝ) (hp0 : ∀ o k, 0 ≤ p o k)
    (hsum : ∑ o, ∑ k, p o k = 1) : objective D p ≤ logb 2 (outputMass D) := by
  have hgap := gap_identity D p hsum
  have hkl : 0 ≤ klGibbs D (marginal p) :=
    kl_nonneg (marginal p) (gibbs D) (fun o => Finset.sum_nonneg fun k _ => hp0 o k)
      (gibbs_pos D) hsum (gibbs_sum D)
  have hex : 0 ≤ ∑ o, ∑ k, p o k * (D o k - minSlack D o) :=
    Finset.sum_nonneg fun o _ => Finset.sum_nonneg fun k _ =>
      mul_nonneg (hp0 o k) (sub_nonneg.2 (minSlack_le D o k))
  linarith

/-- **Attainment.** The Gibbs plan on one cheapest path per output reaches `log₂ Z`. -/
theorem objective_attained (D : O → K → ℝ) :
    ∃ p : O → K → ℝ, (∀ o k, 0 ≤ p o k) ∧ ∑ o, ∑ k, p o k = 1 ∧
      objective D p = logb 2 (outputMass D) := by
  classical
  have hmin : ∀ o, ∃ k, minSlack D o = D o k := by
    intro o
    obtain ⟨k, -, hk⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty (D o)
    exact ⟨k, hk⟩
  choose w hw using hmin
  set p : O → K → ℝ := fun o k => if k = w o then gibbs D o else 0 with hpdef
  have hmarg : ∀ o, marginal p o = gibbs D o := by
    intro o
    simp [marginal, hpdef]
  have hsum : ∑ o, ∑ k, p o k = 1 := by
    have : ∀ o, ∑ k, p o k = gibbs D o := hmarg
    simp only [this]
    exact gibbs_sum D
  refine ⟨p, ?_, hsum, ?_⟩
  · intro o k
    simp only [hpdef]
    split_ifs
    · exact (gibbs_pos D o).le
    · exact le_rfl
  · have hgap := gap_identity D p hsum
    have hkl : klGibbs D (marginal p) = 0 := by
      unfold klGibbs
      refine Finset.sum_eq_zero fun o _ => ?_
      rw [hmarg, div_self (gibbs_pos D o).ne', Real.logb_one, mul_zero]
    have hex : ∑ o, ∑ k, p o k * (D o k - minSlack D o) = 0 := by
      refine Finset.sum_eq_zero fun o _ => Finset.sum_eq_zero fun k _ => ?_
      by_cases h : k = w o
      · rw [h, hw o, sub_self, mul_zero]
      · simp [hpdef, h]
    rw [hkl, hex, add_zero] at hgap
    linarith

/-- **Proposition (§3.1).** `log₂ Z` is the maximum of the objective over all plans. -/
theorem objective_isGreatest (D : O → K → ℝ) :
    IsGreatest
      {v | ∃ p : O → K → ℝ, (∀ o k, 0 ≤ p o k) ∧ ∑ o, ∑ k, p o k = 1 ∧ objective D p = v}
      (logb 2 (outputMass D)) := by
  refine ⟨objective_attained D, ?_⟩
  rintro v ⟨p, hp0, hsum, rfl⟩
  exact objective_le D p hp0 hsum

end TropicalKit
