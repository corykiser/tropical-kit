module

public import Mathlib

/-!
The reciprocal completion inequality (README §3.5).

For every real matrix `F` with nonnegative entries,

  ∑_{F i j > 0} F i j ^ 3 / (F Fᵀ F) i j ≤ rank F.

Division by zero is zero in Lean, and a zero entry of `F` contributes zero, so
the sum is taken over all entries.
-/

@[expose] public section

open Matrix Finset

namespace TropicalKit

variable {m n : Type*} [Fintype m] [Fintype n]

/-- The orthogonal projector onto the column space of `F`: a symmetric idempotent
matrix that fixes `F` and has trace `rank F`. Built from the spectral theorem for
`F Fᵀ`. -/
theorem exists_range_projector (F : Matrix m n ℝ) :
    ∃ P : Matrix m m ℝ, Pᵀ = P ∧ P * P = P ∧ P * F = F ∧ P.trace = (F.rank : ℝ) := by
  classical
  have hGh : (F * Fᵀ).IsHermitian := by
    have h := Matrix.isHermitian_mul_conjTranspose_self F
    rwa [conjTranspose_eq_transpose_of_trivial] at h
  obtain ⟨U, ev, hUU, hUU', hspec, hrank⟩ :
      ∃ (U : Matrix m m ℝ) (ev : m → ℝ), Uᵀ * U = 1 ∧ U * Uᵀ = 1 ∧
        F * Fᵀ = U * diagonal ev * Uᵀ ∧
        (F * Fᵀ).rank = Fintype.card {i // ev i ≠ 0} := by
    refine ⟨(hGh.eigenvectorUnitary : Matrix m m ℝ), hGh.eigenvalues, ?_, ?_, ?_,
      hGh.rank_eq_card_non_zero_eigs⟩
    · have h := Matrix.UnitaryGroup.star_mul_self hGh.eigenvectorUnitary
      rwa [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] at h
    · have h := (Matrix.mem_unitaryGroup_iff).1 hGh.eigenvectorUnitary.property
      rwa [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] at h
    · have h := hGh.spectral_theorem
      rw [Unitary.conjStarAlgAut_apply] at h
      simpa [star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial] using h
  set e : m → ℝ := fun i => if ev i = 0 then 0 else 1 with he
  have hee : diagonal e * diagonal e = diagonal e := by
    rw [diagonal_mul_diagonal]
    congr 1
    funext i
    by_cases h : ev i = 0 <;> simp [he, h]
  have heev : diagonal e * diagonal ev = diagonal ev := by
    rw [diagonal_mul_diagonal]
    congr 1
    funext i
    by_cases h : ev i = 0 <;> simp [he, h]
  set P : Matrix m m ℝ := U * diagonal e * Uᵀ with hP
  have hPt : Pᵀ = P := by
    simp [hP, transpose_mul, Matrix.mul_assoc]
  have hPP : P * P = P := by
    calc P * P = U * (diagonal e * (Uᵀ * U) * diagonal e) * Uᵀ := by
          simp only [hP, Matrix.mul_assoc]
      _ = P := by rw [hUU, Matrix.mul_one, hee]
  have hPG : P * (F * Fᵀ) = F * Fᵀ := by
    calc P * (F * Fᵀ) = U * (diagonal e * (Uᵀ * U) * diagonal ev) * Uᵀ := by
          rw [hspec]
          simp only [hP, Matrix.mul_assoc]
      _ = F * Fᵀ := by rw [hUU, Matrix.mul_one, heev, hspec]
  have hPF : P * F = F := by
    have hN : (F - P * F) * (F - P * F)ᵀ = 0 := by
      have h1 : (F - P * F) * (F - P * F)ᵀ = (F * Fᵀ - P * (F * Fᵀ)) * (1 - P)ᵀ := by
        simp only [transpose_sub, transpose_mul, transpose_one, Matrix.sub_mul, Matrix.mul_sub,
          Matrix.mul_one, Matrix.mul_assoc]
      rw [h1, hPG, sub_self, Matrix.zero_mul]
    have hz : F - P * F = 0 := by
      have h := (Matrix.self_mul_conjTranspose_eq_zero (A := F - P * F)).1
      rw [conjTranspose_eq_transpose_of_trivial] at h
      exact h hN
    exact (sub_eq_zero.1 hz).symm
  refine ⟨P, hPt, hPP, hPF, ?_⟩
  have htr : P.trace = ∑ i, e i := by
    calc P.trace = (Uᵀ * (U * diagonal e)).trace := by
          rw [hP, Matrix.trace_mul_comm]
      _ = (diagonal e).trace := by rw [← Matrix.mul_assoc, hUU, Matrix.one_mul]
      _ = ∑ i, e i := by simp [Matrix.trace]
  have hcard : ∑ i, e i = (Fintype.card {i // ev i ≠ 0} : ℝ) := by
    rw [Fintype.card_subtype]
    simp [he, Finset.sum_ite, Finset.filter_not]
  rw [htr, hcard, ← hrank, rank_self_mul_transpose]

/-- Entries of the completion `F Fᵀ F`. -/
theorem completion_apply (F : Matrix m n ℝ) (i : m) (j : n) :
    (F * Fᵀ * F) i j = ∑ r, (∑ c, F i c * F r c) * F r j := by
  simp [Matrix.mul_apply, Matrix.transpose_apply]

/-- On the support of a nonnegative `F` the completion is positive. -/
theorem completion_pos (F : Matrix m n ℝ) (hF : ∀ i j, 0 ≤ F i j) {i : m} {j : n}
    (h : 0 < F i j) : 0 < (F * Fᵀ * F) i j := by
  rw [completion_apply]
  calc 0 < F i j * F i j * F i j := by positivity
    _ ≤ (∑ c, F i c * F i c) * F i j := by
        refine mul_le_mul_of_nonneg_right ?_ (hF i j)
        exact Finset.single_le_sum (f := fun c => F i c * F i c)
          (fun c _ => mul_nonneg (hF i c) (hF i c)) (Finset.mem_univ j)
    _ ≤ ∑ r, (∑ c, F i c * F r c) * F r j :=
        Finset.single_le_sum (f := fun r => (∑ c, F i c * F r c) * F r j)
          (fun r _ => mul_nonneg (Finset.sum_nonneg fun c _ => mul_nonneg (hF i c) (hF r c))
            (hF r j)) (Finset.mem_univ i)

/-- **Reciprocal completion inequality.** -/
theorem reciprocal_completion (F : Matrix m n ℝ) (hF : ∀ i j, 0 ≤ F i j) :
    ∑ i, ∑ j, F i j ^ 3 / (F * Fᵀ * F) i j ≤ (F.rank : ℝ) := by
  classical
  set D : Matrix m n ℝ := F * Fᵀ * F with hD
  have hDne : ∀ i j, F i j ≠ 0 → D i j ≠ 0 := fun i j h =>
    (completion_pos F hF (lt_of_le_of_ne (hF i j) (Ne.symm h))).ne'
  -- the test matrix `X = F² / D` and `Y = X Fᵀ`
  set X : Matrix m n ℝ := Matrix.of fun i j => F i j ^ 2 / D i j with hX
  set Y : Matrix m m ℝ := X * Fᵀ with hY
  set t : ℝ := ∑ i, ∑ j, F i j ^ 3 / D i j with ht
  have hYapp : ∀ i r, Y i r = ∑ j, X i j * F r j := by
    intro i r
    simp [hY, Matrix.mul_apply, Matrix.transpose_apply]
  have htr : Y.trace = t := by
    simp only [Matrix.trace, Matrix.diag_apply, hYapp, ht]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    simp only [hX, Matrix.of_apply]
    ring
  -- Cauchy–Schwarz: the squared Frobenius norm of `Y` is at most `t`
  have hfro : ∑ i, ∑ r, Y i r ^ 2 ≤ t := by
    rw [ht]
    refine Finset.sum_le_sum fun i _ => ?_
    have hcs : ∀ r, Y i r ^ 2 ≤
        (∑ c, F i c * F r c) * ∑ j, X i j ^ 2 / F i j * F r j := by
      intro r
      rw [hYapp]
      refine Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _
        (fun c _ => mul_nonneg (hF i c) (hF r c))
        (fun j _ => mul_nonneg (div_nonneg (sq_nonneg _) (hF i j)) (hF r j)) ?_
      intro j _
      by_cases h : F i j = 0
      · simp [hX, h]
      · apply le_of_eq
        field_simp
    calc ∑ r, Y i r ^ 2
        ≤ ∑ r, (∑ c, F i c * F r c) * ∑ j, X i j ^ 2 / F i j * F r j :=
          Finset.sum_le_sum fun r _ => hcs r
      _ = ∑ j, X i j ^ 2 / F i j * ∑ r, (∑ c, F i c * F r c) * F r j := by
          simp only [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun r _ => ?_
          ring
      _ = ∑ j, F i j ^ 3 / D i j := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [← completion_apply, ← hD]
          by_cases h : F i j = 0
          · simp [hX, h]
          · have hd := hDne i j h
            simp only [hX, Matrix.of_apply]
            field_simp
  -- compare `Y` with the projector onto the column space of `F`
  obtain ⟨P, hPt, hPP, hPF, hPtr⟩ := exists_range_projector F
  have hsym : ∀ i r, P r i = P i r := by
    intro i r
    have h := congrFun (congrFun hPt i) r
    simpa [Matrix.transpose_apply] using h
  have hYP : Y * P = Y := by
    have h : Fᵀ * P = Fᵀ := by
      have h' := congrArg Matrix.transpose hPF
      rwa [transpose_mul, hPt] at h'
    rw [hY, Matrix.mul_assoc, h]
  have h1 : ∑ i, ∑ r, Y i r * P i r = Y.trace := by
    conv_rhs => rw [← hYP]
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => ?_
    rw [hsym]
  have h2 : ∑ i, ∑ r, P i r ^ 2 = P.trace := by
    conv_rhs => rw [← hPP]
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => ?_
    rw [hsym, sq]
  have hsq : ∑ i, ∑ r, (Y i r - P i r) ^ 2
      = (∑ i, ∑ r, Y i r ^ 2) - 2 * Y.trace + P.trace := by
    rw [← h1, ← h2]
    simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => ?_
    ring
  have hnn : 0 ≤ ∑ i, ∑ r, (Y i r - P i r) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun r _ => sq_nonneg _
  rw [hsq, htr, hPtr] at hnn
  linarith

/-- The inequality with the sum restricted to the support of `F`, as in the README. -/
theorem reciprocal_completion_support (F : Matrix m n ℝ) (hF : ∀ i j, 0 ≤ F i j) :
    ∑ i, ∑ j, (if 0 < F i j then F i j ^ 3 / (F * Fᵀ * F) i j else 0) ≤ (F.rank : ℝ) := by
  refine le_of_eq_of_le ?_ (reciprocal_completion F hF)
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  by_cases h : 0 < F i j
  · simp [h]
  · have h0 : F i j = 0 := le_antisymm (not_lt.1 h) (hF i j)
    simp [h0]

end TropicalKit
