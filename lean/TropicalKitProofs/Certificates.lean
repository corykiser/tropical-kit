module

public import Mathlib

/-!
Certificates used by the library's kernels (README §2.1, §2.3, §2.5).

Scores are combined by an abstract map `f : S → C → V` from a source score and an
edge cost to a destination score. Only monotonicity of `f` is assumed, so the
statements cover exact integer addition and correctly rounded floating-point
addition alike.
-/

@[expose] public section

namespace TropicalKit

/-! ### §2.1 Four incoming edges settle a column -/

section Shortlist

variable {S C V : Type*} [Preorder S] [Preorder C] [Preorder V]

/-- The comparison behind the shortlist. A listed source with score at most `hi`
and cost at most `β` strictly beats an unlisted source with score at least `lo`
and cost at least `c`, as soon as `f hi β < f lo c`. -/
theorem shortlist_strict (f : S → C → V)
    (hf₁ : ∀ c, Monotone fun s => f s c) (hf₂ : ∀ s, Monotone (f s))
    {lo hi xa xk : S} {β c ba bk : C}
    (hxa : xa ≤ hi) (hxk : lo ≤ xk) (hba : ba ≤ β) (hbk : c ≤ bk)
    (gap : f hi β < f lo c) : f xa ba < f xk bk :=
  calc f xa ba ≤ f hi ba := hf₁ _ hxa
    _ ≤ f hi β := hf₂ _ hba
    _ < f lo c := gap
    _ ≤ f xk c := hf₁ _ hxk
    _ ≤ f xk bk := hf₂ _ hbk

/-- **Shortlist theorem.** Index the sources of one column in ascending order of
cost, so `b` is monotone. Disable any set `dead` of at most `h < 4` sources, and
let every live score lie in `[lo, hi]`. If `f hi b₍ₕ₊₁₎ < f lo b₅` (positions
counted from one), then every live source outside the first four is strictly
beaten by a live source among the first `h + 1`. -/
theorem shortlist_beaten {m : ℕ} (f : S → C → V)
    (hf₁ : ∀ c, Monotone fun s => f s c) (hf₂ : ∀ s, Monotone (f s))
    (b : Fin m → C) (hb : Monotone b) (hm : 5 ≤ m) {h : ℕ} (hh : h < 4)
    (dead : Finset (Fin m)) (hdead : dead.card ≤ h)
    (x : Fin m → S) {lo hi : S} (hx : ∀ k ∉ dead, lo ≤ x k ∧ x k ≤ hi)
    (gap : f hi (b ⟨h, by omega⟩) < f lo (b ⟨4, by omega⟩))
    (k : Fin m) (hk : k ∉ dead) (hk4 : 4 ≤ (k : ℕ)) :
    ∃ a, a ∉ dead ∧ (a : ℕ) ≤ h ∧ f (x a) (b a) < f (x k) (b k) := by
  -- pigeonhole: the first `h + 1` sources cannot all be disabled
  have hlive : ∃ a : Fin m, (a : ℕ) ≤ h ∧ a ∉ dead := by
    by_contra hcon
    push Not at hcon
    have hcard : (Finset.univ : Finset (Fin (h + 1))).card ≤ dead.card := by
      refine Finset.card_le_card_of_injOn (fun i => (⟨i, by omega⟩ : Fin m)) ?_ ?_
      · intro i _
        exact hcon _ (by have := i.isLt; simp only; omega)
      · intro i _ j _ hij
        have := congrArg Fin.val hij
        exact Fin.ext (by simpa using this)
    simp at hcard
    omega
  obtain ⟨a, hah, ha⟩ := hlive
  refine ⟨a, ha, hah, ?_⟩
  exact shortlist_strict f hf₁ hf₂ (hx a ha).2 (hx k hk).1
    (hb (show a ≤ ⟨h, by omega⟩ from hah)) (hb (show (⟨4, by omega⟩ : Fin m) ≤ k from hk4)) gap

/-- **Corollary.** Under the same hypotheses, every live source that attains the
minimum over the live sources is one of the first four. -/
theorem shortlist_winner_listed {m : ℕ} (f : S → C → V)
    (hf₁ : ∀ c, Monotone fun s => f s c) (hf₂ : ∀ s, Monotone (f s))
    (b : Fin m → C) (hb : Monotone b) (hm : 5 ≤ m) {h : ℕ} (hh : h < 4)
    (dead : Finset (Fin m)) (hdead : dead.card ≤ h)
    (x : Fin m → S) {lo hi : S} (hx : ∀ k ∉ dead, lo ≤ x k ∧ x k ≤ hi)
    (gap : f hi (b ⟨h, by omega⟩) < f lo (b ⟨4, by omega⟩))
    (k : Fin m) (hk : k ∉ dead)
    (hmin : ∀ a, a ∉ dead → f (x k) (b k) ≤ f (x a) (b a)) : (k : ℕ) < 4 := by
  by_contra hk4
  obtain ⟨a, ha, -, hlt⟩ :=
    shortlist_beaten f hf₁ hf₂ b hb hm hh dead hdead x hx gap k hk (by omega)
  exact absurd (hmin a ha) (not_le_of_gt hlt)

end Shortlist

/-- For exact addition the gap condition is `b₅ - b₍ₕ₊₁₎ > R` with `hi - lo ≤ R`,
as stated in the README. -/
theorem gap_of_sub {α : Type*} [AddCommGroup α] [LinearOrder α] [IsOrderedAddMonoid α]
    {lo hi R b5 bh : α} (hR : hi - lo ≤ R) (hgap : R < b5 - bh) : hi + bh < lo + b5 := by
  have h := lt_of_le_of_lt hR hgap
  rw [sub_lt_sub_iff] at h
  rwa [add_comm b5 lo] at h

/-- The shortlist corollary for exact addition in an ordered group such as `ℤ` or `ℝ`. -/
theorem shortlist_winner_listed_add {α : Type*} [AddCommGroup α] [LinearOrder α]
    [IsOrderedAddMonoid α] {m : ℕ}
    (b : Fin m → α) (hb : Monotone b) (hm : 5 ≤ m) {h : ℕ} (hh : h < 4)
    (dead : Finset (Fin m)) (hdead : dead.card ≤ h)
    (x : Fin m → α) {lo hi R : α} (hx : ∀ k ∉ dead, lo ≤ x k ∧ x k ≤ hi)
    (hR : hi - lo ≤ R) (hgap : R < b ⟨4, by omega⟩ - b ⟨h, by omega⟩)
    (k : Fin m) (hk : k ∉ dead)
    (hmin : ∀ a, a ∉ dead → x k + b k ≤ x a + b a) : (k : ℕ) < 4 :=
  shortlist_winner_listed (fun s c => s + c)
    (fun _ _ _ hst => add_le_add_left hst _) (fun _ _ _ hst => add_le_add_right hst _)
    b hb hm hh dead hdead x hx (gap_of_sub hR hgap) k hk hmin

/-- Strictness is needed: with costs `[1,0,0,0,0]` and scores `[0,1,1,1,1]` all five
sources tie, so the unlisted source 0 wins on index. -/
example : ∀ k : Fin 5, (![0, 1, 1, 1, 1] k : ℤ) + ![1, 0, 0, 0, 0] k = 1 := by decide

/-! ### §2.3 The exact set of sources that can win anywhere in a batch -/

section Box

variable {ι S C V : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι] [Preorder S] [LinearOrder V]

/-- **Box theorem.** Each source `h` has a score interval `[l h, u h]` and a cost
`b h`. Let `U = min_h f (u h) (b h)`. Then `f (l k) (b k) ≤ U` holds exactly when
source `k` attains the minimum, ties included, for some score vector in the box. -/
theorem box_winners (f : S → C → V) (hf : ∀ c, Monotone fun s => f s c)
    (l u : ι → S) (hlu : ∀ h, l h ≤ u h) (b : ι → C) (k : ι) :
    f (l k) (b k) ≤ Finset.univ.inf' Finset.univ_nonempty (fun h => f (u h) (b h)) ↔
      ∃ x : ι → S, (∀ h, l h ≤ x h ∧ x h ≤ u h) ∧ ∀ h, f (x k) (b k) ≤ f (x h) (b h) := by
  constructor
  · intro hk
    refine ⟨Function.update u k (l k), ?_, ?_⟩
    · intro h
      by_cases e : h = k
      · subst e
        simp [hlu]
      · simp [e, hlu]
    · intro h
      by_cases e : h = k
      · subst e
        exact le_rfl
      · simp only [Function.update_self, ne_eq, e, not_false_eq_true, Function.update_of_ne]
        exact hk.trans (Finset.inf'_le _ (Finset.mem_univ h))
  · rintro ⟨x, hx, hmin⟩
    rw [Finset.le_inf'_iff]
    intro h _
    exact (hf _ (hx k).1).trans ((hmin h).trans (hf _ (hx h).2))

end Box

/-- The box theorem for exact addition. -/
theorem box_winners_add {ι α : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
    [AddCommGroup α] [LinearOrder α] [IsOrderedAddMonoid α]
    (l u : ι → α) (hlu : ∀ h, l h ≤ u h) (b : ι → α) (k : ι) :
    l k + b k ≤ Finset.univ.inf' Finset.univ_nonempty (fun h => u h + b h) ↔
      ∃ x : ι → α, (∀ h, l h ≤ x h ∧ x h ≤ u h) ∧ ∀ h, x k + b k ≤ x h + b h :=
  box_winners (fun s c => s + c) (fun _ _ _ hst => add_le_add_left hst _) l u hlu b k

/-! ### §2.5 Dominance in two orders -/

section Dominance

variable {α : Type*} [AddCommGroup α] [PartialOrder α] [IsOrderedAddMonoid α]

/-- **Dominance lemma.** With any prices `p`, a source that precedes another both
in the query order `x + p` and in the column order `B - p` scores at least as well. -/
theorem dominance {xa xk pa pk ba bk : α}
    (hq : xa + pa ≤ xk + pk) (hc : ba - pa ≤ bk - pk) : xa + ba ≤ xk + bk := by
  have h := add_le_add hq hc
  have e : ∀ s q t : α, s + q + (t - q) = s + t := by
    intro s q t
    abel
  rwa [e, e] at h

/-- If either order is strict, so is the conclusion. -/
theorem dominance_strict {xa xk pa pk ba bk : α}
    (hq : xa + pa < xk + pk) (hc : ba - pa ≤ bk - pk) : xa + ba < xk + bk := by
  have h := add_lt_add_of_lt_of_le hq hc
  have e : ∀ s q t : α, s + q + (t - q) = s + t := by
    intro s q t
    abel
  rwa [e, e] at h

end Dominance

end TropicalKit
