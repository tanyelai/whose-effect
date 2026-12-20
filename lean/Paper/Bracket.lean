import Paper.Rayleigh

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Bracketing the top: a chosen direction from below, a computed top from above

Test pairs are drawn from a finite probability space: a finite type `Ω` with weights `π ω ≥ 0` summing to `1`. Each
outcome `ω` carries a symmetric matrix `A ω` (the first-order effect matrix of the test pairs drawn), and the
population's matrix is the mean `M̄ = ∑ π ω • A ω`. The Rayleigh quotient of `A` at `v` is `v ⬝ᵥ A *ᵥ v`, unit vectors
are those with `v ⬝ᵥ v = 1`, and `λ_max A` is the supremum of the Rayleigh quotient over unit vectors (`topEig`). For a
symmetric `A` the supremum is attained and is the top eigenvalue of Rayleigh.lean (`topEig_eq_eigenvalue`).

* A direction `d` chosen without the test pairs has expected first-order effect `d ⬝ᵥ M̄ *ᵥ d ≤ λ_max M̄`
  (`bracket_fixed_direction`).
* The top eigenvalue computed on the test pairs is, in expectation, at least the population's:
  `λ_max M̄ ≤ ∑ π ω * λ_max (A ω)` (`bracket_top_eigenvalue`).

The identity in the first needs no condition on the weights, and the second needs only `π ≥ 0`.
-/

namespace Paper

open Matrix
open scoped RealInnerProductSpace

variable {D : ℕ}

/-- The values of the Rayleigh quotient `v ⬝ᵥ A *ᵥ v` over unit vectors `v ⬝ᵥ v = 1`. -/
def rayleighSet (A : Matrix (Fin D) (Fin D) ℝ) : Set ℝ :=
  {r | ∃ v : Fin D → ℝ, v ⬝ᵥ v = 1 ∧ v ⬝ᵥ (A *ᵥ v) = r}

/-- `λ_max A`, the supremum of the Rayleigh quotient over unit vectors. -/
noncomputable def topEig (A : Matrix (Fin D) (Fin D) ℝ) : ℝ := sSup (rayleighSet A)

/-- A symmetric real matrix acts as a symmetric map on Euclidean space. -/
theorem toEuclideanLin_isSymmetric {A : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsSymm) :
    (Matrix.toEuclideanLin A).IsSymmetric :=
  Matrix.isSymmetric_toEuclideanLin_iff.mpr (Matrix.isHermitian_iff_isSymm.mpr hA)

/-- The Euclidean inner product `⟪v, A v⟫` is the Rayleigh quotient `v ⬝ᵥ A *ᵥ v`. -/
theorem inner_toEuclideanLin (A : Matrix (Fin D) (Fin D) ℝ) (v : EuclideanSpace ℝ (Fin D)) :
    ⟪v, Matrix.toEuclideanLin A v⟫ = WithLp.ofLp v ⬝ᵥ (A *ᵥ WithLp.ofLp v) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct, Matrix.toLpLin_apply, dotProduct_comm]
  simp

/-- A Euclidean vector has norm `1` exactly when its coordinates satisfy `v ⬝ᵥ v = 1`. -/
theorem norm_eq_one_iff_dotProduct (v : EuclideanSpace ℝ (Fin D)) :
    ‖v‖ = 1 ↔ WithLp.ofLp v ⬝ᵥ WithLp.ofLp v = 1 := by
  have h : WithLp.ofLp v ⬝ᵥ WithLp.ofLp v = ‖v‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, EuclideanSpace.inner_eq_star_dotProduct]
    simp
  rw [h]
  constructor
  · intro h1; rw [h1]; norm_num
  · intro h1
    have hn : 0 ≤ ‖v‖ := norm_nonneg v
    nlinarith

/-- For a symmetric `A` (and `D > 0`), the Rayleigh quotient over unit vectors has a greatest value, the top
eigenvalue of Rayleigh.lean, reached at the top eigenvector. -/
theorem rayleighSet_isGreatest (hD : 0 < D) {A : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsSymm) :
    IsGreatest (rayleighSet A)
      ((toEuclideanLin_isSymmetric hA).eigenvalues finrank_euclideanSpace_fin ⟨0, hD⟩) := by
  set hT := toEuclideanLin_isSymmetric hA
  have hn : Module.finrank ℝ (EuclideanSpace ℝ (Fin D)) = D := finrank_euclideanSpace_fin
  refine ⟨⟨WithLp.ofLp (hT.eigenvectorBasis hn ⟨0, hD⟩), ?_, ?_⟩, ?_⟩
  · exact (norm_eq_one_iff_dotProduct _).mp ((hT.eigenvectorBasis hn).orthonormal.1 _)
  · rw [← inner_toEuclideanLin]; exact rayleigh_eigenvector hn hT _
  · rintro r ⟨v, hv, rfl⟩
    have h := rayleigh_le_top hn hT hD (WithLp.toLp 2 v) ((norm_eq_one_iff_dotProduct _).mpr hv)
    rwa [inner_toEuclideanLin] at h

/-- For a symmetric `A` (and `D > 0`), `λ_max A` is the top eigenvalue of Rayleigh.lean. -/
theorem topEig_eq_eigenvalue (hD : 0 < D) {A : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsSymm) :
    topEig A = (toEuclideanLin_isSymmetric hA).eigenvalues finrank_euclideanSpace_fin ⟨0, hD⟩ :=
  (rayleighSet_isGreatest hD hA).csSup_eq

/-- Some unit vector reaches `λ_max A`. -/
theorem exists_topEig (hD : 0 < D) {A : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsSymm) :
    ∃ v : Fin D → ℝ, v ⬝ᵥ v = 1 ∧ v ⬝ᵥ (A *ᵥ v) = topEig A := by
  rw [topEig_eq_eigenvalue hD hA]; exact (rayleighSet_isGreatest hD hA).1

/-- Every unit vector's Rayleigh quotient is at most `λ_max A`. -/
theorem rayleigh_le_topEig {A : Matrix (Fin D) (Fin D) ℝ} (hA : A.IsSymm) (v : Fin D → ℝ) (hv : v ⬝ᵥ v = 1) :
    v ⬝ᵥ (A *ᵥ v) ≤ topEig A := by
  have hD : 0 < D := by
    rcases Nat.eq_zero_or_pos D with h | h
    · subst h; simp [dotProduct] at hv
    · exact h
  rw [topEig_eq_eigenvalue hD hA]; exact (rayleighSet_isGreatest hD hA).2 ⟨v, hv, rfl⟩

variable {Ω : Type*} [Fintype Ω]

/-- The mean `M̄ = ∑ π ω • A ω` of symmetric matrices is symmetric. -/
theorem mean_isSymm (π : Ω → ℝ) {A : Ω → Matrix (Fin D) (Fin D) ℝ} (hA : ∀ ω, (A ω).IsSymm) :
    (∑ ω, π ω • A ω).IsSymm := by
  unfold Matrix.IsSymm
  rw [Matrix.transpose_sum]
  exact Finset.sum_congr rfl fun ω _ => by rw [Matrix.transpose_smul, hA ω]

/-- The mean Rayleigh quotient is the Rayleigh quotient of the mean. -/
theorem mean_rayleigh (π : Ω → ℝ) (A : Ω → Matrix (Fin D) (Fin D) ℝ) (d : Fin D → ℝ) :
    ∑ ω, π ω * (d ⬝ᵥ (A ω *ᵥ d)) = d ⬝ᵥ ((∑ ω, π ω • A ω) *ᵥ d) := by
  rw [Matrix.sum_mulVec, dotProduct_sum]
  exact Finset.sum_congr rfl fun ω _ => by rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

/-- **Bracketing the top, from below.** A fixed unit direction `d`, chosen without the test pairs, has expected
Rayleigh quotient over the test pairs `∑ π ω * (d ⬝ᵥ A ω *ᵥ d) = d ⬝ᵥ M̄ *ᵥ d`, which is at most `λ_max M̄`. -/
theorem bracket_fixed_direction (π : Ω → ℝ) {A : Ω → Matrix (Fin D) (Fin D) ℝ} (hA : ∀ ω, (A ω).IsSymm)
    (d : Fin D → ℝ) (hd : d ⬝ᵥ d = 1) :
    ∑ ω, π ω * (d ⬝ᵥ (A ω *ᵥ d)) = d ⬝ᵥ ((∑ ω, π ω • A ω) *ᵥ d) ∧
      d ⬝ᵥ ((∑ ω, π ω • A ω) *ᵥ d) ≤ topEig (∑ ω, π ω • A ω) :=
  ⟨mean_rayleigh π A d, rayleigh_le_topEig (mean_isSymm π hA) d hd⟩

/-- **Bracketing the top, from above.** The top eigenvalue computed on the test pairs is, in expectation, at least
the population's: `λ_max M̄ ≤ ∑ π ω * λ_max (A ω)`. -/
theorem bracket_top_eigenvalue (π : Ω → ℝ) (hπ : ∀ ω, 0 ≤ π ω) {A : Ω → Matrix (Fin D) (Fin D) ℝ}
    (hA : ∀ ω, (A ω).IsSymm) :
    topEig (∑ ω, π ω • A ω) ≤ ∑ ω, π ω * topEig (A ω) := by
  rcases Nat.eq_zero_or_pos D with h | hD
  · -- no unit vectors: every `λ_max` is `sSup ∅ = 0`
    subst h
    have h0 : ∀ B : Matrix (Fin 0) (Fin 0) ℝ, topEig B = 0 := by
      intro B
      have : rayleighSet B = ∅ := by
        ext r; simp [rayleighSet, dotProduct]
      rw [topEig, this, Real.sSup_empty]
    simp [h0]
  · obtain ⟨v, hv, hvtop⟩ := exists_topEig hD (mean_isSymm π hA)
    rw [← hvtop, ← mean_rayleigh]
    exact Finset.sum_le_sum fun ω _ =>
      mul_le_mul_of_nonneg_left (rayleigh_le_topEig (hA ω) v hv) (hπ ω)

end Paper
