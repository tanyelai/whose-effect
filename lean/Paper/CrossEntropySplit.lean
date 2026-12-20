import Paper.Trapezoid
import Paper.Selection

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Cross-entropy splits into a logistic term and a mass term

Write the logits of the source label `s` and the base label `b` as `o_s` and `o_b`, and the sum of the exponentials of
all other logits as `R ≥ 0`. With `S = exp o_s + exp o_b + R`, `p_s = exp o_s / S`, `p_b = exp o_b / S`, the pair's
mass `m = p_s + p_b` and the log odds `z = o_s - o_b`,

* `-log p_s = log (1 + exp (-z)) - log m` (`ce_split`);
* in `o_b`, the logistic term moves at rate `p_b / m` and the mass term at rate `-p_b (1 - m) / m`; the two add up to
  `p_b`, the rate of `-log p_s` (`ce_split_deriv`), which is `crossEntropy_deriv_base` (`Paper.Trapezoid`) in these
  coordinates (`crossEntropy_eq_neg_log_probS`, `probB_eq_softmax`).

Near the base run, when pair `i`'s log odds move from `zᵢ` by `t eᵢ`, the mean logistic term has derivative
`-(1/n) ∑ᵢ qᵢ eᵢ` at `t = 0`, with `qᵢ = 1 / (1 + exp zᵢ) = p_b / m` (`ce_first_order`, `baseShare_eq`); with equal
shares `q` it is `-q` times the mean effect (`ce_first_order_equal_share`).

When every pair's log odds move in proportion to one quantity, `zᵢ + κᵢ f` with `κᵢ > 0`, the mean logistic loss is a
strictly decreasing function of the mean effect `K f`, `K = (1/n) ∑ κᵢ` (`meanLogLoss_eq_comp`). As an objective on
directions it is then effect-seeking in pure form in the sense of `Paper.Selection` (`ce_effect_seeking`); this holds
under one shared readout direction with a single code when every `cᵢ sᵢ > 0` (`ce_effect_seeking_shared`). When the
mean effect is the Rayleigh form `⟪d, M d⟫` it selects the top eigenspace (`ce_selects_top`).
-/

namespace Paper

open Real
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The normaliser `S = exp o_s + exp o_b + R`. -/
noncomputable def ceNorm (os ob R : ℝ) : ℝ := exp os + exp ob + R

/-- The source label's probability `p_s = exp o_s / S`. -/
noncomputable def probS (os ob R : ℝ) : ℝ := exp os / ceNorm os ob R

/-- The base label's probability `p_b = exp o_b / S`. -/
noncomputable def probB (os ob R : ℝ) : ℝ := exp ob / ceNorm os ob R

/-- The pair's mass `m = p_s + p_b`. -/
noncomputable def pairMass (os ob R : ℝ) : ℝ := probS os ob R + probB os ob R

theorem ceNorm_pos (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) : 0 < ceNorm os ob R := by
  unfold ceNorm; positivity

theorem pairMass_eq (os ob R : ℝ) : pairMass os ob R = (exp os + exp ob) / ceNorm os ob R := by
  unfold pairMass probS probB; rw [add_div]

theorem pairMass_pos (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) : 0 < pairMass os ob R := by
  rw [pairMass_eq]; exact div_pos (by positivity) (ceNorm_pos os ob hR)

/-- `1 + exp (-(o_s - o_b)) = (exp o_s + exp o_b) / exp o_s`. -/
theorem one_add_exp_neg_logOdds (os ob : ℝ) : 1 + exp (-(os - ob)) = (exp os + exp ob) / exp os := by
  rw [show -(os - ob) = ob - os by ring, exp_sub]
  field_simp

/-- **The split.** `-log p_s = log (1 + exp (-z)) - log m` with `z = o_s - o_b`. -/
theorem ce_split (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) :
    -log (probS os ob R) = log (1 + exp (-(os - ob))) - log (pairMass os ob R) := by
  have hS := (ceNorm_pos os ob hR).ne'
  have hsb : exp os + exp ob ≠ 0 := by positivity
  rw [one_add_exp_neg_logOdds, pairMass_eq, probS, log_div (exp_pos os).ne' hS, log_div hsb (exp_pos os).ne',
    log_div hsb hS]
  ring

/-- **The logistic term's rate in `o_b`** is `p_b / m`. -/
theorem hasDerivAt_logistic_term (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) :
    HasDerivAt (fun x => log (1 + exp (-(os - x)))) (probB os ob R / pairMass os ob R) ob := by
  have h := (((hasDerivAt_id ob).const_sub os).neg.exp.const_add 1).log (by positivity)
  have hS := (ceNorm_pos os ob hR).ne'
  convert h using 1
  · funext y; simp
  · simp only [Pi.neg_apply, id]
    rw [pairMass_eq, probB, show -(os - ob) = ob - os by ring, exp_sub]
    field_simp

/-- **The mass term's rate in `o_b`** is `-p_b (1 - m) / m`. -/
theorem hasDerivAt_mass_term (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) :
    HasDerivAt (fun x => -log (pairMass os x R))
      (-(probB os ob R * (1 - pairMass os ob R) / pairMass os ob R)) ob := by
  have hS := (ceNorm_pos os ob hR).ne'
  have hS' : exp os + exp ob + R ≠ 0 := hS
  have hm : (exp os + exp ob) / (exp os + exp ob + R) ≠ 0 := by
    rw [← ceNorm, ← pairMass_eq]; exact (pairMass_pos os ob hR).ne'
  have hnum := (hasDerivAt_exp ob).const_add (exp os)
  have h := ((hnum.div (hnum.add_const R) hS').log hm).neg
  have hsb : exp os + exp ob ≠ 0 := by positivity
  convert h using 1
  · funext x; simp only [Pi.neg_apply, Pi.div_apply, pairMass_eq, ceNorm]
  · simp only [Pi.div_apply]
    rw [pairMass_eq, probB, ceNorm]
    field_simp

/-- **The rates add up.** In `o_b`, `-log p_s` moves at rate `p_b`, the sum of the two terms' rates. -/
theorem ce_split_deriv (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) :
    HasDerivAt (fun x => -log (probS os x R)) (probB os ob R) ob ∧
      probB os ob R / pairMass os ob R + -(probB os ob R * (1 - pairMass os ob R) / pairMass os ob R) =
        probB os ob R := by
  have hsum : probB os ob R / pairMass os ob R + -(probB os ob R * (1 - pairMass os ob R) / pairMass os ob R) =
      probB os ob R := by
    have hm := (pairMass_pos os ob hR).ne'
    field_simp
    ring
  refine ⟨?_, hsum⟩
  have h := (hasDerivAt_logistic_term os ob hR).add (hasDerivAt_mass_term os ob hR)
  rw [hsum] at h
  refine h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => ?_)
  simp only [Pi.add_apply, ce_split os x hR, sub_eq_add_neg]

/-- With `R` the sum of the other labels' exponentials, `S` is the softmax normaliser `∑ⱼ exp zⱼ`. -/
theorem ceNorm_eq_sum {n : ℕ} (z : Fin n → ℝ) (s b : Fin n) (hbs : b ≠ s) :
    ceNorm (z s) (z b) (∑ j ∈ (Finset.univ.erase s).erase b, exp (z j)) = ∑ j, exp (z j) := by
  unfold ceNorm
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ s),
    ← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hbs, Finset.mem_univ b⟩)]
  ring

/-- `crossEntropy z s` of `Paper.Trapezoid` is `-log p_s` in these coordinates. -/
theorem crossEntropy_eq_neg_log_probS {n : ℕ} (z : Fin n → ℝ) (s b : Fin n) (hbs : b ≠ s) :
    crossEntropy z s = -log (probS (z s) (z b) (∑ j ∈ (Finset.univ.erase s).erase b, exp (z j))) := by
  have hpos : 0 < ∑ j, exp (z j) := Finset.sum_pos (fun j _ => exp_pos _) ⟨s, Finset.mem_univ _⟩
  unfold crossEntropy probS
  rw [ceNorm_eq_sum z s b hbs, log_div (exp_pos _).ne' hpos.ne', log_exp]
  ring

/-- `p_b` is the softmax probability of the base label, the rate in `crossEntropy_deriv_base`. -/
theorem probB_eq_softmax {n : ℕ} (z : Fin n → ℝ) (s b : Fin n) (hbs : b ≠ s) :
    probB (z s) (z b) (∑ j ∈ (Finset.univ.erase s).erase b, exp (z j)) = exp (z b) / ∑ j, exp (z j) := by
  rw [probB, ceNorm_eq_sum z s b hbs]

variable {n : ℕ}

/-! ## First order in the effect near the base run -/

/-- The base label's share of the two labels' probability is `p_b / m = 1 / (1 + exp z)`, `z = o_s - o_b`. -/
theorem baseShare_eq (os ob : ℝ) {R : ℝ} (hR : 0 ≤ R) :
    1 / (1 + exp (os - ob)) = probB os ob R / pairMass os ob R := by
  have hS := (ceNorm_pos os ob hR).ne'
  rw [pairMass_eq, probB, exp_sub]
  field_simp
  ring

/-- One pair's logistic term, `t ↦ log (1 + exp (-(z + t e)))`, has derivative `-q e` at `t = 0`, with
`q = 1 / (1 + exp z)`. -/
theorem hasDerivAt_logistic_effect (z e : ℝ) :
    HasDerivAt (fun t => log (1 + exp (-(z + t * e)))) (-(1 / (1 + exp z) * e)) 0 := by
  have h := ((((hasDerivAt_id (0 : ℝ)).mul_const e).const_add z).neg.exp.const_add 1).log (by positivity)
  convert h using 1
  · funext t; simp
  · simp only [Pi.neg_apply, id, zero_mul, add_zero, one_mul, exp_neg]
    field_simp
    ring

/-- **First order in the effect.** Near the base run, the mean logistic term
`t ↦ (1/n) ∑ᵢ log (1 + exp (-(zᵢ + t eᵢ)))` has derivative `-(1/n) ∑ᵢ qᵢ eᵢ` at `t = 0`, with
`qᵢ = 1 / (1 + exp zᵢ)` the base label's share of pair `i`'s two labels (`baseShare_eq`). -/
theorem ce_first_order (z e : Fin n → ℝ) :
    HasDerivAt (fun t => (1 / n : ℝ) * ∑ i, log (1 + exp (-(z i + t * e i))))
      (-((1 / n : ℝ) * ∑ i, 1 / (1 + exp (z i)) * e i)) 0 := by
  have h := (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hasDerivAt_logistic_effect (z i) (e i)).const_mul
    (1 / n : ℝ)
  convert h using 1
  rw [Finset.sum_neg_distrib]
  ring

/-- **First order in the effect, equal shares.** When every `qᵢ` equals `q`, the derivative is `-q` times the mean
effect `(1/n) ∑ᵢ eᵢ`. -/
theorem ce_first_order_equal_share (z e : Fin n → ℝ) (q : ℝ) (hq : ∀ i, 1 / (1 + exp (z i)) = q) :
    HasDerivAt (fun t => (1 / n : ℝ) * ∑ i, log (1 + exp (-(z i + t * e i)))) (-q * ((1 / n : ℝ) * ∑ i, e i)) 0 := by
  convert ce_first_order z e using 1
  simp only [hq, ← Finset.mul_sum]
  ring

/-! ## Effect-seeking in pure form -/

/-- The mean logistic loss `F(f) = (1/n) ∑ᵢ log (1 + exp (-(zᵢ + κᵢ f)))` when pair `i`'s log odds move from `zᵢ`
by `κᵢ f`. -/
noncomputable def meanLogLoss (z κ : Fin n → ℝ) (f : ℝ) : ℝ :=
  (1 / n : ℝ) * ∑ i, log (1 + exp (-(z i + κ i * f)))

/-- The mean slope `K = (1/n) ∑ᵢ κᵢ`, so that the mean effect is `K f`. -/
noncomputable def meanSlope (κ : Fin n → ℝ) : ℝ := (1 / n : ℝ) * ∑ i, κ i

theorem meanSlope_pos (hn : 0 < n) {κ : Fin n → ℝ} (hκ : ∀ i, 0 < κ i) : 0 < meanSlope κ := by
  unfold meanSlope
  have : 0 < ∑ i, κ i := Finset.sum_pos (fun i _ => hκ i) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  positivity

/-- One pair's logistic loss is strictly decreasing in `f` when `κ > 0`. -/
theorem logistic_strictAnti (z : ℝ) {κ : ℝ} (hκ : 0 < κ) : StrictAnti fun f => log (1 + exp (-(z + κ * f))) := by
  intro a b hab
  have h : -(z + κ * b) < -(z + κ * a) := by nlinarith
  exact log_lt_log (by positivity) (by linarith [exp_lt_exp.mpr h])

/-- **The mean loss is strictly decreasing in `f`.** -/
theorem meanLogLoss_strictAnti (hn : 0 < n) (z : Fin n → ℝ) {κ : Fin n → ℝ} (hκ : ∀ i, 0 < κ i) :
    StrictAnti (meanLogLoss z κ) := by
  intro a b hab
  unfold meanLogLoss
  apply mul_lt_mul_of_pos_left _ (by positivity)
  exact Finset.sum_lt_sum_of_nonempty ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    fun i _ => logistic_strictAnti (z i) (hκ i) hab

/-- **The mean loss is a strictly decreasing function of the mean effect.** There is a strictly antitone `g` with
`F f = g (K f)` for every `f`. -/
theorem meanLogLoss_eq_comp (hn : 0 < n) (z : Fin n → ℝ) {κ : Fin n → ℝ} (hκ : ∀ i, 0 < κ i) :
    ∃ g : ℝ → ℝ, StrictAnti g ∧ ∀ f, meanLogLoss z κ f = g (meanSlope κ * f) := by
  have hK := meanSlope_pos hn hκ
  refine ⟨fun y => meanLogLoss z κ (y / meanSlope κ), fun a b hab => ?_, fun f => ?_⟩
  · exact meanLogLoss_strictAnti hn z hκ (div_lt_div_of_pos_right hab hK)
  · simp only [mul_div_cancel_left₀ f hK.ne']

/-- **Effect-seeking in pure form.** For directions `d` in any type, let pair `i`'s effect be `eᵢ(d) = κᵢ φ(d)`. The
objective `d ↦ F(φ d)` depends on `d` only through the mean effect `(1/n) ∑ᵢ eᵢ(d)` and is strictly decreasing in
it. -/
theorem ce_effect_seeking (hn : 0 < n) (z : Fin n → ℝ) {κ : Fin n → ℝ} (hκ : ∀ i, 0 < κ i)
    {Dir : Type*} (φ : Dir → ℝ) :
    ∃ g : ℝ → ℝ, StrictAnti g ∧ ∀ d, meanLogLoss z κ (φ d) = g ((1 / n : ℝ) * ∑ i, κ i * φ d) := by
  obtain ⟨g, hg, hF⟩ := meanLogLoss_eq_comp hn z hκ
  refine ⟨g, hg, fun d => ?_⟩
  rw [hF, meanSlope, ← Finset.sum_mul, mul_assoc]

/-- Under one shared readout direction, `wᵢ = cᵢ w̄`, with a single code, `Δᵢ = sᵢ Δ̄`, the first-order effect of the
rank-one interchange along `d` on pair `i` (`Paper.Range`) is `κᵢ f(d)` with `κᵢ = cᵢ sᵢ` and `f(d) = ⟪w̄, d⟫⟪d, Δ̄⟫`. -/
theorem rank_one_effect_shared_single (c s : ℝ) (wbar Δbar d : E) :
    ⟪c • wbar, ⟪d, s • Δbar⟫ • d⟫ = (c * s) * (⟪wbar, d⟫ * ⟪d, Δbar⟫) := by
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_smul_left]
  ring

/-- **The last claim of the cross-entropy proposition.** Under one shared readout direction with a single code and
every `cᵢ sᵢ > 0`, the mean over the pairs of `log (1 + exp (-(zᵢ + eᵢ(d))))`, with `eᵢ(d)` the first-order effect of
the rank-one interchange along `d`, is a strictly decreasing function of the mean effect `(1/n) ∑ᵢ eᵢ(d)`. -/
theorem ce_effect_seeking_shared (hn : 0 < n) (z : Fin n → ℝ) (c s : Fin n → ℝ) (hcs : ∀ i, 0 < c i * s i)
    (wbar Δbar : E) :
    ∃ g : ℝ → ℝ, StrictAnti g ∧ ∀ d : E,
      (1 / n : ℝ) * ∑ i, log (1 + exp (-(z i + ⟪c i • wbar, ⟪d, s i • Δbar⟫ • d⟫))) =
        g ((1 / n : ℝ) * ∑ i, ⟪c i • wbar, ⟪d, s i • Δbar⟫ • d⟫) := by
  obtain ⟨g, hg, hF⟩ := ce_effect_seeking hn z (κ := fun i => c i * s i) hcs (fun d : E => ⟪wbar, d⟫ * ⟪d, Δbar⟫)
  refine ⟨g, hg, fun d => ?_⟩
  simp only [rank_one_effect_shared_single]
  exact hF d

/-- **Corollary 4(i) for this objective.** If the mean effect `(1/n) ∑ᵢ κᵢ φ(d)` is the Rayleigh form `⟪d, M d⟫`
(Theorem 2(i)), a unit `d` minimises the mean loss over the unit sphere exactly when it reports the top eigenvalue,
and such a `d` lies in the top eigenspace. -/
theorem ce_selects_top [FiniteDimensional ℝ E]
    {k : ℕ} (hk : Module.finrank ℝ E = k) {T : E →ₗ[ℝ] E} (hT : T.IsSymmetric) (h0 : 0 < k)
    (hn : 0 < n) (z : Fin n → ℝ) {κ : Fin n → ℝ} (hκ : ∀ i, 0 < κ i) (φ : E → ℝ)
    (hmean : ∀ d, (1 / n : ℝ) * ∑ i, κ i * φ d = ⟪d, T d⟫) (d : E) (hd : ‖d‖ = 1) :
    ((∀ d' : E, ‖d'‖ = 1 → meanLogLoss z κ (φ d) ≤ meanLogLoss z κ (φ d')) ↔
        ⟪d, T d⟫ = hT.eigenvalues hk ⟨0, h0⟩) ∧
      (⟪d, T d⟫ = hT.eigenvalues hk ⟨0, h0⟩ → T d = hT.eigenvalues hk ⟨0, h0⟩ • d) := by
  obtain ⟨g, hg, hF⟩ := ce_effect_seeking hn z hκ φ
  have hL : ∀ d, meanLogLoss z κ (φ d) = g ⟪d, T d⟫ := fun d => by rw [hF, hmean]
  simp only [hL]
  exact kind1_selects_top hk hT h0 g hg d hd

end Paper
