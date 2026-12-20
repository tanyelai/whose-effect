# The paper's theorems in Lean

The paper's proved statements are checked here in Lean 4 with Mathlib (versions pinned in `lean-toolchain` and
`lakefile.toml`). The few that are not, and why, are listed at the end.

```bash
cd lean
lake exe cache get      # once: Mathlib's prebuilt files
lake build              # builds everything in Paper/, with no sorry
```

Each theorem rests only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`). To see this for one,
put `import Paper` and `#print axioms Paper.<name>` in a file and run `lake env lean <file>` in `lean/` after the build.

**Reading the table.** Statement numbers are the paper's, and its Appendix A.15 lists every statement that is checked;
the table below adds their files and a few supporting lemmas. Mathlib numbers eigenvalues from 0 in decreasing order, so the
paper's `λ₁` and `λ_D` sit at indices `0` and `n - 1`.

**What "first order" means.** For pair `i`, a patch `v` changes the output by `⟪wᵢ, v⟫` to first order, with `wᵢ` the
gradient at the midpoint of the full swap. Lean checks the paper's first-order statements as exact statements about that
quantity. The step from the network to it is the expansion of Appendix A.1, checked too: the second-order term exactly
(`midpoint_second_order` and the lemmas after it), and the remainder bounded by the third derivative, along the segment for
the full swap (`full_swap_third_order`) and along the two segments from the midpoint for any other patch
(`general_patch_third_order`). Lean asks a little more than the paper, `F` differentiable everywhere and the paths `C³` on all
of ℝ; the networks measured are smooth everywhere.

| paper | statement | Lean (file in `Paper/`) |
|---|---|---|
| Prop. 1 | complete-cut identity, `G(C) = T` | `complete_cut_identity` (`CompleteCut`) |
| Thm. 2(i) | the rank-one mean effect is `dᵀMd`; it takes exactly the values in `[λ_D, λ₁]` (dimension ≥ 2) | `rank_one_effect_eq`, `rank_one_effect_range` (`Range`); `rayleigh_range` (`Rayleigh`) |
| Thm. 2(ii) | the own interchange has mean effect `tr M = ∑ λⱼ`; third order for the full swap | `trace_effM`, `trace_effM_eq_sum_eigenvalues` (`Range`); `full_swap_third_order` (`Expansion`) |
| Thm. 2(iii) | rank `k`: mean effect `tr(PᵀMP)`, between the sums of the `k` smallest and `k` largest eigenvalues (Ky Fan) | `rank_k_effect`, `kyfan_upper`, `kyfan_lower` (`KyFan`) |
| Prop. 14 (App. A.11) | a larger rank does not raise the top: every rank-`k` interchange stays at or below the rank-one top, and for every `k < D` some rank-`k` interchange reaches it | `natural_rank_k_le`, `natural_rank_k_attained`, `natural_rank_k_exists` (`RankK`) |
| Thm. 2(iv) | single pair: `λ₁ = (wᵀΔ + ‖w‖‖Δ‖)/2 ≥ wᵀΔ`, equality iff parallel with `wᵀΔ ≥ 0` | `top_eigenvalue_single`, `top_ge_trace_single` (`Range`); `two_vector_isGreatest`, `two_vector_eq_iff` (`TwoVector`) |
| Thm. 2, any basis | along any orthonormal basis the rank-one effects sum to the trace, so one exceeds it exactly when the others sum below zero; grouped into orthogonal parts of any rank (Eq. (4)), the parts' effects, each the sum of its rank-one effects, sum to the trace | `sum_rank_one_effects_basis`, `rank_one_exceeds_iff_rest_negative`, `part_effect_eq_sum_rank_one`, `sum_part_effects_basis` (`AnyBasis`) |
| Ex. 1 | two dimensions, `Δ = (1, 0)`, `w = (1, 1)`: trace `1`, the variable's direction `1`; the bisector and the orthogonal direction are eigenvectors with effects `(1 + √2)/2 ≈ 1.207` and `(1 - √2)/2 ≈ -0.207`, and move the state by `±√2/4 ≈ 0.354` along the second coordinate; with `w = (0, 1)` the trace is `0` and the bisector gives `1/2` | `two_dimensions_example` (`ExampleTwo`) |
| Cor. 4(i) | an effect-seeking objective in pure form selects the top eigenspace and reports `λ₁`; excess `-∑_{j≥2} λⱼ` | `kind1_selects_top`, `top_sub_trace` (`Selection`); `effM_shared_readout` (`Natural`) |
| Cor. 4(ii) | a target-aimed objective in pure form selects the level set when it is non-empty, which holds iff `λ_D ≤ τ ≤ λ₁` | `kind2_selects_level` (`Selection`) |
| Cor. 4(iii) | with `τ = T` it reaches `T` exactly when `T ∈ [λ_D, λ₁]` (always under Prop. 3, not in general) | `kind2_reaches_trace_iff` (`Selection`); `natural_trace_mem_range` (`Natural`); `counterexample_undershoot` (`Counterexamples`) |
| Section 3.1, Eq. (4): whose effect the excess is | where the whole effect is positive, a part exceeds it only through its component perpendicular to `Δ`, which moves the output by at least the excess; the `1.207` example is `confined_example` | `part_exceeds_through_perpendicular`, `part_exceeds_only_perpendicular` (`Perpendicular`) |
| Prop. 5(i) | cross-entropy of the source label has derivative `p_b`, the base label's probability, in that label's logit | `crossEntropy_deriv_base` (`Trapezoid`) |
| Prop. 5(i)-(iii) | (i) `-log p_s = log(1 + e^{-z}) - log m` with `m = p_s + p_b`; in the base label's logit the two terms have derivatives `p_b/m` and `-p_b(1 - m)/m`, which sum to `p_b` (that of `-log p_s`, as in `crossEntropy_deriv_base`); (ii) near the base run, the mean of `log(1 + e^{-(zᵢ + t eᵢ)})` has derivative `-(1/n) ∑ qᵢeᵢ` at `t = 0`, with `qᵢ = 1/(1 + e^{zᵢ}) = p_b/m`, and `-q` times the mean effect when every `qᵢ = q`; (iii) with `eᵢ(d) = κᵢ f(d)`, `κᵢ > 0`, the mean of the first term is a strictly decreasing function of the mean effect, so effect-seeking in pure form, and selects the top as in Cor. 4(i); under one shared readout direction `wᵢ = cᵢw̄` with a single code `Δᵢ = sᵢΔ̄`, `eᵢ(d) = cᵢsᵢ (w̄ᵀd)(dᵀΔ̄)`, so this holds when every `cᵢsᵢ > 0` | `ce_split`, `hasDerivAt_logistic_term`, `hasDerivAt_mass_term`, `ce_split_deriv`, `crossEntropy_eq_neg_log_probS`, `probB_eq_softmax`; `ce_first_order`, `ce_first_order_equal_share`, `baseShare_eq`; `meanLogLoss_strictAnti`, `meanLogLoss_eq_comp`, `ce_effect_seeking`, `ce_selects_top`, `rank_one_effect_shared_single`, `ce_effect_seeking_shared` (`CrossEntropySplit`) |
| Prop. 3 | one shared direction (a shared readout direction or a single code): `e(d) = (dᵀw̄)(dᵀm)`, `tr M = w̄ᵀm`; both natural directions land on the trace; the angle formulas `e(d)/tr M = 1 + sin φ sin(θ - φ)/cos θ` and `λ₁/tr M = (1 + 1/cos θ)/2`, every direction strictly between exceeds the trace, the top is the bisector | `effM_shared_readout`, `effM_single_code`, `natural_effect`, `natural_trace`, `natural_endpoints`, `natural_arc`, `natural_top_ratio`, `natural_between_exceeds`, `natural_top_bisector` (`Natural`) |
| Prop. 7, Cor. 9 | the door: the largest rank-one score change, the logistic bounds on the attention weight, the unread difference | `door_max`, `softmax_eq_sigm`, `door_shut`, `door_open`, `door_unread` (`Door`) |
| Prop. 8 | the trace's error on a mirrored set: for every path of degree at most four the midpoint's error is exactly `-1/2` of the trapezoid's and Simpson's combination is `T`; the errors of a cubic; the mirror's terms | `midpoint_error_neg_half`, `simpson_exact`, `trapezoid_error_cubic`, `midpoint_error_cubic`, `mirror_terms` (`Trapezoid`) |
| Props. 11 and 12 | with `|g⁽⁵⁾| ≤ L` the relation holds up to `L/480` and Simpson's rule up to `L/720`; the leading orders with `|g⁽⁴⁾| ≤ L₄` | `midpoint_neg_half_remainder`, `simpson_remainder`, `trapezoid_leading_order`, `midpoint_leading_order` (`TrapezoidRemainder`) |
| Prop. 13 | attribution patching's second-order term cancels on a mirrored pair; along the path, the base-point trace is within `L/8` of the midpoint trace on a mirrored pair at a complete cut (`L` bounds `g'''` on `[0, 1]`, third order) and a single pair's term within `L₂/2` (`L₂` bounds `g''`, second order) | `atp_mirrored` (`Expansion`); `atp_mirrored_third_order`, `atp_single_second_order` (`TrapezoidRemainder`) |
| Prop. 6 | test pairs drawn with weights `π ≥ 0` around the mean `M̄ = ∑ π_ω A_ω`: a fixed unit `d` has expected Rayleigh quotient `dᵀM̄d ≤ λ₁(M̄)`, and `λ₁(M̄) ≤ ∑ π_ω λ₁(A_ω)`; `λ₁` is the supremum of the Rayleigh quotient over unit vectors, reached, and equal to the top eigenvalue | `bracket_fixed_direction`, `bracket_top_eigenvalue`, `topEig_eq_eigenvalue`, `exists_topEig` (`Bracket`) |
| App. A.1, Lemma 10 | the midpoint expansion: second-order term `½ vᵀH(v-Δ)`, zero for the full swap, its rank-one form, cancelled by a mirrored pair | `midpoint_second_order`, `full_swap_second_order`, `rank_one_second_order`, `mirrored_second_order` (`Expansion`) |
| App. A.1, general patch | `F(h_b + v) - F(h_b) = ⟪w, v⟫ + ½ D²F(c)(v, v - Δ) + R`, `|R| ≤ (L_a + L_b)/6` | `general_patch_third_order` (`GeneralPatch`) |
| Lemma 10, a pair and its mirror | the two errors of the midpoint's first-order value add up to two central-difference remainders | `mirror_pair_error_eq`, `central_difference_le`, `hasDerivAt_line` (`MirrorCancel`) |
| App. A.1, one dimension | `|φ(1) - φ(-1) - 2φ'(0)| ≤ L/3` when `|φ'''| ≤ L` on `[-1, 1]`; `1/3` is sharp | `symm_diff_first_order`, `symm_diff_first_order_sharp` (`SymmetricDifference`) |
| Prop. 15 (App. A.12) | confinement: one code makes the rank-one interchange the own one; the compression keeps the trace of `M`; the confined top (also "size alone"); the `1.207 tr M` example | `single_code_rank_one`, `confined_trace`, `confined_two_vector`, `confined_example` (`Confinement`) |
| App. A.13 | an indefinite `M` with the top below the trace; the first-order undershoot; a per-pair squared error not minimised where the mean effect is `T` | `counterexample_indefinite`, `counterexample_undershoot`, `counterexample_sq_error` (`Counterexamples`) |
| Prop. 16 (App. A.13) | the per-pair squared error's exact minimum and its minimisers' mean effect; with one readout direction for every pair the loss reaches `0` and every minimiser's mean effect is `T` | `sq_error_lower_bound`, `sq_error_attained`, `sq_error_minimiser_mean`, `sq_error_shared_readout` (`SqErrorMinimiser`) |
| Prop. 17 (App. A.14) | a saturating cap makes first order undershoot | `hermite_hadamard_deriv`, `cap_undershoot` (`CapUndershoot`) |

**Not formalised, and why.**

- Statements about trained models are measurements, not theorems. Appendix A.12's "size alone" values follow from
  `confined_two_vector` with the expected share of a random projection, which is not formalised.
- Prop. 3's angle statements are proved in the parametrisation `ŵ = cos θ m̂ + sin θ u` with orthonormal `m̂, u`, which is
  how the angle `θ = ∠(w̄, m)` is defined in their span (`u` is the normalised component of `ŵ` orthogonal to `m̂`).
- Prop. 1 is proved for any network whose output factors through the states at the cut and side inputs that agree; that
  the cuts of Definition 3 factor in this way is the content of the definition, not a theorem.
- Appendix A.14: the facts about `c·tanh(·/c)` (`g'` convex past `0.66c`, decreasing in `|o|`) and how often the hypotheses
  hold in Gemma-2's pairs are measured.
