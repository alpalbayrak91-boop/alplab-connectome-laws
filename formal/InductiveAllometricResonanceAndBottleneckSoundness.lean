/-!
AlpLab Connectome Laws — Integer Algebraic Lemmas (Papers #3 & #4: RLC Polynomial Identities, Two-Level Slope Sign & Flux Pruning)
Scope note: This file checks integer algebraic identities and cross-multiplied arithmetic
inequalities only (Pure Init Lean 4, --trust=0). It does NOT verify empirical connectome,
transcriptomic, or electrophysiological findings, which are tested by the Python/C++ pipelines.

-/

namespace InductiveAllometricAndBottleneck

/-- Capacitive scale coefficient `A = a^2` where `a = C_m / tau_h`. -/
def capTerm (a : Int) : Int := a * a

/-- Restorative HCN1 inductive numerator `B = g_h * (2*a + 2*g_L + g_h)`. -/
def indTerm (a g_L g_h : Int) : Int := g_h * (2 * a + 2 * g_L + g_h)

/-- Reduced inverse-impedance polynomial `D(w) = A*w^2 + K*w + B` for `w = 1 + (omega*tau_h)^2 >= 1`,
    satisfying `|Z(w)|^2 = w / D(w)`. -/
def invImpedanceReduced (A K B w : Int) : Int := A * w * w + K * w + B

/-- Exact algebraic cross-difference lemma:
    `w1 * D(w2) - w2 * D(w1) = (w2 - w1) * (A * w1 * w2 - B)`. -/
theorem inv_impedance_cross_diff (A K B w1 w2 : Int) :
    w1 * invImpedanceReduced A K B w2 - w2 * invImpedanceReduced A K B w1 =
    (w2 - w1) * (A * w1 * w2 - B) := by
  unfold invImpedanceReduced
  have h1 : w1 * (A * w2 * w2 + K * w2 + B) = A * w1 * w2 * w2 + K * w1 * w2 + B * w1 := by
    rw [Int.mul_add, Int.mul_add]
    have ha : w1 * (A * w2 * w2) = A * w1 * w2 * w2 := by
      rw [Int.mul_assoc A w2 w2, ← Int.mul_assoc w1 A (w2 * w2), Int.mul_comm w1 A,
          ← Int.mul_assoc (A * w1) w2 w2]
    have hk : w1 * (K * w2) = K * w1 * w2 := by
      rw [← Int.mul_assoc w1 K w2, Int.mul_comm w1 K]
    have hb : w1 * B = B * w1 := Int.mul_comm w1 B
    rw [ha, hk, hb]
  have h2 : w2 * (A * w1 * w1 + K * w1 + B) = A * w1 * w2 * w1 + K * w1 * w2 + B * w2 := by
    rw [Int.mul_add, Int.mul_add]
    have ha : w2 * (A * w1 * w1) = A * w1 * w2 * w1 := by
      rw [Int.mul_assoc A w1 w1, ← Int.mul_assoc w2 A (w1 * w1), Int.mul_comm w2 A,
          ← Int.mul_assoc (A * w2) w1 w1,
          Int.mul_assoc A w2 w1, Int.mul_comm w2 w1, ← Int.mul_assoc A w1 w2]
    have hk : w2 * (K * w1) = K * w1 * w2 := by
      rw [Int.mul_comm w2 (K * w1)]
    have hb : w2 * B = B * w2 := Int.mul_comm w2 B
    rw [ha, hk, hb]
  have h3 : (w2 - w1) * (A * w1 * w2 - B) =
      (A * w1 * w2 * w2 - A * w1 * w2 * w1) - (B * w2 - B * w1) := by
    rw [Int.mul_sub, Int.sub_mul, Int.sub_mul]
    have hl1 : w2 * (A * w1 * w2) = A * w1 * w2 * w2 := Int.mul_comm w2 (A * w1 * w2)
    have hl2 : w1 * (A * w1 * w2) = A * w1 * w2 * w1 := Int.mul_comm w1 (A * w1 * w2)
    have hr1 : w2 * B = B * w2 := Int.mul_comm w2 B
    have hr2 : w1 * B = B * w1 := Int.mul_comm w1 B
    rw [hl1, hl2, hr1, hr2]
  rw [h1, h2, h3]
  omega

/-- Theorem 1a (Subcritical & Zero-HCN1 Low-Pass Collapse):
    Whenever `0 < A` and `B <= A` (including `g_h = 0`, where `B = 0`, and uncompensated
    allometric expansion where `B <= A`), for all `1 <= w1 < w2`,
    `w2 * D(w1) < w1 * D(w2)`, i.e., `|Z(w2)|^2 < |Z(w1)|^2` strictly decays across all frequencies. -/
theorem hcn_subcritical_and_zero_lowpass_collapse
    (A K B w1 w2 : Int)
    (hA : 0 < A)
    (hBA : B <= A)
    (hw1 : 1 <= w1)
    (hw12 : w1 < w2) :
    w2 * invImpedanceReduced A K B w1 < w1 * invImpedanceReduced A K B w2 := by
  have hdiff := inv_impedance_cross_diff A K B w1 w2
  have hw2_ge2 : 2 <= w2 := by omega
  have hw1w2 : 2 <= w1 * w2 := by
    have hm1 : 1 * 2 <= w1 * 2 := Int.mul_le_mul_of_nonneg_right hw1 (by omega)
    have hm2 : w1 * 2 <= w1 * w2 := Int.mul_le_mul_of_nonneg_left hw2_ge2 (by omega)
    omega
  have hAw1w2 : 2 * A <= A * (w1 * w2) := by
    have hm : A * 2 <= A * (w1 * w2) := Int.mul_le_mul_of_nonneg_left hw1w2 (by omega)
    omega
  have hAw_assoc : A * (w1 * w2) = A * w1 * w2 := by rw [Int.mul_assoc]
  have h_factor2 : 0 < A * w1 * w2 - B := by omega
  have h_factor1 : 0 < w2 - w1 := by omega
  have h_prod : 0 < (w2 - w1) * (A * w1 * w2 - B) := Int.mul_pos h_factor1 h_factor2
  omega

/-- Corollary 1a' (Zero Inductive HCN1 `g_h = 0` Guarantees Strict Low-Pass Collapse): -/
theorem hcn_zero_strict_lowpass_decay
    (a K g_L w1 w2 : Int)
    (ha : 0 < a)
    (hw1 : 1 <= w1)
    (hw12 : w1 < w2) :
    w2 * invImpedanceReduced (capTerm a) K (indTerm a g_L 0) w1 <
    w1 * invImpedanceReduced (capTerm a) K (indTerm a g_L 0) w2 := by
  have hA : 0 < capTerm a := Int.mul_pos ha ha
  have hB : indTerm a g_L 0 = 0 := by unfold indTerm; omega
  have hBA : indTerm a g_L 0 <= capTerm a := by omega
  exact hcn_subcritical_and_zero_lowpass_collapse (capTerm a) K (indTerm a g_L 0) w1 w2 hA hBA hw1 hw12

/-- Theorem 1b (Strict Interior Resonance Peak Optimality at `B = A * w0^2` with `w0 > 1`):
    For every positive frequency `w != w0` (including DC `w = 1`), `|Z(w)|^2 < |Z(w0)|^2`:
    `w * D(w0) < w0 * D(w)` via exact square completion `w0*D(w) - w*D(w0) = A*w0*(w - w0)^2 > 0`. -/
theorem hcn_interior_resonance_peak_optimality
    (A K w0 w : Int)
    (hA : 0 < A)
    (hw0 : 1 < w0)
    (hne : w ≠ w0) :
    w * invImpedanceReduced A K (A * w0 * w0) w0 <
    w0 * invImpedanceReduced A K (A * w0 * w0) w := by
  have hdiff := inv_impedance_cross_diff A K (A * w0 * w0) w0 w
  have h_eq : (w - w0) * (A * w0 * w - A * w0 * w0) = (A * w0) * ((w - w0) * (w - w0)) := by
    have hsub : A * w0 * w - A * w0 * w0 = (A * w0) * (w - w0) := by
      rw [Int.mul_sub]
    rw [hsub, Int.mul_comm (w - w0) ((A * w0) * (w - w0)), Int.mul_assoc]
  have hAw0_pos : 0 < A * w0 := Int.mul_pos hA (by omega)
  have hsq_pos : 0 < (w - w0) * (w - w0) := by
    cases Int.lt_or_gt_of_ne hne with
    | inl hlt =>
      have hneg : w - w0 < 0 := by omega
      have hp : 0 < (-(w - w0)) * (-(w - w0)) := Int.mul_pos (by omega) (by omega)
      have heq_neg : (-(w - w0)) * (-(w - w0)) = (w - w0) * (w - w0) := by
        rw [Int.neg_mul_neg]
      omega
    | inr hgt =>
      exact Int.mul_pos (by omega) (by omega)
  have hprod_pos : 0 < (A * w0) * ((w - w0) * (w - w0)) := Int.mul_pos hAw0_pos hsq_pos
  omega

/-- Theorem 1c (Allometric Proportional HCN1 Scaling Invariance):
    When dendritic membrane area scales by any `s > 0` (`a' = s*a, g_L' = s*g_L`, dropping `R_in` by `1/s`),
    proportional scaling of restorative HCN1 conductance (`g_h' = s*g_h`) scales both `A` and `B`
    quadratically by `s^2`, locking the exact squared resonance frequency ratio `B'/A' == B/A`. -/
theorem allometric_proportional_hcn_locks_resonance_fixed_point
    (s a g_L g_h : Int) :
    indTerm (s * a) (s * g_L) (s * g_h) * capTerm a =
    indTerm a g_L g_h * capTerm (s * a) := by
  unfold indTerm capTerm
  have hlin : 2 * (s * a) + 2 * (s * g_L) + s * g_h = s * (2 * a + 2 * g_L + g_h) := by
    rw [Int.mul_add, Int.mul_add]
    have ha2 : 2 * (s * a) = s * (2 * a) := by
      rw [← Int.mul_assoc 2 s a, Int.mul_comm 2 s, Int.mul_assoc s 2 a]
    have hg2 : 2 * (s * g_L) = s * (2 * g_L) := by
      rw [← Int.mul_assoc 2 s g_L, Int.mul_comm 2 s, Int.mul_assoc s 2 g_L]
    rw [ha2, hg2]
  rw [hlin]
  have lhs_eq : (s * g_h) * (s * (2 * a + 2 * g_L + g_h)) * (a * a) =
      (s * s) * (a * a) * (g_h * (2 * a + 2 * g_L + g_h)) := by
    let M := 2 * a + 2 * g_L + g_h
    calc
      (s * g_h) * (s * M) * (a * a) = s * (g_h * (s * M)) * (a * a) := by rw [Int.mul_assoc s g_h (s * M)]
      _ = s * (s * (g_h * M)) * (a * a) := by
        rw [← Int.mul_assoc g_h s M, Int.mul_comm g_h s, Int.mul_assoc s g_h M]
      _ = (s * s) * (g_h * M) * (a * a) := by rw [← Int.mul_assoc s s (g_h * M)]
      _ = (s * s) * ((g_h * M) * (a * a)) := by rw [Int.mul_assoc (s * s) (g_h * M) (a * a)]
      _ = (s * s) * ((a * a) * (g_h * M)) := by rw [Int.mul_comm (g_h * M) (a * a)]
      _ = (s * s) * (a * a) * (g_h * M) := by rw [← Int.mul_assoc (s * s) (a * a) (g_h * M)]
  have rhs_eq : (g_h * (2 * a + 2 * g_L + g_h)) * ((s * a) * (s * a)) =
      (s * s) * (a * a) * (g_h * (2 * a + 2 * g_L + g_h)) := by
    let M := 2 * a + 2 * g_L + g_h
    have hsa : (s * a) * (s * a) = (s * s) * (a * a) := by
      calc
        (s * a) * (s * a) = s * (a * (s * a)) := by rw [Int.mul_assoc s a (s * a)]
        _ = s * (s * (a * a)) := by rw [← Int.mul_assoc a s a, Int.mul_comm a s, Int.mul_assoc s a a]
        _ = (s * s) * (a * a) := by rw [← Int.mul_assoc s s (a * a)]
    rw [hsa, Int.mul_comm (g_h * M) ((s * s) * (a * a)), Int.mul_assoc]
  rw [lhs_eq, rhs_eq]

/-- Theorem 1d (Empirical L5 ET Witness: Uncompensated 3.34x Expansion Collapses Resonance,
    Allometric HCN1 Surge Restores Supercritical Theta Resonance):
    Scaled by 10x (`a = 45` from `180 pF / 40 ms = 4.5 nS`, `g_L = 52`, `g_h = 30`): Mouse satisfies
    `B > A` (`6720 > 2025`), uncompensated 334/100 expansion flips to `B_uncomp < A_scaled`
    (`21540000 < 22591225`, low-pass collapse!), whereas allometric HCN1 compensation restores `B' > A'`. -/
theorem l5_et_uncompensated_collapse_and_allometric_rescue_witness :
    capTerm 45 < indTerm 45 52 30 ∧
    indTerm (334 * 45) (334 * 52) (100 * 30) < capTerm (334 * 45) ∧
    capTerm (334 * 45) < indTerm (334 * 45) (334 * 52) (334 * 30) := by
  decide

/-- Theorem 2a (Two-Level Allometric Simpson's Reversal):
    Whenever within-species morphological scaling is strictly positive in both Mouse and Human
    (`xm1 < xm2, ym1 < ym2` and `xh1 < xh2, yh1 < yh2`), Human dendrites are longer
    (`xm1 + xm2 < xh1 + xh2`), and Human baseline channel ratio shifts downward
    (`yh1 + yh2 < ym1 + ym2`), both within-species slopes are strictly positive (`> 0`)
    WHILE the cross-species centroid slope is strictly negative (`< 0`). -/
theorem allometric_simpson_paradox_soundness
    (xm1 ym1 xm2 ym2 xh1 yh1 xh2 yh2 : Int)
    (hxm : xm1 < xm2)
    (hym : ym1 < ym2)
    (hxh : xh1 < xh2)
    (hyh : yh1 < yh2)
    (hx_cross : xm1 + xm2 < xh1 + xh2)
    (hy_cross : yh1 + yh2 < ym1 + ym2) :
    0 < (xm2 - xm1) * (ym2 - ym1) ∧
    0 < (xh2 - xh1) * (yh2 - yh1) ∧
    ((xh1 + xh2) - (xm1 + xm2)) * ((yh1 + yh2) - (ym1 + ym2)) < 0 := by
  refine ⟨?_, ?_, ?_⟩
  · exact Int.mul_pos (by omega) (by omega)
  · exact Int.mul_pos (by omega) (by omega)
  · exact Int.mul_neg_of_pos_of_neg (by omega) (by omega)

/-- Theorem 2b (Empirical Berg et al. 2021 Human vs Mouse L2/3 Integer Witness, 1000x scaled):
    Mouse L2/3: `(240, 4200)` to `(341, 4544)` (mean L_apical = 290.5 um, up/down = 4.372).
    Human L2/3: `(450, 3052)` to `(834, 4000)` (mean L_apical = 642.0 um, up/down = 3.526).
    Both within-species slopes are strictly positive while Human cross-species mean is lower! -/
theorem berg2021_human_mouse_l23_simpson_witness :
    0 < (341 - 240 : Int) * (4544 - 4200) ∧
    0 < (834 - 450 : Int) * (4000 - 3052) ∧
    (240 + 341 : Int) < (450 + 834) ∧
    (3052 + 4000 : Int) < (4200 + 4544) := by
  decide

/-- Theorem 3a (Neck Bottleneck Source-Level VNC Corollary Pruning vs Brain-Entry Cancellation):
    For sensory surprise `s`, motor reafference `r`, VNC disynaptic GABA pruning `c` (`0 < c <= r`),
    and ascending neck channel capacity `c_max` with `c_max < s + r` and `s + (r - c) <= c_max`:
    (1) VNC source pruning strictly reduces linear ascending flux `s + (r - c) < s + r`;
    (2) VNC source pruning strictly reduces quadratic metabolic cost `(s + (r - c))^2 < (s + r)^2`;
    (3) Brain-entry cancellation saturates/clips the neck (`c_max < s + r`) whereas VNC source
        pruning stays lossless (`s + (r - c) <= c_max`) with identical unclipped residual `s`. -/
theorem vnc_source_pruning_strictly_reduces_neck_load_and_prevents_clipping
    (s r c c_max : Nat)
    (hc_pos : 0 < c)
    (hc_le : c <= r)
    (h_clip_post : c_max < s + r)
    (h_safe_pre : s + (r - c) <= c_max) :
    s + (r - c) < s + r ∧
    (s + (r - c)) * (s + (r - c)) < (s + r) * (s + r) ∧
    (s + (r - c) <= c_max ∧ c_max < s + r) ∧
    (s + (r - c)) + c - r = s := by
  have h_flux : s + (r - c) < s + r := by have := hc_pos; omega
  have h_pos_sr : 0 < s + r := by omega
  have h_sq : (s + (r - c)) * (s + (r - c)) < (s + r) * (s + r) := by
    have hm1 : (s + (r - c)) * (s + (r - c)) <= (s + (r - c)) * (s + r) :=
      Nat.mul_le_mul_left (s + (r - c)) (Nat.le_of_lt h_flux)
    have hm2 : (s + (r - c)) * (s + r) < (s + r) * (s + r) :=
      Nat.mul_lt_mul_of_pos_right h_flux h_pos_sr
    exact Nat.lt_of_le_of_lt hm1 hm2
  refine ⟨h_flux, h_sq, ⟨h_safe_pre, h_clip_post⟩, ?_⟩
  omega

/-- Theorem 3b (Empirical MaleCNS v0.9 & Female BANC v888 Disynaptic VNC Pure-GABA Gate Witness):
    10,000x scaled pure-GABA fraction `GABA / (ACh + GABA)` from `DN_ACh -> VNC_INT -> AN` vs `MOTOR`:
    MaleCNS: `6188 >= 4314 + 1874` (61.88% vs 43.14%); BANC (SA-excluded): `6792 >= 5386 + 1405` (67.92% vs 53.86%). -/
theorem malecns_and_banc_vnc_disynaptic_gaba_gate_witness :
    (4314 + 1874 <= 6188) ∧
    (5386 + 1405 <= 6792) := by
  decide

#print axioms inv_impedance_cross_diff
#print axioms hcn_subcritical_and_zero_lowpass_collapse
#print axioms hcn_zero_strict_lowpass_decay
#print axioms hcn_interior_resonance_peak_optimality
#print axioms allometric_proportional_hcn_locks_resonance_fixed_point
#print axioms l5_et_uncompensated_collapse_and_allometric_rescue_witness
#print axioms allometric_simpson_paradox_soundness
#print axioms berg2021_human_mouse_l23_simpson_witness
#print axioms vnc_source_pruning_strictly_reduces_neck_load_and_prevents_clipping
#print axioms malecns_and_banc_vnc_disynaptic_gaba_gate_witness

end InductiveAllometricAndBottleneck
