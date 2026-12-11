/-!
AlpLab Connectome Laws — Integer Algebraic Lemmas for Companion Quartet (Papers #5-#8)
Scope note: This file checks integer algebraic identities, cross-multiplied arithmetic
inequalities, and scaled integer witnesses only (Pure Init Lean 4, --trust=0, zero Classical.choice).
It does NOT verify empirical connectome, morphological, or electrophysiological findings,
which are tested by the Python pipelines and zero-shared-code independent verifiers.
-/

namespace CompanionQuartetAlgebraicSoundness

/-! ## 1. Paper #5 (L1EM Whole-Brain Cable Dispersion & Commissural Sum-Path Stabilization) -/

/-- Soma-rooted path length to synapse `b` on an axon whose unique path from soma passes
    through the axon-dendrite split node at trunk distance `trunk`. -/
def somaPathThroughSplit (trunk branchFromSplit : Int) : Int :=
  trunk + branchFromSplit

/-- Theorem 5a (Unipolar Tree-Trunk Signed Cancellation Identity):
    For any two sibling synapses downstream of a shared soma-to-split trunk,
    their signed path difference is strictly invariant to `trunk`. -/
theorem unipolar_trunk_signed_cancellation (trunk bi bj : Int) :
    somaPathThroughSplit trunk bi - somaPathThroughSplit trunk bj = bi - bj := by
  unfold somaPathThroughSplit
  omega

/-- Theorem 5b (Unipolar Tree-Trunk Absolute Dispersion Cancellation):
    The absolute pairwise path difference `|L_soma(i) - L_soma(j)|` cancels `trunk` identically. -/
theorem unipolar_trunk_natAbs_cancellation (trunk bi bj : Int) :
    Int.natAbs (somaPathThroughSplit trunk bi - somaPathThroughSplit trunk bj) =
    Int.natAbs (bi - bj) := by
  rw [unipolar_trunk_signed_cancellation]

/-- Sum-path variance decomposition `Var(L_pre + L_post) = Var(L_pre) + Var(L_post) + 2*Cov`. -/
def sumPathVar (varPre varPost covPrePost : Int) : Int :=
  varPre + varPost + 2 * covPrePost

/-- Theorem 5c (Anti-Parallel Commissural Sum-Path Stabilization Criterion):
    Total pre-plus-post path variance is strictly smaller than the independent variance sum
    `varPre + varPost` if and only if `covPrePost < 0`. -/
theorem sum_variance_antiparallel_stabilization (varPre varPost covPrePost : Int) :
    sumPathVar varPre varPost covPrePost < varPre + varPost ↔ covPrePost < 0 := by
  unfold sumPathVar
  exact Iff.intro (fun h => by omega) (fun h => by omega)

/-- Zero-axiom scaled integer witness for Paper #5 commissural polarity inversion
    (`rho_ipsi = +129/1000 > 0` vs `rho_contra = -140/1000 < 0`). -/
theorem paper5_commissural_polarity_witness :
    sumPathVar 500 500 129 > 500 + 500 ∧
    sumPathVar 500 500 (-140) < 500 + 500 := by
  decide

/-! ## 2. Paper #6 (Ellipsoid-Body Two-Stage 3D Spatial-Residual Factorization & Mass Conservation) -/

/-- Theorem 6a (Two-Target Kernel Mass Conservation):
    Distributing presynaptic fan-out `w` across postsynaptic targets proportionally to
    nonnegative kernel weights `k1, k2` preserves total weighted mass `w * (k1 + k2)`. -/
theorem two_target_kernel_mass_conservation (w k1 k2 : Int) :
    w * k1 + w * k2 = w * (k1 + k2) := by
  rw [Int.mul_add]

/-- Theorem 6b (Exact Cross-Multiplied Two-Stage Spatial-Residual Factorization):
    Without division-by-zero, the uncancelled cross-multiplied equation equating
    `R_obs = (obsEL / totEL) / (obsEPG / totEPG)` with
    `R_spatial * R_residual = [(expEL / totEL) / (expEPG / totEPG)] * [(obsEL / expEL) / (obsEPG / expEPG)]`
    holds identically over `Int`:
    `(obsEL * totEPG) * ((totEL * expEPG) * (expEL * obsEPG)) =`
    `((expEL * totEPG) * (obsEL * expEPG)) * (totEL * obsEPG)`. -/
theorem two_stage_spatial_residual_factorization
    (obsEL obsEPG expEL expEPG totEL totEPG : Int) :
    (obsEL * totEPG) * ((totEL * expEPG) * (expEL * obsEPG)) =
    ((expEL * totEPG) * (obsEL * expEPG)) * (totEL * obsEPG) := by
  simp only [Int.mul_left_comm, Int.mul_comm]

/-! ## 3. Paper #7 (Neck Three-Hop 4-Motif Signed Flux Partition & Disinhibitory Cancellation) -/

def signACh : Int := 1
def signGABA : Int := -1

/-- Theorem 7a (Three-Hop Multiplicative Sign Table & Complete 4-Motif Partition):
    Serial `GABA -> GABA` disinhibition carries multiplicative sign `(-1)*(-1) = +1`,
    and net-excitatory/disinhibitory `(fCC + fGG)` plus net-inhibitory odd-GABA `(fCG + fGC)`
    partition total three-hop flux `fCC + fCG + fGC + fGG`. -/
theorem three_hop_multiplicative_signs_and_partition (fCC fCG fGC fGG : Int) :
    signACh * signACh = 1 ∧
    signACh * signGABA = -1 ∧
    signGABA * signACh = -1 ∧
    signGABA * signGABA = 1 ∧
    (fCC + fGG) + (fCG + fGC) = fCC + fCG + fGC + fGG := by
  unfold signACh signGABA
  refine ⟨rfl, rfl, rfl, rfl, ?_⟩
  omega

/-- Theorem 7b (Naive Last-Hop GABA Overestimation Bias Under Serial Disinhibition):
    The difference between naive last-hop GABA count `(fCG + fGG)` and true net-inhibitory
    odd-GABA flux `(fCG + fGC)` is `fGG - fGC`, which is strictly positive whenever `fGC < fGG`. -/
theorem naive_lasthop_vs_true_odd_gaba_bias (fCG fGC fGG : Int) :
    (fCG + fGG) - (fCG + fGC) = fGG - fGC ∧
    (fGC < fGG ↔ (fCG + fGC) < (fCG + fGG)) := by
  refine ⟨by omega, Iff.intro (fun h => by omega) (fun h => by omega)⟩

/-! ## 4. Paper #8 (Patch-seq Capacitance Visibility Duality & Thermal Capacitance Invariance) -/

/-- Theorem 8a (Cross-Multiplied Capacitance Visibility & Effective Membrane Resistance Duality):
    With `C_app = tau / R_in`, `C_anat = c_m * A_3D`, `eta_vis = C_app / C_anat`,
    and `R_m_eff = R_in * A_3D`, cross-multiplying `eta_vis * R_m_eff * c_m = tau` holds identically. -/
theorem capacitance_visibility_rm_eff_duality (tau rIn a3D cm : Int) :
    tau * ((rIn * a3D) * cm) = (tau * rIn) * (cm * a3D) := by
  have h1 : (rIn * a3D) * cm = rIn * (a3D * cm) := Int.mul_assoc rIn a3D cm
  have h2 : a3D * cm = cm * a3D := Int.mul_comm a3D cm
  have h3 : tau * (rIn * (cm * a3D)) = (tau * rIn) * (cm * a3D) := (Int.mul_assoc tau rIn (cm * a3D)).symm
  rw [h1, h2, h3]

/-- Theorem 8b (Thermal Conductance-Scaling Invariance of Apparent Somatic Capacitance):
    When warming scales membrane time constant `tau -> alpha * tau` and input resistance
    `rIn -> alpha * rIn` by a common conductance factor `alpha`, cross-multiplied apparent
    capacitance `(alpha * tau) / (alpha * rIn) = tau / rIn` holds identically. -/
theorem thermal_conductance_scaling_capacitance_invariance (alpha tau rIn : Int) :
    (alpha * tau) * rIn = tau * (alpha * rIn) := by
  rw [Int.mul_assoc alpha tau rIn, Int.mul_comm alpha (tau * rIn), Int.mul_assoc tau rIn alpha,
      Int.mul_comm rIn alpha]

/-- Zero-axiom scaled integer witness for Paper #8 Berg et al. (2021) L2/3 IT human vs mouse
    effective specific membrane resistance (`1625 > 3 * 541` in `0.01 kOhm*cm^2` units,
    even though `A_human = 12812 > A_mouse = 7620` and `R_in_human = 1521 > R_in_mouse = 741`). -/
theorem paper8_berg2021_l23_rm_eff_witness :
    12812 > 7620 ∧ 1521 > 741 ∧ 1625 > 3 * 541 := by
  decide

#print axioms unipolar_trunk_signed_cancellation
#print axioms unipolar_trunk_natAbs_cancellation
#print axioms sum_variance_antiparallel_stabilization
#print axioms paper5_commissural_polarity_witness
#print axioms two_target_kernel_mass_conservation
#print axioms two_stage_spatial_residual_factorization
#print axioms three_hop_multiplicative_signs_and_partition
#print axioms naive_lasthop_vs_true_odd_gaba_bias
#print axioms capacitance_visibility_rm_eff_duality
#print axioms thermal_conductance_scaling_capacitance_invariance
#print axioms paper8_berg2021_l23_rm_eff_witness


/-- Zero-axiom scaled integer witness for Paper #6 FlyWire two-stage decomposition
    (`658 * 163 = 107254 > 100000`, i.e. `6.58x` 3D cable exposure times `1.63x` local conversion `> 10x`). -/
theorem paper6_flywire_two_stage_witness :
    658 > 100 ∧ 163 > 100 ∧ 658 * 163 = 107254 := by
  decide

/-- Zero-axiom scaled integer witness for Paper #7 three-hop disinhibitory bias
    (`MaleCNS` pooled motif shares in `0.1%` units: `fCC = 313, fCG = 278, fGC = 128, fGG = 281`,
    so naive last-hop GABA `559 > 406` true odd-GABA net inhibition by `+153 = 281 - 128`). -/
theorem paper7_three_hop_disinhibitory_witness :
    (278 + 281) - (278 + 128) = 281 - 128 ∧ (278 + 128) < (278 + 281) := by
  decide

#print axioms paper6_flywire_two_stage_witness
#print axioms paper7_three_hop_disinhibitory_witness

end CompanionQuartetAlgebraicSoundness
