/-!
AlpLab Connectome Laws — Integer Algebraic Lemmas for Paper #9 (Cortical Column LCA Trunk/Myelin Cancellation & Dendritic Tree Geodesics)
Scope note: This file checks integer algebraic identities, cross-multiplied scale invariance,
tree-geodesic vs radial-depth inequalities, and scaled integer witnesses only
(Pure Init Lean 4, --trust=0, zero Classical.choice).
It does NOT verify empirical MICrONS connectome or conduction measurements,
which are tested by the Python pipeline and zero-shared-code HLD+QR verifier.
-/

namespace Paper9LcaTrunkAndGeodesicSoundness

/-- Soma-to-terminal latency or path length decomposed at the lowest common ancestor `w = LCA(i, j)`:
    `tau(v) = tauTrunk + tauPostLCA`. -/
def somaViaLca (tauTrunk tauPostLca : Int) : Int :=
  tauTrunk + tauPostLca

/-- Theorem 9a (Exact LCA Trunk-Myelination Cancellation Identity):
    Replacing an unmyelinated shared soma-to-LCA trunk delay `tauTrunk` by any arbitrary
    myelinated trunk delay `tauTrunkMyel` leaves the pairwise sibling arrival-time difference
    `|tau(i) - tau(j)|` strictly unchanged and equal to `|tauPostI - tauPostJ|`. -/
theorem lca_proximal_myelin_trunk_cancellation
    (tauTrunk tauTrunkMyel tauPostI tauPostJ : Int) :
    Int.natAbs (somaViaLca tauTrunkMyel tauPostI - somaViaLca tauTrunkMyel tauPostJ) =
    Int.natAbs (somaViaLca tauTrunk tauPostI - somaViaLca tauTrunk tauPostJ) ∧
    Int.natAbs (somaViaLca tauTrunkMyel tauPostI - somaViaLca tauTrunkMyel tauPostJ) =
    Int.natAbs (tauPostI - tauPostJ) := by
  unfold somaViaLca
  have h1 : (tauTrunkMyel + tauPostI) - (tauTrunkMyel + tauPostJ) = tauPostI - tauPostJ := by omega
  have h2 : (tauTrunk + tauPostI) - (tauTrunk + tauPostJ) = tauPostI - tauPostJ := by omega
  rw [h1, h2]
  exact ⟨rfl, rfl⟩

/-- Theorem 9b (Cross-Multiplied Reference Velocity/Calibre Scale Invariance):
    Scaling every segment conduction delay by any global reference constant `c` (`v_0^{-1} * sqrt(r_0)`)
    preserves all cross-multiplied sibling/non-sibling and class delay ratios identically. -/
theorem calibre_reference_scale_ratio_invariance (c tauA tauB tauA' tauB' : Int) :
    tauA * tauB' = tauA' * tauB →
    (c * tauA) * (c * tauB') = (c * tauA') * (c * tauB) := by
  intro h
  have hL : (c * tauA) * (c * tauB') = (c * c) * (tauA * tauB') := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  have hR : (c * tauA') * (c * tauB) = (c * c) * (tauA' * tauB) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  rw [hL, hR, h]

/-- Postsynaptic dendritic tree geodesic distance `L(i) + L(j) - 2 * L(LCA_post(i, j))`. -/
def dendriticTreeGeodesic (lSomaI lSomaJ lLca : Int) : Int :=
  lSomaI + lSomaJ - 2 * lLca

/-- Theorem 9c (Exact LCA Decomposition of Postsynaptic Dendritic Tree Geodesic):
    When `lSomaI = lLca + bI` and `lSomaJ = lLca + bJ`, the tree geodesic equals `bI + bJ`. -/
theorem dendritic_lca_geodesic_decomposition (lLca bI bJ : Int) :
    dendriticTreeGeodesic (somaViaLca lLca bI) (somaViaLca lLca bJ) lLca = bI + bJ := by
  unfold dendriticTreeGeodesic somaViaLca
  omega

/-- Theorem 9d (Strict Separation of Dendritic Tree Geodesic over Naive Radial Soma-Depth Difference):
    Whenever two sibling synapses sit on distinct post-LCA dendritic branches (`bI > 0` and `bJ > 0`),
    their exact dendritic tree geodesic strictly exceeds both `bI - bJ` and `bJ - bI` (and hence `|L(i) - L(j)|`). -/
theorem dendritic_geodesic_strictly_exceeds_radial_diff
    (lLca bI bJ : Int) (hI : 0 < bI) (hJ : 0 < bJ) :
    ((Int.natAbs (somaViaLca lLca bI - somaViaLca lLca bJ) : Nat) : Int) <
    dendriticTreeGeodesic (somaViaLca lLca bI) (somaViaLca lLca bJ) lLca := by
  unfold dendriticTreeGeodesic somaViaLca
  omega

/-- Zero-axiom witness for Paper #9 VORTEX upstream myelin geometry (`453 < 1097` and `1064 < 1437`
    in `0.1 um` units) and H4 3D-over-dendritic-geodesic horse-race dominance (`679 > 6 * 112`). -/
theorem paper9_myelin_and_horserace_witness :
    453 < 1097 ∧ 1064 < 1437 ∧ 679 > 6 * 112 := by
  decide

/-- Zero-axiom witness on a symmetric cross-branch dendritic bifurcate (`lLca = 40, bI = 35, bJ = 35`):
    naive radial soma-depth difference vanishes (`0`), whereas exact LCA tree geodesic equals `70`. -/
theorem paper9_cross_branch_dendritic_witness :
    Int.natAbs (somaViaLca 40 35 - somaViaLca 40 35) = 0 ∧
    dendriticTreeGeodesic (somaViaLca 40 35) (somaViaLca 40 35) 40 = 70 := by
  decide

#print axioms lca_proximal_myelin_trunk_cancellation
#print axioms calibre_reference_scale_ratio_invariance
#print axioms dendritic_lca_geodesic_decomposition
#print axioms dendritic_geodesic_strictly_exceeds_radial_diff
#print axioms paper9_myelin_and_horserace_witness
#print axioms paper9_cross_branch_dendritic_witness

end Paper9LcaTrunkAndGeodesicSoundness
