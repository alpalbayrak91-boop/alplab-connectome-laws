# Paper 6 (v1) — Two-stage 3D resolution of ER5 -> EL vs EPG specificity: radial-shell overlap, local synaptic conversion, and EM membrane contact area

## Scope and relationship to Zenodo Paper 1 (`10.5281/zenodo.25047107`)
Paper 1 (`papers/paper1_v3/paper1_v3.pdf`) established across four *Drosophila* connectomes that `ER5` ring neurons supply `6.0x-13.2x` more of `EL` total synaptic input than of `EPG` compass input (`82/83` `ER5` cells), while flagging two key unresolved limitations:
- **Limitation (3):** *"Synapse counts are not synaptic strengths, and automatic synapse detection differs between datasets."*
- **Limitation (5):** *"The opportunity control uses the EB as a single compartment and was possible in two datasets. A control based on synapse positions or on axon--dendrite overlap would be stronger."*

Paper 6 resolves both limitations across `Hemibrain v1.2` (`768,671` traced 3D EB synapse points and `44,345` physical EM membrane-apposition rows) and `FlyWire m783` (`434/434` EB neurons, `3,605,646` 3D skeleton segments, and `302,543` 3D EB connector links).

## Claim -> Data -> Script -> Output -> Figure Provenance Table
| Claim | Source data | Script | JSON key | Manuscript target |
| :--- | :--- | :--- | :--- | :--- |
| `ER5` provides `7.92%` of `EL` vs `0.904%` of `EPG` physical EM membrane apposition (`8.77x`, `95% CI 7.76-9.96`, `AUC = 1.00`, `2.33x` contact voxels/synapse: `5,163` vs `2,212`) | `traced-uncropped-contact-sizes.csv.gz` (`Hemibrain v1.2`) | `analyze_eb_3d_overlap_study71.py` | `H1_hemibrain_em_membrane_contact_area` | Abstract, Sec. 4.1, Fig. 1A |
| Multi-scale 3D synapse-position opportunity decomposition (`sigma = inf -> 8 -> 4 -> 2 um`): at `4 um`, `R_obs = 5.68x = 3.43x spatial * 1.66x residual` (`Hemibrain`, cell ratio `1.68x`, `AUC = 1.00`) and `9.20x = 4.90x spatial * 1.88x residual` (`FlyWire`, cell ratio `2.18x`, `AUC = 0.9925`) | `768,671` Hemibrain 3D EB points & `302,543` FlyWire 3D EB links | `analyze_eb_3d_overlap_study71.py` | `H2_*`, `H3_*` | Table 1, Fig. 1B |
| Direct `4x4x4 um` 3D axon-dendrite cable overlap (`FlyWire`): `6.58x` `ER5` cable exposure (`12.43` vs `1.89 um`; `8.13x` at `2 um`) plus `1.63x` (`95% CI 1.37-1.98`, pooled `1.41x`) higher synapses per `um^2` of cable overlap | `3,605,646` FlyWire 3D skeleton segments (`434/434` neurons) | `analyze_eb_3d_overlap_study71.py` | `H4_flywire_3d_axon_dendrite_cable_overlap` | Table 1, Sec. 4.3, Fig. 2A-B |
| Cross-brain replication of `11` canonical ring classes (`ER1..ER6`) 3D-residual specificity (`Spearman rho = 0.855`, `p_Holm5 = 0.0008`; `r = 0.985` across `ER1..ER5`; `ER3m` `0.132x/0.099x` anti-`EL` avoidance despite `R_spatial = 1.18x/1.10x`) | `Hemibrain v1.2` & `FlyWire m783` 3D EB fields | `analyze_eb_3d_overlap_study71.py` | `H5_cross_brain_11_ring_classes_3d_residual_replication` | Table 2, Sec. 4.4, Fig. 3 |
