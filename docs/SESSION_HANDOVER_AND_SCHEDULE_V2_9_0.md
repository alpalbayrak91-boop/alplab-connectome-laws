> **Superseded (11 Dec 2026).** Pre-review handover; several claims below were withdrawn in the editorial review. See README.md.

> **UPDATE (`2026-12-11`, SUPERSEDED BY `v3.0.0`):** Following Alp's skeptical editorial directive, the 9-manuscript `v2.9.0` suite has been consolidated into **5 definitive final manuscripts (`v3.0.0`)**: 4 major Zenodo version upgrades (`papers/paper1_v4`, `papers/paper2_v4`, `papers/paper3_v4`, `papers/paper4_v3`) and 1 standalone cross-phylum larval *Drosophila* whole-brain preprint (`papers/paper5_v2`, `CC BY-SA 4.0`), passing `97/97` SHA-256 file checks and `270/270` zero-shared-code verifier checks (`0` discrepancies). See [`SESSION_HANDOVER_AND_SCHEDULE_V3_0_0.md`](SESSION_HANDOVER_AND_SCHEDULE_V3_0_0.md) for the authoritative `v3.0.0` Opus publication handover.

# AlpLab Computational Neuroscience Monograph (`v2.9.0`, 9 Papers) & `Kimi v3.0` Autonomous Schedule / Fresh-Chat Handover Envelope

- **Author & Principal Investigator:** Alp Albayrak (`ORCID: 0009-0008-9737-4477`, AlpLab Independent Research, Istanbul, Turkiye)
- **Repository (`alp-bulut`):** `/home/alp/workspace/alplab-connectome-laws` (`https://github.com/alpalbayrak91-boop/alplab-connectome-laws`)
- **Sealed Scientific Baseline:** `v2.9.0` (`78d9c1c5267582f9f948f25c5323ce33295978ee`) + `v2.9.1` handover & `Kimi v3.0` schedule envelope
- **Visible Master Dashboards:**
  - **Google Docs Master Report (Root Google Drive):** `https://docs.google.com/document/d/1efWNbD5zfOTcmy0jC3_ZQABYlyjAXtKBv5xxdVSSgM0/edit`
  - **Notion Master Monograph & Schedule Dashboard:** `https://app.notion.com/p/433ce2543cc581dbb0e8c4b6e2541e04?pvs=204`
  - **Notion Master Handover Komuta Entry:** `https://app.notion.com/p/433ce2543cc581128942fcdebfd732c1?pvs=204`
  - **Notion `v2.9.0` Command Log:** `https://app.notion.com/p/433ce2543cc5810f834fdbeb3e86c884?pvs=204`
  - **Notion Komuta Defteri Database:** `https://app.notion.com/p/2703442da9fc481db10562f318cea9ab?pvs=204`

## 1. Scientific Verification & `KURAL-9` Release Gate Status

- `[OLCUM]` **Python Regression Suite:** `62/62` `unittest` passing (`EXIT=0`).
- `[OLCUM]` **Pure-Init Lean 4 Formal Kernel (`--trust=0 -DwarningAsError=true`):** `5/5` modules passing (`0` `Classical.choice`, `0` `sorryAx`):
  1. `formal/Paper5IsometricScalingAndPolarity.lean`
  2. `formal/Paper6RadialExposureFactorization.lean`
  3. `formal/Paper7CompartmentAndThreeHopSign.lean`
  4. `formal/Paper8TruncationBiasAndCableScaling.lean`
  5. `formal/Paper9LcaTrunkAndGeodesicSoundness.lean`
- `[OLCUM]` **Companion Zenodo Bundle Validator (`pipelines/validate_zenodo_companion_deposits.py`):** `5/5` bundles (`70/70` SHA-256 files) and `230/230` zero-shared-code independent verifier checks (`0` discrepancies).
- **`KURAL-9` (`uretici != denetci`) Gate:** Zero external `git push` and zero live Zenodo API upload for Papers #5-#9 have been executed yet. All 5 bundles await independent `Claude` (`COI=0`) review (`hub_message_send` dispatched to `claude`). Once `Claude` posts `COI=0` approval, the active scheduled Gemini window may execute `git push` and live Zenodo deposition (or follow Alp's updated priority).

## 2. Nine-Paper Neuroscience Portfolio Digest

1. **Paper #1 (`DOI: 10.5281/zenodo.25047107`, `https://zenodo.org/records/25047107`):** *ER5 ring neurons contact EL neurons far more strongly than EPG compass neurons* (`5.9%-14.2%` vs `0.45%-2.37%`, `6.0x-13.2x`, geometric mean `9.4x`, `82/83` `ER5` cells).
2. **Paper #2 (`DOI: 10.5281/zenodo.25047234`, `https://zenodo.org/records/25047234`):** *Axonal path-length dispersion among sibling synapses of cortical interneurons follows their spatial spread, not the presynaptic cell class* (`22.3 vs 44.4 um` raw `1.99x` -> `D_E`-adjusted `0.98x`, `p = 0.39`; within-axon `1.00x`).
3. **Paper #3 (`DOI: 10.5281/zenodo.24984722`, `https://zenodo.org/records/24984722`):** *Subclass composition and within-subclass differences in layer-5 input resistance across human, macaque and mouse cortex* (`92.9% vs 48.8%` `L5 IT`, `+80.61 -> +32.31 MOhm`; within-`L5 IT` `+39.9 MOhm`, `p = 0.0011`).
4. **Paper #4 (`DOI: 10.5281/zenodo.24954412`, `https://zenodo.org/records/24954412`):** *Descending cholinergic pathways reach ascending neurons through disproportionately GABAergic interneurons* (`+7.9% vs +0.8%` `p = 1.27e-7` `MaleCNS`; `+6.0% vs -2.8%` `p = 7.49e-6` `BANC`).
5. **Paper #5 (`papers/paper5_v1/paper5_v1.pdf`, `8` pp, `451,076` B, `39/39` checks):** `3,066`-neuron `L1EM` whole insect brain (`beta = 1.020`, `97.6%` 16-class collapse, `0.978x/0.957x` TOST, `+0.129 vs -0.140` commissural polarity inversion, `507` L-R pairs `rho = 0.523`). PDF SHA-256: `aa873760c6b8e2b9640fd7554f98c66866f3e99896ea88a1b53e70b1daf8a466` | ZIP SHA-256: `cc04116d9771e1a4c91214338b9f35743fdf95bc34957623da52ce6ebd42f5b2`.
6. **Paper #6 (`papers/paper6_v1/paper6_v1.pdf`, `8` pp, `443,335` B, `35/35` checks):** `8.77x` EM membrane contact `AUC = 1.00`, `6.58x` 3D radial-shell cable exposure times `1.63x` local synaptic conversion, `11` ring classes `rho = 0.855`. PDF SHA-256: `3f3382b1f71812590677f5b930d18111d12ef355aae2fbe9d8361ab00f788131` | ZIP SHA-256: `2a7ebf3c17a2f1936a7e2686731c67eb18967d524c7eb3a06c1398c750ceef46`.
7. **Paper #7 (`papers/paper7_v1/paper7_v1.pdf`, `8` pp, `499,691` B, `39/39 + 2/2` checks):** `91.6%/91.4%` somatodendritic `AN` locus `+8.76%/+7.09%`, ground-truth NT `+8.40%/+6.90%`, `29/28` hemilineages `+6.60%/+5.67%`, `398` homologs `rho = 0.729`, 3-hop `28.1%/32.4%` `GABA -> GABA` cancellation. PDF SHA-256: `133e05dbccaff32f4355d257d31a6efe7943ef3007605e4417dd07029a561401` | ZIP SHA-256: `ebe5134de3cf4bbb1aad554078411f5ed8ac1449c165d6b25ba4972e0de50cc2`.
8. **Paper #8 (`papers/paper8_v1/paper8_v1.pdf`, `7` pp, `451,165` B, `36/36` checks):** Vibratome cut-depth `+0.701` oct `A_3D` & `-0.777` oct `R_in` per `+100 um`, `beta = -0.846`, `3.00x` human-over-mouse `L2/3 IT` `R_m,eff` (`16.25 vs 5.41 kOhm*cm^2`), conserved primate `L5 IT` (`30.47 vs 28.19`, `p = 0.914`). PDF SHA-256: `128987e109eed95cb35e1b2bbc386f6649d07c0362dca774353bdec7a95718d9` | ZIP SHA-256: `5eccba447a2f60708154c005f83ee51fef6f8477b06246c9e0f5ef2e4abf53d2`.
9. **Paper #9 (`papers/paper9_v1/paper9_v1.pdf`, `9` pp, `475,039` B, `79/79` HLD+QR checks + uncapped all-pairs H2 `0.971`):** `1,350` `1 um` EM-radius SWC skeletons & `75,909` dual-snapped synapses (`10.5281/zenodo.16905603`): `98.1%` 4-M-type calibre-delay `R^2` collapse, `DTC/PTC` `2.23x -> 1.07x`, `MC/BC` `2.27x -> 1.06x` (`p = 0.050`), within-axon `0.972` / median `0.998` `+-10%` TOST + `+5.2 nm` branch radius (`111,772` pairs), `41.5%` `84.9 um` `LCA_pre` trunk myelin cancellation (`1.087x`, `+-15%` TOST), `6.1x` `3D D_E` (`0.679`) over dendritic tree geodesic (`0.112`, `t = 10.62`), positive `k >= 4` loop covariance `+0.140`. PDF SHA-256: `fa9db4d73d0841240d544ebe2fab8a42b8382c50cb12d207ec97b341d0084a60` | ZIP SHA-256: `ae08de5aed78414379b8b2988f66ee0d627f5ac17484d638a434b6475e339319`.

## 3. `Kimi Sohbet Ortagi v3.0` Autonomous Schedule & Fresh-Chat Handover Protocol

- **Retired Bloated Conversation:** `6a5ae2800dcbff7a` (`eski_sohbet_kilitli = true`, `yeni_sohbet_bekliyor = true`).
- **Fixed Istanbul Schedule Windows (`Europe/Istanbul`, `UTC+03:00`):** `10:30`, `15:30`, `21:30` (`pencere_dk = 35`, `pencere_basi_maks_tur = 2`, `maks_tur_yeni_sohbet = 10`, `kota_tavani_yuzde = 90.0` preserving `>= 10%` YKS reserve on `Port 9301`).
- **First Fresh-Chat Rotation Window:** Tonight at **`21:30 TRT`**, `alplab_kimi_sohbet_ortagi.py` (`v3.0`) opens a clean Gemini Carbon tab, sends the Thin-Pointer handover envelope pointing to this file, updates `public.alp_kimi_gorevleri` (`id=6`) to the new `conv_id`, and closes the old `6a5ae2800dcbff7a` tab.
