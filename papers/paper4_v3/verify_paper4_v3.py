#!/usr/bin/env python3
"""Independent second-implementation COI=0 verifier for Paper 4 v3 (Neck compartment, verified-NT, hemilineage, homologs & 3-hop).

Recomputes all macros in papers/paper7_v1/numbers.tex directly from cached compartment-split
MaleCNS v0.9 and BANC v888 parquet tables using COO->CSR native duplicate summation and
diagonal column scaling (zero shared code with Study 76).
"""
import argparse
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

HERE = Path(__file__).resolve().parent


def parse_numbers_tex(path: Path) -> dict[str, str]:
    out = {}
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            out[k] = v
    return out


def spct(x: float, d: int = 2) -> str:
    v = 100.0 * x
    return ("+" if v >= 0 else "-") + f"{abs(v):.{d}f}"


def coo_threshold_norm(u: np.ndarray, v: np.ndarray, w: np.ndarray, denom: np.ndarray, n_nodes: int, th: int = 5) -> sp.csr_matrix:
    mat = sp.coo_matrix((w.astype(np.float64), (u, v)), shape=(n_nodes, n_nodes)).tocsr()
    mat.sum_duplicates()
    mat.data[mat.data < th] = 0.0
    mat.eliminate_zeros()
    inv_den = 1.0 / np.maximum(denom.astype(np.float64), 1.0)
    return (mat @ sp.diags(inv_den, format="csr")).tocsr()


def two_hop_table(M1: sp.csr_matrix, M2: sp.csr_matrix, dn_ach: np.ndarray, g_int: np.ndarray, a_int: np.ndarray, tgts: np.ndarray, ctypes: np.ndarray, hls: np.ndarray):
    G2 = M2[g_int][:, tgts]
    A2 = M2[a_int][:, tgts]
    b_g = np.asarray(G2.sum(axis=0)).ravel()
    b_a = np.asarray(A2.sum(axis=0)).ravel()
    w_g = np.asarray(M1[dn_ach][:, g_int].sum(axis=0)).ravel()
    w_a = np.asarray(M1[dn_ach][:, a_int].sum(axis=0)).ravel()
    f_g = np.asarray(w_g @ G2).ravel()
    f_a = np.asarray(w_a @ A2).ravel()
    valid = ((f_g + f_a) > 0) & ((b_g + b_a) > 0)
    s2 = f_g[valid] / (f_g + f_a)[valid]
    s1 = b_g[valid] / (b_g + b_a)[valid]
    t_valid = tgts[valid]
    df = pd.DataFrame({
        "idx": t_valid,
        "s2": s2,
        "s1": s1,
        "ex": s2 - s1,
        "ct": ctypes[t_valid],
        "hl": hls[t_valid],
    })
    ct_g = df[df["ct"] != ""].groupby("ct")[["s2", "s1", "ex"]].mean()
    hl_sz = df[df["hl"] != ""].groupby("hl").size()
    keep_hl = hl_sz[hl_sz >= 3].index
    hl_g = df[df["hl"].isin(keep_hl)].groupby("hl")[["s2", "s1", "ex"]].mean()
    return df, ct_g, hl_g


def clean_str(series: pd.Series, extra_bad: tuple[str, ...] = ()) -> np.ndarray:
    arr = series.fillna("").astype(str).str.strip().to_numpy()
    bad = ["", "nan", "None", "NA"] + list(extra_bad)
    return np.where(np.isin(arr, bad), "", arr)


def run_connectome(nodes: pd.DataFrame, edges: pd.DataFrame, role_col: str, nt_col: str, gt_col: str, ct_col: str, hl_col: str, manc_col: str):
    N = len(nodes)
    cls = nodes[role_col].fillna("OTHER").astype(str).to_numpy()
    nt = nodes[nt_col].fillna("unclear").astype(str).str.lower().str.strip().to_numpy()
    gt = nodes[gt_col].fillna("").astype(str).str.lower().str.strip().to_numpy()
    gt = np.where(np.isin(gt, ["", "nan", "none", "unknown", "na", "unclear"]), "", gt)
    ct = clean_str(nodes[ct_col])
    hl = clean_str(nodes[hl_col], ("unknown", "0"))
    manc = clean_str(nodes[manc_col])

    dn_ach = np.flatnonzero((cls == "DN") & (nt == "acetylcholine"))
    g_int = np.flatnonzero((cls == "INT") & (nt == "gaba"))
    a_int = np.flatnonzero((cls == "INT") & (nt == "acetylcholine"))
    g_gt = np.flatnonzero((cls == "INT") & (gt == "gaba"))
    a_gt = np.flatnonzero((cls == "INT") & (gt == "acetylcholine"))
    an_idx = np.flatnonzero(cls == "AN")
    vs_idx = np.flatnonzero(cls == "VSENS")

    u = edges["u"].to_numpy(dtype=np.int32)
    v = edges["v"].to_numpy(dtype=np.int32)
    cp = edges["pre_comp"].to_numpy(dtype=np.int8)
    cq = edges["post_comp"].to_numpy(dtype=np.int8)
    w = edges["count"].to_numpy(dtype=np.int32)

    tot_in = nodes["tot_in"].to_numpy(dtype=np.int64)
    in_dend = (nodes["in_dendrite"] + nodes["in_primary_dendrite"]).to_numpy(dtype=np.int64)
    in_axon = nodes["in_axon"].to_numpy(dtype=np.int64)

    # H1 compartment synapse budget on AN
    m_g_an = np.isin(u, g_int) & (cp == 0) & np.isin(v, an_idx)
    w_gan = w[m_g_an].astype(np.int64)
    cq_gan = cq[m_g_an]
    syn_tot = int(w_gan.sum())
    syn_dend = int(w_gan[(cq_gan == 1) | (cq_gan == 2)].sum())
    syn_ax = int(w_gan[cq_gan == 0].sum())

    M_tot = coo_threshold_norm(u, v, w, tot_in, N, th=5)
    m_ad = (cp == 0) & ((cq == 1) | (cq == 2))
    M_ad = coo_threshold_norm(u[m_ad], v[m_ad], w[m_ad], in_dend, N, th=5)
    m_aa = (cp == 0) & (cq == 0)
    M_aa = coo_threshold_norm(u[m_aa], v[m_aa], w[m_aa], in_axon, N, th=5)

    cell_base, ct_base, hl_base = two_hop_table(M_tot, M_tot, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_dend, _ = two_hop_table(M_tot, M_ad, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_ax, _ = two_hop_table(M_tot, M_aa, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_vs, _ = two_hop_table(M_tot, M_aa, dn_ach, g_int, a_int, vs_idx, ct, hl)
    _, ct_gt, _ = two_hop_table(M_tot, M_tot, dn_ach, g_gt, a_gt, an_idx, ct, hl)

    dual_ct = ct_dend.index.intersection(ct_ax.index)

    # H5 3-hop 4-motif algebra on AN
    c1 = np.asarray(M_tot[dn_ach][:, a_int].sum(axis=0)).ravel()
    g1 = np.asarray(M_tot[dn_ach][:, g_int].sum(axis=0)).ravel()
    MCC = M_tot[a_int][:, a_int]; MCG = M_tot[a_int][:, g_int]
    MGC = M_tot[g_int][:, a_int]; MGG = M_tot[g_int][:, g_int]
    HC = M_tot[a_int][:, an_idx]; HG = M_tot[g_int][:, an_idx]

    fcc = np.asarray((c1 @ MCC) @ HC).ravel()
    fcg = np.asarray((c1 @ MCG) @ HG).ravel()
    fgc = np.asarray((g1 @ MGC) @ HC).ravel()
    fgg = np.asarray((g1 @ MGG) @ HG).ravel()
    ftot = fcc + fcg + fgc + fgg

    oc = np.ones(len(a_int)); og = np.ones(len(g_int))
    bcc = np.asarray((oc @ MCC) @ HC).ravel()
    bcg = np.asarray((oc @ MCG) @ HG).ravel()
    bgc = np.asarray((og @ MGC) @ HC).ravel()
    bgg = np.asarray((og @ MGG) @ HG).ravel()
    btot = bcc + bcg + bgc + bgg

    ok3 = (ftot > 0) & (btot > 0)
    e3 = (fcg[ok3] + fgc[ok3]) / ftot[ok3] - (bcg[ok3] + bgc[ok3]) / btot[ok3]
    ct3 = pd.DataFrame({"ct": ct[an_idx[ok3]], "e3": e3})
    ct3_g = ct3[ct3["ct"] != ""].groupby("ct")["e3"].mean()
    common3 = ct_base.index.intersection(ct3_g.index)
    e2_c = ct_base.loc[common3, "ex"].to_numpy()
    e3_c = ct3_g.loc[common3].to_numpy()

    cell_m = cell_base.copy()
    cell_m["manc"] = manc[cell_m["idx"].to_numpy()]
    manc_g = cell_m[cell_m["manc"] != ""].groupby("manc")[["s2", "s1", "ex"]].mean()

    return {
        "pol_dend_pct": 100.0 * syn_dend / (syn_dend + syn_ax),
        "all_dend_pct": 100.0 * syn_dend / syn_tot,
        "all_ax_pct": 100.0 * syn_ax / syn_tot,
        "dend_ex_vec": ct_dend["ex"].to_numpy(),
        "dual_n": len(dual_ct),
        "dual_dend": float(ct_dend.loc[dual_ct, "ex"].mean()),
        "dual_ax": float(ct_ax.loc[dual_ct, "ex"].mean()),
        "vsens_base_pct": 100.0 * float(ct_vs["s1"].mean()),
        "gt_ex": float(ct_gt["ex"].mean()),
        "gt_gaba_n": len(g_gt),
        "gt_ach_n": len(a_gt),
        "hl_n": len(hl_base),
        "hl_ex": float(hl_base["ex"].mean()),
        "disinh_pct": 100.0 * float(fgg.sum() / ftot.sum()),
        "e2_mean": float(e2_c.mean()),
        "e3_mean": float(e3_c.mean()),
        "atten": float((e2_c - e3_c).mean()),
        "cell_base": cell_base,
        "ct_base": ct_base,
        "manc_g": manc_g,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/var/tmp/paper7_neck_compartment_cache/extracted"))
    args = ap.parse_args()

    macros = parse_numbers_tex(HERE / "numbers.tex")
    bn = pd.read_parquet(args.data_dir / "banc_nodes.parquet")
    be = pd.read_parquet(args.data_dir / "banc_compartment_edges.parquet")
    mn = pd.read_parquet(args.data_dir / "mcns_nodes.parquet")
    me = pd.read_parquet(args.data_dir / "mcns_compartment_edges.parquet")

    mn["nt_m"] = mn["consensus_nt"].fillna(mn["neurotransmitter_predicted"]).fillna("unclear")
    mn["ct_m"] = mn["type"].fillna(mn["cell_type"]).fillna("")
    mn["hl_m"] = mn["trumanHl"].fillna(mn["hemilineage"]).fillna("")
    mn["manc_m"] = mn["mancType"].fillna(mn["manc_cell_type"]).fillna("")

    mc = run_connectome(mn, me, "role_cls_janelia", "nt_m", "ground_truth", "ct_m", "hl_m", "manc_m")
    mcu = run_connectome(mn, me, "role_cls_unified", "nt_m", "ground_truth", "ct_m", "hl_m", "manc_m")
    bc = run_connectome(bn, be, "role_cls", "neurotransmitter_predicted", "neurotransmitter_verified", "cell_type", "hemilineage", "manc_cell_type")

    # H4 cross-sex homolog correlations
    sh_manc = mcu["manc_g"].index.intersection(bc["manc_g"].index)
    rho_manc = float(stats.spearmanr(mcu["manc_g"].loc[sh_manc, "s2"], bc["manc_g"].loc[sh_manc, "s2"]).statistic)

    b_cells = bc["cell_base"].copy()
    b_cells["mc_ct"] = clean_str(bn["malecns_cell_type"])[b_cells["idx"].to_numpy()]
    b_mc = b_cells[b_cells["mc_ct"] != ""].groupby("mc_ct")[["s2", "s1", "ex"]].mean()
    sh_mc = mcu["ct_base"].index.intersection(b_mc.index)
    rho_s2 = float(stats.spearmanr(mcu["ct_base"].loc[sh_mc, "s2"], b_mc.loc[sh_mc, "s2"]).statistic)
    rho_ex = float(stats.spearmanr(mcu["ct_base"].loc[sh_mc, "ex"], b_mc.loc[sh_mc, "ex"]).statistic)

    # Independent bootstrap CI sanity check on H1 axo-dendritic excess
    rng = np.random.default_rng(77777)
    mc_b = mc["dend_ex_vec"][rng.integers(0, len(mc["dend_ex_vec"]), size=(10000, len(mc["dend_ex_vec"])))].mean(axis=1)
    bc_b = bc["dend_ex_vec"][rng.integers(0, len(bc["dend_ex_vec"]), size=(10000, len(bc["dend_ex_vec"])))].mean(axis=1)
    mc_ci = np.percentile(100.0 * mc_b, [2.5, 97.5])
    bc_ci = np.percentile(100.0 * bc_b, [2.5, 97.5])
    exp_mc_ci = [float(x) for x in macros["mcDendCI"].split(" to ")]
    exp_bc_ci = [float(x) for x in macros["bcDendCI"].split(" to ")]
    assert abs(mc_ci[0] - exp_mc_ci[0]) < 0.15 and abs(mc_ci[1] - exp_mc_ci[1]) < 0.15
    assert abs(bc_ci[0] - exp_bc_ci[0]) < 0.15 and abs(bc_ci[1] - exp_bc_ci[1]) < 0.15

    # Independent checks of unsplit Paper 4 effective-rank & share arrays
    p4_pipe = HERE.parents[1] / "pipelines" / "neck_controls_claude"
    z_mc = np.load(p4_pipe / "arrays_mcns_syn5.npz")
    z_bc = np.load(p4_pipe / "arrays_banc_syn5.npz")
    mc_rmn = round(100.0 * float(z_mc["effrank__MN"][0].mean() / z_mc["effrank__MN"][1].mean()))
    mc_ran = round(100.0 * float(z_mc["effrank__AN"][0].mean() / z_mc["effrank__AN"][1].mean()))
    bc_rmn = round(100.0 * float(z_bc["effrank__MN"][0].mean() / z_bc["effrank__MN"][1].mean()))
    bc_ran = round(100.0 * float(z_bc["effrank__AN"][0].mean() / z_bc["effrank__AN"][1].mean()))
    checks = [
        ("pFourMcRankMN", str(mc_rmn), macros["pFourMcRankMN"]),
        ("pFourMcRankAN", str(mc_ran), macros["pFourMcRankAN"]),
        ("pFourBcRankMN", str(bc_rmn), macros["pFourBcRankMN"]),
        ("pFourBcRankAN", str(bc_ran), macros["pFourBcRankAN"]),

        ("mcANDendPolPct", f"{mc['pol_dend_pct']:.1f}", macros["mcANDendPolPct"]),
        ("bcANDendPolPct", f"{bc['pol_dend_pct']:.1f}", macros["bcANDendPolPct"]),
        ("mcANDendAllPct", f"{mc['all_dend_pct']:.1f}", macros["mcANDendAllPct"]),
        ("bcANDendAllPct", f"{bc['all_dend_pct']:.1f}", macros["bcANDendAllPct"]),
        ("mcANAxAllPct", f"{mc['all_ax_pct']:.1f}", macros["mcANAxAllPct"]),
        ("bcANAxAllPct", f"{bc['all_ax_pct']:.1f}", macros["bcANAxAllPct"]),
        ("mcDendEx", spct(float(mc["dend_ex_vec"].mean()), 2), macros["mcDendEx"]),
        ("bcDendEx", spct(float(bc["dend_ex_vec"].mean()), 2), macros["bcDendEx"]),
        ("mcDualN", str(mc["dual_n"]), macros["mcDualN"]),
        ("mcDualDendEx", spct(mc["dual_dend"], 2), macros["mcDualDendEx"]),
        ("mcDualAxEx", spct(mc["dual_ax"], 2), macros["mcDualAxEx"]),
        ("bcDualN", str(bc["dual_n"]), macros["bcDualN"]),
        ("bcDualDendEx", spct(bc["dual_dend"], 2), macros["bcDualDendEx"]),
        ("bcDualAxEx", spct(bc["dual_ax"], 2), macros["bcDualAxEx"]),
        ("mcVSensBase", f"{mc['vsens_base_pct']:.1f}", macros["mcVSensBase"]),
        ("bcVSensBase", f"{bc['vsens_base_pct']:.1f}", macros["bcVSensBase"]),
        ("mcGTEx", spct(mc["gt_ex"], 2), macros["mcGTEx"]),
        ("bcGTEx", spct(bc["gt_ex"], 2), macros["bcGTEx"]),
        ("mcGTGabaN", f"{mc['gt_gaba_n']:,}", macros["mcGTGabaN"]),
        ("mcGTAchN", f"{mc['gt_ach_n']:,}", macros["mcGTAchN"]),
        ("bcGTGabaN", f"{bc['gt_gaba_n']:,}", macros["bcGTGabaN"]),
        ("bcGTAchN", f"{bc['gt_ach_n']:,}", macros["bcGTAchN"]),
        ("mcHLN", str(mc["hl_n"]), macros["mcHLN"]),
        ("mcHLEx", spct(mc["hl_ex"], 2), macros["mcHLEx"]),
        ("bcHLN", str(bc["hl_n"]), macros["bcHLN"]),
        ("bcHLEx", spct(bc["hl_ex"], 2), macros["bcHLEx"]),
        ("homologN", str(len(sh_mc)), macros["homologN"]),
        ("homologShareRho", f"{rho_s2:.3f}", macros["homologShareRho"]),
        ("homologExRho", f"{rho_ex:.3f}", macros["homologExRho"]),
        ("mancHomologN", str(len(sh_manc)), macros["mancHomologN"]),
        ("mancShareRho", f"{rho_manc:.3f}", macros["mancShareRho"]),
        ("mcDisinhPct", f"{mc['disinh_pct']:.1f}", macros["mcDisinhPct"]),
        ("bcDisinhPct", f"{bc['disinh_pct']:.1f}", macros["bcDisinhPct"]),
        ("mcTwoHopEx", spct(mc["e2_mean"], 2), macros["mcTwoHopEx"]),
        ("mcThreeHopEx", spct(mc["e3_mean"], 2), macros["mcThreeHopEx"]),
        ("mcAttenDelta", spct(mc["atten"], 2), macros["mcAttenDelta"]),
        ("bcTwoHopEx", spct(bc["e2_mean"], 2), macros["bcTwoHopEx"]),
        ("bcThreeHopEx", spct(bc["e3_mean"], 2), macros["bcThreeHopEx"]),
        ("bcAttenDelta", spct(bc["atten"], 2), macros["bcAttenDelta"]),
    ]
    lines = [
        f"Paper 4 v3 independent COI=0 verification (COO-CSR second implementation; independent bootstrap CIs: MaleCNS +{mc_ci[0]:.2f} to +{mc_ci[1]:.2f} vs {macros['mcDendCI']}, BANC +{bc_ci[0]:.2f} to +{bc_ci[1]:.2f} vs {macros['bcDendCI']}):"
    ]
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: independent={got} == numbers.tex={exp}")
    lines.append(f"ALL {len(checks)}/{len(checks)} PAPER 4 V3 DETERMINISTIC MACRO CHECKS + 2/2 BOOTSTRAP CI CHECKS PASSED (0 DISCREPANCIES).")
    report = chr(10).join(lines) + chr(10)
    assert chr(36) not in report
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
