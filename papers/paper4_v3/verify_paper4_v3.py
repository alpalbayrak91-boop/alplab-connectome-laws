#!/usr/bin/env python3
"""Second implementation that recomputes the number macros of Paper 4 v3 specific to version 3.

Recomputes the compartment, lineage-assigned transmitter, hemilineage, matched-type and three-hop
macros of numbers.tex from the intermediate compartment tables (MaleCNS v0.9, BANC v888 v3 synapse set)
with sparse-matrix code written separately from the analysis pipeline, and checks the effective-rank
macros against the version-2 arrays. Macros for the BANC v2-synapse replication come from the referee
re-implementation (review/recompute_results.json) and are checked for consistency with that file only.
"""
import argparse
import json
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
            out[k] = normalise(v)
    return out


def normalise(v: str) -> str:
    """Strip LaTeX wrappers so that macro values compare as plain strings."""
    bs = chr(92)
    v = v.replace(bs + "ensuremath{-}", "-")
    if v.startswith(bs + "ensuremath{") and v.endswith("}"):
        v = v[len(bs + "ensuremath{"):-1]
    return v.replace(bs + "times ", "e").replace("10^{", "").replace("}", "")


def fmt_p(p: float) -> str:
    """Plain-text twin of make_tables_figs.fmt_p after normalise()."""
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        m = p / 10.0 ** e
        if round(m, 1) >= 10:
            m, e = m / 10, e + 1
        return f"{m:.1f}e{e}"
    if p < 0.01:
        return f"{p:.4f}"
    if p < 0.1:
        return f"{p:.3f}"
    return f"{p:.2f}" if p < 0.995 else "1.00"


def wil(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x != 0.0)]
    return float(stats.wilcoxon(x, alternative="two-sided").pvalue) if len(x) >= 5 else 1.0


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

    mn_idx = np.flatnonzero(cls == "MN")
    syn_other = syn_tot - syn_dend - syn_ax

    M_tot = coo_threshold_norm(u, v, w, tot_in, N, th=5)
    m_ad = (cp == 0) & ((cq == 1) | (cq == 2))
    M_ad = coo_threshold_norm(u[m_ad], v[m_ad], w[m_ad], in_dend, N, th=5)
    m_aa = (cp == 0) & (cq == 0)
    M_aa = coo_threshold_norm(u[m_aa], v[m_aa], w[m_aa], in_axon, N, th=5)
    M_tot10 = coo_threshold_norm(u, v, w, tot_in, N, th=10)
    M_ad10 = coo_threshold_norm(u[m_ad], v[m_ad], w[m_ad], in_dend, N, th=10)

    # input composition of ANs (share of all AN input synapses by presynaptic class)
    on_an = np.isin(v, an_idx)
    an_tot = float(tot_in[an_idx].sum())
    dn_direct = float(w[on_an & (cls[u] == "DN")].sum()) / an_tot
    int_in = float(w[on_an & (cls[u] == "INT")].sum()) / an_tot

    # lineage-assigned labels: coverage and agreement with the prediction
    is_int = cls == "INT"
    lab = is_int & (gt != "")
    gt_cover = float(lab.sum()) / float(is_int.sum())
    gt_agree = float((gt[lab] == nt[lab]).mean())
    gt_unlab = int((is_int & np.isin(nt, ["gaba", "acetylcholine"]) & (gt == "")).sum())

    cell_base, ct_base, hl_base = two_hop_table(M_tot, M_tot, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_base_mn, hl_base_mn = two_hop_table(M_tot, M_tot, dn_ach, g_int, a_int, mn_idx, ct, hl)
    _, ct_dend, _ = two_hop_table(M_tot, M_ad, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_dend_mn, _ = two_hop_table(M_tot, M_ad, dn_ach, g_int, a_int, mn_idx, ct, hl)
    _, ct_dend10, _ = two_hop_table(M_tot10, M_ad10, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_dend10_mn, _ = two_hop_table(M_tot10, M_ad10, dn_ach, g_int, a_int, mn_idx, ct, hl)
    _, ct_gt_mn, _ = two_hop_table(M_tot, M_tot, dn_ach, g_gt, a_gt, mn_idx, ct, hl)
    g_inh = np.flatnonzero((cls == "INT") & np.isin(nt, ["gaba", "glutamate"]))
    a_exc = np.flatnonzero((cls == "INT") & np.isin(nt, ["acetylcholine", "glutamate"]))
    _, ct_glu_inh, _ = two_hop_table(M_tot, M_tot, dn_ach, g_inh, a_int, an_idx, ct, hl)
    _, ct_glu_exc, _ = two_hop_table(M_tot, M_tot, dn_ach, g_int, a_exc, an_idx, ct, hl)
    _, ct_ax, _ = two_hop_table(M_tot, M_aa, dn_ach, g_int, a_int, an_idx, ct, hl)
    _, ct_vs, _ = two_hop_table(M_tot, M_aa, dn_ach, g_int, a_int, vs_idx, ct, hl)
    _, ct_gt, _ = two_hop_table(M_tot, M_tot, dn_ach, g_gt, a_gt, an_idx, ct, hl)

    dual_ct = ct_dend.index.intersection(ct_ax.index)

    # three-hop signed motifs (all compartments, threshold 5)
    c1 = np.asarray(M_tot[dn_ach][:, a_int].sum(axis=0)).ravel()
    g1 = np.asarray(M_tot[dn_ach][:, g_int].sum(axis=0)).ravel()
    MCC = M_tot[a_int][:, a_int]; MCG = M_tot[a_int][:, g_int]
    MGC = M_tot[g_int][:, a_int]; MGG = M_tot[g_int][:, g_int]
    oc = np.ones(len(a_int)); og = np.ones(len(g_int))
    three = {}
    for tname, tg in (("AN", an_idx), ("MN", mn_idx)):
        HC = M_tot[a_int][:, tg]; HG = M_tot[g_int][:, tg]
        fcc = np.asarray((c1 @ MCC) @ HC).ravel(); fcg = np.asarray((c1 @ MCG) @ HG).ravel()
        fgc = np.asarray((g1 @ MGC) @ HC).ravel(); fgg = np.asarray((g1 @ MGG) @ HG).ravel()
        bcc = np.asarray((oc @ MCC) @ HC).ravel(); bcg = np.asarray((oc @ MCG) @ HG).ravel()
        bgc = np.asarray((og @ MGC) @ HC).ravel(); bgg = np.asarray((og @ MGG) @ HG).ravel()
        ftot = fcc + fcg + fgc + fgg; btot = bcc + bcg + bgc + bgg
        ok3 = (ftot > 0) & (btot > 0)
        e_net = (fcg[ok3] + fgc[ok3]) / ftot[ok3] - (bcg[ok3] + bgc[ok3]) / btot[ok3]
        e_last = (fcg[ok3] + fgg[ok3]) / ftot[ok3] - (bcg[ok3] + bgg[ok3]) / btot[ok3]
        t3 = pd.DataFrame({"ct": ct[tg[ok3]], "e_net": e_net, "e_last": e_last})
        t3 = t3[t3["ct"] != ""].groupby("ct")[["e_net", "e_last"]].mean()
        three[tname] = {"gg_share": float(fgg.sum() / ftot.sum()), "e_net": float(t3["e_net"].mean()),
                        "e_net_p": wil(t3["e_net"]), "e_last": float(t3["e_last"].mean()), "e_last_p": wil(t3["e_last"])}

    cell_m = cell_base.copy()
    cell_m["manc"] = manc[cell_m["idx"].to_numpy()]
    manc_g = cell_m[cell_m["manc"] != ""].groupby("manc")[["s2", "s1", "ex"]].mean()

    return {
        "unlab_pct": 100.0 * syn_other / syn_tot,
        "dend_n": len(ct_dend), "dend_p": wil(ct_dend["ex"]),
        "dend_mn_ex": float(ct_dend_mn["ex"].mean()),
        "dend_an_gt_mn_p": float(stats.mannwhitneyu(ct_dend["ex"], ct_dend_mn["ex"], alternative="greater").pvalue),
        "dend10_ex": float(ct_dend10["ex"].mean()), "dend10_n": len(ct_dend10), "dend10_p": wil(ct_dend10["ex"]),
        "dend10_mn_ex": float(ct_dend10_mn["ex"].mean()),
        "dend10_an_gt_mn_p": float(stats.mannwhitneyu(ct_dend10["ex"], ct_dend10_mn["ex"], alternative="greater").pvalue),
        "ax_ex": float(ct_ax["ex"].mean()), "ax_n": len(ct_ax), "ax_base": float(ct_ax["s1"].mean()), "dend_base": float(ct_dend["s1"].mean()),
        "dual_p": wil(ct_dend.loc[dual_ct, "ex"].to_numpy() - ct_ax.loc[dual_ct, "ex"].to_numpy()),
        "gt_mn_ex": float(ct_gt_mn["ex"].mean()), "gt_cover": gt_cover, "gt_agree": gt_agree, "gt_unlab": gt_unlab,
        "glu_inh_ex": float(ct_glu_inh["ex"].mean()), "glu_exc_ex": float(ct_glu_exc["ex"].mean()),
        "hl_p": wil(hl_base["ex"]), "hl_pos": int((hl_base["ex"] > 0).sum()),
        "hl_an_gt_mn_p": float(stats.mannwhitneyu(hl_base["ex"], hl_base_mn["ex"], alternative="greater").pvalue),
        "three": three, "dn_direct": dn_direct, "int_in": int_in,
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
        "e2_mean": float(ct_base.loc[ct_base.index, "ex"].mean()),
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
    b_cells = bc["cell_base"].copy()
    b_cells["mc_ct"] = clean_str(bn["malecns_cell_type"])[b_cells["idx"].to_numpy()]
    b_mc = b_cells[b_cells["mc_ct"] != ""].groupby("mc_ct")[["s2", "s1", "ex"]].mean()
    sh_mc = mcu["ct_base"].index.intersection(b_mc.index)
    rho = {k: float(stats.spearmanr(mcu["ct_base"].loc[sh_mc, k], b_mc.loc[sh_mc, k]).statistic) for k in ("s2", "s1", "ex")}
    an_b = (bn["role_cls"].to_numpy() == "AN")
    pairs = pd.DataFrame({"b": clean_str(bn["cell_type"]), "m": clean_str(bn["malecns_cell_type"])})[an_b]
    pairs = pairs[(pairs["b"] != "") & (pairs["m"] != "")]
    multi_map = int((pairs.groupby("b")["m"].nunique() > 1).sum())

    # bootstrap CI sanity check on the dendritic-compartment excess
    rng = np.random.default_rng(77777)
    mc_b = mc["dend_ex_vec"][rng.integers(0, len(mc["dend_ex_vec"]), size=(10000, len(mc["dend_ex_vec"])))].mean(axis=1)
    bc_b = bc["dend_ex_vec"][rng.integers(0, len(bc["dend_ex_vec"]), size=(10000, len(bc["dend_ex_vec"])))].mean(axis=1)
    mc_ci = np.percentile(100.0 * mc_b, [2.5, 97.5])
    bc_ci = np.percentile(100.0 * bc_b, [2.5, 97.5])
    exp_mc_ci = [float(x) for x in macros["mcDendCI"].split(" to ")]
    exp_bc_ci = [float(x) for x in macros["bcDendCI"].split(" to ")]
    assert abs(mc_ci[0] - exp_mc_ci[0]) < 0.15 and abs(mc_ci[1] - exp_mc_ci[1]) < 0.15
    assert abs(bc_ci[0] - exp_bc_ci[0]) < 0.15 and abs(bc_ci[1] - exp_bc_ci[1]) < 0.15

    # effective-rank macros against the version-2 arrays
    p4_pipe = HERE.parents[1] / "pipelines" / "neck_controls_claude"
    z_mc = np.load(p4_pipe / "arrays_mcns_syn5.npz")
    z_bc = np.load(p4_pipe / "arrays_banc_syn5.npz")
    mc_rmn = round(100.0 * float(z_mc["effrank__MN"][0].mean() / z_mc["effrank__MN"][1].mean()))
    mc_ran = round(100.0 * float(z_mc["effrank__AN"][0].mean() / z_mc["effrank__AN"][1].mean()))
    bc_rmn = round(100.0 * float(z_bc["effrank__MN"][0].mean() / z_bc["effrank__MN"][1].mean()))
    bc_ran = round(100.0 * float(z_bc["effrank__AN"][0].mean() / z_bc["effrank__AN"][1].mean()))
    checks = [
        ("pFourMcRankMN", str(mc_rmn)), ("pFourMcRankAN", str(mc_ran)),
        ("pFourBcRankMN", str(bc_rmn)), ("pFourBcRankAN", str(bc_ran)),
    ]
    for k, r in (("mc", mc), ("bc", bc)):
        t3a, t3m = r["three"]["AN"], r["three"]["MN"]
        checks += [
            (f"{k}ANDendPolPct", f"{r['pol_dend_pct']:.1f}"),
            (f"{k}Unlab", f"{r['unlab_pct']:.1f}"),
            (f"{k}DendEx", spct(float(r["dend_ex_vec"].mean()))),
            (f"{k}DendN", str(r["dend_n"])),
            (f"{k}DendP", fmt_p(r["dend_p"])),
            (f"{k}DendMNEx", spct(r["dend_mn_ex"])),
            (f"{k}DendANvsMNp", fmt_p(r["dend_an_gt_mn_p"])),
            (f"{k}DendTenEx", spct(r["dend10_ex"])),
            (f"{k}DendTenN", str(r["dend10_n"])),
            (f"{k}DendTenP", fmt_p(r["dend10_p"])),
            (f"{k}DendTenMNEx", spct(r["dend10_mn_ex"])),
            (f"{k}DendTenANvsMNp", fmt_p(r["dend10_an_gt_mn_p"])),
            (f"{k}AxEx", spct(r["ax_ex"])),
            (f"{k}AxN", str(r["ax_n"])),
            (f"{k}AxBase", f"{100.0 * r['ax_base']:.0f}"),
            (f"{k}DendBase", f"{100.0 * r['dend_base']:.0f}"),
            (f"{k}DualN", str(r["dual_n"])),
            (f"{k}DualDendEx", spct(r["dual_dend"])),
            (f"{k}DualAxEx", spct(r["dual_ax"])),
            (f"{k}DualP", fmt_p(r["dual_p"])),
            (f"{k}GTEx", spct(r["gt_ex"])),
            (f"{k}GTMNEx", spct(r["gt_mn_ex"])),
            (f"{k}GTGabaN", f"{r['gt_gaba_n']:,}"),
            (f"{k}GTAchN", f"{r['gt_ach_n']:,}"),
            (f"{k}GTCover", f"{100.0 * r['gt_cover']:.1f}"),
            (f"{k}GTAgree", f"{100.0 * r['gt_agree']:.1f}"),
            (f"{k}GTUnlab", f"{r['gt_unlab']:,}"),
            (f"{k}GluInhEx", spct(r["glu_inh_ex"])),
            (f"{k}GluExcEx", spct(r["glu_exc_ex"])),
            (f"{k}HLN", str(r["hl_n"])),
            (f"{k}HLEx", spct(r["hl_ex"])),
            (f"{k}HLP", fmt_p(r["hl_p"])),
            (f"{k}HLPos", str(r["hl_pos"])),
            (f"{k}HLANvsMNp", fmt_p(r["hl_an_gt_mn_p"])),
            (f"{k}TwoHopEx", spct(r["e2_mean"])),
            (f"{k}ThreeHopEx", spct(t3a["e_net"])),
            (f"{k}ThreeHopP", fmt_p(t3a["e_net_p"])),
            (f"{k}LastHopEx", spct(t3a["e_last"])),
            (f"{k}LastHopP", fmt_p(t3a["e_last_p"])),
            (f"{k}LastHopMNEx", spct(t3m["e_last"])),
            (f"{k}DisinhPct", f"{100.0 * t3a['gg_share']:.1f}"),
            (f"{k}DisinhMNPct", f"{100.0 * t3m['gg_share']:.1f}"),
            (f"{k}DNdirect", f"{100.0 * r['dn_direct']:.0f}"),
            (f"{k}INTin", f"{100.0 * r['int_in']:.0f}"),
        ]
    checks += [
        ("homologN", str(len(sh_mc))),
        ("homologShareRho", f"{rho['s2']:.2f}"),
        ("homologExRho", f"{rho['ex']:.2f}"),
        ("homologBaseRho", f"{rho['s1']:.2f}"),
        ("homologMultiMap", str(multi_map)),
    ]
    checks = [(n, g, macros[n]) for n, g in checks]

    # BANC v2-synapse replication: consistency with the referee re-implementation output
    rv = json.loads((HERE / "review" / "recompute_results.json").read_text(encoding="utf-8"))["BANC_v2syn"]
    v2 = [
        ("bcVtwoDendPolPct", f"{100.0 * rv['compartment_budget']['AN']['dend_frac_polarized']:.1f}"),
        ("bcVtwoUnlab", f"{100.0 * (1.0 - rv['compartment_budget']['AN']['dend_frac_all'] - rv['compartment_budget']['AN']['axon_frac_all']):.0f}"),
        ("bcVtwoSumEx", spct(rv["celltype"]["unsplit_sum_AN"]["ex"])),
        ("bcVtwoDendEx", spct(rv["celltype"]["axdend_AN"]["ex"])),
        ("bcVtwoDendN", str(rv["celltype"]["axdend_AN"]["n_types"])),
        ("bcVtwoDendP", fmt_p(rv["celltype"]["axdend_AN"]["p_wilcoxon"])),
        ("bcVtwoDendMNEx", spct(rv["celltype"]["axdend_MN"]["ex"])),
        ("bcVtwoDendANvsMNp", fmt_p(rv["AN_gt_MN_p"]["axdend_th5"])),
        ("bcVtwoTenDendEx", spct(rv["th10"]["axdend_AN"]["ex"])),
        ("bcVtwoTenDendP", fmt_p(rv["th10"]["axdend_AN"]["p_wilcoxon"])),
        ("bcVtwoTenANvsMNp", fmt_p(rv["th10"]["AN_gt_MN_p_axdend"])),
        ("bcVtwoTenSumANvsMNp", fmt_p(rv["th10"]["AN_gt_MN_p_unsplit_sum"])),
    ]
    v2_checks = [(n, g, macros[n]) for n, g in v2]
    assert rv["crosscheck_vs_simple_v2"]["frac_pairs_equal"] == 1.0
    assert abs(rv["th10"]["AN_gt_MN_p_unsplit_sum"] - 0.14506403707906818) < 1e-9  # = version-2 BANC threshold-10 test

    checked = {n for n, _, _ in checks + v2_checks}
    unchecked = sorted(set(macros) - checked)
    lines = [
        "Paper 4 v3 verification: second implementation from the intermediate compartment tables "
        f"(bootstrap CIs for the dendritic-compartment excess: MaleCNS {mc_ci[0]:+.2f} to {mc_ci[1]:+.2f} vs {macros['mcDendCI']}, "
        f"BANC {bc_ci[0]:+.2f} to {bc_ci[1]:+.2f} vs {macros['bcDendCI']}):"
    ]
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: recomputed={got} == numbers.tex={exp}")
    for name, got, exp in v2_checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: review output={got} == numbers.tex={exp} (consistency only)")
    lines.append(f"{len(checks)} macros recomputed and matched; {len(v2_checks)} BANC v2-synapse macros consistent with the referee output; "
                 "2 bootstrap intervals within 0.15 points.")
    lines.append("Not checked here (taken from the version-2 outputs or bootstrap/ablation summaries of the pipeline): " + ", ".join(unchecked))
    report = chr(10).join(lines) + chr(10)
    assert chr(36) not in report
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
