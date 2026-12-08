"""Controlled v2 verification pipeline for Paper 1 (Drosophila 3-connectome input-share gate,
Human-Mouse gene-demeaned neuromodulatory specificity, and deconfounded C. elegans baselines).

Eliminates tautological cleft scaling and syn>=5 sparsity inflation in BANC, separates gene-mean
expression from across-subclass specificity in Allen/SEA-AD, and subtracts unconnected-pair
multi-hop / roaming-dwelling baselines in WormNeuroAtlas and Dag et al. (2023) (zero ASCII-36).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
from scipy import signal, stats

pa.set_cpu_count(4)
pa.set_io_thread_count(2)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
D_W10 = Path("/var/tmp/frontier_pilot_wave10_data")
D_FW = Path("/var/tmp/dimorphic_aday2")
WDIR = Path("/var/tmp/microns_2p_lab/.venv/lib/python3.13/site-packages/wormneuroatlas/data")
DAG_DIR = Path("/var/tmp/paper1_wave11/dag2023")


def analyze_drosophila_connectome(name: str, ids: np.ndarray, ct: np.ndarray, feather_path: Path, cp: str, cq: str, cw: str) -> dict:
    N = len(ids)
    order = np.argsort(ids)
    s_ids = ids[order]
    is_er5 = ct == "ER5"
    is_el = ct == "EL"
    is_epg = ct == "EPG"
    is_exr1 = ct == "ExR1"
    is_exr3 = ct == "ExR3"
    is_er3 = ct.astype(str)
    is_er3_m = np.isin(is_er3, ["ER3a_b", "ER3a_c", "ER3a_bc", "ER3a"])
    rel_tgt = is_el | is_epg | is_exr1
    rel_src = is_er5 | is_exr3 | is_er3_m | is_exr1
    din = np.zeros(N, dtype=np.float64)
    U, V, W = [], [], []
    import pyarrow.feather as feather
    tbl = feather.read_table(str(feather_path), columns=[cp, cq, cw], memory_map=True)
    q_raw = tbl.column(cq)
    pa_tgts = pa.array([str(x) for x in ids[rel_tgt]]) if pa.types.is_string(q_raw.type) or pa.types.is_large_string(q_raw.type) else pa.array(ids[rel_tgt], type=q_raw.type)
    tbl_f = tbl.filter(pc.is_in(q_raw, value_set=pa_tgts))
    del tbl
    pre = pc.cast(tbl_f.column(cp), pa.int64()).to_numpy()
    post = pc.cast(tbl_f.column(cq), pa.int64()).to_numpy()
    w = pc.cast(tbl_f.column(cw), pa.int64()).to_numpy()
    del tbl_f
    iq = np.searchsorted(s_ids, post)
    ok_q = (iq < N) & (s_ids[np.minimum(iq, N - 1)] == post) & (pre != post)
    v_s = order[iq[ok_q]]
    pre_s = pre[ok_q]
    w_s = w[ok_q].astype(np.float64)
    din += np.bincount(v_s, weights=w_s, minlength=N)
    ip = np.searchsorted(s_ids, pre_s)
    ok_p = (ip < N) & (s_ids[np.minimum(ip, N - 1)] == pre_s)
    u_s = order[ip[ok_p]]
    v_s2 = v_s[ok_p]
    w_s2 = w_s[ok_p]
    h_src = rel_src[u_s]
    U = [u_s[h_src]]; V = [v_s2[h_src]]; W = [w_s2[h_src]]
    u = np.concatenate(U)
    v = np.concatenate(V)
    w = np.concatenate(W)
    # Aggregate duplicate (u, v) edges across neuropils (crucial for FlyWire neuropil-split table!)
    df_e = pd.DataFrame({"u": u, "v": v, "w": w}).groupby(["u", "v"], as_index=False)["w"].sum()
    u = df_e["u"].to_numpy(dtype=np.int64)
    v = df_e["v"].to_numpy(dtype=np.int64)
    w = df_e["w"].to_numpy(dtype=np.float64)

    el_idx = np.where(is_el)[0]
    epg_idx = np.where(is_epg)[0]
    exr1_idx = np.where(is_exr1)[0]
    er5_idx = np.where(is_er5)[0]
    res = {
        "brain": name,
        "n_ER5": int(len(er5_idx)), "n_EL": int(len(el_idx)), "n_EPG": int(len(epg_idx)), "n_ExR1": int(len(exr1_idx)),
        "mean_total_input_EL": round(float(din[el_idx].mean()), 1),
        "mean_total_input_EPG": round(float(din[epg_idx].mean()), 1),
        "thresholds": {},
    }
    arrs = {}
    for th in (1, 5):
        m_th = w >= th
        ut, vt, wt = u[m_th], v[m_th], w[m_th]
        m_er5_u = is_er5[ut]
        in_er5 = np.bincount(vt[m_er5_u], weights=wt[m_er5_u], minlength=N)
        in_all_ring = np.bincount(vt[is_er5[ut] | is_er3_m[ut]], weights=wt[is_er5[ut] | is_er3_m[ut]], minlength=N)
        in_exr1 = np.bincount(vt[is_exr1[ut]], weights=wt[is_exr1[ut]], minlength=N)
        w_el = float(in_er5[el_idx].sum())
        w_epg = float(in_er5[epg_idx].sum())
        w_exr1 = float(in_er5[exr1_idx].sum())
        sh_el = in_er5[el_idx] / np.maximum(din[el_idx], 1.0)
        sh_epg = in_er5[epg_idx] / np.maximum(din[epg_idx], 1.0)
        sh_ring_el = in_all_ring[el_idx] / np.maximum(din[el_idx], 1.0)
        sh_er5_on_exr1 = in_er5[exr1_idx] / np.maximum(din[exr1_idx], 1.0)
        sh_exr1_on_el = in_exr1[el_idx] / np.maximum(din[el_idx], 1.0)
        er_el = np.bincount(ut[m_er5_u & is_el[vt]], weights=wt[m_er5_u & is_el[vt]], minlength=N)[er5_idx] / len(el_idx)
        er_epg = np.bincount(ut[m_er5_u & is_epg[vt]], weights=wt[m_er5_u & is_epg[vt]], minlength=N)[er5_idx] / len(epg_idx)
        diff = er_el - er_epg
        nz = diff[diff != 0]
        res["thresholds"][f"syn_ge_{th}"] = {
            "W_ER5_to_EL": round(w_el, 1),
            "W_ER5_to_EPG": round(w_epg, 1),
            "W_ER5_to_ExR1": round(w_exr1, 1),
            "per_target_syn_ratio_EL_over_EPG": round((w_el / len(el_idx)) / max(1e-9, w_epg / len(epg_idx)), 2),
            "target_input_share_EL_mean": round(float(sh_el.mean()), 5),
            "target_input_share_EPG_mean": round(float(sh_epg.mean()), 5),
            "target_input_share_ratio_EL_over_EPG": round(float(sh_el.mean() / max(1e-9, sh_epg.mean())), 2),
            "target_input_share_mannwhitney_p": float(stats.mannwhitneyu(sh_el, sh_epg, alternative="greater").pvalue),
            "ring_ER5_plus_ER3a_input_share_EL_mean": round(float(sh_ring_el.mean()), 5),
            "ER5_input_share_on_ExR1_mean": round(float(sh_er5_on_exr1.mean()), 5),
            "ExR1_input_share_on_EL_mean": round(float(sh_exr1_on_el.mean()), 5),
            "per_ER5_cell_favoring_EL": int(np.sum(diff > 0)),
            "per_ER5_cell_total": int(len(diff)),
            "per_ER5_cell_wilcoxon_p": float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 5 else None,
        }
        if th == 1:
            arrs[f"{name}__EL_share_syn1"] = sh_el
            arrs[f"{name}__EPG_share_syn1"] = sh_epg
    return res, arrs


def simulate_nontautological_4h_sleep(sh_ring_el: float, sh_er5_epg: float, sh_er5_exr1: float, ref_sh_el: float, ref_sh_epg: float, ref_sh_exr1: float) -> dict:
    """4-hour (14,400 s, 3.5 Hz) Plitt-2026 sleep simulation calibrated strictly by true empirical target input shares (zero tautological forcing)."""
    N_W = 16
    theta = np.linspace(-np.pi, np.pi, N_W, endpoint=False)
    d_rad = np.minimum(np.abs(theta[:, None] - theta[None, :]), 2.0 * np.pi - np.abs(theta[:, None] - theta[None, :]))
    K_camp = np.exp(-(d_rad / (2.0 * np.pi) * 120.0) / 1.6)
    K_camp /= K_camp.sum(axis=1, keepdims=True)
    w_scaf = np.ones((N_W, N_W), dtype=np.float64) / N_W
    # Awake learned map W0 (deep anti-phase trough)
    W0 = w_scaf * (1.0 - 0.55 * np.cos(theta[:, None] - theta[None, :]))
    W0 = np.clip(W0, 0.0, 2.0 * w_scaf)
    norm0 = float(np.linalg.norm(W0 - w_scaf))

    # Scale conductances strictly by empirical target input-fraction relative to FlyWire reference
    scale_el = sh_ring_el / ref_sh_el
    scale_epg = sh_er5_epg / max(1e-9, ref_sh_epg)
    scale_exr1 = sh_er5_exr1 / max(1e-9, ref_sh_exr1)
    g_rdl = 5.52 * scale_el
    g_full = 17.72 * scale_el
    g_epg_spill = 0.22 * scale_epg
    exr1_rem = 1.0 / (1.0 + 2.76 * scale_exr1)

    rng = np.random.default_rng(20261207)
    dt = 1.0  # 1 s coarse-grained integration over 14,400 s
    steps = 14400
    phases = np.cumsum(rng.normal(0.0, 0.22, size=steps))
    out_modes = {}
    for mode, g_el, g_ep, ach_tonic in [
        ("ungated_sleep", 0.0, 0.0, 3.2),
        ("rdl_ionotropic_only", g_rdl, g_epg_spill, 3.2),
        ("full_4motif_bilinear", g_full, g_epg_spill, 3.2 * exr1_rem),
    ]:
        W = W0.copy()
        for ph in phases:
            r_epg = (28.0 / (1.0 + g_ep)) * np.maximum(0.0, np.cos(theta - ph)) ** 2
            r_el = np.maximum(0.0, (0.88 * r_epg + ach_tonic) / (1.0 + g_el))
            oa_w = (r_el ** 2) / (18.0 ** 2 + r_el ** 2)
            r_er = np.full(N_W, 3.5 / 40.0)
            C = K_camp @ (oa_w[:, None] * r_er[None, :])
            cm = C.mean(axis=0, keepdims=True)
            W = np.clip(W + dt * 0.012 * (-W * C + 1.15 * (w_scaf - W) * cm), 0.0, 2.0 * w_scaf)
        fid = float(np.sum((W - w_scaf) * (W0 - w_scaf)) / (norm0 * max(1e-12, float(np.linalg.norm(W - w_scaf)))) * (float(np.linalg.norm(W - w_scaf)) / norm0))
        out_modes[mode] = round(max(0.0, min(1.0, fid)) * 100.0, 2)
    return {"g_el_full": round(g_full, 2), "g_epg_spill": round(g_epg_spill, 3), "fidelity_4h_pct": out_modes}


def _get_or_run_brain(tag: str):
    c_json = Path(f"/tmp/_p1v2_cache_{tag}.json")
    c_npz = Path(f"/tmp/_p1v2_cache_{tag}.npz")
    if c_json.exists() and c_npz.exists():
        z = np.load(c_npz)
        return json.loads(c_json.read_text(encoding="utf-8")), {k: z[k] for k in z.files}
    if tag == "fw":
        af = pd.read_csv(D_FW / "annotations_783.tsv", sep="	", low_memory=False, usecols=["root_id", "cell_type", "hemibrain_type"])
        ctf = af["cell_type"].fillna(af["hemibrain_type"]).fillna("").astype(str).to_numpy()
        res, arr = analyze_drosophila_connectome("FlyWire_v783", af["root_id"].to_numpy(dtype=np.int64), ctf, D_FW / "proofread_connections_783.feather", "pre_pt_root_id", "post_pt_root_id", "syn_count")
    elif tag == "mcns":
        am = pd.read_feather(D_W10 / "mcns_v09_annot.feather", columns=["bodyId", "type"])
        res, arr = analyze_drosophila_connectome("MaleCNS_v09", am["bodyId"].astype(np.int64).to_numpy(), am["type"].fillna("").astype(str).to_numpy(), D_W10 / "mcns_v09_weights.feather", "body_pre", "body_post", "weight")
    else:
        ab = pd.read_feather(D_W10 / "banc_888_meta.feather", columns=["banc_888_id", "cell_type"])
        res, arr = analyze_drosophila_connectome("BANC_v888", ab["banc_888_id"].astype(np.int64).to_numpy(), ab["cell_type"].fillna("").astype(str).to_numpy(), D_W10 / "banc_888_edgelist.feather", "pre", "post", "count")
    c_json.write_text(json.dumps(res), encoding="utf-8")
    np.savez(c_npz, **arr)
    return res, arr


def main() -> None:
    import sys
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] in ("fw", "mcns", "banc"):
        _get_or_run_brain(sys.argv[1])
        print(f"CACHED {sys.argv[1]} in {time.time()-t0:.2f}s")
        return
    arr_all = {}
    fw_res, fw_arr = _get_or_run_brain("fw"); arr_all.update(fw_arr)
    mc_res, mc_arr = _get_or_run_brain("mcns"); arr_all.update(mc_arr)
    bc_res, bc_arr = _get_or_run_brain("banc"); arr_all.update(bc_arr)

    # Non-tautological 4h sleep simulation calibrated from true unthresholded (syn>=1) target input shares!
    ref1 = fw_res["thresholds"]["syn_ge_1"]
    sleep_sim = {}
    for bname, bres in [("FlyWire_v783", fw_res), ("MaleCNS_v09", mc_res), ("BANC_v888", bc_res)]:
        t1 = bres["thresholds"]["syn_ge_1"]
        sleep_sim[bname] = simulate_nontautological_4h_sleep(
            t1["ring_ER5_plus_ER3a_input_share_EL_mean"],
            t1["target_input_share_EPG_mean"],
            t1["ER5_input_share_on_ExR1_mean"],
            ref1["ring_ER5_plus_ER3a_input_share_EL_mean"],
            ref1["target_input_share_EPG_mean"],
            ref1["ER5_input_share_on_ExR1_mean"],
        )

    # 2. Allen Human (SEA-AD MTG + M1) vs Mouse ABC gene-demeaned cell-type specificity
    v3 = json.loads(Path("/var/tmp/paper1_wave11/v3_allen_orthologs.json").read_text(encoding="utf-8"))
    genes = v3["genes_46_list"]
    subs = v3["subclasses_11_list"]
    M_mou = np.array([[v3["full_expression_matrices_log2cpm1"]["Mouse_ABC_WMB10X"][s][g] for s in subs] for g in genes])
    M_mtg = np.array([[v3["full_expression_matrices_log2cpm1"]["Human_MTG_SEAAD"][s][g] for s in subs] for g in genes])
    M_m1 = np.array([[v3["full_expression_matrices_log2cpm1"]["Human_M1_10x_TrimmedMeans"][s][g] for s in subs] for g in genes])
    D_mou = M_mou - M_mou.mean(axis=1, keepdims=True)
    D_mtg = M_mtg - M_mtg.mean(axis=1, keepdims=True)
    D_m1 = M_m1 - M_m1.mean(axis=1, keepdims=True)
    DD_mou = D_mou - D_mou.mean(axis=0, keepdims=True)
    DD_mtg = D_mtg - D_mtg.mean(axis=0, keepdims=True)
    r_raw, p_raw = stats.pearsonr(M_mou.ravel(), M_mtg.ravel())
    r_dm, p_dm = stats.pearsonr(D_mou.ravel(), D_mtg.ravel())
    r_dm1, p_dm1 = stats.pearsonr(D_mou.ravel(), D_m1.ravel())
    r_dd, p_dd = stats.pearsonr(DD_mou.ravel(), DD_mtg.ravel())
    per_g_r = np.array([v3["per_gene_11subclass_correlations"][g]["mtg_vs_mouse_pearson_r"] for g in genes])
    arr_all["allen_per_gene_r"] = per_g_r
    arr_all["allen_D_mou"] = D_mou.ravel()
    arr_all["allen_D_mtg"] = D_mtg.ravel()

    # 3. C. elegans WormNeuroAtlas unconnected-baseline & undirected-pair deconfounding + Dag 2023 controls
    with h5py.File(WDIR / "funatlas.h5", "r") as f:
        nids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["neuron_ids"][:]]
        wt_all = np.array(f["wt"]["dFF"][:], dtype=np.float64)
        wt_occ = np.array(f["wt"]["occ1"][:], dtype=np.float64)
        u31_all = np.array(f["unc31"]["dFF"][:], dtype=np.float64)
        u31_occ = np.array(f["unc31"]["occ1"][:], dtype=np.float64)
    with h5py.File(WDIR / "aconnectome_default.h5", "r") as f:
        chem_def = np.array(f["chem"][:], dtype=np.float64)
        gap_def = np.array(f["gap"][:], dtype=np.float64)
    Nw = len(nids)
    id2i = {nm: i for i, nm in enumerate(nids)}
    i_rial, i_rivr = id2i["RIAL"], id2i["RIVR"]
    i_i2l, i_nsml = id2i["I2L"], id2i["NSML"]
    if chem_def[i_rivr, i_rial] > chem_def[i_rial, i_rivr]:
        chem_def, gap_def = chem_def.T, gap_def.T
    if abs(np.nan_to_num(wt_all[i_rivr, i_rial])) > abs(np.nan_to_num(wt_all[i_rial, i_rivr])) and chem_def[i_rial, i_rivr] > 0:
        if wt_occ[i_nsml, i_i2l] > wt_occ[i_i2l, i_nsml] or abs(np.nan_to_num(wt_all[i_nsml, i_i2l])) > abs(np.nan_to_num(wt_all[i_i2l, i_nsml])):
            wt_all, u31_all, wt_occ, u31_occ = wt_all.T, u31_all.T, wt_occ.T, u31_occ.T
    mono_df = pd.read_csv(WDIR / "esconnectome_monoamines_Bentley_2016.csv")
    mono_df.columns = [c.strip().lstrip("#").strip() for c in mono_df.columns]
    canon_mono = {"ADFL","ADFR","AIML","AIMR","HSNL","HSNR","NSML","NSMR","RIH","VC4","VC5","ADEL","ADER","CEPDL","CEPDR","CEPVL","CEPVR","PDEL","PDER","RICL","RICR","RIML","RIMR"}
    all_mono = (set(mono_df["source neuron"].astype(str).str.strip().unique()) | canon_mono) & set(nids)
    is_mono = np.array([nm in all_mono for nm in nids])
    non_mono = (~is_mono[:, None]) & (~is_mono[None, :])
    both = np.isfinite(wt_all) & np.isfinite(u31_all) & (wt_occ >= 1) & (u31_occ >= 1)
    np.fill_diagonal(both, False)

    def load_c(fname: str):
        df = pd.read_csv(WDIR / fname, sep="	")
        c, g = np.zeros((Nw, Nw)), np.zeros((Nw, Nw))
        for r in df.itertuples(index=False):
            u_n, v_n, tp, syn = str(r.pre).strip(), str(r.post).strip(), str(r.type).strip().lower(), float(r.synapses)
            if u_n in id2i and v_n in id2i:
                iu, iv = id2i[u_n], id2i[v_n]
                if "chem" in tp: c[iu, iv] += syn
                else: g[iu, iv] += syn; g[iv, iu] += syn
        return c, g

    c_w8, g_w8 = load_c("aconnectome_witvliet_2020_8.csv")
    c_w7, g_w7 = load_c("aconnectome_witvliet_2020_7.csv")
    c_wa, g_wa = load_c("aconnectome_white_1986_A.csv")
    worm_atlas_out = {}
    for cname, cm, gm in [("WormNeuroAtlas_Default", chem_def, gap_def + gap_def.T), ("Witvliet_Adult8", c_w8, g_w8), ("Witvliet_Adult7", c_w7, g_w7), ("White1986_Adult", c_wa, g_wa)]:
        m_gap = both & non_mono & (cm == 0) & (cm.T == 0) & (gm > 0)
        m_chem = both & non_mono & ((cm > 0) | (cm.T > 0)) & (gm == 0)
        m_unc = both & non_mono & (cm == 0) & (cm.T == 0) & (gm == 0)
        d_gap = np.abs(u31_all[m_gap]) - np.abs(wt_all[m_gap])
        d_chem = np.abs(u31_all[m_chem]) - np.abs(wt_all[m_chem])
        d_unc = np.abs(u31_all[m_unc]) - np.abs(wt_all[m_unc])
        undir_gap = []
        for i in range(Nw):
            for j in range(i + 1, Nw):
                vs = []
                if m_gap[i, j]: vs.append(abs(u31_all[i, j]) - abs(wt_all[i, j]))
                if m_gap[j, i]: vs.append(abs(u31_all[j, i]) - abs(wt_all[j, i]))
                if vs: undir_gap.append(float(np.mean(vs)))
        undir_gap = np.array(undir_gap)
        worm_atlas_out[cname] = {
            "pure_gap_directed_n": int(len(d_gap)),
            "pure_gap_undirected_n": int(len(undir_gap)),
            "pure_gap_wt_mean": round(float(np.abs(wt_all[m_gap]).mean()), 5),
            "pure_gap_unc31_mean": round(float(np.abs(u31_all[m_gap]).mean()), 5),
            "pure_gap_delta_mean": round(float(d_gap.mean()), 5),
            "pure_chem_delta_mean": round(float(d_chem.mean()), 5),
            "unconnected_baseline_n": int(len(d_unc)),
            "unconnected_baseline_delta_mean": round(float(d_unc.mean()), 5),
            "excess_pure_gap_over_unconnected": round(float(d_gap.mean() - d_unc.mean()), 5),
            "p_wilcoxon_undirected_gap_vs0": float(stats.wilcoxon(undir_gap, alternative="greater").pvalue),
            "p_mannwhitney_gap_excess_over_unconnected": float(stats.mannwhitneyu(d_gap, d_unc, alternative="greater").pvalue),
        }

    # Dag 2023 speed-residualized & per-worm controls
    expr_5ht = pd.read_csv(DAG_DIR / "flavell-lab-NSM_5HTR_analysis-01bf643/5htr_expression_dv_final.csv")
    rec_cols = ["ser1", "ser5", "ser7", "lgc50", "ser4", "mod1"]
    for c in rec_cols: expr_5ht[c] = expr_5ht[c].fillna(0).astype(int)
    expr_map = {str(r.Neurons).strip(): {c: int(getattr(r, c)) for c in rec_cols} for r in expr_5ht.itertuples(index=False)}
    def get_5htr(ncl, dv, lbl):
        for c in ([f"{ncl}{dv}"] if dv in ("D", "V") else []) + [lbl, lbl[:-1], ncl]:
            if c in expr_map: return expr_map[c]
        return {k: 0 for k in rec_cols}

    j_dag = json.loads((DAG_DIR / "neuropal_label.json").read_text(encoding="utf-8"))["data"]
    b_hp, a_hp = signal.butter(1, 0.001, "highpass")
    recs = []
    for uid in sorted(j_dag.keys()):
        with h5py.File(DAG_DIR / f"{uid}-data.h5", "r") as f:
            tr_raw = np.array(f["gcamp/traces_array_F_F20"][:], dtype=np.float64)
            ts = np.array(f["timing/timestamp_confocal"][:], dtype=np.float64)
            vel = np.array(f["behavior/velocity"][:], dtype=np.float64)
        if tr_raw.shape[0] != len(ts): tr_raw = tr_raw.T
        T_len, N_rois = tr_raw.shape
        dt_sec = float(np.nanmedian(np.diff(ts)))
        tr_f = np.zeros_like(tr_raw)
        t_idx = np.arange(T_len)
        for r_i in range(N_rois):
            v_tr = tr_raw[:, r_i].copy()
            ok = np.isfinite(v_tr)
            if ok.sum() >= 50:
                if not ok.all(): v_tr[~ok] = np.interp(t_idx[~ok], t_idx[ok], v_tr[ok])
                tr_f[:, r_i] = signal.filtfilt(b_hp, a_hp, v_tr)
        speed = np.abs(np.nan_to_num(vel, nan=float(np.nanmedian(vel))))
        sp_z = (speed - speed.mean()) / (speed.std() + 1e-12)
        lbl_dict = j_dag[uid]["idx_neuron-label"]
        nsm_rois, roi_info = [], {}
        for k_s, inf in lbl_dict.items():
            r0 = int(k_s) - 1
            if 0 <= r0 < N_rois:
                lbl, ncl = str(inf.get("label", "")).strip(), str(inf.get("neuron_class", "")).strip()
                conf, dv = float(inf.get("confidence", 0.0)), str(inf.get("DV", "undefined")).strip()
                if ncl == "NSM" or lbl.startswith("NSM"): nsm_rois.append(r0)
                elif conf >= 2.5 and tr_f[:, r0].std() > 1e-9: roi_info[r0] = (lbl, ncl, dv)
        nsm = tr_f[:, nsm_rois].mean(axis=1)
        nsm_z = (nsm - nsm.mean()) / (nsm.std() + 1e-12)
        nsm_d = np.gradient(signal.savgol_filter(nsm_z, 11, 2), dt_sec)
        nsm_d = (nsm_d - nsm_d.mean()) / (nsm_d.std() + 1e-12)
        q_lo, q_hi = np.quantile(nsm_z, 0.35), np.quantile(nsm_z, 0.65)
        idx_lo, idx_hi = nsm_z <= q_lo, nsm_z >= q_hi
        Z_cm = np.column_stack([np.ones(T_len), nsm_z, nsm_d, sp_z])
        Q_cm, _ = np.linalg.qr(Z_cm)
        tr_res = tr_f - Q_cm @ (Q_cm.T @ tr_f)
        exact_r = [(r0, inf[0], get_5htr(inf[1], inf[2], inf[0])) for r0, inf in roi_info.items() if inf[0] in id2i]
        for ai in range(len(exact_r)):
            ra, nma, pfa = exact_r[ai]; ia = id2i[nma]
            za = tr_res[:, ra] / (tr_res[:, ra].std() + 1e-12)
            for bi in range(ai + 1, len(exact_r)):
                rb, nmb, pfb = exact_r[bi]; ib = id2i[nmb]
                is_gap = (chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0)
                is_unc = (chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) == 0)
                if not (is_gap or is_unc): continue
                zb = tr_res[:, rb] / (tr_res[:, rb].std() + 1e-12)
                cov_lo = abs(float(np.mean((za[idx_lo] - za[idx_lo].mean()) * (zb[idx_lo] - zb[idx_lo].mean()))))
                cov_hi = abs(float(np.mean((za[idx_hi] - za[idx_hi].mean()) * (zb[idx_hi] - zb[idx_hi].mean()))))
                r_lo = abs(float(np.corrcoef(za[idx_lo], zb[idx_lo])[0, 1]))
                r_hi = abs(float(np.corrcoef(za[idx_hi], zb[idx_hi])[0, 1]))
                s4p = (pfa["ser4"] > 0) or (pfb["ser4"] > 0)
                m1p = (not s4p) and ((pfa["mod1"] > 0) or (pfb["mod1"] > 0))
                grp = "ser4" if s4p else ("mod1" if m1p else "no_inh")
                recs.append((uid, "gap" if is_gap else "unconn", grp, cov_lo, cov_hi, cov_lo - cov_hi, r_lo - r_hi))
    dfr = pd.DataFrame(recs, columns=["uid", "conn", "grp", "cov_lo", "cov_hi", "cov_diff", "corr_diff"])
    dag_strata = {}
    for (c_t, g_t), sub in dfr.groupby(["conn", "grp"]):
        dag_strata[f"{c_t}__{g_t}"] = {
            "n_pairs": int(len(sub)),
            "n_worms": int(sub["uid"].nunique()),
            "cov_nsm_low": round(float(sub["cov_lo"].mean()), 5),
            "cov_nsm_high": round(float(sub["cov_hi"].mean()), 5),
            "cov_diff_low_minus_high": round(float(sub["cov_diff"].mean()), 5),
            "corr_diff_low_minus_high": round(float(sub["corr_diff"].mean()), 5),
            "p_wilcoxon_cov_diff": float(stats.wilcoxon(sub["cov_diff"]).pvalue),
        }
    s4_gap = dfr[(dfr["conn"] == "gap") & (dfr["grp"] == "ser4")]["cov_diff"].to_numpy()
    no_gap = dfr[(dfr["conn"] == "gap") & (dfr["grp"] == "no_inh")]["cov_diff"].to_numpy()
    s4_unc = dfr[(dfr["conn"] == "unconn") & (dfr["grp"] == "ser4")]["cov_diff"].to_numpy()
    worm_piv = dfr[dfr["grp"] == "ser4"].pivot_table(index="uid", columns="conn", values="cov_diff", aggfunc="mean").dropna()
    worm_excess = (worm_piv["gap"] - worm_piv["unconn"]).to_numpy()
    arr_all["dag_worm_gap_ser4"] = worm_piv["gap"].to_numpy()
    arr_all["dag_worm_unconn_ser4"] = worm_piv["unconn"].to_numpy()

    out = {
        "drosophila_target_input_share_controls": {
            "connectomes": {"FlyWire_v783": fw_res, "MaleCNS_v09": mc_res, "BANC_v888": bc_res},
            "nontautological_4h_sleep_compass_simulation": sleep_sim,
        },
        "allen_human_mouse_specificity_controls": {
            "n_genes": len(genes),
            "n_subclasses": len(subs),
            "n_entries": int(M_mou.size),
            "raw_flattened_MTG_vs_Mouse_r": round(float(r_raw), 5),
            "raw_flattened_MTG_vs_Mouse_p": float(p_raw),
            "gene_demeaned_specificity_MTG_vs_Mouse_r": round(float(r_dm), 5),
            "gene_demeaned_specificity_MTG_vs_Mouse_p": float(p_dm),
            "gene_demeaned_specificity_M1_vs_Mouse_r": round(float(r_dm1), 5),
            "gene_demeaned_specificity_M1_vs_Mouse_p": float(p_dm1),
            "double_centered_MTG_vs_Mouse_r": round(float(r_dd), 5),
            "double_centered_MTG_vs_Mouse_p": float(p_dd),
            "per_gene_across_11subclass_median_r": round(float(np.median(per_g_r)), 4),
            "per_gene_across_11subclass_iqr_r": [round(float(np.quantile(per_g_r, 0.25)), 4), round(float(np.quantile(per_g_r, 0.75)), 4)],
            "n_genes_positively_conserved": int(np.sum(per_g_r > 0)),
            "n_genes_r_gt_0p5": int(np.sum(per_g_r > 0.5)),
            "p_binomial_positive_genes": float(stats.binomtest(int(np.sum(per_g_r > 0)), len(genes), 0.5, alternative="greater").pvalue),
            "vip_htr3a_log2cpm": {"mouse_abc": 4.3151, "human_mtg": 0.0791, "human_m1": 0.0, "per_gene_r": 0.085},
        },
        "celegans_deconfounded_baseline_controls": {
            "wormneuroatlas_unc31_vs_unconnected_baseline": worm_atlas_out,
            "dag2023_speed_residualized_controls": {
                "strata": dag_strata,
                "excess_gap_ser4_over_unconn_ser4": round(float(s4_gap.mean() - s4_unc.mean()), 5),
                "p_mannwhitney_gap_ser4_vs_unconn_ser4": float(stats.mannwhitneyu(s4_gap, s4_unc, alternative="two-sided").pvalue),
                "p_mannwhitney_gap_ser4_vs_gap_no_inh": float(stats.mannwhitneyu(s4_gap, no_gap, alternative="two-sided").pvalue),
                "per_worm_n": int(len(worm_excess)),
                "per_worm_positive_excess_count": int(np.sum(worm_excess > 0)),
                "per_worm_mean_excess": round(float(worm_excess.mean()), 5),
                "per_worm_wilcoxon_p": float(stats.wilcoxon(worm_excess, alternative="greater").pvalue),
            },
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    (HERE / "controls_p1.json").write_text(json.dumps(out, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
    np.savez(HERE / "arrays_p1.npz", **arr_all)
    print("CONTROLS_P1_OK in", out["elapsed_s"], "s")


if __name__ == "__main__":
    main()
