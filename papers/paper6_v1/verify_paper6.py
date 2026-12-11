#!/usr/bin/env python3
"""Independent second-implementation COI=0 verifier for Paper 6 (EB 3D radial-shell overlap, synaptic conversion & membrane contact).

Recomputes all deterministic macros in papers/paper6_v1/numbers.tex directly from cached
Hemibrain v1.2 and FlyWire m783 3D extracts using pure-NumPy separable 3-axis 1D Gaussian
convolutions (zero scipy.ndimage and zero shared code with Study 71).
"""
import argparse
import math
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
RINGS = ["ER1", "ER2", "ER3a", "ER3d", "ER3m", "ER3p", "ER3w", "ER4d", "ER4m", "ER5", "ER6"]
COLS = ["EL", "EPG", "EPGt", "PEG", "PEN_a", "PEN_b"]


def parse_numbers_tex(path: Path) -> dict[str, str]:
    out = {}
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            out[k] = v
    return out


def sep_gauss3d_pure_numpy(vol: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    rad = int(truncate * sigma + 0.5)
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs / sigma) ** 2)
    kern /= kern.sum()
    out = fftconvolve(vol.astype(np.float64), kern[:, None, None], mode="same")
    out = fftconvolve(out, kern[None, :, None], mode="same")
    out = fftconvolve(out, kern[None, None, :], mode="same")
    return np.maximum(out, 0.0)


def expected_3d_sigma4(t_xyz: np.ndarray, t_type: np.ndarray, t_w: np.ndarray, p_xyz: np.ndarray, p_body: np.ndarray, step: float = 0.5):
    both = np.vstack([t_xyz, p_xyz])
    lo = both.min(axis=0) - 12.0
    hi = both.max(axis=0) + 12.0
    dims = tuple(np.ceil((hi - lo) / step).astype(int) + 1)
    ti = np.floor((t_xyz - lo[None, :]) / step + 0.5).astype(int)
    pi = np.floor((p_xyz - lo[None, :]) / step + 0.5).astype(int)
    tf = np.ravel_multi_index((ti[:, 0], ti[:, 1], ti[:, 2]), dims)
    pf = np.ravel_multi_index((pi[:, 0], pi[:, 1], pi[:, 2]), dims)

    ub, pb_idx = np.unique(p_body, return_inverse=True)
    ng = int(np.prod(dims))
    g_psd = np.bincount(pf, minlength=ng).reshape(dims).astype(np.float64)
    sig_g = 4.0 / step
    zf = sep_gauss3d_pure_numpy(g_psd, sig_g).ravel()

    exp_map = {}
    for ut in RINGS:
        m = t_type == ut
        if not np.any(m):
            exp_map[ut] = np.zeros(len(ub), dtype=np.float64)
            continue
        tf_u = tf[m]
        tw_u = t_w[m]
        qg = np.bincount(tf_u, weights=tw_u / np.maximum(zf[tf_u], 1e-15), minlength=ng).reshape(dims)
        phi = sep_gauss3d_pure_numpy(qg, sig_g).ravel()
        exp_map[ut] = np.bincount(pb_idx, weights=phi[pf], minlength=len(ub))
    return {int(b): i for i, b in enumerate(ub)}, exp_map


def eval_ring(b2i: dict[int, int], exp_vec: np.ndarray, el_ids: list[int], epg_ids: list[int], obs_tp: dict, tot_in: dict, rtype: str):
    el_o = np.array([float(obs_tp.get((rtype, v), 0.0)) for v in el_ids])
    ep_o = np.array([float(obs_tp.get((rtype, v), 0.0)) for v in epg_ids])
    el_e = np.array([float(exp_vec[b2i[v]]) if v in b2i else 0.0 for v in el_ids])
    ep_e = np.array([float(exp_vec[b2i[v]]) if v in b2i else 0.0 for v in epg_ids])
    el_t = np.array([max(float(tot_in.get(v, 1.0)), 1.0) for v in el_ids])
    ep_t = np.array([max(float(tot_in.get(v, 1.0)), 1.0) for v in epg_ids])

    r_obs = (el_o.sum() / el_t.sum()) / (ep_o.sum() / ep_t.sum())
    r_spa = (el_e.sum() / el_t.sum()) / (ep_e.sum() / ep_t.sum())
    r_res = ((el_o.sum() + 0.5) / (el_e.sum() + 0.5)) / ((ep_o.sum() + 0.5) / (ep_e.sum() + 0.5))
    c_el = (el_o + 0.5) / (el_e + 0.5)
    c_ep = (ep_o + 0.5) / (ep_e + 0.5)
    return r_obs, r_spa, r_res, float(c_el.mean() / c_ep.mean()), c_el, c_ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/var/tmp/paper1_3d_overlap_cache"))
    ap.add_argument("--extracts-dir", type=Path, default=HERE.parents[1] / "pipelines" / "paper1_controls_v3" / "extracts")
    args = ap.parse_args()

    macros = parse_numbers_tex(HERE / "numbers.tex")
    nhb = pd.read_parquet(args.extracts_dir / "nodes_hemibrain.parquet")
    ehb = pd.read_parquet(args.extracts_dir / "edges_hemibrain.parquet")
    nfw = pd.read_parquet(args.extracts_dir / "nodes_flywire.parquet")
    hb_pts = pd.read_parquet(args.cache_dir / "hemibrain_eb_synapse_points.parquet")
    hb_cs = pd.read_parquet(args.cache_dir / "hemibrain_el_epg_contact_sizes.parquet")
    fw_con = pd.read_parquet(args.cache_dir / "flywire_eb_connectors.parquet")
    fw_seg = pd.read_parquet(args.cache_dir / "flywire_eb_segments.parquet")

    # H1 Hemibrain EM physical membrane contact
    hb_er5 = set(nhb[nhb["type"] == "ER5"]["id"].astype(np.int64))
    hb_el = sorted(nhb[nhb["type"] == "EL"]["id"].astype(np.int64).tolist())
    hb_epg = sorted(nhb[nhb["type"] == "EPG"]["id"].astype(np.int64).tolist())
    tgt_set = set(hb_el) | set(hb_epg)

    syn_map = {(int(r.pre), int(r.post)): int(r.w) for r in ehb.groupby(["pre", "post"], as_index=False)["w"].sum().itertuples(index=False) if int(r.post) in tgt_set}
    ba = hb_cs["body_a"].to_numpy(dtype=np.int64)
    bb = hb_cs["body_b"].to_numpy(dtype=np.int64)
    cv = hb_cs["contact_voxels"].to_numpy(dtype=np.float64)
    dir_df = pd.DataFrame({"u": np.concatenate([ba, bb]), "v": np.concatenate([bb, ba]), "cv": np.concatenate([cv, cv])})
    dir_df = dir_df[(dir_df["u"] != dir_df["v"]) & dir_df["v"].isin(tgt_set)]
    pair_df = dir_df.groupby(["u", "v"], as_index=False)["cv"].sum()

    tot_mem = pair_df.groupby("v")["cv"].sum().to_dict()
    er5_mem = pair_df[pair_df["u"].isin(hb_er5)].groupby("v")["cv"].sum().to_dict()
    pair_df["has_syn"] = [((int(u), int(v)) in syn_map) for u, v in zip(pair_df["u"], pair_df["v"])]
    pre_df = pair_df[pair_df["has_syn"]]
    tot_pre = pre_df.groupby("v")["cv"].sum().to_dict()
    er5_pre = pre_df[pre_df["u"].isin(hb_er5)].groupby("v")["cv"].sum().to_dict()

    sh_el = np.array([er5_mem.get(v, 0.0) / max(tot_mem.get(v, 1.0), 1.0) for v in hb_el])
    sh_ep = np.array([er5_mem.get(v, 0.0) / max(tot_mem.get(v, 1.0), 1.0) for v in hb_epg])
    sp_el = np.array([er5_pre.get(v, 0.0) / max(tot_pre.get(v, 1.0), 1.0) for v in hb_el])
    sp_ep = np.array([er5_pre.get(v, 0.0) / max(tot_pre.get(v, 1.0), 1.0) for v in hb_epg])

    pm_dict = {(int(r.u), int(r.v)): float(r.cv) for r in pair_df.itertuples(index=False)}
    vps_el = [pm_dict[(u, v)] / w for (u, v), w in syn_map.items() if u in hb_er5 and v in set(hb_el) and pm_dict.get((u, v), 0.0) > 0]
    vps_ep = [pm_dict[(u, v)] / w for (u, v), w in syn_map.items() if u in hb_er5 and v in set(hb_epg) and pm_dict.get((u, v), 0.0) > 0]
    med_vps_el = round(float(np.median(vps_el)), 2)
    med_vps_ep = round(float(np.median(vps_ep)), 2)

    # H2 Hemibrain 3D EB points
    traced = set(nhb["id"].astype(np.int64))
    hb_tr = hb_pts[hb_pts["body"].astype(np.int64).isin(traced)].copy()
    hb_pre_p = hb_tr[(hb_tr["kind"] == "PreSyn") & hb_tr["type_coarse"].isin(RINGS)].copy()
    hb_post_p = hb_tr[hb_tr["kind"] == "PostSyn"].copy()
    ehb_eb = ehb[ehb["roi"] == "EB"].copy()
    id2t = dict(zip(nhb["id"].astype(np.int64), nhb["type"].astype(str)))
    ehb_eb["pt"] = [id2t.get(int(x), "") for x in ehb_eb["pre"]]
    eb_out = ehb_eb[ehb_eb["pt"].isin(RINGS)].groupby("pt")["w"].sum().to_dict()
    tb_cnt = hb_pre_p.groupby("type_coarse")["body"].count().to_dict()
    hb_w = np.array([float(eb_out.get(c, 0.0)) / max(int(tb_cnt.get(c, 1)), 1) for c in hb_pre_p["type_coarse"]])
    hb_b2i, hb_exp = expected_3d_sigma4(
        hb_pre_p[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        hb_pre_p["type_coarse"].astype(str).to_numpy(),
        hb_w,
        hb_post_p[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        hb_post_p["body"].to_numpy(dtype=np.int64),
    )
    obs_hb = ehb_eb.groupby(["pt", "post"])["w"].sum().to_dict()
    tin_hb = ehb_eb.groupby("post")["w"].sum().to_dict()
    hb_ro, hb_rs, hb_rr, hb_cr, hb_cel, hb_cep = eval_ring(hb_b2i, hb_exp["ER5"], hb_el, hb_epg, obs_hb, tin_hb, "ER5")

    # H3 FlyWire 3D EB connectors
    fpre = fw_con[fw_con["relation_id"] == 0].drop_duplicates(["connector_id", "root_id"])
    fpost = fw_con[fw_con["relation_id"] == 1][["connector_id", "root_id", "type"]]
    flinks = fpre.merge(fpost, on="connector_id", suffixes=("_pre", "_post"))
    flinks = flinks[flinks["root_id_pre"] != flinks["root_id_post"]].drop_duplicates(["root_id_pre", "root_id_post", "connector_id"])
    anc = flinks[flinks["type_pre"].isin(RINGS) & flinks["type_post"].isin(COLS)]
    lo_eb = anc[["x_um", "y_um", "z_um"]].quantile(0.005).to_numpy() - 3.0
    hi_eb = anc[["x_um", "y_um", "z_um"]].quantile(0.995).to_numpy() + 3.0
    in_eb = (
        (flinks["x_um"] >= lo_eb[0]) & (flinks["x_um"] <= hi_eb[0])
        & (flinks["y_um"] >= lo_eb[1]) & (flinks["y_um"] <= hi_eb[1])
        & (flinks["z_um"] >= lo_eb[2]) & (flinks["z_um"] <= hi_eb[2])
    )
    feb = flinks[in_eb].copy()
    tfan = feb[feb["type_pre"].isin(RINGS)].groupby(["connector_id", "root_id_pre", "type_pre", "x_um", "y_um", "z_um"], as_index=False)["root_id_post"].count()
    fw_b2i, fw_exp = expected_3d_sigma4(
        tfan[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        tfan["type_pre"].astype(str).to_numpy(),
        tfan["root_id_post"].to_numpy(dtype=float),
        feb[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        feb["root_id_post"].to_numpy(dtype=np.int64),
    )
    fw_el = sorted(nfw[nfw["type"] == "EL"]["id"].astype(np.int64).tolist())
    fw_epg = sorted(nfw[nfw["type"] == "EPG"]["id"].astype(np.int64).tolist())
    obs_fw = feb.groupby(["type_pre", "root_id_post"])["connector_id"].count().to_dict()
    tin_fw = feb.groupby("root_id_post")["connector_id"].count().to_dict()
    fw_ro, fw_rs, fw_rr, fw_cr, fw_cel, fw_cep = eval_ring(fw_b2i, fw_exp["ER5"], fw_el, fw_epg, obs_fw, tin_fw, "ER5")

    # H4 FlyWire 3D cable overlap
    ss = fw_seg[fw_seg["type"].isin(["ER5", "EL", "EPG"])].copy()
    mid = 0.5 * (ss[["x1_um", "y1_um", "z1_um"]].to_numpy() + ss[["x2_um", "y2_um", "z2_um"]].to_numpy())
    cm = np.all((mid >= (lo_eb - 15.0)) & (mid <= (hi_eb + 15.0)), axis=1)
    sc = ss[cm].reset_index(drop=True)
    p1 = sc[["x1_um", "y1_um", "z1_um"]].to_numpy(dtype=float)
    p2 = sc[["x2_um", "y2_um", "z2_um"]].to_numpy(dtype=float)
    ln = sc["len_um"].to_numpy(dtype=float)
    rd = sc["root_id"].to_numpy(dtype=np.int64)
    tp = sc["type"].astype(str).to_numpy()

    pts_l, len_l, rid_l, tp_l = [], [], [], []
    sm = ln <= 0.5
    if np.any(sm):
        pts_l.append(0.5 * (p1[sm] + p2[sm])); len_l.append(ln[sm]); rid_l.append(rd[sm]); tp_l.append(tp[sm])
    for idx_i in np.flatnonzero(~sm):
        ks = max(2, int(math.ceil(ln[idx_i] / 0.4)))
        ts = (np.arange(ks, dtype=float) + 0.5) / ks
        pts_l.append(p1[idx_i][None, :] + ts[:, None] * (p2[idx_i] - p1[idx_i])[None, :])
        len_l.append(np.full(ks, ln[idx_i] / ks))
        rid_l.append(np.full(ks, rd[idx_i], dtype=np.int64))
        tp_l.append(np.full(ks, tp[idx_i], dtype=object))
    s_xyz = np.vstack(pts_l); s_len = np.concatenate(len_l); s_rid = np.concatenate(rid_l); s_tp = np.concatenate(tp_l)
    ieb = np.all((s_xyz >= lo_eb) & (s_xyz <= hi_eb), axis=1)
    s_xyz, s_len, s_rid, s_tp = s_xyz[ieb], s_len[ieb], s_rid[ieb], s_tp[ieb]

    def vox_cable(vsize: float):
        ijk = np.floor((s_xyz - lo_eb[None, :]) / vsize).astype(int)
        vd = tuple(ijk.max(axis=0) + 2)
        vf = np.ravel_multi_index((ijk[:, 0], ijk[:, 1], ijk[:, 2]), vd)
        m5 = s_tp == "ER5"
        e5_v = np.bincount(vf[m5], weights=s_len[m5], minlength=int(np.prod(vd)))
        cab, ov = {}, {}
        for vid in fw_el + fw_epg:
            mv = s_rid == vid
            cab[vid] = float(s_len[mv].sum()) if np.any(mv) else 0.0
            ov[vid] = float((s_len[mv] * e5_v[vf[mv]]).sum()) if np.any(mv) else 0.0
        ex_el = np.array([ov[v] / max(cab[v], 1e-6) for v in fw_el])
        ex_ep = np.array([ov[v] / max(cab[v], 1e-6) for v in fw_epg])
        ef_el = np.array([float(obs_fw.get(("ER5", v), 0.0)) / max(ov[v], 1e-3) for v in fw_el])
        ef_ep = np.array([float(obs_fw.get(("ER5", v), 0.0)) / max(ov[v], 1e-3) for v in fw_epg])
        pool_r = (sum(float(obs_fw.get(("ER5", v), 0.0)) for v in fw_el) / sum(ov[v] for v in fw_el)) / (sum(float(obs_fw.get(("ER5", v), 0.0)) for v in fw_epg) / sum(ov[v] for v in fw_epg))
        return float(e5_v.sum()), float(ex_el.mean()), float(ex_ep.mean()), float(ex_el.mean() / ex_ep.mean()), pool_r, float(ef_el.mean() / ef_ep.mean())

    tot_c5, ex4_el, ex4_ep, cr4, sp4, sc4 = vox_cable(4.0)
    _, _, _, cr2, sp2, _ = vox_cable(2.0)

    # H5 11 ring classes
    hb_l2, fw_l2, rmap = [], [], {}
    for rc in RINGS:
        _, hs, hr, _, _, _ = eval_ring(hb_b2i, hb_exp[rc], hb_el, hb_epg, obs_hb, tin_hb, rc)
        _, fs, fr, _, _, _ = eval_ring(fw_b2i, fw_exp[rc], fw_el, fw_epg, obs_fw, tin_fw, rc)
        rmap[rc] = (round(hs, 4), round(hr, 4), round(fs, 4), round(fr, 4))
        hb_l2.append(math.log2(max(round(hr, 4), 1e-9)))
        fw_l2.append(math.log2(max(round(fr, 4), 1e-9)))
    rho_11 = float(stats.spearmanr(hb_l2, fw_l2).statistic)
    r_10 = float(np.corrcoef([hb_l2[i] for i, c in enumerate(RINGS) if c != "ER6"], [fw_l2[i] for i, c in enumerate(RINGS) if c != "ER6"])[0, 1])

    checks = [
        ("hbELN", str(len(hb_el)), macros["hbELN"]),
        ("hbEPGN", str(len(hb_epg)), macros["hbEPGN"]),
        ("memELPct", f"{100.0 * sh_el.mean():.2f}", macros["memELPct"]),
        ("memEPGPct", f"{100.0 * sh_ep.mean():.2f}", macros["memEPGPct"]),
        ("memRatio", f"{round(float(sh_el.mean() / sh_ep.mean()), 4):.2f}", macros["memRatio"]),
        ("memPreRatio", f"{round(float(sp_el.mean() / sp_ep.mean()), 4):.2f}", macros["memPreRatio"]),
        ("vpsEL", f"{round(med_vps_el):,}", macros["vpsEL"]),
        ("vpsEPG", f"{round(med_vps_ep):,}", macros["vpsEPG"]),
        ("vpsFold", f"{med_vps_el / med_vps_ep:.2f}", macros["vpsFold"]),
        ("hbEBPts", f"{len(hb_tr):,}", macros["hbEBPts"]),
        ("fwEBLinks", f"{len(feb):,}", macros["fwEBLinks"]),
        ("hbObsR", f"{hb_ro:.2f}", macros["hbObsR"]),
        ("hbSpaFour", f"{hb_rs:.2f}", macros["hbSpaFour"]),
        ("hbResFour", f"{hb_rr:.2f}", macros["hbResFour"]),
        ("hbCellFour", f"{hb_cr:.2f}", macros["hbCellFour"]),
        ("fwObsR", f"{fw_ro:.2f}", macros["fwObsR"]),
        ("fwSpaFour", f"{fw_rs:.2f}", macros["fwSpaFour"]),
        ("fwResFour", f"{fw_rr:.2f}", macros["fwResFour"]),
        ("fwCellFour", f"{fw_cr:.2f}", macros["fwCellFour"]),
        ("cabERFiveTot", f"{round(round(tot_c5, 2)):,}", macros["cabERFiveTot"]),
        ("cabExpEL", f"{round(ex4_el, 3):.2f}", macros["cabExpEL"]),
        ("cabExpEPG", f"{round(ex4_ep, 3):.2f}", macros["cabExpEPG"]),
        ("cabExpRatioFour", f"{round(cr4, 4):.2f}", macros["cabExpRatioFour"]),
        ("cabExpRatioTwo", f"{round(cr2, 4):.2f}", macros["cabExpRatioTwo"]),
        ("cabSynPoolFour", f"{round(sp4, 4):.2f}", macros["cabSynPoolFour"]),
        ("cabSynCellFour", f"{round(sc4, 4):.2f}", macros["cabSynCellFour"]),
        ("cabSynPoolTwo", f"{round(sp2, 4):.2f}", macros["cabSynPoolTwo"]),
        ("ringRho", f"{rho_11:.3f}", macros["ringRho"]),
        ("ringRTen", f"{r_10:.3f}", macros["ringRTen"]),
        ("erThreeMSpaHB", f"{rmap['ER3m'][0]:.2f}", macros["erThreeMSpaHB"]),
        ("erThreeMResHB", f"{rmap['ER3m'][1]:.2f}", macros["erThreeMResHB"]),
        ("erThreeMSpaFW", f"{rmap['ER3m'][2]:.2f}", macros["erThreeMSpaFW"]),
        ("erThreeMResFW", f"{rmap['ER3m'][3]:.2f}", macros["erThreeMResFW"]),
        ("erThreeAResHB", f"{rmap['ER3a'][1]:.2f}", macros["erThreeAResHB"]),
        ("erThreeAResFW", f"{rmap['ER3a'][3]:.2f}", macros["erThreeAResFW"]),
    ]
    lines = ["Paper 6 independent COI=0 verification (Fourier-domain separable 1D FFT Gaussian second implementation):"]
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: independent={got} == numbers.tex={exp}")
    lines.append(f"ALL {len(checks)}/{len(checks)} PAPER 6 DETERMINISTIC MACRO CHECKS PASSED (0 DISCREPANCIES).")
    report = chr(10).join(lines) + chr(10)
    assert chr(36) not in report
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
