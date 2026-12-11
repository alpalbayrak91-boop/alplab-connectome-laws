import os, sys, json, math, time, argparse
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import stats
from scipy.ndimage import gaussian_filter

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

SEED = 20261211
RING_CLASSES = ["ER1", "ER2", "ER3a", "ER3d", "ER3m", "ER3p", "ER3w", "ER4d", "ER4m", "ER5", "ER6"]
COL_CLASSES = ["EL", "EPG", "EPGt", "PEG", "PEN_a", "PEN_b"]

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj.tolist()

def perm_two_sample_diff(x_el, x_epg, rng, B=10000):
    x_el = np.asarray(x_el, dtype=float)
    x_epg = np.asarray(x_epg, dtype=float)
    n1 = len(x_el)
    pooled = np.concatenate([x_el, x_epg])
    obs_diff = float(np.mean(x_el) - np.mean(x_epg))
    cnt = 0
    tot = float(np.sum(pooled))
    n2 = len(x_epg)
    for _ in range(B):
        idx = rng.choice(len(pooled), size=n1, replace=False)
        s1 = float(np.sum(pooled[idx]))
        d = (s1 / n1) - ((tot - s1) / n2)
        if abs(d) >= abs(obs_diff) - 1e-12:
            cnt += 1
    p_perm = float((cnt + 1) / (B + 1))
    boot_ratios = []
    for _ in range(min(B, 5000)):
        b1 = float(np.mean(x_el[rng.integers(0, n1, size=n1)]))
        b2 = float(np.mean(x_epg[rng.integers(0, n2, size=n2)]))
        if b2 > 1e-12:
            boot_ratios.append(b1 / b2)
    ci = [round(float(np.percentile(boot_ratios, 2.5)), 4), round(float(np.percentile(boot_ratios, 97.5)), 4)] if boot_ratios else [0.0, 0.0]
    u_stat = float(stats.mannwhitneyu(x_el, x_epg, alternative="greater").statistic)
    auc = u_stat / (n1 * n2)
    return {
        "mean_EL": round(float(np.mean(x_el)), 6),
        "mean_EPG": round(float(np.mean(x_epg)), 6),
        "median_EL": round(float(np.median(x_el)), 6),
        "median_EPG": round(float(np.median(x_epg)), 6),
        "ratio_of_means": round(float(np.mean(x_el) / max(float(np.mean(x_epg)), 1e-15)), 4),
        "ratio_ci95": ci,
        "auc_EL_gt_EPG": round(auc, 4),
        "p_perm_two_sided": p_perm,
    }

def gaussian_opportunity_3d(tbar_xyz, tbar_type, tbar_weight, psd_xyz, psd_body, sigmas=(2.0, 4.0, 8.0), step=0.5):
    all_xyz = np.vstack([tbar_xyz, psd_xyz])
    mins = all_xyz.min(axis=0) - 12.0
    maxs = all_xyz.max(axis=0) + 12.0
    dims = tuple(np.ceil((maxs - mins) / step).astype(int) + 1)

    t_ijk = np.floor((tbar_xyz - mins[None, :]) / step + 0.5).astype(int)
    p_ijk = np.floor((psd_xyz - mins[None, :]) / step + 0.5).astype(int)
    t_flat = np.ravel_multi_index((t_ijk[:, 0], t_ijk[:, 1], t_ijk[:, 2]), dims)
    p_flat = np.ravel_multi_index((p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]), dims)

    uniq_bodies, p_bidx = np.unique(psd_body, return_inverse=True)
    n_grid = int(np.prod(dims))
    g_psd = np.bincount(p_flat, minlength=n_grid).reshape(dims).astype(float)

    # Whole-compartment (sigma = inf) baseline
    body_psd_counts = np.bincount(p_bidx, minlength=len(uniq_bodies)).astype(float)
    tot_psd = float(np.sum(body_psd_counts))

    out = {"uniq_bodies": uniq_bodies, "body_psd_counts": body_psd_counts}
    uniq_types = sorted(set(tbar_type.tolist()))

    out["inf"] = {}
    for ut in uniq_types:
        m_t = (tbar_type == ut)
        w_tot = float(np.sum(tbar_weight[m_t]))
        out["inf"][ut] = w_tot * (body_psd_counts / max(tot_psd, 1.0))

    # Discrete 4-um 3D voxel baseline
    v4_t = np.floor((tbar_xyz - mins[None, :]) / 4.0).astype(int)
    v4_p = np.floor((psd_xyz - mins[None, :]) / 4.0).astype(int)
    dims4 = tuple(np.maximum(v4_t.max(axis=0), v4_p.max(axis=0)) + 2)
    tf4 = np.ravel_multi_index((v4_t[:, 0], v4_t[:, 1], v4_t[:, 2]), dims4)
    pf4 = np.ravel_multi_index((v4_p[:, 0], v4_p[:, 1], v4_p[:, 2]), dims4)
    z_v4 = np.bincount(pf4, minlength=int(np.prod(dims4))).astype(float)
    out["vox4"] = {}
    for ut in uniq_types:
        m_t = (tbar_type == ut)
        tf_u = tf4[m_t]
        tw_u = tbar_weight[m_t]
        valid_v = z_v4[tf_u] > 0
        q_v4 = np.bincount(tf_u[valid_v], weights=tw_u[valid_v] / z_v4[tf_u[valid_v]], minlength=len(z_v4))
        exp_b = np.bincount(p_bidx, weights=q_v4[pf4], minlength=len(uniq_bodies))
        out["vox4"][ut] = exp_b

    for sig in sigmas:
        sig_g = sig / step
        z_field = gaussian_filter(g_psd, sigma=sig_g, mode="constant", cval=0.0).ravel()
        out[sig] = {}
        for ut in uniq_types:
            m_t = (tbar_type == ut)
            tf_u = t_flat[m_t]
            tw_u = tbar_weight[m_t]
            denom = np.maximum(z_field[tf_u], 1e-15)
            q_grid = np.bincount(tf_u, weights=tw_u / denom, minlength=n_grid).reshape(dims).astype(float)
            phi = gaussian_filter(q_grid, sigma=sig_g, mode="constant", cval=0.0).ravel()
            exp_b = np.bincount(p_bidx, weights=phi[p_flat], minlength=len(uniq_bodies))
            out[sig][ut] = exp_b
    return out

def run_study71(cache_dir, extracts_dir, out_dir, B=10000, export_fixture=None, grid_step=0.5):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    nhb = pd.read_parquet(os.path.join(extracts_dir, "nodes_hemibrain.parquet"))
    ehb = pd.read_parquet(os.path.join(extracts_dir, "edges_hemibrain.parquet"))
    nfw = pd.read_parquet(os.path.join(extracts_dir, "nodes_flywire.parquet"))
    efw = pd.read_parquet(os.path.join(extracts_dir, "edges_flywire.parquet"))

    hb_pts = pd.read_parquet(os.path.join(cache_dir, "hemibrain_eb_synapse_points.parquet"))
    hb_cs = pd.read_parquet(os.path.join(cache_dir, "hemibrain_el_epg_contact_sizes.parquet"))
    fw_con = pd.read_parquet(os.path.join(cache_dir, "flywire_eb_connectors.parquet"))
    fw_seg = pd.read_parquet(os.path.join(cache_dir, "flywire_eb_segments.parquet"))

    if export_fixture:
        os.makedirs(export_fixture, exist_ok=True)
        # Compact deterministic fixture: all ER5/ER2/ER3a/EL/EPG synapse points & segments (sampled 1-in-8 for speed)
        keep_hb_types = {"ER5", "ER2", "ER3a", "EL", "EPG", "ExR1", "PEG", "PEN_a", "PEN_b"}
        hb_sub = hb_pts[hb_pts["type_coarse"].isin(keep_hb_types)].iloc[::6].copy()
        hb_sub.to_parquet(os.path.join(export_fixture, "hemibrain_eb_synapse_points.parquet"), index=False)
        hb_cs.to_parquet(os.path.join(export_fixture, "hemibrain_el_epg_contact_sizes.parquet"), index=False)
        fw_con_sub = fw_con[fw_con["type"].isin(set(RING_CLASSES) | set(COL_CLASSES))].iloc[::4].copy()
        fw_con_sub.to_parquet(os.path.join(export_fixture, "flywire_eb_connectors.parquet"), index=False)
        fw_seg_sub = fw_seg[fw_seg["type"].isin({"ER5", "EL", "EPG"})].iloc[::8].copy()
        fw_seg_sub.to_parquet(os.path.join(export_fixture, "flywire_eb_segments.parquet"), index=False)

    # --- H1: Hemibrain v1.2 EM Physical Membrane Contact Area ---
    hb_er5_ids = set(nhb[nhb["type"] == "ER5"]["id"].astype(np.int64))
    hb_el_ids = sorted(nhb[nhb["type"] == "EL"]["id"].astype(np.int64).tolist())
    hb_epg_ids = sorted(nhb[nhb["type"] == "EPG"]["id"].astype(np.int64).tolist())
    hb_target_set = set(hb_el_ids) | set(hb_epg_ids)

    ehb_tot = ehb.groupby(["pre", "post"], as_index=False)["w"].sum()
    syn_lookup = {(int(r.pre), int(r.post)): int(r.w) for r in ehb_tot.itertuples(index=False) if int(r.post) in hb_target_set}

    tot_mem_by_v = {v: 0.0 for v in hb_target_set}
    er5_mem_by_v = {v: 0.0 for v in hb_target_set}
    tot_presyn_mem_by_v = {v: 0.0 for v in hb_target_set}
    er5_presyn_mem_by_v = {v: 0.0 for v in hb_target_set}
    pair_mem = {}

    for r in hb_cs.itertuples(index=False):
        ba, bb, cv = int(r.body_a), int(r.body_b), float(r.contact_voxels)
        for u, v in ((ba, bb), (bb, ba)):
            if v in hb_target_set and u != v:
                tot_mem_by_v[v] += cv
                if u in hb_er5_ids:
                    er5_mem_by_v[v] += cv
                pair_mem[(u, v)] = pair_mem.get((u, v), 0.0) + cv
                if (u, v) in syn_lookup:
                    tot_presyn_mem_by_v[v] += cv
                    if u in hb_er5_ids:
                        er5_presyn_mem_by_v[v] += cv

    sh_mem_el = [er5_mem_by_v[v] / max(tot_mem_by_v[v], 1.0) for v in hb_el_ids]
    sh_mem_epg = [er5_mem_by_v[v] / max(tot_mem_by_v[v], 1.0) for v in hb_epg_ids]
    sh_pre_el = [er5_presyn_mem_by_v[v] / max(tot_presyn_mem_by_v[v], 1.0) for v in hb_el_ids]
    sh_pre_epg = [er5_presyn_mem_by_v[v] / max(tot_presyn_mem_by_v[v], 1.0) for v in hb_epg_ids]

    vox_per_syn_el = [pair_mem.get((u, v), 0.0) / syn_lookup[(u, v)] for (u, v) in syn_lookup if u in hb_er5_ids and v in set(hb_el_ids) and pair_mem.get((u, v), 0.0) > 0]
    vox_per_syn_epg = [pair_mem.get((u, v), 0.0) / syn_lookup[(u, v)] for (u, v) in syn_lookup if u in hb_er5_ids and v in set(hb_epg_ids) and pair_mem.get((u, v), 0.0) > 0]

    rng1 = np.random.default_rng(SEED + 10)
    h1_all_mem = perm_two_sample_diff(sh_mem_el, sh_mem_epg, rng1, B=B)
    h1_pre_mem = perm_two_sample_diff(sh_pre_el, sh_pre_epg, rng1, B=B)

    # --- H2: Hemibrain v1.2 3D Synapse-Position Opportunity Null inside EB ---
    traced_hb_ids = set(nhb["id"].astype(np.int64).tolist())
    hb_tr = hb_pts[hb_pts["body"].astype(np.int64).isin(traced_hb_ids)].copy()
    hb_pre_pts = hb_tr[(hb_tr["kind"] == "PreSyn") & (hb_tr["type_coarse"].isin(RING_CLASSES))].copy()
    hb_post_pts = hb_tr[hb_tr["kind"] == "PostSyn"].copy()

    ehb_eb = ehb[ehb["roi"] == "EB"].copy()
    hb_id_to_type = dict(zip(nhb["id"].astype(np.int64), nhb["type"].astype(str)))
    ehb_eb["pre_type"] = ehb_eb["pre"].astype(np.int64).map(lambda x: hb_id_to_type.get(x, ""))
    # Fanout per ring class inside EB so sum_v w_exp(type -> v) == observed total EB output of type
    eb_out_by_type = ehb_eb[ehb_eb["pre_type"].isin(RING_CLASSES)].groupby("pre_type")["w"].sum().to_dict()
    tbar_cnt_by_type = hb_pre_pts.groupby("type_coarse")["body"].count().to_dict()
    hb_pre_pts["fanout_w"] = hb_pre_pts["type_coarse"].map(
        lambda c: float(eb_out_by_type.get(c, 0.0)) / max(int(tbar_cnt_by_type.get(c, 1)), 1)
    )

    hb_opp = gaussian_opportunity_3d(
        hb_pre_pts[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        hb_pre_pts["type_coarse"].to_numpy(dtype=object),
        hb_pre_pts["fanout_w"].to_numpy(dtype=float),
        hb_post_pts[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        hb_post_pts["body"].to_numpy(dtype=np.int64),
        sigmas=(2.0, 4.0, 8.0),
        step=grid_step,
    )
    hb_b2i = {int(b): i for i, b in enumerate(hb_opp["uniq_bodies"])}
    obs_eb_hb = ehb_eb.groupby(["pre_type", "post"])["w"].sum().to_dict()
    tot_in_eb_hb = ehb_eb.groupby("post")["w"].sum().to_dict()

    def eval_3d_scale(opp_dict, el_ids, epg_ids, obs_type_post, tot_in_dict, scale_key, rtype="ER5", rng_s=None):
        exp_vec = opp_dict[scale_key].get(rtype, np.zeros(len(opp_dict["uniq_bodies"])))
        b2i = {int(b): i for i, b in enumerate(opp_dict["uniq_bodies"])}
        el_obs = np.array([float(obs_type_post.get((rtype, v), 0.0)) for v in el_ids])
        epg_obs = np.array([float(obs_type_post.get((rtype, v), 0.0)) for v in epg_ids])
        el_exp = np.array([float(exp_vec[b2i[v]]) if v in b2i else 0.0 for v in el_ids])
        epg_exp = np.array([float(exp_vec[b2i[v]]) if v in b2i else 0.0 for v in epg_ids])
        el_tot = np.array([max(float(tot_in_dict.get(v, 1.0)), 1.0) for v in el_ids])
        epg_tot = np.array([max(float(tot_in_dict.get(v, 1.0)), 1.0) for v in epg_ids])

        r_obs_pooled = (float(np.sum(el_obs)) / float(np.sum(el_tot))) / max(float(np.sum(epg_obs)) / float(np.sum(epg_tot)), 1e-12)
        r_spa_pooled = (float(np.sum(el_exp)) / float(np.sum(el_tot))) / max(float(np.sum(epg_exp)) / float(np.sum(epg_tot)), 1e-12)
        r_res_pooled = (float(np.sum(el_obs) + 0.5) / float(np.sum(el_exp) + 0.5)) / ((float(np.sum(epg_obs) + 0.5) / float(np.sum(epg_exp) + 0.5)))

        e_el = (el_obs + 0.5) / (el_exp + 0.5)
        e_epg = (epg_obs + 0.5) / (epg_exp + 0.5)
        res = {
            "sum_obs_EL": round(float(np.sum(el_obs)), 2),
            "sum_exp_EL": round(float(np.sum(el_exp)), 2),
            "sum_obs_EPG": round(float(np.sum(epg_obs)), 2),
            "sum_exp_EPG": round(float(np.sum(epg_exp)), 2),
            "pooled_R_observed_EB": round(r_obs_pooled, 4),
            "pooled_R_spatial_opportunity": round(r_spa_pooled, 4),
            "pooled_R_residual_specificity": round(r_res_pooled, 4),
        }
        if rng_s is not None:
            res["cell_enrichment_test"] = perm_two_sample_diff(e_el, e_epg, rng_s, B=B)
        return res

    rng2 = np.random.default_rng(SEED + 20)
    h2_scales = {}
    for sk in ["inf", 8.0, 4.0, 2.0, "vox4"]:
        h2_scales[str(sk)] = eval_3d_scale(hb_opp, hb_el_ids, hb_epg_ids, obs_eb_hb, tot_in_eb_hb, sk, "ER5", rng2 if sk == 4.0 else None)

    # --- H3: FlyWire m783 3D Connector-Position Opportunity Null in EB ---
    fw_pre = fw_con[fw_con["relation_id"] == 0].drop_duplicates(subset=["connector_id", "root_id"]).copy()
    fw_post = fw_con[fw_con["relation_id"] == 1].copy()
    fw_links = fw_pre.merge(fw_post[["connector_id", "root_id", "type"]], on="connector_id", suffixes=("_pre", "_post"))
    fw_links = fw_links[fw_links["root_id_pre"] != fw_links["root_id_post"]].drop_duplicates(subset=["root_id_pre", "root_id_post", "connector_id"])

    eb_anchor = fw_links[fw_links["type_pre"].isin(RING_CLASSES) & fw_links["type_post"].isin(COL_CLASSES)]
    lo_eb = eb_anchor[["x_um", "y_um", "z_um"]].quantile(0.005).to_numpy() - 3.0
    hi_eb = eb_anchor[["x_um", "y_um", "z_um"]].quantile(0.995).to_numpy() + 3.0

    in_box_links = (
        (fw_links["x_um"] >= lo_eb[0]) & (fw_links["x_um"] <= hi_eb[0])
        & (fw_links["y_um"] >= lo_eb[1]) & (fw_links["y_um"] <= hi_eb[1])
        & (fw_links["z_um"] >= lo_eb[2]) & (fw_links["z_um"] <= hi_eb[2])
    )
    fw_eb_links = fw_links[in_box_links].copy()

    # Exact observed fanout onto S per presynaptic connector inside EB
    tbar_fan = fw_eb_links[fw_eb_links["type_pre"].isin(RING_CLASSES)].groupby(
        ["connector_id", "root_id_pre", "type_pre", "x_um", "y_um", "z_um"], as_index=False
    )["root_id_post"].count().rename(columns={"root_id_post": "fanout_S"})

    fw_opp = gaussian_opportunity_3d(
        tbar_fan[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        tbar_fan["type_pre"].to_numpy(dtype=object),
        tbar_fan["fanout_S"].to_numpy(dtype=float),
        fw_eb_links[["x_um", "y_um", "z_um"]].to_numpy(dtype=float),
        fw_eb_links["root_id_post"].to_numpy(dtype=np.int64),
        sigmas=(2.0, 4.0, 8.0),
        step=grid_step,
    )
    fw_el_ids = sorted(nfw[nfw["type"] == "EL"]["id"].astype(np.int64).tolist())
    fw_epg_ids = sorted(nfw[nfw["type"] == "EPG"]["id"].astype(np.int64).tolist())
    obs_eb_fw = fw_eb_links.groupby(["type_pre", "root_id_post"])["connector_id"].count().to_dict()
    tot_in_eb_fw = fw_eb_links.groupby("root_id_post")["connector_id"].count().to_dict()

    rng3 = np.random.default_rng(SEED + 30)
    h3_scales = {}
    for sk in ["inf", 8.0, 4.0, 2.0, "vox4"]:
        h3_scales[str(sk)] = eval_3d_scale(fw_opp, fw_el_ids, fw_epg_ids, obs_eb_fw, tot_in_eb_fw, sk, "ER5", rng3 if sk == 4.0 else None)

    # --- H4: FlyWire m783 Direct 3D Axon-Dendrite Neurite Cable-Length Overlap Peters Rule ---
    seg_sub = fw_seg[fw_seg["type"].isin(["ER5", "EL", "EPG"])].copy()
    mx = 0.5 * (seg_sub["x1_um"].to_numpy() + seg_sub["x2_um"].to_numpy())
    my = 0.5 * (seg_sub["y1_um"].to_numpy() + seg_sub["y2_um"].to_numpy())
    mz = 0.5 * (seg_sub["z1_um"].to_numpy() + seg_sub["z2_um"].to_numpy())
    # Coarse filter to EB + 15 um before fine subdivision
    c_mask = (
        (mx >= lo_eb[0] - 15.0) & (mx <= hi_eb[0] + 15.0)
        & (my >= lo_eb[1] - 15.0) & (my <= hi_eb[1] + 15.0)
        & (mz >= lo_eb[2] - 15.0) & (mz <= hi_eb[2] + 15.0)
    )
    seg_c = seg_sub[c_mask].reset_index(drop=True)
    p1 = seg_c[["x1_um", "y1_um", "z1_um"]].to_numpy(dtype=float)
    p2 = seg_c[["x2_um", "y2_um", "z2_um"]].to_numpy(dtype=float)
    lens = seg_c["len_um"].to_numpy(dtype=float)
    rids = seg_c["root_id"].to_numpy(dtype=np.int64)
    tps = seg_c["type"].to_numpy(dtype=object)

    sub_xyz_list = []
    sub_len_list = []
    sub_rid_list = []
    sub_tp_list = []

    short_m = lens <= 0.5
    if np.any(short_m):
        sub_xyz_list.append(0.5 * (p1[short_m] + p2[short_m]))
        sub_len_list.append(lens[short_m])
        sub_rid_list.append(rids[short_m])
        sub_tp_list.append(tps[short_m])

    for i in np.where(~short_m)[0]:
        k_s = max(2, int(math.ceil(lens[i] / 0.4)))
        ts = (np.arange(k_s, dtype=float) + 0.5) / k_s
        pts_i = p1[i][None, :] + ts[:, None] * (p2[i] - p1[i])[None, :]
        sub_xyz_list.append(pts_i)
        sub_len_list.append(np.full(k_s, lens[i] / k_s))
        sub_rid_list.append(np.full(k_s, rids[i], dtype=np.int64))
        sub_tp_list.append(np.full(k_s, tps[i], dtype=object))

    s_xyz = np.vstack(sub_xyz_list)
    s_len = np.concatenate(sub_len_list)
    s_rid = np.concatenate(sub_rid_list)
    s_tp = np.concatenate(sub_tp_list)

    in_eb_s = (
        (s_xyz[:, 0] >= lo_eb[0]) & (s_xyz[:, 0] <= hi_eb[0])
        & (s_xyz[:, 1] >= lo_eb[1]) & (s_xyz[:, 1] <= hi_eb[1])
        & (s_xyz[:, 2] >= lo_eb[2]) & (s_xyz[:, 2] <= hi_eb[2])
    )
    s_xyz = s_xyz[in_eb_s]
    s_len = s_len[in_eb_s]
    s_rid = s_rid[in_eb_s]
    s_tp = s_tp[in_eb_s]

    def eval_cable_overlap(vox_um, rng_c=None):
        ijk = np.floor((s_xyz - lo_eb[None, :]) / vox_um).astype(int)
        vdims = tuple(ijk.max(axis=0) + 2)
        vflat = np.ravel_multi_index((ijk[:, 0], ijk[:, 1], ijk[:, 2]), vdims)
        nvox = int(np.prod(vdims))
        m_er5 = (s_tp == "ER5")
        er5_vox = np.bincount(vflat[m_er5], weights=s_len[m_er5], minlength=nvox)

        ov_by_v = {}
        cab_by_v = {}
        for v in fw_el_ids + fw_epg_ids:
            mv = (s_rid == v)
            if np.any(mv):
                cab_by_v[v] = float(np.sum(s_len[mv]))
                ov_by_v[v] = float(np.sum(s_len[mv] * er5_vox[vflat[mv]]))
            else:
                cab_by_v[v] = 0.0
                ov_by_v[v] = 0.0

        exp_dens_el = [ov_by_v[v] / max(cab_by_v[v], 1e-6) for v in fw_el_ids]
        exp_dens_epg = [ov_by_v[v] / max(cab_by_v[v], 1e-6) for v in fw_epg_ids]
        eff_el = [float(obs_eb_fw.get(("ER5", v), 0.0)) / max(ov_by_v[v], 1e-3) for v in fw_el_ids]
        eff_epg = [float(obs_eb_fw.get(("ER5", v), 0.0)) / max(ov_by_v[v], 1e-3) for v in fw_epg_ids]

        res_c = {
            "voxel_size_um": vox_um,
            "total_ER5_EB_cable_um": round(float(np.sum(er5_vox)), 2),
            "mean_EL_EB_cable_um": round(float(np.mean([cab_by_v[v] for v in fw_el_ids])), 2),
            "mean_EPG_EB_cable_um": round(float(np.mean([cab_by_v[v] for v in fw_epg_ids])), 2),
            "mean_ER5_cable_exposure_EL_um": round(float(np.mean(exp_dens_el)), 3),
            "mean_ER5_cable_exposure_EPG_um": round(float(np.mean(exp_dens_epg)), 3),
            "cable_exposure_ratio_EL_over_EPG": round(float(np.mean(exp_dens_el)) / max(float(np.mean(exp_dens_epg)), 1e-12), 4),
            "pooled_syn_per_overlap_ratio_EL_over_EPG": round(
                (sum(float(obs_eb_fw.get(("ER5", v), 0.0)) for v in fw_el_ids) / max(sum(ov_by_v[v] for v in fw_el_ids), 1e-6))
                / max(sum(float(obs_eb_fw.get(("ER5", v), 0.0)) for v in fw_epg_ids) / max(sum(ov_by_v[v] for v in fw_epg_ids), 1e-6), 1e-12),
                4,
            ),
        }
        if rng_c is not None:
            res_c["synapses_per_overlap_test"] = perm_two_sample_diff(eff_el, eff_epg, rng_c, B=B)
        return res_c

    rng4 = np.random.default_rng(SEED + 40)
    h4_voxels = {
        "4um_primary": eval_cable_overlap(4.0, rng4),
        "2um_sensitivity": eval_cable_overlap(2.0, None),
        "8um_sensitivity": eval_cable_overlap(8.0, None),
    }

    # --- H5: All 11 Shared Canonical Ring Classes ER1..ER6 Cross-Brain 3D-Adjusted Profile ---
    ring_profile = []
    hb_log2_res = []
    fw_log2_res = []
    for rc in RING_CLASSES:
        r_hb = eval_3d_scale(hb_opp, hb_el_ids, hb_epg_ids, obs_eb_hb, tot_in_eb_hb, 4.0, rc, None)
        r_fw = eval_3d_scale(fw_opp, fw_el_ids, fw_epg_ids, obs_eb_fw, tot_in_eb_fw, 4.0, rc, None)
        l_hb = math.log2(max(r_hb["pooled_R_residual_specificity"], 1e-9))
        l_fw = math.log2(max(r_fw["pooled_R_residual_specificity"], 1e-9))
        hb_log2_res.append(l_hb)
        fw_log2_res.append(l_fw)
        ring_profile.append({
            "ring_class": rc,
            "hemibrain_R_obs_EB": r_hb["pooled_R_observed_EB"],
            "hemibrain_R_spatial_4um": r_hb["pooled_R_spatial_opportunity"],
            "hemibrain_R_residual_4um": r_hb["pooled_R_residual_specificity"],
            "flywire_R_obs_EB": r_fw["pooled_R_observed_EB"],
            "flywire_R_spatial_4um": r_fw["pooled_R_spatial_opportunity"],
            "flywire_R_residual_4um": r_fw["pooled_R_residual_specificity"],
        })

    x_hb = np.array(hb_log2_res)
    x_fw = np.array(fw_log2_res)
    rho_h5 = float(stats.spearmanr(x_hb, x_fw).statistic)
    r_p_h5 = float(stats.pearsonr(x_hb, x_fw).statistic)
    rng5 = np.random.default_rng(SEED + 50)
    rk_hb = stats.rankdata(x_hb) - np.mean(stats.rankdata(x_hb))
    rk_fw = stats.rankdata(x_fw) - np.mean(stats.rankdata(x_fw))
    den5 = math.sqrt(float(np.sum(rk_hb ** 2) * np.sum(rk_fw ** 2)))
    cnt5 = 0
    for _ in range(B):
        p_rk = rng5.permutation(rk_fw)
        if float(np.sum(rk_hb * p_rk) / max(den5, 1e-30)) >= rho_h5 - 1e-12:
            cnt5 += 1
    p_perm_h5 = float((cnt5 + 1) / (B + 1))

    raw_p5 = [
        h1_all_mem["p_perm_two_sided"],
        h2_scales["4.0"]["cell_enrichment_test"]["p_perm_two_sided"],
        h3_scales["4.0"]["cell_enrichment_test"]["p_perm_two_sided"],
        h4_voxels["4um_primary"]["synapses_per_overlap_test"]["p_perm_two_sided"],
        p_perm_h5,
    ]
    holm_p5 = holm_bonferroni(raw_p5)

    results = {
        "study": "KONU-16-NOROBILIM-VERI Study 71 — 3D Synapse-Position, Axon-Dendrite Cable Overlap & EM Membrane Contact-Area Controls for ER5 -> EL vs EPG",
        "resolves_zenodo_paper1_doi": "10.5281/zenodo.25047107",
        "seed": SEED,
        "permutations_B": B,
        "H1_hemibrain_em_membrane_contact_area": {
            "n_EL": len(hb_el_ids),
            "n_EPG": len(hb_epg_ids),
            "all_membrane_apposition_share": {
                **h1_all_mem,
                "p_holm5": round(holm_p5[0], 6),
            },
            "directed_presyn_partner_membrane_share": h1_pre_mem,
            "contact_voxels_per_synapse": {
                "n_ER5_to_EL_pairs": len(vox_per_syn_el),
                "median_ER5_to_EL_vox_per_syn": round(float(np.median(vox_per_syn_el)), 2) if vox_per_syn_el else 0.0,
                "n_ER5_to_EPG_pairs": len(vox_per_syn_epg),
                "median_ER5_to_EPG_vox_per_syn": round(float(np.median(vox_per_syn_epg)), 2) if vox_per_syn_epg else 0.0,
            },
        },
        "H2_hemibrain_3d_synapse_position_opportunity": {
            "n_eb_traced_synapse_points": int(len(hb_tr)),
            "scales": h2_scales,
            "p_holm5_primary_4um": round(holm_p5[1], 6),
        },
        "H3_flywire_3d_connector_position_opportunity": {
            "n_eb_S_directed_connector_links": int(len(fw_eb_links)),
            "scales": h3_scales,
            "p_holm5_primary_4um": round(holm_p5[2], 6),
        },
        "H4_flywire_3d_axon_dendrite_cable_overlap": {
            **h4_voxels,
            "p_holm5_primary_4um": round(holm_p5[3], 6),
        },
        "H5_cross_brain_11_ring_classes_3d_residual_replication": {
            "n_ring_classes": len(RING_CLASSES),
            "spearman_rho_log2_residual": round(rho_h5, 5),
            "pearson_r_log2_residual": round(r_p_h5, 5),
            "p_perm_one_sided_pos": p_perm_h5,
            "p_holm5": round(holm_p5[4], 6),
            "per_ring_class_4um_table": ring_profile,
        },
        "holm_bonferroni_m5_summary": [
            {"id": "H1_membrane_contact_area", "raw_p": raw_p5[0], "p_holm5": round(holm_p5[0], 6), "significant_fwer05": bool(holm_p5[0] < 0.05)},
            {"id": "H2_hemibrain_3d_synapse_4um", "raw_p": raw_p5[1], "p_holm5": round(holm_p5[1], 6), "significant_fwer05": bool(holm_p5[1] < 0.05)},
            {"id": "H3_flywire_3d_connector_4um", "raw_p": raw_p5[2], "p_holm5": round(holm_p5[2], 6), "significant_fwer05": bool(holm_p5[2] < 0.05)},
            {"id": "H4_flywire_3d_cable_overlap_4um", "raw_p": raw_p5[3], "p_holm5": round(holm_p5[3], 6), "significant_fwer05": bool(holm_p5[3] < 0.05)},
            {"id": "H5_cross_brain_11_ring_classes", "raw_p": raw_p5[4], "p_holm5": round(holm_p5[4], 6), "significant_fwer05": bool(holm_p5[4] < 0.05)},
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "study71_eb_3d_overlap_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/var/tmp/paper1_3d_overlap_cache")
    ap.add_argument("--extracts-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper1_controls_v3", "extracts")))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--export-fixture", default=None)
    ap.add_argument("--grid-step", type=float, default=0.5)
    args = ap.parse_args()
    res = run_study71(args.cache_dir, args.extracts_dir, args.out_dir, B=args.permutations, export_fixture=args.export_fixture, grid_step=args.grid_step)
    print(json.dumps(res["holm_bonferroni_m5_summary"], indent=2))

if __name__ == "__main__":
    main()
