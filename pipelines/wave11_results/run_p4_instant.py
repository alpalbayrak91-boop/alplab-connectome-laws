import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import json, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
from scipy import sparse

DATA_DIR = '/var/tmp/frontier_pilot_wave10_data'
OUT_DIR = '/home/alp/workspace/alplab-connectome-laws/pipelines/wave11_results'

def eff_rank_and_curve(A):
    gram = (A @ A.T) if (A.shape[0] <= A.shape[1]) else (A.T @ A)
    s2 = np.maximum(0.0, np.linalg.eigvalsh(gram)[::-1])
    tot = float(np.sum(s2))
    if tot <= 0:
        return 0.0, 0.0, {}
    p = s2 / tot
    p_pos = p[p > 1e-15]
    er = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    pr = float(1.0 / np.sum(p_pos ** 2))
    cum = np.cumsum(p)
    curve = {str(k): round(float(cum[min(k - 1, len(cum) - 1)]), 5) for k in [1, 2, 5, 10, 20, 50, 100, 200, 400, 800]}
    return er, pr, curve

def eval_fast_filtered(name, role, nt, u_all, v_all, w_all):
    t0 = time.time()
    N = len(role)
    d_in_all = np.bincount(v_all, weights=w_all, minlength=N).astype(np.float64)
    d_in_safe = np.where(d_in_all > 0, d_in_all, 1.0)

    keep_node = np.isin(role, ['DN', 'AN', 'VNC_INT', 'MOTOR'])
    sub_nodes = np.where(keep_node)[0]
    remap = np.full(N, -1, dtype=np.int32)
    remap[sub_nodes] = np.arange(len(sub_nodes), dtype=np.int32)

    em = keep_node[u_all] & keep_node[v_all] & (w_all >= 3) & (u_all != v_all)
    u_s = remap[u_all[em]]
    v_s = remap[v_all[em]]
    w_s = w_all[em].astype(np.float64)
    wf_s = w_s / d_in_safe[v_all[em]]

    role_s = role[sub_nodes]
    nt_s = nt[sub_nodes]
    NS = len(sub_nodes)
    idx_dn = np.where(role_s == 'DN')[0]
    idx_an = np.where(role_s == 'AN')[0]  # SA sensory_ascending strictly excluded!
    idx_vnc = np.where(role_s == 'VNC_INT')[0]
    idx_mot = np.where(role_s == 'MOTOR')[0]
    idx_dn_ach = idx_dn[nt_s[idx_dn] == 'acetylcholine']
    idx_vk = idx_vnc[np.isin(nt_s[idx_vnc], ['acetylcholine', 'gaba', 'glutamate'])]
    vk_gaba = (nt_s[idx_vk] == 'gaba').astype(np.float64)
    vk_inh = np.isin(nt_s[idx_vk], ['gaba', 'glutamate']).astype(np.float64)
    vk_ag_mask = np.isin(nt_s[idx_vk], ['acetylcholine', 'gaba'])
    idx_vk_ag = idx_vk[vk_ag_mask]
    vk_ag_gaba = (nt_s[idx_vk_ag] == 'gaba').astype(np.float64)

    out_ds = {'dataset': name, 'n_DN': int(len(idx_dn)), 'n_AN_pure_no_SA': int(len(idx_an)), 'n_MOTOR': int(len(idx_mot)), 'n_VNC_INT': int(len(idx_vnc)), 'thresholds': {}}
    for w_min in [3, 5, 10]:
        tm = (w_s >= w_min)
        Wf = sparse.csr_matrix((wf_s[tm], (v_s[tm], u_s[tm])), shape=(NS, NS)).tocsc()
        def sub(M, r, c):
            return M[:, c].tocsr()[r, :]
        J_an = (sub(Wf, idx_an, idx_dn) + sub(Wf, idx_an, idx_vnc) @ sub(Wf, idx_vnc, idx_dn)).toarray()
        J_mot = (sub(Wf, idx_mot, idx_dn) + sub(Wf, idx_mot, idx_vnc) @ sub(Wf, idx_vnc, idx_dn)).toarray()
        er_an_f, pr_an_f, c_an = eff_rank_and_curve(J_an)
        er_mot_f, pr_mot_f, c_mot = eff_rank_and_curve(J_mot)
        k_sub = min(800, len(idx_an), len(idx_mot))
        rng = np.random.default_rng(100 + w_min)
        er_a, er_m, pr_a, pr_m = np.empty(25), np.empty(25), np.empty(25), np.empty(25)
        for b in range(6):
            ia = rng.choice(len(idx_an), size=k_sub, replace=False)
            im = rng.choice(len(idx_mot), size=k_sub, replace=False)
            er_a[b], pr_a[b], _ = eff_rank_and_curve(J_an[ia, :])
            er_m[b], pr_m[b], _ = eff_rank_and_curve(J_mot[im, :])

        # Fractional 2-hop flux via ACh vs GABA VNC_INT (exact match to exp_a definition)
        T_vk_dn = np.asarray(sub(Wf, idx_vk_ag, idx_dn_ach).sum(axis=1)).ravel()
        T_an_vk = np.asarray(sub(Wf, idx_an, idx_vk_ag).sum(axis=0)).ravel()
        T_mot_vk = np.asarray(sub(Wf, idx_mot, idx_vk_ag).sum(axis=0)).ravel()
        fl_an = T_vk_dn * T_an_vk
        fl_mot = T_vk_dn * T_mot_vk
        gf_an = float(np.sum(fl_an * vk_ag_gaba) / (np.sum(fl_an) + 1e-15))
        gf_mot = float(np.sum(fl_mot * vk_ag_gaba) / (np.sum(fl_mot) + 1e-15))
        obs_d = gf_an - gf_mot
        P_mat = np.array([rng.permutation(vk_ag_gaba) for _ in range(1000)])
        d_p = (P_mat @ fl_an) / (np.sum(fl_an) + 1e-15) - (P_mat @ fl_mot) / (np.sum(fl_mot) + 1e-15)
        p_val = float((1 + np.sum(d_p >= obs_d)) / 1001.0)

        out_ds['thresholds'][f'w_ge_{w_min}'] = {
            'full_R_eff_AN': round(er_an_f, 3),
            'full_R_eff_MOTOR': round(er_mot_f, 3),
            'full_ratio_AN_over_MOTOR': round(float(er_an_f / max(er_mot_f, 1e-9)), 3),
            'equal_k': int(k_sub),
            'equal_k_R_eff_AN_mean': round(float(np.mean(er_a)), 3),
            'equal_k_R_eff_AN_sd': round(float(np.std(er_a)), 3),
            'equal_k_R_eff_MOTOR_mean': round(float(np.mean(er_m)), 3),
            'equal_k_R_eff_MOTOR_sd': round(float(np.std(er_m)), 3),
            'equal_k_ratio_mean': round(float(np.mean(er_a / np.maximum(er_m, 1e-9))), 3),
            'equal_k_PR_AN_mean': round(float(np.mean(pr_a)), 3),
            'equal_k_PR_MOTOR_mean': round(float(np.mean(pr_m)), 3),
            'cum_var_AN': c_an,
            'cum_var_MOTOR': c_mot,
            'twohop_DN_ACh_VNC_GABA_over_AChGABA_to_AN': round(gf_an, 5),
            'twohop_DN_ACh_VNC_GABA_over_AChGABA_to_MOTOR': round(gf_mot, 5),
            'twohop_GABA_diff_AN_minus_MOTOR': round(float(obs_d), 5),
            'twohop_GABA_perm1000_p': round(p_val, 6),
        }
    out_ds['elapsed_sec'] = round(time.time() - t0, 2)
    return out_ds

import sys
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'both'
    p_out = os.path.join(OUT_DIR, 'kural9_paper4_hardened.json')
    out = json.load(open(p_out)) if os.path.exists(p_out) else {}
    t0 = time.time()
    if mode in ('banc', 'both'):
        # BANC v888
        bm = pd.read_feather(os.path.join(DATA_DIR, 'banc_888_meta.feather'), columns=['banc_888_id', 'super_class', 'neurotransmitter_predicted'])
        sc_b = bm['super_class'].fillna('None').astype(str).to_numpy()
        role_b = np.full(len(bm), 'OTHER', dtype=object)
        role_b[sc_b == 'descending'] = 'DN'
        role_b[sc_b == 'ascending'] = 'AN'
        role_b[sc_b == 'sensory_ascending'] = 'SA'
        role_b[sc_b == 'ventral_nerve_cord_intrinsic'] = 'VNC_INT'
        role_b[np.isin(sc_b, ['motor', 'visceral_circulatory'])] = 'MOTOR'
        nt_b = bm['neurotransmitter_predicted'].fillna('unclear').astype(str).str.lower().to_numpy()
        bids_b = bm['banc_888_id'].astype(np.int64).to_numpy()
        order_b = np.argsort(bids_b)
        b_sorted_b = bids_b[order_b]
        be_tbl = feather.read_table(os.path.join(DATA_DIR, 'banc_888_edgelist.feather'), columns=['pre', 'post', 'count'], memory_map=True)
        pre_b = pc.cast(be_tbl['pre'], pa.int64()).to_numpy()
        post_b = pc.cast(be_tbl['post'], pa.int64()).to_numpy()
        w_b = pc.cast(be_tbl['count'], pa.int32()).to_numpy()
        NB = len(bids_b)
        ipb, iqb = np.searchsorted(b_sorted_b, pre_b), np.searchsorted(b_sorted_b, post_b)
        vb = (ipb < NB) & (iqb < NB) & (b_sorted_b[np.minimum(ipb, NB - 1)] == pre_b) & (b_sorted_b[np.minimum(iqb, NB - 1)] == post_b)
        out['BANC_v888'] = eval_fast_filtered('BANC_v888', role_b, nt_b, order_b[ipb[vb]].astype(np.int32), order_b[iqb[vb]].astype(np.int32), w_b[vb])
    
    if mode in ('malecns', 'both'):
        # MaleCNS v0.9
        ann_m = pd.read_feather(os.path.join(DATA_DIR, 'mcns_v09_annot.feather'), columns=['bodyId', 'superclass'])
        nt_m = pd.read_feather(os.path.join(DATA_DIR, 'mcns_v09_nt.feather'), columns=['body', 'consensus_nt']).drop_duplicates('body')
        merged_nt = pd.merge(ann_m[['bodyId']], nt_m[['body', 'consensus_nt']], left_on='bodyId', right_on='body', how='left')
        nt_clean_m = merged_nt['consensus_nt'].fillna('unclear').astype(str).str.lower().to_numpy()
        sc_m = ann_m['superclass'].fillna('None').to_numpy()
        role_m = np.full(len(ann_m), 'OTHER', dtype=object)
        role_m[sc_m == 'descending_neuron'] = 'DN'
        role_m[sc_m == 'ascending_neuron'] = 'AN'
        role_m[sc_m == 'sensory_ascending'] = 'SA'
        role_m[sc_m == 'vnc_intrinsic'] = 'VNC_INT'
        role_m[np.isin(sc_m, ['vnc_motor', 'vnc_efferent'])] = 'MOTOR'
        b_ids_m = ann_m['bodyId'].to_numpy().astype(np.int64)
        order_m = np.argsort(b_ids_m)
        b_sorted_m = b_ids_m[order_m]
        wt_tbl = feather.read_table(os.path.join(DATA_DIR, 'mcns_v09_weights.feather'), memory_map=True)
        pre_m = wt_tbl['body_pre'].to_numpy().astype(np.int64)
        post_m = wt_tbl['body_post'].to_numpy().astype(np.int64)
        w_m = wt_tbl['weight'].to_numpy().astype(np.int32)
        del wt_tbl
        NM = len(b_ids_m)
        ipm, iqm = np.searchsorted(b_sorted_m, pre_m), np.searchsorted(b_sorted_m, post_m)
        vm = (ipm < NM) & (iqm < NM) & (b_sorted_m[np.minimum(ipm, NM - 1)] == pre_m) & (b_sorted_m[np.minimum(iqm, NM - 1)] == post_m)
        out['MaleCNS_v0.9'] = eval_fast_filtered('MaleCNS_v0.9', role_m, nt_clean_m, order_m[ipm[vm]].astype(np.int32), order_m[iqm[vm]].astype(np.int32), w_m[vm])
    
    out['last_elapsed_sec'] = round(time.time() - t0, 2)
    json.dump(out, open(p_out, 'w'), indent=2)
    print('SAVED_P4', mode, out['last_elapsed_sec'], 's', flush=True)

if __name__ == '__main__':
    main()
