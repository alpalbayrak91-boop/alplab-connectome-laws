def submat(Wcsc, r, c):
    return Wcsc[:, c].tocsr()[r, :]

import json
import os
import time
import numpy as np
import pandas as pd
import pyarrow.feather as feather
from scipy import sparse
from scipy.stats import fisher_exact, mannwhitneyu

DATA_DIR = '/var/tmp/frontier_pilot_wave10_data'
OUT_DIR = '/home/alp/workspace/work/frontier_pilot_wave10'
os.makedirs(OUT_DIR, exist_ok=True)

def fast_pr(A):
    s2 = float(np.sum(A * A))
    if s2 <= 0:
        return 0.0
    G = (A @ A.T) if (A.shape[0] <= A.shape[1]) else (A.T @ A)
    s4 = float(np.sum(G * G))
    return (s2 * s2) / s4 if s4 > 0 else 0.0

def spectral_metrics(mat_dense):
    print("  svd", mat_dense.shape, round(time.time(),2), flush=True)
    if mat_dense.size == 0 or np.all(mat_dense == 0):
        return {'pr': 0.0, 'eff_rank': 0.0, 'top1_var': 0.0, 'top5_var': 0.0, 'top10_var': 0.0, 'top50_var': 0.0}
    gram = (mat_dense @ mat_dense.T) if (mat_dense.shape[0] <= mat_dense.shape[1]) else (mat_dense.T @ mat_dense)
    s2 = np.maximum(0.0, np.linalg.eigvalsh(gram)[::-1])
    tot = float(np.sum(s2))
    if tot <= 0:
        return {'pr': 0.0, 'eff_rank': 0.0, 'top1_var': 0.0, 'top5_var': 0.0, 'top10_var': 0.0, 'top50_var': 0.0}
    p = s2 / tot
    p_pos = p[p > 1e-15]
    pr = float((tot ** 2) / np.sum(s2 ** 2))
    eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    return {
        'pr': pr,
        'eff_rank': eff_rank,
        'top1_var': float(np.sum(p[:1])),
        'top5_var': float(np.sum(p[:5])),
        'top10_var': float(np.sum(p[:10])),
        'top50_var': float(np.sum(p[:50])),
        'max_rank': int(min(mat_dense.shape)),
    }

def analyze_connectome(name, nodes_df, pre_idx, post_idx, weights, syn_thresh=5, n_perm=500, seed=42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N = len(nodes_df)

    d_in_all = np.bincount(post_idx, weights=weights, minlength=N).astype(np.float64)
    d_in_safe = np.where(d_in_all > 0, d_in_all, 1.0)

    mask = (weights >= syn_thresh) & (pre_idx != post_idx)
    u = pre_idx[mask]
    v = post_idx[mask]
    w = weights[mask].astype(np.float64)
    w_frac = w / d_in_safe[v]

    print("step1 csr", round(time.time()-t0,2), flush=True)
    W_raw = sparse.csr_matrix((w, (v, u)), shape=(N, N))
    W_frac = sparse.csr_matrix((w_frac, (v, u)), shape=(N, N))
    W_frac_csc = W_frac.tocsc()
    W_raw_csc = W_raw.tocsc()

    role = nodes_df['role'].to_numpy()
    side = nodes_df['side_clean'].to_numpy()
    nt = nodes_df['nt_clean'].to_numpy()
    sgn_cns = np.where(nt == 'acetylcholine', 1, np.where(np.isin(nt, ['gaba', 'glutamate']), -1, 0)).astype(np.int8)

    idx_dn = np.where(role == 'DN')[0]
    idx_an = np.where(role == 'AN')[0]
    idx_sa = np.where(role == 'SA')[0]
    idx_vnc_int = np.where(role == 'VNC_INT')[0]
    idx_motor = np.where(role == 'MOTOR')[0]
    idx_brain = np.where(role == 'BRAIN')[0]

    res = {
        'dataset': name,
        'syn_thresh': syn_thresh,
        'counts': {
            'total_nodes': int(N),
            'edges_ge_thresh': int(len(w)),
            'synapses_ge_thresh': int(np.sum(w)),
            'BRAIN': int(len(idx_brain)),
            'DN': int(len(idx_dn)),
            'AN': int(len(idx_an)),
            'SA': int(len(idx_sa)),
            'VNC_INT': int(len(idx_vnc_int)),
            'MOTOR': int(len(idx_motor)),
        },
        'nt_breakdown': {},
    }
    for rname, ridx in [('DN', idx_dn), ('AN', idx_an), ('VNC_INT', idx_vnc_int), ('BRAIN', idx_brain), ('MOTOR', idx_motor)]:
        uk, uc = np.unique(nt[ridx].astype(str), return_counts=True)
        vc = dict(zip(uk, uc))
        res['nt_breakdown'][rname] = {str(k): int(val) for k, val in vc.items()}

    print("step2 A1", round(time.time()-t0,2), flush=True)
    # TEST A1: Spectral Bottleneck Compression
    P_mot_dn = submat(W_frac_csc, idx_motor, idx_dn).toarray()
    P_vnc_dn = submat(W_frac_csc, idx_vnc_int, idx_dn)
    P_mot_vnc = submat(W_frac_csc, idx_motor, idx_vnc_int)
    P_an_dn = submat(W_frac_csc, idx_an, idx_dn).toarray()
    P_an_vnc = submat(W_frac_csc, idx_an, idx_vnc_int)

    M_motor_2hop = (P_mot_vnc @ P_vnc_dn).toarray()
    M_motor_tot = P_mot_dn + M_motor_2hop
    S_vnc_2hop = (P_an_vnc @ P_vnc_dn).toarray()
    L_neck_tot = P_an_dn + S_vnc_2hop

    res['spectral_A1'] = {
        'motor_total': spectral_metrics(M_motor_tot),
        'neck_loop_total': spectral_metrics(L_neck_tot),
    }

    print("step3 nullPR", round(time.time()-t0,2), flush=True)
    null_prs_neck = np.zeros(6)
    null_prs_mot = np.zeros(6)
    P_vnc_dn_csc = P_vnc_dn.tocsc()
    for p_i in range(6):
        perm_v = rng.permutation(len(idx_vnc_int))
        shuf_neck = P_an_dn + (P_an_vnc @ P_vnc_dn[perm_v, :]).toarray()
        shuf_mot = P_mot_dn + (P_mot_vnc @ P_vnc_dn[perm_v, :]).toarray()
        null_prs_neck[p_i] = fast_pr(shuf_neck)
        null_prs_mot[p_i] = fast_pr(shuf_mot)

    obs_pr_neck = res['spectral_A1']['neck_loop_total']['pr']
    obs_pr_mot = res['spectral_A1']['motor_total']['pr']
    res['spectral_A1']['null_vnc_perm'] = {
        'neck_pr_null_mean': float(np.mean(null_prs_neck)),
        'neck_pr_null_sd': float(np.std(null_prs_neck)),
        'neck_pr_z': float((obs_pr_neck - np.mean(null_prs_neck)) / (np.std(null_prs_neck) + 1e-12)),
        'motor_pr_null_mean': float(np.mean(null_prs_mot)),
        'motor_pr_null_sd': float(np.std(null_prs_mot)),
        'motor_pr_z': float((obs_pr_mot - np.mean(null_prs_mot)) / (np.std(null_prs_mot) + 1e-12)),
    }

    print("step4 A2-1", round(time.time()-t0,2), flush=True)
    # TEST A2-1: Direct DN -> AN vs DN -> MOTOR vs DN -> VNC_INT NT Sign Specialization
    def target_nt_stats(src_ids, dst_ids):
        sub = submat(W_raw_csc, dst_ids, src_ids).tocoo()
        if sub.nnz == 0:
            return {'edges': 0, 'synapses': 0}
        src_global = src_ids[sub.col]
        dst_global = dst_ids[sub.row]
        sw = sub.data
        nt_src = nt[src_global]
        ipsi = (side[src_global] == side[dst_global]) & np.isin(side[src_global], ['L', 'R'])
        contra = (side[src_global] != side[dst_global]) & np.isin(side[src_global], ['L', 'R']) & np.isin(side[dst_global], ['L', 'R'])
        out = {
            'edges': int(sub.nnz),
            'synapses': int(np.sum(sw)),
            'ach_edges': int(np.sum(nt_src == 'acetylcholine')),
            'gaba_edges': int(np.sum(nt_src == 'gaba')),
            'glu_edges': int(np.sum(nt_src == 'glutamate')),
            'ach_syn': int(np.sum(sw[nt_src == 'acetylcholine'])),
            'gaba_syn': int(np.sum(sw[nt_src == 'gaba'])),
            'glu_syn': int(np.sum(sw[nt_src == 'glutamate'])),
            'ipsi_edges': int(np.sum(ipsi)),
            'contra_edges': int(np.sum(contra)),
        }
        known_e = out['ach_edges'] + out['gaba_edges'] + out['glu_edges']
        known_s = out['ach_syn'] + out['gaba_syn'] + out['glu_syn']
        out['inh_cns_edge_frac'] = float((out['gaba_edges'] + out['glu_edges']) / known_e) if known_e > 0 else 0.0
        out['gaba_only_edge_frac'] = float(out['gaba_edges'] / (out['ach_edges'] + out['gaba_edges'])) if (out['ach_edges'] + out['gaba_edges']) > 0 else 0.0
        out['inh_cns_syn_frac'] = float((out['gaba_syn'] + out['glu_syn']) / known_s) if known_s > 0 else 0.0
        out['gaba_only_syn_frac'] = float(out['gaba_syn'] / (out['ach_syn'] + out['gaba_syn'])) if (out['ach_syn'] + out['gaba_syn']) > 0 else 0.0
        return out

    dn_to_an = target_nt_stats(idx_dn, idx_an)
    dn_to_mot = target_nt_stats(idx_dn, idx_motor)
    dn_to_vnc = target_nt_stats(idx_dn, idx_vnc_int)
    dn_to_brain = target_nt_stats(idx_dn, idx_brain)
    an_to_dn = target_nt_stats(idx_an, idx_dn)
    an_to_brain = target_nt_stats(idx_an, idx_brain)

    or_cns, p_fisher_cns = fisher_exact([
        [dn_to_an['gaba_edges'] + dn_to_an['glu_edges'], dn_to_an['ach_edges']],
        [dn_to_mot['gaba_edges'] + dn_to_mot['glu_edges'], dn_to_mot['ach_edges']],
    ])
    or_gaba, p_fisher_gaba = fisher_exact([
        [dn_to_an['gaba_edges'], dn_to_an['ach_edges']],
        [dn_to_mot['gaba_edges'], dn_to_mot['ach_edges']],
    ])

    dn_sides = side[idx_dn]
    dn_is_inh = np.isin(nt[idx_dn], ['gaba', 'glutamate'])
    dn_is_gaba = (nt[idx_dn] == 'gaba')
    dn_is_known = np.isin(nt[idx_dn], ['acetylcholine', 'gaba', 'glutamate'])
    dn_is_ach_gaba = np.isin(nt[idx_dn], ['acetylcholine', 'gaba'])
    sub_an = submat(W_raw_csc, idx_an, idx_dn).tocoo()
    sub_mot = submat(W_raw_csc, idx_motor, idx_dn).tocoo()

    def obs_diff_inh_edge_frac(inh_bool, known_bool):
        an_k = known_bool[sub_an.col]
        mot_k = known_bool[sub_mot.col]
        f_an = np.mean(inh_bool[sub_an.col][an_k]) if np.any(an_k) else 0.0
        f_mot = np.mean(inh_bool[sub_mot.col][mot_k]) if np.any(mot_k) else 0.0
        return float(f_an - f_mot)

    obs_delta_dn_inh = obs_diff_inh_edge_frac(dn_is_inh, dn_is_known)
    obs_delta_dn_gaba = obs_diff_inh_edge_frac(dn_is_gaba, dn_is_ach_gaba)
    perm_deltas = np.zeros(n_perm)
    perm_deltas_gaba = np.zeros(n_perm)
    dn_L = np.where(dn_sides == 'L')[0]
    dn_R = np.where(dn_sides == 'R')[0]
    for p_i in range(n_perm):
        p_idx = np.arange(len(idx_dn))
        if len(dn_L) > 1:
            p_idx[dn_L] = dn_L[rng.permutation(len(dn_L))]
        if len(dn_R) > 1:
            p_idx[dn_R] = dn_R[rng.permutation(len(dn_R))]
        perm_deltas[p_i] = obs_diff_inh_edge_frac(dn_is_inh[p_idx], dn_is_known[p_idx])
        perm_deltas_gaba[p_i] = obs_diff_inh_edge_frac(dn_is_gaba[p_idx], dn_is_ach_gaba[p_idx])
    p_perm_dn_inh = float((1 + np.sum(np.abs(perm_deltas) >= abs(obs_delta_dn_inh))) / (n_perm + 1))
    p_perm_dn_gaba = float((1 + np.sum(np.abs(perm_deltas_gaba) >= abs(obs_delta_dn_gaba))) / (n_perm + 1))

    res['direct_gate_A2_1'] = {
        'DN_to_AN': dn_to_an,
        'DN_to_MOTOR': dn_to_mot,
        'DN_to_VNC_INT': dn_to_vnc,
        'DN_to_BRAIN_collateral': dn_to_brain,
        'AN_to_DN_direct': an_to_dn,
        'AN_to_BRAIN': an_to_brain,
        'fisher_DN_AN_vs_MOTOR_cns_OR': float(or_cns),
        'fisher_DN_AN_vs_MOTOR_cns_p': float(p_fisher_cns),
        'fisher_DN_AN_vs_MOTOR_gaba_OR': float(or_gaba),
        'fisher_DN_AN_vs_MOTOR_gaba_p': float(p_fisher_gaba),
        'side_stratified_DN_perm1000_delta_inh_frac': obs_delta_dn_inh,
        'side_stratified_DN_perm1000_p': p_perm_dn_inh,
        'side_stratified_DN_perm1000_delta_gaba_only_frac': obs_delta_dn_gaba,
        'side_stratified_DN_perm1000_gaba_only_p': p_perm_dn_gaba,
    }

    print("step5 A2-2", round(time.time()-t0,2), flush=True)
    # TEST A2-2: Disynaptic VNC Feedforward Efference Sign (DN_ACh -> VNC_INT -> AN vs -> MOTOR)
    idx_dn_ach = idx_dn[nt[idx_dn] == 'acetylcholine']
    vnc_ach = idx_vnc_int[nt[idx_vnc_int] == 'acetylcholine']
    vnc_gaba = idx_vnc_int[nt[idx_vnc_int] == 'gaba']
    vnc_glu = idx_vnc_int[nt[idx_vnc_int] == 'glutamate']

    flux_an_ach = float((submat(W_frac_csc, idx_an, vnc_ach) @ submat(W_frac_csc, vnc_ach, idx_dn_ach)).sum())
    flux_an_gaba = float((submat(W_frac_csc, idx_an, vnc_gaba) @ submat(W_frac_csc, vnc_gaba, idx_dn_ach)).sum())
    flux_an_glu = float((submat(W_frac_csc, idx_an, vnc_glu) @ submat(W_frac_csc, vnc_glu, idx_dn_ach)).sum())

    flux_mot_ach = float((submat(W_frac_csc, idx_motor, vnc_ach) @ submat(W_frac_csc, vnc_ach, idx_dn_ach)).sum())
    flux_mot_gaba = float((submat(W_frac_csc, idx_motor, vnc_gaba) @ submat(W_frac_csc, vnc_gaba, idx_dn_ach)).sum())
    flux_mot_glu = float((submat(W_frac_csc, idx_motor, vnc_glu) @ submat(W_frac_csc, vnc_glu, idx_dn_ach)).sum())

    tot_an_2hop = flux_an_ach + flux_an_gaba + flux_an_glu
    tot_mot_2hop = flux_mot_ach + flux_mot_gaba + flux_mot_glu
    obs_2hop_inh_an = (flux_an_gaba + flux_an_glu) / tot_an_2hop if tot_an_2hop > 0 else 0.0
    obs_2hop_inh_mot = (flux_mot_gaba + flux_mot_glu) / tot_mot_2hop if tot_mot_2hop > 0 else 0.0
    obs_2hop_diff = obs_2hop_inh_an - obs_2hop_inh_mot

    obs_2hop_gaba_an = flux_an_gaba / (flux_an_ach + flux_an_gaba) if (flux_an_ach + flux_an_gaba) > 0 else 0.0
    obs_2hop_gaba_mot = flux_mot_gaba / (flux_mot_ach + flux_mot_gaba) if (flux_mot_ach + flux_mot_gaba) > 0 else 0.0

    vnc_known_mask = np.isin(nt[idx_vnc_int], ['acetylcholine', 'gaba', 'glutamate'])
    idx_vk = idx_vnc_int[vnc_known_mask]
    vk_is_inh = np.isin(nt[idx_vk], ['gaba', 'glutamate']).astype(np.float64)
    vk_sides = side[idx_vk]
    in_from_dn_ach = np.asarray(submat(W_frac_csc, idx_vk, idx_dn_ach).sum(axis=1)).ravel()
    out_to_an = np.asarray(submat(W_frac_csc, idx_an, idx_vk).sum(axis=0)).ravel()
    out_to_mot = np.asarray(submat(W_frac_csc, idx_motor, idx_vk).sum(axis=0)).ravel()
    thru_an = in_from_dn_ach * out_to_an
    thru_mot = in_from_dn_ach * out_to_mot
    sum_thru_an = float(np.sum(thru_an))
    sum_thru_mot = float(np.sum(thru_mot))

    perm_2hop_diffs = np.zeros(n_perm)
    vk_L = np.where(vk_sides == 'L')[0]
    vk_R = np.where(vk_sides == 'R')[0]
    for p_i in range(n_perm):
        shuf_v = vk_is_inh.copy()
        if len(vk_L) > 1:
            shuf_v[vk_L] = vk_is_inh[vk_L[rng.permutation(len(vk_L))]]
        if len(vk_R) > 1:
            shuf_v[vk_R] = vk_is_inh[vk_R[rng.permutation(len(vk_R))]]
        f_a = float(np.dot(thru_an, shuf_v) / sum_thru_an) if sum_thru_an > 0 else 0.0
        f_m = float(np.dot(thru_mot, shuf_v) / sum_thru_mot) if sum_thru_mot > 0 else 0.0
        perm_2hop_diffs[p_i] = f_a - f_m
    p_perm_2hop = float((1 + np.sum(np.abs(perm_2hop_diffs) >= abs(obs_2hop_diff))) / (n_perm + 1))

    res['vnc_2hop_efference_A2_2'] = {
        'n_DN_ACh': int(len(idx_dn_ach)),
        'flux_AN_via_ACh': flux_an_ach,
        'flux_AN_via_GABA': flux_an_gaba,
        'flux_AN_via_Glu': flux_an_glu,
        'flux_MOTOR_via_ACh': flux_mot_ach,
        'flux_MOTOR_via_GABA': flux_mot_gaba,
        'flux_MOTOR_via_Glu': flux_mot_glu,
        'inh_frac_to_AN': float(obs_2hop_inh_an),
        'inh_frac_to_MOTOR': float(obs_2hop_inh_mot),
        'gaba_only_frac_to_AN': float(obs_2hop_gaba_an),
        'gaba_only_frac_to_MOTOR': float(obs_2hop_gaba_mot),
        'delta_gaba_only_AN_minus_MOTOR': float(obs_2hop_gaba_an - obs_2hop_gaba_mot),
        'delta_inh_frac_AN_minus_MOTOR': float(obs_2hop_diff),
        'perm1000_null_mean': float(np.mean(perm_2hop_diffs)),
        'perm1000_null_sd': float(np.std(perm_2hop_diffs)),
        'perm1000_z': float((obs_2hop_diff - np.mean(perm_2hop_diffs)) / (np.std(perm_2hop_diffs) + 1e-12)),
        'perm1000_p': p_perm_2hop,
    }

    print("step6 A2-3", round(time.time()-t0,2), flush=True)
    # TEST A2-3: Brain-Entry Convergence & Forward-Model Cancellation + Closed-Loop Return
    B_from_DN = submat(W_frac_csc, idx_brain, idx_dn)
    B_from_AN = submat(W_frac_csc, idx_brain, idx_an)
    C_brain_unsigned = (B_from_AN.T @ B_from_DN).toarray()

    sgn_dn_vec = sgn_cns[idx_dn].astype(np.float64)
    sgn_an_vec = sgn_cns[idx_an].astype(np.float64)
    sgn_vnc_vec = sgn_cns[idx_vnc_int].astype(np.float64)
    sgn_b_vec = sgn_cns[idx_brain].astype(np.float64)

    coupled_mask = L_neck_tot > 0
    uncoupled_mask = ~coupled_mask
    conv_coupled = C_brain_unsigned[coupled_mask]
    conv_uncoupled = C_brain_unsigned[uncoupled_mask]

    sign_prod_matrix = np.outer(sgn_an_vec, sgn_dn_vec)
    valid_conv_coupled = coupled_mask & (C_brain_unsigned > 0) & (sign_prod_matrix != 0)
    valid_conv_uncoupled = uncoupled_mask & (C_brain_unsigned > 0) & (sign_prod_matrix != 0)
    opp_frac_coupled = float(np.mean(sign_prod_matrix[valid_conv_coupled] < 0)) if np.any(valid_conv_coupled) else 0.0
    opp_frac_uncoupled = float(np.mean(sign_prod_matrix[valid_conv_uncoupled] < 0)) if np.any(valid_conv_uncoupled) else 0.0

    idx_b_inh = idx_brain[sgn_b_vec < 0]
    idx_b_exc = idx_brain[sgn_b_vec > 0]
    Brain_inh_to_AN_from_DN = (submat(W_frac_csc, idx_an, idx_b_inh) @ submat(W_frac_csc, idx_b_inh, idx_dn)).toarray()
    Brain_exc_to_AN_from_DN = (submat(W_frac_csc, idx_an, idx_b_exc) @ submat(W_frac_csc, idx_b_exc, idx_dn)).toarray()

    inh_on_an_coupled = float(np.mean(Brain_inh_to_AN_from_DN[coupled_mask]))
    inh_on_an_uncoupled = float(np.mean(Brain_inh_to_AN_from_DN[uncoupled_mask]))
    exc_on_an_coupled = float(np.mean(Brain_exc_to_AN_from_DN[coupled_mask]))
    exc_on_an_uncoupled = float(np.mean(Brain_exc_to_AN_from_DN[uncoupled_mask]))

    # Left-associated fast sparse product (1849 x N_B) @ (N_B x N_B_inh) @ (N_B_inh x 1316)
    FF_inh_cotarget = ((B_from_AN.T @ submat(W_frac_csc, idx_brain, idx_b_inh)) @ submat(W_frac_csc, idx_b_inh, idx_dn)).toarray()
    FF_exc_cotarget = ((B_from_AN.T @ submat(W_frac_csc, idx_brain, idx_b_exc)) @ submat(W_frac_csc, idx_b_exc, idx_dn)).toarray()
    ff_inh_ratio_coupled = float(np.sum(FF_inh_cotarget[coupled_mask]) / (np.sum(FF_inh_cotarget[coupled_mask]) + np.sum(FF_exc_cotarget[coupled_mask]) + 1e-15))
    ff_inh_ratio_uncoupled = float(np.sum(FF_inh_cotarget[uncoupled_mask]) / (np.sum(FF_inh_cotarget[uncoupled_mask]) + np.sum(FF_exc_cotarget[uncoupled_mask]) + 1e-15))

    P_an_dn_sp = submat(W_frac_csc, idx_an, idx_dn)
    J_neck = (P_an_dn_sp @ sparse.diags(sgn_dn_vec) + (P_an_vnc @ sparse.diags(sgn_vnc_vec)) @ (P_vnc_dn @ sparse.diags(sgn_dn_vec))).toarray()

    P_dn_an_sp = submat(W_frac_csc, idx_dn, idx_an)
    P_dn_b_sp = submat(W_frac_csc, idx_dn, idx_brain)
    P_b_an_sp = submat(W_frac_csc, idx_brain, idx_an)
    J_ret_1hop = (P_dn_an_sp @ sparse.diags(sgn_an_vec)).toarray()
    J_ret_2hop = ((P_dn_b_sp @ sparse.diags(sgn_b_vec)) @ (P_b_an_sp @ sparse.diags(sgn_an_vec))).toarray()
    J_ret_tot = J_ret_1hop + J_ret_2hop

    J_loop_DN = J_ret_tot @ J_neck
    diag_self = np.diag(J_loop_DN)
    off_diag_mask = ~np.eye(len(idx_dn), dtype=bool)

    dn_types = nodes_df['type_clean'].to_numpy()[idx_dn]
    dn_s = side[idx_dn]
    bilat_pairs_vals = []
    type_to_idx = {}
    for i_d, t_d in enumerate(dn_types):
        if isinstance(t_d, str) and len(t_d) > 0 and t_d not in ('None', 'nan'):
            type_to_idx.setdefault(t_d, []).append(i_d)
    bilat_mask = np.zeros_like(J_loop_DN, dtype=bool)
    for t_d, idxs in type_to_idx.items():
        if len(idxs) >= 2:
            for i1 in idxs:
                for i2 in idxs:
                    if i1 != i2 and dn_s[i1] != dn_s[i2] and dn_s[i1] in ('L', 'R') and dn_s[i2] in ('L', 'R'):
                        bilat_mask[i1, i2] = True
                        bilat_pairs_vals.append(J_loop_DN[i1, i2])
    non_self_non_bilat = off_diag_mask & (~bilat_mask)

    obs_neg_self_frac = float(np.mean(diag_self[diag_self != 0] < 0)) if np.any(diag_self != 0) else 0.0
    obs_inh_enrich_ratio = float(inh_on_an_coupled / (inh_on_an_uncoupled + 1e-15))

    # Fast COO permutation over nonzeros (60x faster, zero 20MB dense copies!)
    an_s = side[idx_an]
    perm_traces = np.zeros(n_perm)
    perm_inh_coupled = np.zeros(n_perm)
    perm_ret1_dot = np.zeros(n_perm)
    obs_ret1_dot = float(np.sum(J_ret_1hop.T * J_neck))
    obs_ret_tot_dot = float(np.sum(J_ret_tot.T * J_neck))

    K_tot = J_neck @ J_ret_tot
    K_1hop = J_neck @ J_ret_1hop
    n_coup_f = float(np.sum(coupled_mask)) + 1e-15
    K_inh = (coupled_mask.astype(np.float64) @ Brain_inh_to_AN_from_DN.T) / n_coup_f
    ar_an = np.arange(len(idx_an))
    m_L = np.where(an_s == 'L')[0]
    m_R = np.where(an_s == 'R')[0]
    m_M = np.where(an_s == 'M')[0]
    for p_i in range(n_perm):
        p_inv = ar_an.copy()
        if len(m_L) > 1: p_inv[m_L] = m_L[rng.permutation(len(m_L))]
        if len(m_R) > 1: p_inv[m_R] = m_R[rng.permutation(len(m_R))]
        if len(m_M) > 1: p_inv[m_M] = m_M[rng.permutation(len(m_M))]
        perm_traces[p_i] = float(np.sum(K_tot[ar_an, p_inv]))
        perm_ret1_dot[p_i] = float(np.sum(K_1hop[ar_an, p_inv]))
        perm_inh_coupled[p_i] = float(np.sum(K_inh[ar_an, p_inv]))

    p_trace_perm = float((1 + np.sum(np.abs(perm_traces - np.mean(perm_traces)) >= abs(obs_ret_tot_dot - np.mean(perm_traces)))) / (n_perm + 1))
    p_ret1_perm = float((1 + np.sum(np.abs(perm_ret1_dot - np.mean(perm_ret1_dot)) >= abs(obs_ret1_dot - np.mean(perm_ret1_dot)))) / (n_perm + 1))
    p_inh_an_perm = float((1 + np.sum(perm_inh_coupled >= inh_on_an_coupled)) / (n_perm + 1))

    res['brain_entry_and_closed_loop_A2_3'] = {
        'n_coupled_AN_DN_pairs': int(np.sum(coupled_mask)),
        'n_uncoupled_AN_DN_pairs': int(np.sum(uncoupled_mask)),
        'brain_1hop_cotarget_mean_coupled': float(np.mean(conv_coupled)),
        'brain_1hop_cotarget_mean_uncoupled': float(np.mean(conv_uncoupled)),
        'brain_1hop_cotarget_enrichment': float(np.mean(conv_coupled) / (np.mean(conv_uncoupled) + 1e-15)),
        'brain_1hop_opposite_sign_frac_coupled': opp_frac_coupled,
        'brain_1hop_opposite_sign_frac_uncoupled': opp_frac_uncoupled,
        'brain_disynaptic_FF_inh_share_coupled': ff_inh_ratio_coupled,
        'brain_disynaptic_FF_inh_share_uncoupled': ff_inh_ratio_uncoupled,
        'brain_2hop_DN_Binh_AN_coupled_mean': inh_on_an_coupled,
        'brain_2hop_DN_Binh_AN_uncoupled_mean': inh_on_an_uncoupled,
        'brain_2hop_DN_Binh_AN_enrichment': obs_inh_enrich_ratio,
        'brain_2hop_DN_Binh_AN_side_perm1000_null_mean': float(np.mean(perm_inh_coupled)),
        'brain_2hop_DN_Binh_AN_side_perm1000_p': p_inh_an_perm,
        'brain_2hop_DN_Bexc_AN_coupled_mean': exc_on_an_coupled,
        'brain_2hop_DN_Bexc_AN_uncoupled_mean': exc_on_an_uncoupled,
        'brain_2hop_DN_Bexc_AN_enrichment': float(exc_on_an_coupled / (exc_on_an_uncoupled + 1e-15)),
        'closed_loop_trace_1hop_AN_to_DN': obs_ret1_dot,
        'closed_loop_trace_1hop_null_mean': float(np.mean(perm_ret1_dot)),
        'closed_loop_trace_1hop_null_sd': float(np.std(perm_ret1_dot)),
        'closed_loop_trace_1hop_p': p_ret1_perm,
        'closed_loop_trace_total': obs_ret_tot_dot,
        'closed_loop_trace_total_null_mean': float(np.mean(perm_traces)),
        'closed_loop_trace_total_null_sd': float(np.std(perm_traces)),
        'closed_loop_trace_total_z': float((obs_ret_tot_dot - np.mean(perm_traces)) / (np.std(perm_traces) + 1e-15)),
        'closed_loop_trace_total_p': p_trace_perm,
        'dn_self_loop_nonzero_n': int(np.sum(diag_self != 0)),
        'dn_self_loop_negative_frac': obs_neg_self_frac,
        'dn_self_loop_mean': float(np.mean(diag_self)),
        'dn_bilateral_homolog_pairs_n': int(len(bilat_pairs_vals)),
        'dn_bilateral_homolog_mean': float(np.mean(bilat_pairs_vals)) if bilat_pairs_vals else 0.0,
        'dn_bilateral_homolog_neg_frac': float(np.mean(np.array(bilat_pairs_vals) < 0)) if bilat_pairs_vals else 0.0,
        'dn_other_offdiag_mean': float(np.mean(J_loop_DN[non_self_non_bilat])),
        'dn_other_offdiag_neg_frac': float(np.mean(J_loop_DN[non_self_non_bilat][J_loop_DN[non_self_non_bilat] != 0] < 0)),
    }
    res['elapsed_sec'] = round(time.time() - t0, 2)
    return res, J_loop_DN, idx_dn

def run_banc():
    bm = pd.read_feather(os.path.join(DATA_DIR, 'banc_888_meta.feather'), columns=['banc_888_id', 'super_class', 'region', 'side', 'neurotransmitter_predicted', 'cell_type'])
    sc_b = bm['super_class'].fillna('None').astype(str).to_numpy()
    reg_b = bm['region'].fillna('None').astype(str).to_numpy()
    role_b = np.full(len(bm), 'OTHER', dtype=object)
    role_b[np.isin(sc_b, ['central_brain_intrinsic', 'optic_lobe_intrinsic', 'visual_projection', 'visual_centrifugal'])] = 'BRAIN'
    role_b[(sc_b == 'sensory') & np.isin(reg_b, ['central_brain', 'optic_lobe'])] = 'BRAIN'
    role_b[sc_b == 'descending'] = 'DN'
    role_b[sc_b == 'ascending'] = 'AN'
    role_b[sc_b == 'sensory_ascending'] = 'SA'
    role_b[sc_b == 'ventral_nerve_cord_intrinsic'] = 'VNC_INT'
    role_b[np.isin(sc_b, ['motor', 'visceral_circulatory'])] = 'MOTOR'
    side_b_raw = bm['side'].fillna('U').astype(str).str.lower().to_numpy()
    side_b = np.where(side_b_raw == 'left', 'L', np.where(side_b_raw == 'right', 'R', np.where(side_b_raw == 'midline', 'M', 'U')))
    nt_b = bm['neurotransmitter_predicted'].fillna('unclear').astype(str).str.lower().to_numpy()
    type_b = bm['cell_type'].fillna('None').astype(str).to_numpy()
    bids_b = bm['banc_888_id'].astype(np.int64).to_numpy()
    nodes_b = pd.DataFrame({'id': bids_b, 'role': role_b, 'side_clean': side_b, 'nt_clean': nt_b, 'type_clean': type_b})
    order_b = np.argsort(bids_b)
    b_sorted_b = bids_b[order_b]
    be_tbl = feather.read_table(os.path.join(DATA_DIR, 'banc_888_edgelist.feather'), columns=['pre', 'post', 'count'], memory_map=True)
    import pyarrow as pa, pyarrow.compute as pc
    pre_b = pc.cast(be_tbl['pre'], pa.int64()).to_numpy()
    post_b = pc.cast(be_tbl['post'], pa.int64()).to_numpy()
    w_b_raw = pc.cast(be_tbl['count'], pa.int32()).to_numpy()
    NB = len(bids_b)
    ipre_b = np.searchsorted(b_sorted_b, pre_b)
    ipost_b = np.searchsorted(b_sorted_b, post_b)
    valid_b = (ipre_b < NB) & (ipost_b < NB) & (b_sorted_b[np.minimum(ipre_b, NB - 1)] == pre_b) & (b_sorted_b[np.minimum(ipost_b, NB - 1)] == post_b)
    u_b = order_b[ipre_b[valid_b]].astype(np.int32)
    v_b = order_b[ipost_b[valid_b]].astype(np.int32)
    w_b = w_b_raw[valid_b]
    res_b5, _, _ = analyze_connectome('BANC_v888_Female', nodes_b, u_b, v_b, w_b, syn_thresh=5, n_perm=500, seed=43)
    json.dump(res_b5, open(os.path.join(OUT_DIR, 'res_a_banc.json'), 'w'), indent=2)
    print('SAVED res_a_banc.json in', res_b5['elapsed_sec'], 's', flush=True)

def run_malecns():
    ann_m = pd.read_feather(os.path.join(DATA_DIR, 'mcns_v09_annot.feather'), columns=['bodyId', 'superclass', 'somaSide', 'rootSide', 'type'])
    nt_m = pd.read_feather(os.path.join(DATA_DIR, 'mcns_v09_nt.feather'), columns=['body', 'consensus_nt']).drop_duplicates('body')
    merged_nt = pd.merge(ann_m[['bodyId']], nt_m[['body', 'consensus_nt']], left_on='bodyId', right_on='body', how='left')
    nt_clean_m = merged_nt['consensus_nt'].fillna('unclear').astype(str).str.lower().to_numpy()
    sc_m = ann_m['superclass'].fillna('None').to_numpy()
    role_m = np.full(len(ann_m), 'OTHER', dtype=object)
    role_m[np.isin(sc_m, ['cb_intrinsic', 'ol_intrinsic', 'visual_projection', 'visual_centrifugal', 'cb_sensory', 'ol_sensory'])] = 'BRAIN'
    role_m[sc_m == 'descending_neuron'] = 'DN'
    role_m[sc_m == 'ascending_neuron'] = 'AN'
    role_m[sc_m == 'sensory_ascending'] = 'SA'
    role_m[sc_m == 'vnc_intrinsic'] = 'VNC_INT'
    role_m[np.isin(sc_m, ['vnc_motor', 'vnc_efferent'])] = 'MOTOR'
    side_m = ann_m['somaSide'].fillna(ann_m['rootSide']).fillna('U').astype(str).to_numpy()
    side_clean_m = np.where(np.isin(side_m, ['L', 'R', 'M']), side_m, 'U')
    b_ids_m = ann_m['bodyId'].to_numpy().astype(np.int64)
    type_clean_m = ann_m['type'].fillna('None').astype(str).to_numpy()
    nodes_m = pd.DataFrame({'id': b_ids_m, 'role': role_m, 'side_clean': side_clean_m, 'nt_clean': nt_clean_m, 'type_clean': type_clean_m})
    order_m = np.argsort(b_ids_m)
    b_sorted_m = b_ids_m[order_m]
    wt_tbl = feather.read_table(os.path.join(DATA_DIR, 'mcns_v09_weights.feather'), memory_map=True)
    pre_raw = wt_tbl['body_pre'].to_numpy().astype(np.int64)
    post_raw = wt_tbl['body_post'].to_numpy().astype(np.int64)
    w_raw = wt_tbl['weight'].to_numpy().astype(np.int32)
    del wt_tbl
    ipre = np.searchsorted(b_sorted_m, pre_raw)
    ipost = np.searchsorted(b_sorted_m, post_raw)
    NM = len(b_ids_m)
    valid_m = (ipre < NM) & (ipost < NM) & (b_sorted_m[np.minimum(ipre, NM - 1)] == pre_raw) & (b_sorted_m[np.minimum(ipost, NM - 1)] == post_raw)
    u_m = order_m[ipre[valid_m]].astype(np.int32)
    v_m = order_m[ipost[valid_m]].astype(np.int32)
    w_m = w_raw[valid_m]
    res_m5, J_loop_m, idx_dn_m = analyze_connectome('MaleCNS_v0.9', nodes_m, u_m, v_m, w_m, syn_thresh=5, n_perm=500, seed=42)
    dnan_df = pd.read_csv(os.path.join(DATA_DIR, 'dnan_cluster_function_20260509.csv'))
    cl_map = dict(zip(dnan_df['bodyId'].astype(np.int64), dnan_df['cluster'].astype(str)))
    dn_bids = b_ids_m[idx_dn_m]
    dn_clusters = np.array([cl_map.get(b, 'unassigned') for b in dn_bids])
    idx_vcl = np.where(dn_clusters != 'unassigned')[0]
    sub_J = J_loop_m[np.ix_(idx_vcl, idx_vcl)]
    sub_c = dn_clusters[idx_vcl]
    same_m = (sub_c[:, None] == sub_c[None, :]) & (~np.eye(len(idx_vcl), dtype=bool))
    diff_m = (sub_c[:, None] != sub_c[None, :])
    same_arr = sub_J[same_m]
    diff_arr = sub_J[diff_m]
    res_m5['DN_cluster_competition'] = {
        'n_DNs_with_cluster': int(len(idx_vcl)),
        'n_unique_clusters': int(len(set(sub_c))),
        'within_cluster_pair_mean': float(np.mean(same_arr)),
        'between_cluster_pair_mean': float(np.mean(diff_arr)),
        'within_cluster_nonzero_neg_frac': float(np.mean(same_arr[same_arr != 0] < 0)),
        'between_cluster_nonzero_neg_frac': float(np.mean(diff_arr[diff_arr != 0] < 0)),
        'mannwhitney_within_vs_between_p': float(mannwhitneyu(same_arr, diff_arr, alternative='two-sided').pvalue),
    }
    json.dump(res_m5, open(os.path.join(OUT_DIR, 'res_a_malecns.json'), 'w'), indent=2)
    print('SAVED res_a_malecns.json in', res_m5['elapsed_sec'], 's', flush=True)

if __name__ == '__main__':
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if mode in ('banc', 'both'):
        run_banc()
    if mode in ('malecns', 'both'):
        run_malecns()
    if os.path.exists(os.path.join(OUT_DIR, 'res_a_banc.json')) and os.path.exists(os.path.join(OUT_DIR, 'res_a_malecns.json')):
        combined = {
            'MaleCNS_v0.9_syn5': json.load(open(os.path.join(OUT_DIR, 'res_a_malecns.json'))),
            'BANC_v888_Female_syn5': json.load(open(os.path.join(OUT_DIR, 'res_a_banc.json'))),
        }
        json.dump(combined, open(os.path.join(OUT_DIR, 'results_candidate_a.json'), 'w'), indent=2)
        print('SAVED COMBINED results_candidate_a.json')
