import os, time, pickle
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = '/var/tmp/microns_2p_lab/data'

def l2_norm_cols(X):
    Xm = X - np.mean(X, axis=0, keepdims=True)
    nrm = np.sqrt(np.sum(Xm * Xm, axis=0, keepdims=True))
    return (Xm / np.maximum(nrm, np.float32(1e-12))).astype(np.float32)

def process_one_scan(item, cut_frames):
    (sess_id, scan_id), sdata = item
    uids = sdata['unit_ids']
    U = len(uids)
    vids = sorted(sdata['videos'].keys())

    mu_all, mu_post = [], []
    res_30hz, res_267ms, res_1s, mod_267ms = [], [], [], []
    schoppe_v, fano_v = [], []

    for v in vids:
        Y = sdata['videos'][v]
        M = sdata['modulations'][v]
        R = Y.shape[0]
        mu = Y.mean(axis=0)
        mu_all.append(mu)

        Yp = Y[:, 10:, :]
        Mp = M[:, 10:, :]
        mup = Yp.mean(axis=0)
        mu_post.append(mup)

        var_m = np.var(mup, axis=0, ddof=1)
        m_var = np.mean(np.var(Yp, axis=1, ddof=1), axis=0)
        sp = (R * var_m - m_var) / np.maximum((R - 1) * var_m, 1e-12)
        schoppe_v.append(np.sqrt(np.clip(sp, 0.0, 1.0)))
        fano_v.append(m_var / np.maximum(np.mean(np.maximum(mup, 0.0), axis=0), 1e-6))

        scale = np.float32(np.sqrt(R / max(R - 1.0, 1.0)))
        res_30hz.append(((Yp - mup[None, :, :]) * scale).reshape(-1, U))

        Y267 = Yp[:, :288, :].reshape(R, 36, 8, U).mean(axis=2)
        M267 = Mp[:, :288, :].reshape(R, 36, 8, 2).mean(axis=2)
        res_267ms.append(((Y267 - Y267.mean(axis=0, keepdims=True)) * scale).reshape(-1, U))
        mod_267ms.append((M267 - M267.mean(axis=0, keepdims=True)).reshape(-1, 2))

        Y1s = Yp.reshape(R, 10, 29, U).mean(axis=2)
        res_1s.append(((Y1s - Y1s.mean(axis=0, keepdims=True)) * scale).reshape(-1, U))

    r_on_clip = np.mean([np.maximum(m[3:18, :], 0.0).mean(axis=0) for m in mu_all], axis=0)
    r_on_fast = np.mean([np.maximum(m[1:12, :], 0.0).mean(axis=0) for m in mu_all], axis=0)
    r_sus_clip = np.mean([np.maximum(m[30:, :], 0.0).mean(axis=0) for m in mu_all], axis=0)
    onset_tsi_clip = (r_on_clip - r_sus_clip) / (r_on_clip + r_sus_clip + 1e-6)
    onset_tsi_fast = (r_on_fast - r_sus_clip) / (r_on_fast + r_sus_clip + 1e-6)

    cut_evoked, cut_pre = [], []
    for iv, v in enumerate(vids):
        m = np.maximum(mu_all[iv], 0.0)
        for cf in cut_frames[v]:
            cut_evoked.append(m[cf+2:cf+10, :].mean(axis=0))
            cut_pre.append(m[cf-10:cf, :].mean(axis=0))
    r_cut_ev = np.mean(cut_evoked, axis=0)
    r_cut_pr = np.mean(cut_pre, axis=0)
    onset_tsi_scenecut = (r_cut_ev - r_cut_pr) / (r_cut_ev + r_cut_pr + 1e-6)

    mu_cat = np.concatenate(mu_post, axis=0)
    mu_pos_cat = np.maximum(mu_cat, 0.0)
    diffs_cat = np.concatenate([np.diff(m, axis=0) for m in mu_post], axis=0)
    temp_sharpness_hf = np.std(diffs_cat, axis=0) / np.maximum(np.std(mu_cat, axis=0), 1e-8)

    T_tot = mu_pos_cat.shape[0]
    m1 = np.mean(mu_pos_cat, axis=0)
    m2 = np.mean(mu_pos_cat * mu_pos_cat, axis=0)
    lifetime_sparseness = (1.0 - (m1 * m1) / np.maximum(m2, 1e-12)) / (1.0 - 1.0 / T_tot)

    max_lag = 30
    acov = np.zeros((max_lag + 1, U), dtype=np.float32)
    for m in mu_post:
        mc = m - np.mean(m, axis=0, keepdims=True)
        acov[0] += np.mean(mc * mc, axis=0)
        for lag in range(1, max_lag + 1):
            acov[lag] += np.mean(mc[:-lag] * mc[lag:], axis=0)
    acf = acov / np.maximum(acov[0:1, :], 1e-12)
    acf_tau50_ms = np.full(U, max_lag * (1000.0 / 30.0), dtype=np.float32)
    for u in range(U):
        below = np.where(acf[1:, u] <= 0.5)[0]
        if len(below) > 0:
            k = int(below[0]) + 1
            a_prev, a_cur = float(acf[k - 1, u]), float(acf[k, u])
            frac = (a_prev - 0.5) / max(a_prev - a_cur, 1e-8)
            acf_tau50_ms[u] = ((k - 1) + np.clip(frac, 0.0, 1.0)) * (1000.0 / 30.0)

    schoppe_mean = np.mean(schoppe_v, axis=0)
    fano_mean = np.mean(fano_v, axis=0)

    df_s = pd.DataFrame({
        'session': sess_id,
        'scan_idx': scan_id,
        'unit_id': uids.astype(np.int32),
        'oracle_emp_30hz': sdata['oracle_emp'].astype(np.float32),
        'schoppe_cc_max_30hz': schoppe_mean.astype(np.float32),
        'trial_fano_30hz': fano_mean.astype(np.float32),
        'mean_rate_30hz': m1.astype(np.float32),
        'onset_tsi_clip': onset_tsi_clip.astype(np.float32),
        'onset_tsi_fast': onset_tsi_fast.astype(np.float32),
        'onset_tsi_scenecut': onset_tsi_scenecut.astype(np.float32),
        'temp_sharpness_hf': temp_sharpness_hf.astype(np.float32),
        'lifetime_sparseness': lifetime_sparseness.astype(np.float32),
        'acf_tau50_ms': acf_tau50_ms,
    })

    R30 = np.concatenate(res_30hz, axis=0)
    R267 = np.concatenate(res_267ms, axis=0)
    R1s = np.concatenate(res_1s, axis=0)
    Mcat = np.concatenate(mod_267ms, axis=0).astype(np.float32)
    Xmod = np.column_stack([np.ones(len(Mcat), dtype=np.float32), Mcat[:, 0], Mcat[:, 1], Mcat[:, 0]**2, Mcat[:, 1]**2])
    Qmod, _ = np.linalg.qr(Xmod)
    Qmod = Qmod.astype(np.float32)
    R267_mod_res = R267 - Qmod @ (Qmod.T @ R267)

    vecs = {
        'unit_ids': uids,
        'Z_sig_30hz': l2_norm_cols(mu_cat),
        'Z_noise_30hz': l2_norm_cols(R30),
        'Z_noise_267ms': l2_norm_cols(R267),
        'Z_noise_1s': l2_norm_cols(R1s),
        'Z_noise_267ms_mod_resid': l2_norm_cols(R267_mod_res),
    }
    return (sess_id, scan_id), df_s, vecs

def main():
    t0 = time.time()
    with open(os.path.join(DATA_DIR, 'live_2p_oracle_traces.pkl'), 'rb') as f:
        tr = pickle.load(f)
    scans, stim_info = tr['scans'], tr['stim_info']
    cut_frames = {}
    for v, sdict in stim_info.items():
        fd = sdict['frame_diff']
        cand = np.argsort(fd[20:280])[::-1] + 20
        picked = []
        for c in cand:
            if fd[c] < np.percentile(fd[20:280], 92): break
            if all(abs(int(c) - p) >= 15 for p in picked): picked.append(int(c))
        cut_frames[v] = sorted(picked)

    dfs, scan_norm_vecs = [], {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(process_one_scan, item, cut_frames) for item in sorted(scans.items())]
        for fut in futs:
            key, df_s, vecs = fut.result()
            dfs.append(df_s)
            scan_norm_vecs[key] = vecs
            print(f'Done scan {key}: U={len(df_s)} ({time.time()-t0:.1f}s)', flush=True)

    df_u = pd.concat(dfs, ignore_index=True)
    df_u.to_parquet(os.path.join(DATA_DIR, 'live_2p_unit_metrics.parquet'), index=False)
    with open(os.path.join(DATA_DIR, 'scan_norm_vecs.pkl'), 'wb') as f:
        pickle.dump(scan_norm_vecs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'STEP 3A FAST COMPLETE: {len(df_u)} units in {time.time()-t0:.1f}s!', flush=True)

if __name__ == '__main__':
    main()
