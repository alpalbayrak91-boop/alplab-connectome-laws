import ctypes, json, math, time
import h5py, remfile
import numpy as np
import pandas as pd
from scipy import signal, stats

t0 = time.time()
rng = np.random.default_rng(20261206)
LAB = '/var/tmp/neuropixels_lab'
_libccg = ctypes.CDLL(f'{LAB}/libccg.so')
_libccg.compute_ccg_120.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
_libccg.stark_abeles_1000_jitters.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]
S3_BASE = 'https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-neuropixels/ecephys-cache'

sess_df = pd.read_csv(f'{LAB}/sessions.csv')
units_df = pd.read_csv(f'{LAB}/units.csv', usecols=['id','ecephys_channel_id','quality','firing_rate','duration','isi_violations','presence_ratio'])
chan_df = pd.read_csv(f'{LAB}/channels.csv', usecols=['id','ecephys_probe_id','ecephys_structure_acronym','probe_vertical_position'])
probe_df = pd.read_csv(f'{LAB}/probes.csv', usecols=['id','ecephys_session_id','has_lfp_data','lfp_sampling_rate'])

m = units_df[units_df['quality']=='good'].merge(chan_df, left_on='ecephys_channel_id', right_on='id', suffixes=('','_ch')).merge(probe_df, left_on='ecephys_probe_id', right_on='id', suffixes=('','_pr'))
v1_counts = m[(m['ecephys_structure_acronym']=='VISp') & (m['has_lfp_data']==True)].groupby(['ecephys_session_id','ecephys_probe_id']).size().reset_index(name='n_v1')
v1_counts = v1_counts.merge(sess_df[['id','genotype','session_type']], left_on='ecephys_session_id', right_on='id')
v1_bo = v1_counts[v1_counts['session_type'] == 'brain_observatory_1.1'].sort_values('n_v1', ascending=False)

pv_sessions = v1_bo[v1_bo['genotype'].str.contains('Pvalb')].head(3).to_dict('records')
sst_sessions = v1_bo[v1_bo['genotype'].str.contains('Sst')].head(3).to_dict('records')
selected = pv_sessions + sst_sessions
print('Selected 6 awake V1 sessions:', [(r['ecephys_session_id'], r['ecephys_probe_id'], r['n_v1'], r['genotype'].split('/')[0]) for r in selected], flush=True)

def compute_ppc(phases):
    n = len(phases)
    if n < 30:
        return np.nan
    z = np.sum(np.exp(1j * phases))
    return float((np.abs(z)**2 - n) / (n * (n - 1.0)))

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    m_len = len(p)
    if m_len == 0:
        return p
    order = np.argsort(p)
    ranked = np.empty(m_len, dtype=np.float64)
    q_min = 1.0
    for rank_rev in range(m_len - 1, -1, -1):
        idx = order[rank_rev]
        q = min(q_min, p[idx] * m_len / (rank_rev + 1))
        q_min = q
        ranked[idx] = q
    return ranked

flash_latencies = {'Pvalb_opto': [], 'Sst_opto': [], 'FS_putative': [], 'RS_putative': []}
ccg_candidates = []  # (kind, session_id, pre_uid, post_uid, z_analytic, obs_ccg, pre_spikes, post_spikes)
ppc_records = []     # per unit Beta & Gamma PPC in spont vs grating
rsc_session_summary = []
optotag_summary = []

for rec in selected:
    sid = int(rec['ecephys_session_id'])
    pid = int(rec['ecephys_probe_id'])
    cre = 'Pvalb' if 'Pvalb' in rec['genotype'] else 'Sst'
    ts0 = time.time()
    print(f'\n--- Processing session {sid} ({cre}, probe {pid}) ---', flush=True)

    v1_u = m[(m['ecephys_session_id']==sid) & (m['ecephys_probe_id']==pid) & (m['ecephys_structure_acronym']=='VISp') & (m['presence_ratio']>=0.85)].copy()
    v1_uid_set = set(v1_u['id'].astype(int).values)
    uid_to_dur = v1_u.set_index('id')['duration'].to_dict()

    rf = remfile.File(f'{S3_BASE}/session_{sid}/session_{sid}.nwb')
    f = h5py.File(rf, 'r')
    all_uids = f['units']['id'][:].astype(int)
    st_idx = f['units']['spike_times_index'][:].astype(np.int64)
    # Read contiguous slice covering our VISp units or pull unit-by-unit slices cleanly
    match_pos = sorted([i for i, uid in enumerate(all_uids) if int(uid) in v1_uid_set])
    spikes_by_uid = {}
    st_ds = f['units']['spike_times']
    p_min, p_max = match_pos[0], match_pos[-1]
    base_off = 0 if p_min == 0 else int(st_idx[p_min - 1])
    end_off = int(st_idx[p_max])
    probe_spikes = st_ds[base_off:end_off]
    for pos in match_pos:
        uid = int(all_uids[pos])
        s0 = (0 if pos == 0 else int(st_idx[pos - 1])) - base_off
        s1 = int(st_idx[pos]) - base_off
        spikes_by_uid[uid] = probe_spikes[s0:s1]
    del probe_spikes

    # 1. Optotagging (10 ms short laser pulses)
    op = f['processing']['optotagging']['optogenetic_stimulation']
    op_start = op['start_time'][:]
    op_dur = op['duration'][:]
    op_lvl = op['level'][:]
    opto_epoch_t0 = float(np.min(op_start)) - 5.0
    short_pulses = op_start[(op_dur >= 0.004) & (op_dur <= 0.015) & (op_lvl >= np.percentile(op_lvl, 50))]

    opto_uids = set()
    for uid, spk in spikes_by_uid.items():
        spk_op = spk[spk >= opto_epoch_t0]
        ev_counts = np.array([np.sum((spk_op >= t_p + 0.0008) & (spk_op <= t_p + 0.0095)) for t_p in short_pulses], dtype=np.float64)
        bs_counts = np.array([np.sum((spk_op >= t_p - 0.0097) & (spk_op <= t_p - 0.0010)) for t_p in short_pulses], dtype=np.float64)
        ev_hz = ev_counts.mean() / 0.0087
        bs_hz = bs_counts.mean() / 0.0087
        diff_c = ev_counts - bs_counts
        if ev_hz >= bs_hz * 2.0 + 8.0 and np.sum(diff_c != 0) >= 5:
            _, p_w = stats.wilcoxon(diff_c, alternative='greater')
            if p_w < 0.002:
                opto_uids.add(uid)

    # Classify non-optotagged VISp units into RS (waveform_duration >= 0.45 ms) and FS (< 0.40 ms)
    rs_uids = [uid for uid in spikes_by_uid if uid not in opto_uids and uid_to_dur.get(uid, 0.5) >= 0.45]
    fs_uids = [uid for uid in spikes_by_uid if uid not in opto_uids and uid_to_dur.get(uid, 0.5) < 0.40]
    optotag_summary.append({'session_id': sid, 'cre': cre, 'n_v1_good': len(spikes_by_uid), 'n_optotagged': len(opto_uids), 'n_RS': len(rs_uids), 'n_FS_untagged': len(fs_uids)})
    print(f'  Units: total={len(spikes_by_uid)}, {cre}+ opto={len(opto_uids)}, RS={len(rs_uids)}, FS={len(fs_uids)}', flush=True)

    # 2. Test NP-1a: Full-field visual flash cascade latency (0..100 ms, 1 ms bins)
    fl_starts = f['intervals']['flashes_presentations']['start_time'][:]
    fl_starts = fl_starts[fl_starts < opto_epoch_t0]
    bins_fl = np.linspace(-0.050, 0.100, 151)  # 1 ms bins
    for uid, spk in spikes_by_uid.items():
        spk_pre = spk[spk < opto_epoch_t0]
        psth = np.zeros(150, dtype=np.float64)
        for tf in fl_starts:
            i0, i1 = np.searchsorted(spk_pre, [tf - 0.050, tf + 0.100])
            if i1 > i0:
                psth += np.histogram(spk_pre[i0:i1] - tf, bins=bins_fl)[0]
        bs_m, bs_s = psth[:50].mean(), psth[:50].std() + 1e-6
        resp = psth[50:]  # 0..100 ms
        pk_z = (np.max(resp[:80]) - bs_m) / bs_s
        if pk_z >= 3.5:
            half_thr = bs_m + 0.5 * (np.max(resp[:80]) - bs_m)
            lat_ms = float(np.argmax(resp[:80] >= half_thr)) + 0.5
            if uid in opto_uids:
                flash_latencies[f'{cre}_opto'].append(lat_ms)
            elif uid in rs_uids:
                flash_latencies['RS_putative'].append(lat_ms)
            elif uid in fs_uids:
                flash_latencies['FS_putative'].append(lat_ms)

    # 3. Test NP-1b: 0.25 ms CCG candidate screening (Opto/FS -> RS vs Sst -> RS)
    # Restrict to pre-optotagging awake period [0, opto_epoch_t0]
    inh_pool = [(uid, f'{cre}_opto') for uid in opto_uids] + ([(uid, 'PV_FS') for uid in fs_uids] if cre == 'Pvalb' else [])
    rs_active = [uid for uid in rs_uids if len(spikes_by_uid[uid][spikes_by_uid[uid] < opto_epoch_t0]) >= 3000]
    bins_ccg = np.linspace(-0.015, 0.015, 121)  # 120 bins of 0.25 ms!
    box20 = np.ones(20, dtype=np.float64) / 20.0  # 5.0 ms = 20 x 0.25 ms boxcar expectation!

    pre_clean = {u: np.ascontiguousarray(spikes_by_uid[u][spikes_by_uid[u] < opto_epoch_t0], dtype=np.float64) for u in set([x[0] for x in inh_pool] + rs_active)}
    for i_uid, kind in inh_pool:
        s_pre = pre_clean[i_uid]
        if len(s_pre) < 2000:
            continue
        for r_uid in rs_active:
            s_post = pre_clean[r_uid]
            ccg = np.zeros(120, dtype=np.int64)
            _libccg.compute_ccg_120(s_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(s_pre), s_post.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(s_post), ccg.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
            if ccg.sum() < 400:
                continue
            exp_ccg = np.convolve(ccg.astype(np.float64), box20, mode='same')
            # Causal monosynaptic window [+0.75 ms, +6.0 ms] -> bins 63..84
            z_bins = (ccg[63:84] - exp_ccg[63:84]) / np.sqrt(np.maximum(exp_ccg[63:84], 4.0))
            min_z = float(np.min(z_bins))
            if min_z <= -3.0:
                ccg_candidates.append((kind, sid, i_uid, r_uid, min_z, ccg, s_pre, s_post))

    # 4. Test NP-2: Live VISp LFP (1250 Hz) Beta (15-25 Hz) vs Gamma (35-65 Hz) PPC & RS-RS Noise Correlation!
    sp_st = f['intervals']['spontaneous_presentations']['start_time'][:]
    sp_en = f['intervals']['spontaneous_presentations']['stop_time'][:]
    sp_durs = sp_en - sp_st
    valid_sp = np.where((sp_en < opto_epoch_t0) & (sp_durs >= 60.0))[0]
    sp_t0, sp_t1 = float(sp_st[valid_sp[0]]), float(min(sp_en[valid_sp[0]], sp_st[valid_sp[0]] + 180.0))

    dg_st = f['intervals']['drifting_gratings_presentations']['start_time'][:]
    dg_en = f['intervals']['drifting_gratings_presentations']['stop_time'][:]
    dg_valid = dg_st < opto_epoch_t0
    dg_st, dg_en = dg_st[dg_valid], dg_en[dg_valid]
    # Take contiguous drifting gratings block (~180 s)
    dg_win_t0 = float(dg_st[0])
    dg_win_t1 = float(min(dg_st[0] + 220.0, opto_epoch_t0))
    dg_sub = (dg_st >= dg_win_t0) & (dg_en <= dg_win_t1)
    dg_intervals = np.column_stack([dg_st[dg_sub] + 0.25, dg_en[dg_sub]])  # exclude [0, 250ms] onset ERP!

    # Open probe LFP NWB via remfile and read ONLY the two 180s slices on 1 middle VISp channel!
    rf_lfp = remfile.File(f'{S3_BASE}/session_{sid}/probe_{pid}_lfp.nwb')
    f_lfp = h5py.File(rf_lfp, 'r')
    lfp_grp = f_lfp['acquisition'][f'probe_{pid}_lfp_data']
    lfp_elec_ids = f_lfp['general']['extracellular_ephys']['electrodes']['id'][:].astype(int)
    v1_ch_ids = set(chan_df[(chan_df['ecephys_probe_id']==pid) & (chan_df['ecephys_structure_acronym']=='VISp')]['id'].astype(int).values)
    v1_lfp_cols = [ci for ci, eid in enumerate(lfp_elec_ids) if int(eid) in v1_ch_ids]
    mid_col = int(v1_lfp_cols[len(v1_lfp_cols) // 2])
    ts_ds = lfp_grp['timestamps']
    n_lfp = ts_ds.shape[0]
    ts_head = ts_ds[:2000]
    fs_lfp = float(1.0 / np.median(np.diff(ts_head)))
    t0_lfp = float(ts_head[0])
    def fetch_lfp_seg(t_a, t_b):
        i0 = max(0, min(n_lfp - 100, int((t_a - t0_lfp) * fs_lfp)))
        i1 = max(i0 + 100, min(n_lfp, int((t_b - t0_lfp) * fs_lfp)))
        return ts_ds[i0:i1], lfp_grp['data'][i0:i1, mid_col].astype(np.float64)
    def band_ph(sig_raw, f_lo, f_hi):
        sos = signal.butter(4, [f_lo / (0.5 * fs_lfp), f_hi / (0.5 * fs_lfp)], btype='bandpass', output='sos')
        return np.angle(signal.hilbert(signal.sosfiltfilt(sos, sig_raw)))
    ts_sp_b, sig_sp = fetch_lfp_seg(sp_t0, sp_t1)
    ph_sp_beta, ph_sp_gam = band_ph(sig_sp, 15.0, 25.0), band_ph(sig_sp, 35.0, 65.0)
    ts_dg_b, sig_dg = fetch_lfp_seg(dg_win_t0, dg_win_t1)
    ph_dg_beta, ph_dg_gam = band_ph(sig_dg, 15.0, 25.0), band_ph(sig_dg, 35.0, 65.0)

    for uid, spk in spikes_by_uid.items():
        u_cls = f'{cre}_opto' if uid in opto_uids else ('RS' if uid in rs_uids else ('FS' if uid in fs_uids else 'other'))
        if u_cls == 'other':
            continue
        spk_sp = spk[(spk >= sp_t0 + 0.5) & (spk <= sp_t1 - 0.5)]
        # Spikes inside sustained visual grating intervals [+250ms, end]
        spk_dg_list = [spk[(spk >= a) & (spk <= b)] for a, b in dg_intervals]
        spk_dg = np.concatenate(spk_dg_list) if spk_dg_list else np.array([])
        if len(spk_sp) >= 35 and len(spk_dg) >= 35:
            idx_sp = np.clip(np.searchsorted(ts_sp_b, spk_sp), 0, len(ph_sp_beta)-1)
            idx_dg = np.clip(np.searchsorted(ts_dg_b, spk_dg), 0, len(ph_dg_beta)-1)
            ppc_records.append({
                'session_id': sid, 'uid': uid, 'cell_class': u_cls,
                'ppc_beta_spont': compute_ppc(ph_sp_beta[idx_sp]),
                'ppc_beta_vis': compute_ppc(ph_dg_beta[idx_dg]),
                'ppc_gamma_spont': compute_ppc(ph_sp_gam[idx_sp]),
                'ppc_gamma_vis': compute_ppc(ph_dg_gam[idx_dg]),
            })

    # RS-RS 100 ms spike-count correlation in spont vs sustained visual gratings
    rs_top = rs_active[:45]
    if len(rs_top) >= 10:
        sp_bins = np.arange(sp_t0, sp_t1, 0.100)
        mat_sp = np.array([np.histogram(spikes_by_uid[u], bins=sp_bins)[0] for u in rs_top], dtype=np.float64)
        mat_dg = []
        for u in rs_top:
            cnts = [np.histogram(spikes_by_uid[u], bins=np.arange(a, b, 0.100))[0] for a, b in dg_intervals if b - a >= 0.5]
            mat_dg.append(np.concatenate(cnts))
        mat_dg = np.array(mat_dg, dtype=np.float64)
        valid_r = (mat_sp.std(axis=1) > 0) & (mat_dg.std(axis=1) > 0)
        if valid_r.sum() >= 8:
            c_sp = np.corrcoef(mat_sp[valid_r])
            c_dg = np.corrcoef(mat_dg[valid_r])
            triu = np.triu_indices(c_sp.shape[0], k=1)
            rsc_session_summary.append({
                'session_id': sid,
                'n_rs_pairs': int(len(triu[0])),
                'mean_rsc_spont': round(float(np.nanmean(c_sp[triu])), 5),
                'mean_rsc_vis_clamped': round(float(np.nanmean(c_dg[triu])), 5),
            })
    print(f'  Session {sid} finished in {time.time()-ts0:.1f}s (ccg_cand so far={len(ccg_candidates)})', flush=True)

# Exact 1,000 Monte Carlo 5-ms interval jitters (Stark & Abeles 2009) on candidate INH -> RS pairs!
print(f'\nRunning 1,000 Stark & Abeles 5ms Monte Carlo jitters on {len(ccg_candidates)} candidate pairs...', flush=True)
bins_ccg = np.linspace(-0.015, 0.015, 121)
centers_ms = 0.5 * (bins_ccg[:-1] + bins_ccg[1:]) * 1000.0
validated_ccgs = []
p_raw_list = []
cand_meta = []
for kind, sid, i_uid, r_uid, min_z, ccg_obs, s_pre, s_post in ccg_candidates:
    # 1,000 5-ms interval jitters: floor(s_pre / 0.005)*0.005 + Uniform(0, 0.005)
    s_pre_c = np.ascontiguousarray(s_pre, dtype=np.float64)
    s_post_c = np.ascontiguousarray(s_post, dtype=np.float64)
    null_ccgs = np.zeros((1000, 21), dtype=np.float64)
    _libccg.stark_abeles_1000_jitters(
        s_pre_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(s_pre_c),
        s_post_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(s_post_c),
        1000, int(sid + i_uid + r_uid), null_ccgs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    mu_c = null_ccgs.mean(axis=0)
    sd_c = null_ccgs.std(axis=0, ddof=1) + 1.0
    z_obs_vec = (ccg_obs[63:84] - mu_c) / sd_c
    z_null_min = np.min((null_ccgs - mu_c[None, :]) / sd_c[None, :], axis=1)
    obs_min = float(np.min(z_obs_vec))
    p_mc = float((1 + np.sum(z_null_min <= obs_min)) / 1001.0)
    trough_bin = int(np.argmin(z_obs_vec))
    lat_ms = float(centers_ms[63 + trough_bin])
    # Trough half-width (FWHM in ms): contiguous bins below 50% of peak suppression depth
    depth = mu_c - ccg_obs[63:84]
    pk_d = depth[trough_bin]
    fwhm_ms = float(np.sum(depth >= 0.5 * pk_d) * 0.25)
    p_raw_list.append(p_mc)
    cand_meta.append({'kind': kind, 'session_id': sid, 'pre_uid': i_uid, 'post_uid': r_uid, 'z_mc_1000': round(obs_min, 2), 'p_mc': round(p_mc, 5), 'trough_latency_ms': round(lat_ms, 3), 'fwhm_window_ms': round(fwhm_ms, 3)})

q_ccg = bh_fdr(p_raw_list)
for d, qv in zip(cand_meta, q_ccg):
    d['q_fdr'] = round(float(qv), 5)
    if qv < 0.05:
        validated_ccgs.append(d)

# Summarize PPC with 1,000 paired sign-flip permutations!
ppc_df = pd.DataFrame(ppc_records).dropna()
ppc_summary = {}
for cls in ppc_df['cell_class'].unique():
    g = ppc_df[ppc_df['cell_class'] == cls]
    dbeta = (g['ppc_beta_vis'] - g['ppc_beta_spont']).values
    dgam = (g['ppc_gamma_vis'] - g['ppc_gamma_spont']).values
    di_inter = (dgam - dbeta)
    def perm1000(arr):
        obs = float(arr.mean())
        ns = np.array([float((arr * rng.choice([-1.0, 1.0], size=len(arr))).mean()) for _ in range(1000)])
        z = float(obs / (ns.std(ddof=1) + 1e-12))
        p = float((1 + np.sum(np.abs(ns) >= abs(obs))) / 1001.0)
        return obs, z, p
    mb, zb, pb = perm1000(dbeta)
    mg, zg, pg = perm1000(dgam)
    mi, zi, pi = perm1000(di_inter)
    ppc_summary[cls] = {
        'n_units': int(len(g)),
        'beta_spont_mean': round(float(g['ppc_beta_spont'].mean()), 6),
        'beta_vis_mean': round(float(g['ppc_beta_vis'].mean()), 6),
        'delta_beta': round(mb, 6), 'z_beta_1000perm': round(zb, 2), 'p_beta': round(pb, 5),
        'gamma_spont_mean': round(float(g['ppc_gamma_spont'].mean()), 6),
        'gamma_vis_mean': round(float(g['ppc_gamma_vis'].mean()), 6),
        'delta_gamma': round(mg, 6), 'z_gamma_1000perm': round(zg, 2), 'p_gamma': round(pg, 5),
        'gamma_minus_beta_interaction_z': round(zi, 2), 'p_interaction': round(pi, 5),
    }

# Summarize flash latencies & validated CCGs
flash_sum = {k: {'n': len(v), 'median_ms': round(float(np.median(v)), 2) if v else None, 'iqr_ms': round(float(np.percentile(v,75)-np.percentile(v,25)), 2) if v else None} for k, v in flash_latencies.items()}
if flash_latencies['Pvalb_opto'] and flash_latencies['Sst_opto']:
    _, p_pv_sst_fl = stats.mannwhitneyu(flash_latencies['Pvalb_opto'], flash_latencies['Sst_opto'], alternative='less')
    flash_sum['p_Pvalb_faster_than_Sst'] = float(p_pv_sst_fl)

ccg_df = pd.DataFrame(validated_ccgs)
ccg_sum = {}
if len(ccg_df):
    for k, g in ccg_df.groupby('kind'):
        ccg_sum[k] = {
            'n_q05_pairs': int(len(g)),
            'median_trough_latency_ms': round(float(g['trough_latency_ms'].median()), 3),
            'median_fwhm_ms': round(float(g['fwhm_window_ms'].median()), 3),
            'mean_z': round(float(g['z_mc_1000'].mean()), 2),
        }

final = {
    'elapsed_s': round(time.time() - t0, 2),
    'optotag_sessions': optotag_summary,
    'flash_latency_cascade': flash_sum,
    'ccg_total_candidates': len(ccg_candidates),
    'ccg_validated_q05_summary': ccg_sum,
    'ccg_validated_pairs_sample': validated_ccgs[:25],
    'ppc_15_25_beta_vs_35_65_gamma': ppc_summary,
    'rs_rs_noise_correlation_100ms': rsc_session_summary,
}
with open(f'{LAB}/ref2_neuropixels_30khz_results.json', 'w') as fp:
    json.dump(final, fp, indent=2)
print('DONE JOB3:', json.dumps(final, indent=2), flush=True)
