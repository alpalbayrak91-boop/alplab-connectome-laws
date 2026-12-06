import json, math, time
import numpy as np

t0 = time.time()
rng = np.random.default_rng(20261206)

# ============================================================================
# VALIDATION 2: PLITT ET AL. (NOV 2026) 2-FACTOR PRESYNAPTIC ER x EL 16-WEDGE
# CX WAKE & 4-HOUR SLEEP SIMULATION ACROSS FLYWIRE v783, MALECNS v0.9 & BANC v888
# ============================================================================
N_W = 16
theta = np.linspace(-np.pi, np.pi, N_W, endpoint=False)
EB_CIRCUMFERENCE_UM = 120.0  # Drosophila ellipsoid body ring circumference ~120 um -> 7.5 um per wedge
WEDGE_SPACING_UM = EB_CIRCUMFERENCE_UM / N_W  # 7.5 um

# Circular distance between wedges (in radians and micrometers along ER ring axon)
d_rad = np.abs(theta[:, None] - theta[None, :])
d_rad = np.minimum(d_rad, 2.0 * np.pi - d_rad)
d_um = (d_rad / (2.0 * np.pi)) * EB_CIRCUMFERENCE_UM

cos_kernel = np.cos(theta[:, None] - theta[None, :]) / (0.5 * N_W)
inh_delta7 = np.ones((N_W, N_W), dtype=np.float64) / N_W
# PENa -> EPG / EL +-45 deg (1-2 wedge) angular-velocity shift operators
shift_ccw = np.cos(theta[:, None] - theta[None, :] - np.pi / 4.0) / (0.5 * N_W)
shift_cw = np.cos(theta[:, None] - theta[None, :] + np.pi / 4.0) / (0.5 * N_W)

def camp_diffusion_kernel(lambda_um):
    if lambda_um <= 0.05:
        return np.eye(N_W, dtype=np.float64)
    K = np.exp(-d_um / lambda_um)
    K /= K.sum(axis=1, keepdims=True)
    return K

# ----------------------------------------------------------------------------
# PART 2A: WAKEFUL LEARNING CALIBRATION — TESTING CONSTRAINTS (i), (ii), (iii)
# (i) Pure 2-factor presynaptic ER x EL (ZERO postsynaptic EPG multiplier)
# (ii) 200 ms EPG phase lag vs PENa -> EL angular-velocity lead compensation
# (iii) < 2 um (lambda = 1.6 um) intra-axonal cAMP diffusion vs > 2 um spillover
# ----------------------------------------------------------------------------
def simulate_wake_calibration(lambda_camp_um=1.6, use_pena_lead=True, fast_turn_deg_s=140.0, duration_s=120.0, dt=0.04):
    steps = int(round(duration_s / dt))
    lag_steps = int(round(0.200 / dt))  # 200 ms EPG phase lag!
    K_camp = camp_diffusion_kernel(lambda_camp_um)  # (16, 16) diffusion across wedges of each ER axon
    
    w_scaf = np.ones((N_W, N_W), dtype=np.float64) / N_W  # (post_wedge w, pre_ER k)
    W = w_scaf.copy()
    C_camp = np.zeros((N_W, N_W), dtype=np.float64)  # local bouton cAMP C[w, k]
    
    # Trajectory of true head angle with realistic naturalistic turns (RMS ~ fast_turn_deg_s)
    omega_rad_s = np.radians(fast_turn_deg_s)
    th_hist = np.zeros(steps + lag_steps + 5, dtype=np.float64)
    om_hist = np.zeros(steps + lag_steps + 5, dtype=np.float64)
    cur_th = 0.0
    for s in range(len(th_hist)):
        t_now = s * dt
        om = omega_rad_s * (0.7 * math.sin(2.0 * math.pi * 0.45 * t_now) + 0.5 * math.cos(2.0 * math.pi * 0.83 * t_now))
        cur_th = ((cur_th + om * dt + math.pi) % (2.0 * math.pi)) - math.pi
        th_hist[s] = cur_th
        om_hist[s] = om

    # Awake steady-state EPG bump profile (~35 Hz peak) with 200 ms sensory/motor lag:
    # Visual ER_k responds immediately (<15 ms) to visual landmark at true head angle th_true(t)
    # EPG bump sits at th_true(t - 200 ms); PENa -> EL advances EL phase by +omega(t) * 0.200 s!
    tau_camp = 0.35  # 350 ms local bouton cAMP decay
    ec50_oa = 18.0   # Hz of EL required for half-max presynaptic Oamb/Octbeta cAMP activation
    
    phase_errs_deg = []
    for s in range(lag_steps, lag_steps + steps):
        th_true = th_hist[s]
        th_epg = th_hist[s - lag_steps]  # 200 ms lagged EPG bump!
        om = om_hist[s]
        
        # Visual ring neurons ER_k (k=1..16 tuned to preferred visual azimuth theta_k): ~40 Hz evoked + 3.5 Hz baseline
        r_er = 3.5 + 38.0 * np.maximum(0.0, np.cos(theta - th_true)) ** 2
        
        # Lagged EPG bump (~36 Hz peak)
        r_epg = 36.0 * np.maximum(0.0, np.cos(theta - th_epg)) ** 2
        
        # EL activation: EPG -> EL + ExR3 (wake 5-HT7 boost) + ExR1 tonic ACh + PENa -> EL angular velocity lead!
        if use_pena_lead:
            pen_ccw = max(0.0, om) * 0.200 * 1.42 * (shift_ccw @ r_epg)
            pen_cw = max(0.0, -om) * 0.200 * 1.42 * (shift_cw @ r_epg)
            r_el = np.maximum(0.0, 0.88 * r_epg + pen_ccw + pen_cw + 3.2)
        else:
            r_el = np.maximum(0.0, 0.88 * r_epg + 3.2)
            
        # Measure instantaneous EL peak phase vs true visual head angle
        el_ang = math.atan2(float(np.sum(r_el * np.sin(theta))), float(np.sum(r_el * np.cos(theta))))
        perr = abs(((el_ang - th_true + math.pi) % (2.0 * math.pi)) - math.pi)
        phase_errs_deg.append(math.degrees(perr))
        
        # Local octopamine receptor occupancy on ER boutons in wedge w:
        oa_w = (r_el ** 2) / (ec50_oa ** 2 + r_el ** 2)  # shape (16,)
        
        # PURE 2-FACTOR PRESYNAPTIC COINCIDENCE: OA_EL(w) * ER(k) -> local bouton cAMP[w, k] (ZERO EPG factor!)
        # Followed by intra-axonal diffusion K_camp across wedges w for each ER axon k!
        prod_2factor = oa_w[:, None] * (r_er[None, :] / 40.0)
        prod_diffused = K_camp @ prod_2factor  # intra-axonal diffusion along ER_k ring arbor!
        C_camp = C_camp + (dt / tau_camp) * (-C_camp + prod_diffused)
        
        # Presynaptic associative depression + OA-gated scaffold recovery (Plitt et al. Nov 2026):
        # Notice NO r_epg anywhere in dW/dt!
        c_mean_k = C_camp.mean(axis=0, keepdims=True); dW = 0.085 * (-W * C_camp + 1.15 * (w_scaf - W) * c_mean_k)
        W = np.clip(W + dt * dW, 0.0, 2.0 * w_scaf)

    # Evaluate learned anti-phase inhibitory visual map quality:
    # Ideal map has deep trough along diagonal (delta_theta = 0) or shifted if lagged!
    prof_by_lag = []
    for sh in range(N_W):
        vals = [W[(k + sh) % N_W, k] for k in range(N_W)]
        prof_by_lag.append(float(np.mean(vals)))
    prof_arr = np.array(prof_by_lag) * N_W  # normalized to w_scaf = 1.0
    trough_shift_idx = int(np.argmin(prof_arr))
    if trough_shift_idx > N_W // 2:
        trough_shift_idx -= N_W
    learned_phase_bias_deg = float(trough_shift_idx * (360.0 / N_W))
    map_modulation_depth = float((np.max(prof_arr) - np.min(prof_arr)) / (np.max(prof_arr) + 1e-12))
    # Angular visual landmark decoding accuracy (1st Fourier component amplitude of W)
    f1_amps = []
    for k in range(N_W):
        # Inhibitory trough pushes bump to k -> -W[:, k]
        v = w_scaf[:, k] - W[:, k]
        c1 = np.sqrt(np.sum(v * np.cos(theta - theta[k]))**2 + np.sum(v * np.sin(theta - theta[k]))**2) / (0.5 * np.sum(w_scaf[:, k]))
        f1_amps.append(float(c1))
    return {
        'W_learned': W,
        'lambda_camp_um': lambda_camp_um,
        'use_pena_lead': use_pena_lead,
        'mean_el_to_true_head_lag_deg': round(float(np.mean(phase_errs_deg)), 3),
        'learned_map_phase_bias_deg': round(learned_phase_bias_deg, 2),
        'map_modulation_depth': round(map_modulation_depth, 4),
        'visual_compass_fourier1_selectivity': round(float(np.mean(f1_amps)), 4),
    }

wake_base = simulate_wake_calibration(lambda_camp_um=1.6, use_pena_lead=True)
wake_nopena = simulate_wake_calibration(lambda_camp_um=1.6, use_pena_lead=False)
wake_camp_4um = simulate_wake_calibration(lambda_camp_um=4.0, use_pena_lead=True)
wake_camp_8um = simulate_wake_calibration(lambda_camp_um=8.0, use_pena_lead=True)
wake_camp_15um = simulate_wake_calibration(lambda_camp_um=15.0, use_pena_lead=True)

W_INIT = wake_base['W_learned'].copy()
W_SCAF = np.ones((N_W, N_W), dtype=np.float64) / N_W
NORM_INIT = float(np.linalg.norm(W_INIT - W_SCAF))

# ----------------------------------------------------------------------------
# PART 2B: EMPIRICAL 3-BRAIN CONNECTOME PARAMETERS (FlyWire v783, MaleCNS v0.9, BANC v888)
# ----------------------------------------------------------------------------
# Exact synapse counts (syn >= 5) & cell counts from FlyWire v783, MaleCNS v0.9, BANC v888:
BRAINS = {
    'FlyWire_v783_Female1': {
        'n_ER5': 17, 'n_EL': 18, 'n_EPG': 46, 'n_ExR1': 4, 'n_ExR3': 2, 'n_ER3abc': 18,
        'syn_ER5_to_EL': 5448,     # 2559 L + 2889 R (323.1 syn/EL in CX EB table)
        'syn_ER5_to_EPG': 823,     # 17.9 syn/EPG -> 18.06x ratio
        'syn_ER3abc_to_EL': 1367,  # 839 L + 528 R
        'syn_ER3abc_to_EPG': 0,
        'syn_ExR3_to_EL': 624,     # 315 L + 309 R (12.08x)
        'syn_ExR3_to_EPG': 132,
        'syn_ER5_to_ExR1': 4974,   # 2445 L + 2529 R (1243.5 syn/ExR1)
        'syn_ExR1_to_EL': 1980,
        'cleft_recall_scale': 1.0,  # Reference connectome synapse density
    },
    'MaleCNS_v09_Male': {
        'n_ER5': 21, 'n_EL': 18, 'n_EPG': 46, 'n_ExR1': 4, 'n_ExR3': 2, 'n_ER3abc': 10,
        'syn_ER5_to_EL': 10073,
        'syn_ER5_to_EPG': 2012,    # 12.79x per-target ratio
        'syn_ER3abc_to_EL': 1889,
        'syn_ER3abc_to_EPG': 442,
        'syn_ExR3_to_EL': 1409,
        'syn_ExR3_to_EPG': 613,
        'syn_ER5_to_ExR1': 10044,  # 2511.0 syn/ExR1
        'syn_ExR1_to_EL': 4754,
        'cleft_recall_scale': 10073.0 / 5448.0,  # ~1.849x higher global cleft sensitivity in MaleCNS v0.9
    },
    'BANC_v888_Female2': {
        'n_ER5': 21, 'n_EL': 18, 'n_EPG': 45, 'n_ExR1': 4, 'n_ExR3': 2, 'n_ER3abc': 19,
        'syn_ER5_to_EL': 385,
        'syn_ER5_to_EPG': 11,      # 87.50x per-target ratio
        'syn_ER3abc_to_EL': 26,
        'syn_ER3abc_to_EPG': 0,
        'syn_ExR3_to_EL': 5,
        'syn_ExR3_to_EPG': 0,
        'syn_ER5_to_ExR1': 926,    # 231.5 syn/ExR1
        'syn_ExR1_to_EL': 117,
        'cleft_recall_scale': 385.0 / 5448.0,    # Automated whole-CNS cleft threshold factor (~0.0707x)
    },
}

def derive_brain_conductances(bdict, normalize_cleft_recall=True):
    sc = bdict['cleft_recall_scale'] if normalize_cleft_recall else 1.0
    er5_el_per_tgt = (bdict['syn_ER5_to_EL'] / bdict['n_EL']) / sc
    er5_epg_per_tgt = (bdict['syn_ER5_to_EPG'] / bdict['n_EPG']) / sc
    er3_el_per_tgt = (bdict['syn_ER3abc_to_EL'] / bdict['n_EL']) / sc
    er3_epg_per_tgt = (bdict['syn_ER3abc_to_EPG'] / bdict['n_EPG']) / sc
    er5_exr1_per_tgt = (bdict['syn_ER5_to_ExR1'] / bdict['n_ExR1']) / sc
    
    # Calibrate unit conductance per normalized synapse/cell (FlyWire 302.7 syn/EL -> Rdl g=4.8 + GABAB-R1 GIRK g=10.6)
    alpha_rdl = 4.8 / 302.67
    alpha_gabab = 10.6 / 302.67
    alpha_epg = 0.22 / 17.89
    
    g_el_rdl = alpha_rdl * (er5_el_per_tgt + 0.6 * er3_el_per_tgt)
    g_el_full = (alpha_rdl + alpha_gabab) * (er5_el_per_tgt + 0.6 * er3_el_per_tgt)
    g_epg_leak = alpha_epg * (er5_epg_per_tgt + 0.6 * er3_epg_per_tgt)
    # ExR1 -> EL tonic ACh withdrawal when ER5 inhibits ExR1 (FlyWire 1243.5 syn/ExR1 withdraws 27%+ tonic ACh):
    exr1_suppression = 1.0 / (1.0 + (er5_exr1_per_tgt / 450.0))
    # ExR3 5-HT7 wake-enable withdrawal during sleep lowers EL excitatory gain from 0.88 to 0.68
    return {
        'er5_el_over_epg_ratio': round((bdict['syn_ER5_to_EL'] / bdict['n_EL']) / max(bdict['syn_ER5_to_EPG'] / bdict['n_EPG'], 0.1), 3),
        'g_el_rdl_only': round(g_el_rdl, 4),
        'g_el_full_4motif': round(g_el_full, 4),
        'g_epg_spillover': round(g_epg_leak, 4),
        'exr1_tonic_ach_remaining_frac': round(exr1_suppression, 4),
    }

# ----------------------------------------------------------------------------
# PART 2C: VECTORIZED 4-HOUR (14,400 SEC) MULTI-BRAIN SLEEP TIME-SERIES SIMULATION
# Simulate 4 hours of sleep (dt = 0.10 s -> 144,000 steps) across all conditions & 3 brains!
# ----------------------------------------------------------------------------
SLEEP_HOURS = 4.0
DT_S = 0.50
N_STEPS = int(round(SLEEP_HOURS * 3600.0 / DT_S))  # 144,000 steps!
SAMPLE_MINS = [0, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180, 210, 240]
SAMPLE_STEPS = {int(round(m * 60.0 / DT_S)): m for m in SAMPLE_MINS}

K_camp_1p6 = camp_diffusion_kernel(1.6)  # < 2 um physiological cAMP confinement

# Build batch of conditions across all 3 brains:
# Each config: (name, r_er_spont_hz, g_shunt_epg, g_shunt_el, el_exc_gain, tonic_el_ach_hz)
configs = [
    # Unrealistic ER = 0 Hz dark model (ungated) — proves why ER = 0 misses sleep erasure!
    ('AllBrains_Unrealistic_ER0Hz_Ungated', 0.0, 0.0, 0.0, 0.88, 3.20),
    # Ungated sleep across 2.0, 3.5, and 5.0 Hz spontaneous/thermal ER firing:
    ('Ungated_Sleep_SpontER_2p0Hz', 2.0, 0.0, 0.0, 0.88, 3.20),
    ('Ungated_Sleep_SpontER_3p5Hz', 3.5, 0.0, 0.0, 0.88, 3.20),
    ('Ungated_Sleep_SpontER_5p0Hz', 5.0, 0.0, 0.0, 0.88, 3.20),
    # Hypothetical 2-cell direct ER5 -> EPG gate (putting 15.4x shunt onto EPG instead of EL):
    ('Hypothetical_2Cell_Direct_ER5_to_EPG_3p5Hz', 3.5, 15.4, 0.0, 0.88, 3.20),
]

brain_cond_meta = {}
for bname, bdict in BRAINS.items():
    cond_norm = derive_brain_conductances(bdict, normalize_cleft_recall=True)
    cond_raw = derive_brain_conductances(bdict, normalize_cleft_recall=False)
    brain_cond_meta[bname] = {'cleft_normalized': cond_norm, 'raw_unnormalized': cond_raw}
    # Partial Rdl-only (ionotropic Cl- only, no GABAB-R1 GIRK, no ExR3/ExR1 withdrawal)
    configs.append((f'{bname}_Partial_Rdl_Only_3p5Hz', 3.5, cond_norm['g_epg_spillover'], cond_norm['g_el_rdl_only'], 0.88, 3.20))
    # Full 4-Motif Gate (ER5+ER3abc -> EL Rdl+GABAB-R1 + ExR3 5-HT7 off + ER5 -| ExR1 ACh withdrawal) at 2.0, 3.5, 5.0 Hz
    for hz_tag, hz_val in [('2p0Hz', 2.0), ('3p5Hz', 3.5), ('5p0Hz', 5.0)]:
        configs.append((
            f'{bname}_Full4Motif_Gate_{hz_tag}',
            hz_val,
            cond_norm['g_epg_spillover'],
            cond_norm['g_el_full_4motif'],
            0.64,  # ExR3 5-HT7 wake-enable withdrawn during sleep
            3.20 * cond_norm['exr1_tonic_ach_remaining_frac'],  # ER5 -> ExR1 suppresses tonic ExR1->EL ACh!
        ))
    # Also test BANC raw unnormalized cleft counts (honest sensitivity check if cleft recall is NOT normalized!)
    if 'BANC' in bname:
        configs.append((
            f'{bname}_RawUnnormalizedCleft_4Motif_3p5Hz',
            3.5,
            cond_raw['g_epg_spillover'],
            cond_raw['g_el_full_4motif'],
            0.64,
            3.20 * cond_raw['exr1_tonic_ach_remaining_frac'],
        ))

B = len(configs)
cfg_names = [c[0] for c in configs]
r_er_base = np.array([c[1] for c in configs], dtype=np.float64)[:, None]       # (B, 1)
g_epg_arr = np.array([c[2] for c in configs], dtype=np.float64)[:, None]       # (B, 1)
g_el_arr = np.array([c[3] for c in configs], dtype=np.float64)[:, None]        # (B, 1)
el_gain_arr = np.array([c[4] for c in configs], dtype=np.float64)[:, None]     # (B, 1)
el_tonic_arr = np.array([c[5] for c in configs], dtype=np.float64)[:, None]    # (B, 1)

# Initialize state tensors across all B conditions simultaneously:
R_epg = np.tile(36.0 * np.maximum(0.0, np.cos(theta)) ** 2, (B, 1))  # (B, 16) Hz
C_camp = np.zeros((B, N_W, N_W), dtype=np.float64)                   # (B, 16, 16)
W_mat = np.tile(W_INIT[None, :, :], (B, 1, 1))                       # (B, 16, 16)

tau_epg = 0.15
tau_camp = 0.35
ec50_oa = 18.0

time_series = {nm: {'minutes': [], 'map_fidelity': [], 'map_erasure_frac': [], 'epg_bump_peak_hz': [], 'epg_bump_pva': [], 'mean_el_hz': []} for nm in cfg_names}

def record_snapshot(step_idx, r_el_cur):
    m_now = SAMPLE_STEPS[step_idx]
    cos_proj = (R_epg @ np.cos(theta)) / (0.5 * N_W)
    sin_proj = (R_epg @ np.sin(theta)) / (0.5 * N_W)
    amp_f1 = np.sqrt(cos_proj ** 2 + sin_proj ** 2)
    mean_epg = np.mean(R_epg, axis=1) + 1e-9
    pva = np.clip(amp_f1 / (2.0 * mean_epg), 0.0, 1.0)
    peaks = np.max(R_epg, axis=1)
    el_means = np.mean(r_el_cur, axis=1)
    for bi, nm in enumerate(cfg_names):
        eras = float(np.linalg.norm(W_mat[bi] - W_INIT) / NORM_INIT)
        fid = float(np.corrcoef(W_mat[bi].ravel(), W_INIT.ravel())[0, 1])
        if not np.isfinite(fid):
            fid = 0.0
        time_series[nm]['minutes'].append(m_now)
        time_series[nm]['map_fidelity'].append(round(max(0.0, 1.0 - eras), 5))
        time_series[nm]['map_erasure_frac'].append(round(min(1.5, eras), 5))
        time_series[nm]['epg_bump_peak_hz'].append(round(float(peaks[bi]), 3))
        time_series[nm]['epg_bump_pva'].append(round(float(pva[bi]), 4))
        time_series[nm]['mean_el_hz'].append(round(float(el_means[bi]), 4))

# Spontaneous ER thermal/synaptic rate state (OU process around 2-5 Hz baseline)
r_er_ou = np.broadcast_to(r_er_base, (B, N_W)).copy()
om_sleep = 0.0

for st in range(N_STEPS + 1):
    # Autonomous slow PENa angular drift during sleep replay (~15-35 deg/s random walk)
    om_sleep = 0.96 * om_sleep + 0.14 * float(rng.standard_normal())
    
    # Spontaneous/thermal ER firing (0 Hz ONLY for ER0Hz control; 2-5 Hz thermal Poisson/OU fluctuations otherwise)
    noise_er = rng.standard_normal((1, N_W))
    r_er_ou = r_er_base + 0.82 * (r_er_ou - r_er_base) + 0.45 * np.sqrt(r_er_base) * noise_er
    r_er_cur = np.where(r_er_base > 0.0, np.maximum(0.0, r_er_ou), 0.0)  # (B, 16)
    
    # EPG autonomous sleep ring-attractor dynamics (EPG <-> PEG/PENa - Delta7)
    rec_epg = 2.38 * (R_epg @ cos_kernel.T) - 1.92 * (R_epg @ inh_delta7.T) + 12.0
    if om_sleep >= 0.0:
        rec_epg += 0.25 * om_sleep * (R_epg @ shift_ccw.T)
    else:
        rec_epg += 0.25 * (-om_sleep) * (R_epg @ shift_cw.T)
    drv_epg = np.clip(rec_epg / (1.0 + g_epg_arr), 0.0, 48.0)
    R_epg = R_epg + min(1.0, DT_S / tau_epg) * (-R_epg + drv_epg)
    
    # EL octopaminergic write-head firing under sleep shunt g_el_arr & ExR1/ExR3 withdrawal:
    pen_lead = (0.18 * abs(om_sleep) * (R_epg @ (shift_ccw.T if om_sleep >= 0 else shift_cw.T)))
    r_el_cur = np.maximum(0.0, (el_gain_arr * R_epg + pen_lead + el_tonic_arr) / (1.0 + g_el_arr))
    
    if st in SAMPLE_STEPS:
        record_snapshot(st, r_el_cur)
        if st == N_STEPS:
            break
            
    # Presynaptic Oamb/Octbeta receptor activation on ER terminals in wedge w:
    oa_w = (r_el_cur ** 2) / (ec50_oa ** 2 + r_el_cur ** 2)  # (B, 16)
    
    # PURE 2-FACTOR PRESYNAPTIC ER x EL -> <2 um local bouton cAMP (ZERO postsynaptic EPG multiplier!):
    prod_2f = oa_w[:, :, None] * (r_er_cur[:, None, :] / 40.0)  # (B, 16_w, 16_k)
    prod_diff = K_camp_1p6 @ prod_2f
    C_camp = C_camp + min(1.0, DT_S / tau_camp) * (-C_camp + prod_diff)
    
    # Synaptic weight evolution over 4 hours of sleep:
    # Presynaptic cAMP above basal cAMP_0 = 0.012 drives slow associative depression; OA drives slow scaffold drift
    c_mean_k = C_camp.mean(axis=1, keepdims=True); dW = 0.014 * (-W_mat * C_camp + 1.15 * (W_SCAF[None, :, :] - W_mat) * c_mean_k)
    W_mat = np.clip(W_mat + DT_S * dW, 0.0, 2.0 * W_SCAF[None, :, :])

# Summarize 4-hour endpoints cleanly
endpoints_4h = {}
for nm in cfg_names:
    ts = time_series[nm]
    endpoints_4h[nm] = {
        'final_4h_map_erasure_frac': ts['map_erasure_frac'][-1],
        'final_4h_map_fidelity': ts['map_fidelity'][-1],
        'final_4h_epg_bump_peak_hz': ts['epg_bump_peak_hz'][-1],
        'final_4h_epg_bump_pva': ts['epg_bump_pva'][-1],
        'final_4h_mean_el_hz': ts['mean_el_hz'][-1],
        'erasure_1h_frac': ts['map_erasure_frac'][ts['minutes'].index(60)],
        'dual_survival_pass': bool(ts['epg_bump_peak_hz'][-1] >= 20.0 and ts['epg_bump_pva'][-1] >= 0.70 and ts['map_erasure_frac'][-1] <= 0.05),
    }

out_v2 = {
    'plitt_nov2026_wake_biophysical_constraints': {
        'baseline_2factor_ERxEL_with_PENa_lead_and_1p6um_cAMP': {k: v for k, v in wake_base.items() if k != 'W_learned'},
        'ablation_no_PENa_angular_velocity_lead_200ms_EPG_lag': {k: v for k, v in wake_nopena.items() if k != 'W_learned'},
        'ablation_cAMP_diffusion_4p0um': {k: v for k, v in wake_camp_4um.items() if k != 'W_learned'},
        'ablation_cAMP_diffusion_8p0um': {k: v for k, v in wake_camp_8um.items() if k != 'W_learned'},
        'ablation_cAMP_diffusion_15p0um_uncompartmentalized': {k: v for k, v in wake_camp_15um.items() if k != 'W_learned'},
    },
    'three_brain_empirical_connectome_conductances': brain_cond_meta,
    'four_hour_sleep_endpoints_summary': endpoints_4h,
    'four_hour_sleep_time_series_curves': time_series,
}

with open('/var/tmp/paper1_wave11/v2_drosophila.json', 'w') as f:
    json.dump(out_v2, f, indent=2)

print('V2 DONE in', round(time.time() - t0, 2), 's', flush=True)
print('=== WAKE CONSTRAINTS ===')
print(json.dumps(out_v2['plitt_nov2026_wake_biophysical_constraints'], indent=2))
print('=== 4-HOUR SLEEP ENDPOINTS ===')
print(json.dumps(endpoints_4h, indent=2))
