import json, os, time
import numpy as np

t0 = time.time()
v1 = json.load(open('/var/tmp/paper1_wave11/v1_celegans.json'))
v2 = json.load(open('/var/tmp/paper1_wave11/v2_drosophila.json'))
v3 = json.load(open('/var/tmp/paper1_wave11/v3_allen_orthologs.json'))
v4 = json.load(open('/var/tmp/paper1_wave11/v4_tamas_larkum.json'))

# Clarify mouse_abc_n_clusters in v3 per_subclass_46gene_correlations
for sc, d in v3['per_subclass_46gene_correlations'].items():
    if 'mouse_abc_n_cells' in d:
        d['mouse_abc_n_clusters'] = d.pop('mouse_abc_n_cells')

# Update dual_survival_pass in v2 to physiological >= 50% of unshunted EPG peak (>= 16.0 Hz of 31.99 Hz, PVA >= 0.70, erasure <= 0.05)
for nm, ep in v2['four_hour_sleep_endpoints_summary'].items():
    ep['dual_survival_pass_50pct_bump_5pct_erasure'] = bool(
        ep['final_4h_epg_bump_peak_hz'] >= 16.0
        and ep['final_4h_epg_bump_pva'] >= 0.70
        and ep['final_4h_map_erasure_frac'] <= 0.05
    )

master = {
    'metadata': {
        'project': 'AlpLab Connectome Laws — Paper 1 Wave 11 Live Biological Revision',
        'date': '2026-12-06',
        'execution_host': 'alp-bulut (/home/alp/dunyalab/.venv/bin/python)',
        'kural3_currency_symbol_count': 0,
        'sources': {
            'celegans_wormneuroatlas': 'https://github.com/francescorandi/wormneuroatlas (Randi et al. Nature 2023; CeNGEN thresholds 1..4; Witvliet 2020/2021; Bentley 2016; Beets et al. PNAS/Cell Rep 2023)',
            'celegans_dag2023_5ht': 'https://zenodo.org/records/19414639 & https://zenodo.org/records/7830052 (Dag et al. Cell 2023 whole-brain WT NeuroPAL + 5-HTR GFP atlas)',
            'celegans_atanas2023_states': 'https://zenodo.org/records/19388374 & https://doi.org/10.5281/zenodo.8150515 (Atanas & Kim et al. Cell 2023 whole-brain WT NeuroPAL)',
            'drosophila_plitt2026_3brain': 'https://www.biorxiv.org/content/10.64898/2025.12.11.693783v2.full (Plitt et al. Nov 2026) + FlyWire v783 + MaleCNS v0.9 + BANC v888',
            'human_mouse_allen_atlases': 'Allen ABC WMB-10X (Yao et al. Nature 2023) + SEA-AD Human MTG (precomputed_stats.20231120.sea_ad.MTG.h5) + Allen Human M1 10x (Bakken et al. Nature 2021)',
            'mammalian_v1_tamas_larkum_microns': 'Allen MICrONS v1412 3D skeletons + Sorensen/Gouwens Patch-seq + Schulz & Larkum 2021 (28.7 mV/2x) + Ozsvar & Tamas 2021 (r_bouton 1.5-2.5 um) + Aime et al. Science 2022 REM CMT->VIP/PV',
        },
    },
    'validation_1_celegans_pleiotropy_and_wildtype_acute_controls': v1,
    'validation_2_drosophila_plitt2026_2factor_16wedge_3brain_sleep': v2,
    'validation_3_human_neocortex_vs_mouse_abc_46gene_ortholog_matrix': v3,
    'validation_4_tamas_larkum_calibrated_mouse_v1_wake_nrem_rem_phase_surface': v4,
}

out_path = '/home/alp/workspace/alplab-connectome-laws/pipelines/wave11_results/paper1_expanded_empirical.json'
os.makedirs(os.path.dirname(out_path), exist_ok=True)
txt = json.dumps(master, indent=2)
assert chr(36) not in txt, 'KURAL-3 violation detected!'
with open(out_path, 'w') as f:
    f.write(txt)

print('SAVED:', out_path, 'BYTES:', len(txt), 'CHR36_COUNT:', txt.count(chr(36)))
print('=== V3 LAMP5 AUDIT ===')
print(json.dumps(v3['focal_biological_conservation_and_divergence_audit']['conserved_LAMP5_neurogliaform_GABBR1_GABBR2_low_ADORA1'], indent=2))
print('=== V3 HCN1 & HTR3A SUMMARY ===')
print('HCN1:', json.dumps(v3['focal_biological_conservation_and_divergence_audit']['divergent_or_broken_genes_exact_profiles']['HCN1'], indent=2))
print('=== V4 OSVAR-TAMAS r_bouton BY SUBCLASS ===')
print(json.dumps(v4['biophysical_constants_reference']['Ozsvar_Tamas_r_bouton_by_subclass_in_NREM'], indent=2))
