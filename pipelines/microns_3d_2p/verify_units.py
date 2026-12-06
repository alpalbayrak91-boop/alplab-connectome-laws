import io, zipfile, pickle, requests, numpy as np, pandas as pd
from scipy import stats
DATA_DIR = '/var/tmp/microns_2p_lab/data'
url = 'https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/foundation_model/foundational_model_weights_and_metadata_v1.zip'
r = requests.get(url, timeout=60)
with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
    fm_units = pd.read_csv(zf.open('units.csv'))
fm_units.to_parquet(f'{DATA_DIR}/fm_units.parquet', index=False)
dt_perf = pd.read_csv(f'{DATA_DIR}/dt_v2_perf_units.csv')
all_same = True
for (s, sc), g_dt in dt_perf.groupby(['session', 'scan_idx']):
    g_fm = fm_units[(fm_units['session']==s) & (fm_units['scan_idx']==sc)]
    same = np.array_equal(g_dt['unit_id'].values, g_fm['unit_id'].values)
    if not same:
        all_same = False
        print(f'MISMATCH ({s},{sc}): dt[:5]={g_dt["unit_id"].values[:5]} vs fm[:5]={g_fm["unit_id"].values[:5]}')
print('ALL 13 SCANS EXACT_UNIT_ORDER:', all_same)

with open(f'{DATA_DIR}/live_2p_oracle_traces.pkl', 'rb') as f:
    tr = pickle.load(f)
nd = pd.read_pickle(f'{DATA_DIR}/node_data_v1.pkl')
nd47 = nd[(nd['scan_session']==4) & (nd['scan_idx']==7)].head(30)
sc47 = tr['scans'][(4,7)]
uid_to_pos = {int(u): i for i, u in enumerate(sc47['unit_ids'])}
corrs_iv = []
for _, row in nd47.iterrows():
    uid = int(row['unit_id'])
    pos = uid_to_pos[uid]
    # Check 120 bins: is it 6 videos x 20 bins, or 1 video of 120 frames, or burnin?
    cat20 = np.concatenate([sc47['videos'][f'video{v}'][:,:,pos].mean(axis=0).reshape(20, 15).mean(axis=1) for v in range(6)])
    r_iv, _ = stats.pearsonr(cat20, row['in_vivo_mean_resp'])
    corrs_iv.append(r_iv)
print('r with in_vivo_mean_resp (6x20):', np.median(corrs_iv), corrs_iv[:5])
print('DONE VERIFY')
