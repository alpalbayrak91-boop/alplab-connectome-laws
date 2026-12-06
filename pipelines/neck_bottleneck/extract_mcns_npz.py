import os, time, numpy as np, pandas as pd
import pyarrow.compute as pc, pyarrow.feather as feather
t0 = time.time()
D = '/var/tmp/frontier_pilot_wave10_data'
ann_m = pd.read_feather(os.path.join(D, 'mcns_v09_annot.feather'), columns=['bodyId'])
b_ids_m = ann_m['bodyId'].to_numpy().astype(np.int64)
order_m = np.argsort(b_ids_m); b_sorted_m = b_ids_m[order_m]; NM = len(b_ids_m)
wt_tbl = feather.read_table(os.path.join(D, 'mcns_v09_weights.feather'), memory_map=True)
grp = wt_tbl.group_by('body_post').aggregate([('weight', 'sum')])
post_g = grp['body_post'].to_numpy().astype(np.int64)
sum_g = grp['weight_sum'].to_numpy().astype(np.float64)
ig = np.searchsorted(b_sorted_m, post_g)
vg = (ig < NM) & (b_sorted_m[np.minimum(ig, NM-1)] == post_g)
d_in = np.zeros(NM, dtype=np.float64)
d_in[order_m[ig[vg]]] = sum_g[vg]
wt_sub = wt_tbl.filter(pc.greater_equal(wt_tbl['weight'], 5))
pre_m = wt_sub['body_pre'].to_numpy().astype(np.int64)
post_m = wt_sub['body_post'].to_numpy().astype(np.int64)
w_m = wt_sub['weight'].to_numpy().astype(np.int32)
ipre = np.searchsorted(b_sorted_m, pre_m)
ipost = np.searchsorted(b_sorted_m, post_m)
valid = (ipre < NM) & (ipost < NM) & (b_sorted_m[np.minimum(ipre, NM-1)] == pre_m) & (b_sorted_m[np.minimum(ipost, NM-1)] == post_m)
u = order_m[ipre[valid]].astype(np.int32)
v = order_m[ipost[valid]].astype(np.int32)
w = w_m[valid]
tmp = os.path.join(D, 'mcns_syn5_fast.tmp.npz')
np.savez(tmp, u=u, v=v, w=w, d_in=d_in)
os.replace(tmp, os.path.join(D, 'mcns_syn5_fast.npz'))
print(f'SAVED mcns_syn5_fast.npz ({len(w)} edges) in {time.time()-t0:.2f}s', flush=True)
