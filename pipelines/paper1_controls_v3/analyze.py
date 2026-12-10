"""Step 2: ER5 -> EL versus ER5 -> EPG, with baselines, in four Drosophila connectomes.

Reads the compact extracts written by extract.py (edges_<ds>.parquet, nodes_<ds>.parquet) and writes
results.json and arrays.npz next to this script. All statistics are computed here; nothing is typed by hand.

Usage: python -I analyze.py [extract_dir]
"""
import json, os, sys, re
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'extracts')
DATASETS = ['hemibrain', 'flywire', 'malecns', 'banc']
THRESHOLDS = [1, 3, 5, 10]
COLUMNAR = ['EL', 'EPG', 'EPGt', 'PEG', 'PEN_a', 'PEN_b']
NBOOT = 10000
rng = np.random.default_rng(20261210)


def is_er(t): return bool(re.match(r'^ER\d[a-z]?$', t))
def is_exr(t): return bool(re.match(r'^ExR\d$', t))


def boot_ratio(x, y, f=np.mean):
    """Bootstrap CI for f(x)/f(y), resampling cells of each group independently."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    bx = f(x[rng.integers(0, len(x), (NBOOT, len(x)))], axis=1)
    by = f(y[rng.integers(0, len(y), (NBOOT, len(y)))], axis=1)
    ok = by > 0
    r = bx[ok] / by[ok]
    lo, hi = np.percentile(r, [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
    return {'ratio': float(f(x) / f(y)) if f(y) > 0 else None, 'ci95': [float(lo), float(hi)] if ok.any() else None, 'n_boot_zero_denominator': int((~ok).sum())}


def boot_mean(x):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {'mean': float(x.mean()), 'ci95': [float(lo), float(hi)]}


def mwu(x, y):
    """One-sided Mann-Whitney (x > y) with the common-language effect size P(x > y) + 0.5 P(x = y)."""
    u, p = stats.mannwhitneyu(x, y, alternative='greater')
    return {'p': float(p), 'auc': float(u / (len(x) * len(y)))}


def compare(nodes, P, tot_in, src_ids, el, epg, thr, denom=None):
    """Per-target and per-source comparison for one source set and one synapse threshold."""
    denom = tot_in if denom is None else denom
    Q = P[(P.w >= thr) & P.pre.isin(src_ids)]
    c = Q.groupby('post').w.sum()
    c_el = c.reindex(el).fillna(0).to_numpy(); c_epg = c.reindex(epg).fillna(0).to_numpy()
    d_el = denom.reindex(el).fillna(0).to_numpy(); d_epg = denom.reindex(epg).fillna(0).to_numpy()
    s_el = np.divide(c_el, d_el, out=np.zeros_like(c_el, float), where=d_el > 0)
    s_epg = np.divide(c_epg, d_epg, out=np.zeros_like(c_epg, float), where=d_epg > 0)
    out = {
        'threshold': thr, 'n_src': int(len(src_ids)), 'n_EL': int(len(el)), 'n_EPG': int(len(epg)),
        'syn_to_EL_total': int(c_el.sum()), 'syn_to_EPG_total': int(c_epg.sum()),
        'syn_per_EL_cell_mean': float(c_el.mean()), 'syn_per_EPG_cell_mean': float(c_epg.mean()),
        'syn_per_EL_cell_median': float(np.median(c_el)), 'syn_per_EPG_cell_median': float(np.median(c_epg)),
        'n_EL_cells_with_input': int((c_el > 0).sum()), 'n_EPG_cells_with_input': int((c_epg > 0).sum()),
        'per_target_synapse_ratio': boot_ratio(c_el, c_epg),
        'share_EL_mean': float(s_el.mean()), 'share_EPG_mean': float(s_epg.mean()),
        'share_EL_pooled': float(c_el.sum() / d_el.sum()), 'share_EPG_pooled': float(c_epg.sum() / d_epg.sum()),
        'share_ratio_of_means': boot_ratio(s_el, s_epg),
        'share_ratio_pooled': float((c_el.sum() / d_el.sum()) / (c_epg.sum() / d_epg.sum())) if c_epg.sum() > 0 else None,
        'share_mwu_EL_gt_EPG': mwu(s_el, s_epg),
        'count_mwu_EL_gt_EPG': mwu(c_el, c_epg),
    }
    # one value per source cell: mean synapses per EL cell versus mean synapses per EPG cell
    a = Q[Q.post.isin(el)].groupby('pre').w.sum().reindex(src_ids).fillna(0).to_numpy() / len(el)
    b = Q[Q.post.isin(epg)].groupby('pre').w.sum().reindex(src_ids).fillna(0).to_numpy() / len(epg)
    diff = a - b
    out['per_source_cell'] = {
        'n': int(len(src_ids)), 'n_prefer_EL': int((diff > 0).sum()), 'n_prefer_EPG': int((diff < 0).sum()), 'n_tie': int((diff == 0).sum()),
        'wilcoxon_p_EL_gt_EPG': float(stats.wilcoxon(diff[diff != 0], alternative='greater').pvalue) if (diff != 0).sum() >= 6 else None,
        'median_per_cell_ratio': float(np.median(a[b > 0] / b[b > 0])) if (b > 0).any() else None,
        'n_cells_with_zero_EPG': int((b == 0).sum()),
    }
    return out, {'c_el': c_el, 'c_epg': c_epg, 's_el': s_el, 's_epg': s_epg, 'src_a': a, 'src_b': b}


def run(ds, arrays):
    nodes = pd.read_parquet(os.path.join(SRC, f'nodes_{ds}.parquet'))
    edges = pd.read_parquet(os.path.join(SRC, f'edges_{ds}.parquet'))
    typ = dict(zip(nodes.id, nodes.type))
    has_roi = ds in ('flywire', 'hemibrain')
    if ds == 'hemibrain':
        P = edges[edges.roi == '*'][['pre', 'post', 'w']].copy()
        PEB = edges[edges.roi == 'EB'][['pre', 'post', 'w']].copy()
    elif ds == 'flywire':
        P = edges.groupby(['pre', 'post'], as_index=False).w.sum()
        PEB = edges[edges.roi == 'EB'].groupby(['pre', 'post'], as_index=False).w.sum()
    else:
        P = edges[['pre', 'post', 'w']].copy(); PEB = None
    for D in ([P, PEB] if has_roi else [P]):
        D['tpre'] = D.pre.map(typ).fillna(''); D['tpost'] = D.post.map(typ).fillna('')
    tot_in = P.groupby('post').w.sum(); tot_out = P.groupby('pre').w.sum()
    ids = lambda t, col='type': nodes.loc[nodes[col] == t, 'id'].to_numpy()
    er5, el, epg = ids('ER5'), ids('EL'), ids('EPG')
    S_types = sorted({t for t in nodes.type.unique() if is_er(t) or is_exr(t)}) + COLUMNAR
    n_by_type = nodes[nodes.type.isin(S_types)].groupby('type').size().to_dict()
    R = {'dataset': ds, 'n_cells': {t: int(n_by_type.get(t, 0)) for t in S_types}}
    R['labels'] = {}
    for t in ['ER5', 'EL', 'EPG']:
        sub = nodes[nodes.type == t]
        R['labels'][t] = {'n': int(len(sub)), 'side': sub.side.value_counts().to_dict(), 'raw_types': sub.type_raw.value_counts().to_dict(),
                          'alt_label_types': sub.alt_type.value_counts().to_dict(), 'n_with_this_alt_label_total': int((nodes.alt == t).sum()),
                          'nt_predicted': sub.nt_pred.value_counts().to_dict(), 'nt_known_or_verified': sub.nt_known.value_counts().to_dict(),
                          'nt_known_source': sub.nt_known_source.value_counts().to_dict(),
                          'total_input_synapses_mean': float(tot_in.reindex(sub.id).fillna(0).mean()),
                          'total_output_synapses_mean': float(tot_out.reindex(sub.id).fillna(0).mean())}
    # ---- main comparison, by threshold
    R['main'] = {}
    for thr in THRESHOLDS:
        res, arr = compare(nodes, P, tot_in, er5, el, epg, thr)
        R['main'][f'thr{thr}'] = res
        if thr == 1:
            for k, v in arr.items(): arrays[f'{ds}__{k}'] = v
    # ---- hemispheres (soma side of ER5; soma side of targets)
    R['by_side'] = {}
    side = dict(zip(nodes.id, nodes.side))
    for sd in ['L', 'R']:
        src = np.array([i for i in er5 if side.get(i) == sd])
        if len(src) >= 3:
            R['by_side'][f'ER5_{sd}'] = compare(nodes, P, tot_in, src, el, epg, 1)[0]
        tel = np.array([i for i in el if side.get(i) == sd]); tep = np.array([i for i in epg if side.get(i) == sd])
        if len(tel) >= 3 and len(tep) >= 3:
            R['by_side'][f'targets_{sd}'] = compare(nodes, P, tot_in, er5, tel, tep, 1)[0]
    # ---- alternative cell-type labels (a second typing source carried in the same annotation table)
    if (nodes.alt != '').any():
        a5, ael, aepg = ids('ER5', 'alt'), ids('EL', 'alt'), ids('EPG', 'alt')
        if len(a5) and len(ael) and len(aepg):
            r = compare(nodes, P, tot_in, a5, ael, aepg, 1)[0]
            r['n_label_disagreements'] = {t: int(((nodes.type == t) != (nodes.alt == t)).sum()) for t in ['ER5', 'EL', 'EPG']}
            R['alt_labels'] = r
    # ---- EB-restricted version (both the ER5 synapses and the target's total input counted inside EB only)
    if has_roi:
        eb_in = PEB.groupby('post').w.sum()
        res, arr = compare(nodes, PEB, eb_in, er5, el, epg, 1)
        res['EB_fraction_of_total_input'] = {'EL': float(eb_in.reindex(el).fillna(0).sum() / tot_in.reindex(el).sum()),
                                             'EPG': float(eb_in.reindex(epg).fillna(0).sum() / tot_in.reindex(epg).sum())}
        res['ER5_fraction_of_output_inside_EB'] = float(PEB[PEB.pre.isin(er5)].w.sum() / tot_out.reindex(er5).sum())
        R['eb_restricted'] = res
        arrays[f'{ds}__eb_s_el'] = arr['s_el']; arrays[f'{ds}__eb_s_epg'] = arr['s_epg']
    # ---- type-by-type matrices: sources = ring + ExR + columnar; targets = columnar + ring
    src_types = [t for t in S_types]
    tgt_types = COLUMNAR + [t for t in S_types if is_er(t)] + [t for t in S_types if is_exr(t)]
    T = P[P.tpre.isin(S_types) & P.tpost.isin(S_types)].groupby(['tpre', 'tpost']).w.sum().unstack(fill_value=0).reindex(index=src_types, columns=tgt_types, fill_value=0)
    tin = nodes[nodes.type.isin(S_types)].assign(ti=lambda d: d.id.map(tot_in).fillna(0)).groupby('type').ti.sum().reindex(tgt_types)
    ncell = pd.Series(n_by_type).reindex(tgt_types)
    share = T / tin.to_numpy()[None, :]
    R['matrix'] = {'sources': src_types, 'targets': tgt_types, 'synapses': T.to_numpy().tolist(),
                   'pooled_input_share': share.to_numpy().tolist(), 'synapses_per_target_cell': (T / ncell.to_numpy()[None, :]).to_numpy().tolist()}
    # ---- per ring type: preference for EL over EPG, and observed/expected under two proportional nulls
    ER = [t for t in S_types if is_er(t)]
    ring_to = T.loc[ER]                                   # ring-type -> target-type synapse counts
    # null A ("ring-proportional"): a ring type's synapses onto the EB columnar types are spread over them in
    # proportion to the input each columnar type receives from ALL ring neurons together.
    col_from_ring = ring_to[COLUMNAR].sum(axis=0)
    nullA = {}
    for t in ER:
        out_t = ring_to.loc[t, COLUMNAR].sum()
        exp = out_t * col_from_ring / col_from_ring.sum()
        nullA[t] = {c: (float(ring_to.loc[t, c] / exp[c]) if exp[c] > 0 and out_t > 0 else None) for c in COLUMNAR}
        nullA[t]['synapses_onto_columnar'] = int(out_t)
    R['null_ring_proportional_obs_over_exp'] = nullA
    pref = {}
    for t in ER + [x for x in S_types if is_exr(x)]:
        s_el = share.loc[t, 'EL']; s_epg = share.loc[t, 'EPG']
        pref[t] = {'n_cells': int(n_by_type.get(t, 0)), 'syn_to_EL': int(T.loc[t, 'EL']), 'syn_to_EPG': int(T.loc[t, 'EPG']),
                   'share_of_EL_input': float(s_el), 'share_of_EPG_input': float(s_epg),
                   'share_ratio_EL_over_EPG': float(s_el / s_epg) if s_epg > 0 else None,
                   'per_target_synapse_ratio': float((T.loc[t, 'EL'] / len(el)) / (T.loc[t, 'EPG'] / len(epg))) if T.loc[t, 'EPG'] > 0 else None,
                   'fraction_of_own_output_to_EL': float(T.loc[t, 'EL'] / tot_out.reindex(ids(t)).sum()),
                   'fraction_of_own_output_to_EPG': float(T.loc[t, 'EPG'] / tot_out.reindex(ids(t)).sum())}
    R['ring_type_preference'] = pref
    allring_el = float(ring_to['EL'].sum() / tin['EL']); allring_epg = float(ring_to['EPG'].sum() / tin['EPG'])
    R['all_ring_neurons'] = {'share_of_EL_input': allring_el, 'share_of_EPG_input': allring_epg, 'share_ratio_EL_over_EPG': allring_el / allring_epg,
                             'ER5_fraction_of_ring_input_to_EL': float(ring_to.loc['ER5', 'EL'] / ring_to['EL'].sum()),
                             'ER5_fraction_of_ring_input_to_EPG': float(ring_to.loc['ER5', 'EPG'] / ring_to['EPG'].sum())}
    # cell-level version of the ring-normalised measure: ER5 synapses / all ring-neuron synapses onto the cell
    ring_ids = nodes.loc[nodes.type.isin(ER), 'id'].to_numpy()
    ring_in = P[P.pre.isin(ring_ids)].groupby('post').w.sum()
    res, arr = compare(nodes, P, tot_in, er5, el, epg, 1, denom=ring_in)
    R['ER5_fraction_of_ring_input_per_cell'] = {k: res[k] for k in ['share_EL_mean', 'share_EPG_mean', 'share_EL_pooled', 'share_EPG_pooled', 'share_ratio_of_means', 'share_ratio_pooled', 'share_mwu_EL_gt_EPG']}
    arrays[f'{ds}__ringfrac_el'] = arr['s_el']; arrays[f'{ds}__ringfrac_epg'] = arr['s_epg']
    # ---- null B (EB opportunity): ER5's EB synapses onto ring+columnar neurons spread in proportion to each cell's total EB input
    if has_roi:
        S_ids = nodes.loc[nodes.type.isin(S_types), 'id'].to_numpy()
        eb_in_S = eb_in.reindex(S_ids).fillna(0)
        tS = pd.Series(S_ids).map(typ).to_numpy()
        nullB = {}
        for t in ER:
            o = PEB[PEB.pre.isin(ids(t)) & PEB.post.isin(S_ids)]
            o_tot = o.w.sum(); row = {}
            for c in ['EL', 'EPG', 'EPGt', 'PEG', 'PEN_a', 'PEN_b', t]:
                exp = o_tot * eb_in_S[tS == c].sum() / eb_in_S.sum()
                obs = o[o.tpost == c].w.sum()
                row[c if c != t else 'same_type'] = float(obs / exp) if exp > 0 else None
            row['EB_synapses_onto_ring_and_columnar'] = int(o_tot)
            nullB[t] = row
        R['null_EB_opportunity_obs_over_exp'] = nullB
        # permutation version for ER5: P(EL obs/exp >= observed) under multinomial reallocation
        o = PEB[PEB.pre.isin(er5) & PEB.post.isin(S_ids)]
        pvec = (eb_in_S / eb_in_S.sum()).to_numpy()
        draws = rng.multinomial(int(o.w.sum()), pvec, size=2000)
        sim_el = draws[:, tS == 'EL'].sum(axis=1); sim_epg = draws[:, tS == 'EPG'].sum(axis=1)
        obs_el = o[o.tpost == 'EL'].w.sum(); obs_epg = o[o.tpost == 'EPG'].w.sum()
        R['null_EB_opportunity_ER5_multinomial'] = {'obs_EL': int(obs_el), 'null_EL_mean': float(sim_el.mean()), 'null_EL_max': int(sim_el.max()),
                                                    'obs_EPG': int(obs_epg), 'null_EPG_mean': float(sim_epg.mean()), 'null_EPG_min': int(sim_epg.min()), 'n_draws': 2000}
    # ---- composition of EL and EPG input by presynaptic type (all types, not only EB types)
    comp = {}
    for name, cells in [('EL', el), ('EPG', epg)]:
        q = P[P.post.isin(cells)]
        g = (q.groupby('tpre').w.sum() / q.w.sum()).sort_values(ascending=False)
        comp[name] = {'total_input_synapses': int(q.w.sum()), 'top': [[(k if k else '(untyped)'), float(v)] for k, v in g.head(15).items()],
                      'from_all_ER_types': float(q[q.tpre.map(is_er)].w.sum() / q.w.sum()), 'from_ER5': float(q[q.tpre == 'ER5'].w.sum() / q.w.sum())}
    R['input_composition'] = comp
    # ---- ER5 output budget and ER5 input from EL / EPG
    q = P[P.pre.isin(er5)]
    g = (q.groupby('tpost').w.sum() / q.w.sum()).sort_values(ascending=False)
    qi = P[P.post.isin(er5)]
    R['ER5_output_budget'] = {'total_output_synapses': int(q.w.sum()), 'top': [[(k if k else '(untyped)'), float(v)] for k, v in g.head(12).items()],
                              'to_EL': float(g.get('EL', 0)), 'to_EPG': float(g.get('EPG', 0)), 'to_ER5': float(g.get('ER5', 0)),
                              'to_other_ER': float(sum(v for k, v in g.items() if is_er(k) and k != 'ER5')),
                              'to_ExR': float(sum(v for k, v in g.items() if is_exr(k)))}
    R['ER5_input_from'] = {'total_input_synapses': int(qi.w.sum()), 'EL': float(qi[qi.tpre == 'EL'].w.sum() / qi.w.sum()), 'EPG': float(qi[qi.tpre == 'EPG'].w.sum() / qi.w.sum()),
                           'syn_from_EL': int(qi[qi.tpre == 'EL'].w.sum()), 'syn_from_EPG': int(qi[qi.tpre == 'EPG'].w.sum())}
    return R


def main():
    arrays = {}; out = {'datasets': {}, 'extract_info': {}}
    for ds in DATASETS:
        out['datasets'][ds] = run(ds, arrays)
        out['extract_info'][ds] = json.load(open(os.path.join(SRC, f'extract_{ds}.json')))
    # across-brain summary: the brain is the unit of replication
    D = out['datasets']
    def col(f): return [f(D[d]) for d in DATASETS]
    summ = {}
    for key, f in [('share_ratio_of_means', lambda r: r['main']['thr1']['share_ratio_of_means']['ratio']),
                   ('per_target_synapse_ratio', lambda r: r['main']['thr1']['per_target_synapse_ratio']['ratio']),
                   ('ER5_ring_fraction_ratio', lambda r: r['ER5_fraction_of_ring_input_per_cell']['share_ratio_pooled']),
                   ('all_ring_share_ratio', lambda r: r['all_ring_neurons']['share_ratio_EL_over_EPG'])]:
        v = np.array(col(f), float)
        summ[key] = {'values': dict(zip(DATASETS, v.tolist())), 'min': float(v.min()), 'max': float(v.max()), 'geometric_mean': float(np.exp(np.log(v).mean()))}
    out['across_brains'] = summ
    out['settings'] = {'thresholds': THRESHOLDS, 'n_bootstrap': NBOOT, 'seed': 20261210}
    json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(HERE, 'arrays.npz'), **arrays)
    for ds in DATASETS:
        r = D[ds]; m = r['main']['thr1']
        print(ds, 'n', m['n_src'], m['n_EL'], m['n_EPG'], 'syn', m['syn_to_EL_total'], m['syn_to_EPG_total'],
              'ratio/target %.1f' % m['per_target_synapse_ratio']['ratio'], 'share %.4f %.4f ratio %.1f' % (m['share_EL_mean'], m['share_EPG_mean'], m['share_ratio_of_means']['ratio']),
              'ringfrac ratio %.2f' % r['ER5_fraction_of_ring_input_per_cell']['share_ratio_pooled'], 'allring ratio %.2f' % r['all_ring_neurons']['share_ratio_EL_over_EPG'])


if __name__ == '__main__':
    main()
