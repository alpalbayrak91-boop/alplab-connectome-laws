#!/usr/bin/env python3
"""Compute version 4.1 statistics for Paper 1 (ER5 -> EL vs EPG) from v3 extracts.

Recomputes from pipelines/paper1_controls_v3/extracts/:
  - Per-brain ER5, EL, EPG counts, mean shares, share ratios, AUCs, ER5 preferring EL
  - One-way (target-only) 95% bootstrap CIs (20,000 resamples, seed 20261220)
  - Two-way dyadic bootstrap 95% CIs (resampling ER5 AND target EL/EPG cells simultaneously)
  - Per-brain EPG cells with zero ER5 input
  - Brain-level (n=4) descriptive geometric mean, log-scale SD, 95% t_3 interval,
    and exact sign-flip test floor (one-sided p = 1/16 = 0.0625)
  - Exploratory t_3 vs H0 ratio=1, 2, 5 (explicitly marked descriptive, normal-theory)

Outputs v4_1_stats.json and numbers_v4_1.tex in the same directory.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXTRACTS = REPO / "pipelines" / "paper1_controls_v3" / "extracts"
N_BOOT = 20000
SEED = 20261220


def bootstrap_oneway_ratio(e5_el, tot_el, e5_epg, tot_epg, rng, n_boot=N_BOOT):
    sh_el = e5_el / tot_el
    sh_epg = e5_epg / tot_epg
    n_el, n_epg = sh_el.size, sh_epg.size
    ratios = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx_el = rng.integers(0, n_el, size=(m, n_el))
        idx_epg = rng.integers(0, n_epg, size=(m, n_epg))
        ratios[start:start + m] = sh_el[idx_el].mean(axis=1) / sh_epg[idx_epg].mean(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_twoway_ratio(mat_el, tot_el, mat_epg, tot_epg, rng, n_boot=N_BOOT):
    """Simultaneously resample ER5 presynaptic cells (rows) and EL/EPG target cells (cols)."""
    n_er, n_el = mat_el.shape
    _, n_epg = mat_epg.shape
    # Weighted contribution matrix: row r, col c = synapses(ER5_r -> target_c) / total_input(target_c)
    s_el = mat_el / tot_el[None, :]
    s_epg = mat_epg / tot_epg[None, :]
    ratios = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        # Draw multinomial weights for ER5 rows and target columns (equivalent to resampling with replacement)
        w_er = rng.multinomial(n_er, np.full(n_er, 1.0 / n_er), size=m).astype(np.float64)  # (m, n_er)
        w_el = rng.multinomial(n_el, np.full(n_el, 1.0 / n_el), size=m).astype(np.float64)  # (m, n_el)
        w_epg = rng.multinomial(n_epg, np.full(n_epg, 1.0 / n_epg), size=m).astype(np.float64)  # (m, n_epg)
        num = np.einsum("mi,ij,mj->m", w_er, s_el, w_el) / n_el
        den = np.einsum("mi,ij,mj->m", w_er, s_epg, w_epg) / n_epg
        ratios[start:start + m] = np.where(den > 0, num / den, np.nan)
    valid = ratios[np.isfinite(ratios)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return float(lo), float(hi), int(ratios.size - valid.size)


def main():
    rng = np.random.default_rng(SEED)
    datasets = [("hemibrain", "hb"), ("flywire", "fw"), ("malecns", "mc"), ("banc", "ba")]
    per_ds = {}
    log_ratios = []
    tot_pref, tot_er = 0, 0

    for ds, ab in datasets:
        nd = pd.read_parquet(EXTRACTS / f"nodes_{ds}.parquet")
        ed = pd.read_parquet(EXTRACTS / f"edges_{ds}.parquet")
        if ds == "hemibrain":
            ed = ed[ed.roi == "*"]
        ed = ed[ed.pre != ed.post]
        ed_agg = ed.groupby(["pre", "post"], as_index=False)["w"].sum()
        tot_in = ed_agg.groupby("post")["w"].sum()

        er5 = sorted(nd.loc[nd.type == "ER5", "id"].tolist())
        el = sorted(nd.loc[nd.type == "EL", "id"].tolist())
        epg = sorted(nd.loc[nd.type == "EPG", "id"].tolist())

        er_idx = {u: i for i, u in enumerate(er5)}
        el_idx = {v: j for j, v in enumerate(el)}
        epg_idx = {v: j for j, v in enumerate(epg)}

        mat_el = np.zeros((len(er5), len(el)), dtype=np.float64)
        mat_epg = np.zeros((len(er5), len(epg)), dtype=np.float64)
        e5_ed = ed_agg[ed_agg.pre.isin(er_idx)]
        for p, q, w in e5_ed[["pre", "post", "w"]].itertuples(index=False):
            i = er_idx[p]
            if q in el_idx:
                mat_el[i, el_idx[q]] += w
            elif q in epg_idx:
                mat_epg[i, epg_idx[q]] += w

        tot_el = np.array([float(tot_in[v]) for v in el], dtype=np.float64)
        tot_epg = np.array([float(tot_in[v]) for v in epg], dtype=np.float64)
        e5_el = mat_el.sum(axis=0)
        e5_epg = mat_epg.sum(axis=0)
        sh_el = e5_el / tot_el
        sh_epg = e5_epg / tot_epg
        ratio = float(sh_el.mean() / sh_epg.mean())

        one_lo, one_hi = bootstrap_oneway_ratio(e5_el, tot_el, e5_epg, tot_epg, rng)
        two_lo, two_hi, n_zero_den = bootstrap_twoway_ratio(mat_el, tot_el, mat_epg, tot_epg, rng)

        auc = float(stats.mannwhitneyu(sh_el, sh_epg, alternative="two-sided").statistic / (len(el) * len(epg)))
        p_mw_one = float(stats.mannwhitneyu(sh_el, sh_epg, alternative="greater").pvalue)
        epg_zero = int((e5_epg == 0).sum())
        el_zero = int((e5_el == 0).sum())
        er_pref = int((mat_el.mean(axis=1) > mat_epg.mean(axis=1)).sum())
        tot_pref += er_pref
        tot_er += len(er5)
        log_ratios.append(math.log(ratio))

        per_ds[ds] = {
            "abbrev": ab,
            "n_ER5": len(er5),
            "n_EL": len(el),
            "n_EPG": len(epg),
            "syn_EL": int(e5_el.sum()),
            "syn_EPG": int(e5_epg.sum()),
            "share_EL_pct": float(100.0 * sh_el.mean()),
            "share_EPG_pct": float(100.0 * sh_epg.mean()),
            "share_ratio": ratio,
            "ci_oneway_95": [one_lo, one_hi],
            "ci_twoway_95": [two_lo, two_hi],
            "twoway_zero_den_draws": n_zero_den,
            "auc": auc,
            "p_mw_onesided": p_mw_one,
            "epg_zero_er5_count": epg_zero,
            "el_zero_er5_count": el_zero,
            "er5_preferring_el": er_pref,
        }

    lr = np.array(log_ratios, dtype=np.float64)
    n_brains = int(lr.size)
    gm = float(math.exp(lr.mean()))
    sd_log = float(lr.std(ddof=1))
    se_log = float(sd_log / math.sqrt(n_brains))
    t_crit = float(stats.t.ppf(0.975, df=n_brains - 1))
    gm_ci_lo = float(math.exp(lr.mean() - t_crit * se_log))
    gm_ci_hi = float(math.exp(lr.mean() + t_crit * se_log))
    t_vs_1 = float(lr.mean() / se_log)
    p_vs_1_two = float(2.0 * stats.t.sf(abs(t_vs_1), df=n_brains - 1))
    t_vs_2 = float((lr.mean() - math.log(2.0)) / se_log)
    p_vs_2_one = float(stats.t.sf(t_vs_2, df=n_brains - 1))
    t_vs_5 = float((lr.mean() - math.log(5.0)) / se_log)
    p_vs_5_one = float(stats.t.sf(t_vs_5, df=n_brains - 1))
    sign_flip_floor = float(1.0 / (2 ** n_brains))

    out = {
        "version": "4.1",
        "seed": SEED,
        "n_boot": N_BOOT,
        "source_extracts": str(EXTRACTS.relative_to(REPO)),
        "per_connectome": per_ds,
        "totals": {
            "er5_preferring_el": tot_pref,
            "er5_total": tot_er,
        },
        "brain_level_descriptive": {
            "n_brains": n_brains,
            "gm_ratio": gm,
            "sd_log": sd_log,
            "t_ci_95_gm": [gm_ci_lo, gm_ci_hi],
            "t3_vs_1": t_vs_1,
            "p_t3_vs_1_twosided": p_vs_1_two,
            "t3_vs_2": t_vs_2,
            "p_t3_vs_2_onesided": p_vs_2_one,
            "t3_vs_5": t_vs_5,
            "p_t3_vs_5_onesided": p_vs_5_one,
            "exact_sign_flip_onesided_p": sign_flip_floor,
        },
    }
    (HERE / "v4_1_stats.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    lines = ["% Auto-generated by compute_v4_1_stats.py (seed 20261220, 20000 resamples)"]
    for ds, d in per_ds.items():
        a = d["abbrev"]
        lines.append(f"\\expandafter\\def\\csname n@{a}.twolo\\endcsname{{{d['ci_twoway_95'][0]:.1f}}}")
        lines.append(f"\\expandafter\\def\\csname n@{a}.twohi\\endcsname{{{d['ci_twoway_95'][1]:.1f}}}")
        lines.append(f"\\expandafter\\def\\csname n@{a}.onelo\\endcsname{{{d['ci_oneway_95'][0]:.1f}}}")
        lines.append(f"\\expandafter\\def\\csname n@{a}.onehi\\endcsname{{{d['ci_oneway_95'][1]:.1f}}}")
        lines.append(f"\\expandafter\\def\\csname n@{a}.epgzero\\endcsname{{{d['epg_zero_er5_count']}}}")
        lines.append(f"\\expandafter\\def\\csname n@{a}.elzero\\endcsname{{{d['el_zero_er5_count']}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.gm\\endcsname{{{gm:.2f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.sdlog\\endcsname{{{sd_log:.2f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.tcilo\\endcsname{{{gm_ci_lo:.1f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.tcihi\\endcsname{{{gm_ci_hi:.1f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.tthree\\endcsname{{{t_vs_1:.2f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.ptthree\\endcsname{{{p_vs_1_two:.2e}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.signflip\\endcsname{{{sign_flip_floor:.4f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.twowayminlo\\endcsname{{{min(d['ci_twoway_95'][0] for d in per_ds.values()):.1f}}}")
    lines.append(f"\\expandafter\\def\\csname n@v41.twowaymaxhi\\endcsname{{{max(d['ci_twoway_95'][1] for d in per_ds.values()):.1f}}}")
    (HERE / "numbers_v4_1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
