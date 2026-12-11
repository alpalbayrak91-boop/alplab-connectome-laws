#!/usr/bin/env python3
"""Independent second-implementation COI=0 verifier for Paper 5 (L1EM whole-brain cable dispersion).

Recomputes primary metrics directly from cached Winding et al. (2023) CATMAID parquet extracts
using sorted flat NumPy boundary slices (zero shared code with analyze_l1em_sibling_dispersion_study66.py)
and asserts 0 macro discrepancies against papers/paper5_v1/numbers.tex.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def parse_numbers_tex(path: Path) -> dict[str, str]:
    out = {}
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/var/tmp/l1em_winding2023_cache"))
    args = ap.parse_args()

    macros = parse_numbers_tex(HERE / "numbers.tex")
    neurons = pd.read_parquet(args.cache_dir / "neurons_winding2023.parquet")
    raw_links = pd.read_parquet(args.cache_dir / "raw_synaptic_links_winding2023.parquet")
    tbars = pd.read_parquet(args.cache_dir / "unique_tbar_contacts_winding2023.parquet")

    n_tot = len(neurons)
    n_soma = int(neurons["has_soma_tag"].sum())
    n_split = int(neurons["has_axon_split"].sum())
    n_raw = len(raw_links)
    n_uniq = len(tbars)
    n_dup = n_raw - n_uniq

    hemi_map = dict(zip(neurons["skeleton_id"].to_numpy(), neurons["hemisphere"].astype(str).to_numpy()))
    cls_map = dict(zip(neurons["skeleton_id"].to_numpy(), neurons["cell_class"].astype(str).to_numpy()))
    soma_map = dict(zip(neurons["skeleton_id"].to_numpy(), neurons["has_soma_tag"].to_numpy(dtype=bool)))

    pre_arr = tbars["pre_skid"].to_numpy(dtype=np.int64)
    post_arr = tbars["post_skid"].to_numpy(dtype=np.int64)
    order = np.lexsort((post_arr, pre_arr))
    pre_s = pre_arr[order]
    post_s = post_arr[order]
    l_pre_s = tbars["L_pre_soma_um"].to_numpy(dtype=np.float64)[order]
    l_post_s = tbars["L_post_soma_um"].to_numpy(dtype=np.float64)[order]
    l_sp_s = tbars["L_pre_split_um"].to_numpy(dtype=np.float64)[order]
    xyz_s = tbars[["conn_x_um", "conn_y_um", "conn_z_um"]].to_numpy(dtype=np.float64)[order]
    comp_s = tbars["pre_comp"].astype(str).to_numpy()[order]

    cuts = np.flatnonzero((pre_s[1:] != pre_s[:-1]) | (post_s[1:] != post_s[:-1])) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [len(pre_s)]))
    ks = ends - starts
    multi_idx = np.flatnonzero(ks >= 2)

    n_multi = int(multi_idx.size)
    n_highk = int(np.sum(ks[multi_idx] >= 4))
    out_pre = np.empty(n_multi, dtype=np.int64)
    out_post = np.empty(n_multi, dtype=np.int64)
    out_k = np.empty(n_multi, dtype=np.int64)
    out_dl_pre = np.empty(n_multi, dtype=np.float64)
    out_dl_post = np.empty(n_multi, dtype=np.float64)
    out_de = np.empty(n_multi, dtype=np.float64)
    out_mean_lp = np.empty(n_multi, dtype=np.float64)
    out_pre_soma = np.empty(n_multi, dtype=bool)
    out_post_soma = np.empty(n_multi, dtype=bool)
    out_var_lp = np.full(n_multi, -1.0)
    out_var_lq = np.full(n_multi, -1.0)
    out_var_sum = np.full(n_multi, -1.0)
    out_cov = np.zeros(n_multi, dtype=np.float64)

    triu_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_pure_ax = 0
    max_ax_err = 0.0
    mixed_errs = []

    for j, gi in enumerate(multi_idx):
        a, b = int(starts[gi]), int(ends[gi])
        k = b - a
        u_id = int(pre_s[a])
        v_id = int(post_s[a])
        out_pre[j] = u_id
        out_post[j] = v_id
        out_k[j] = k
        out_pre_soma[j] = soma_map.get(u_id, False)
        out_post_soma[j] = soma_map.get(v_id, False)

        if k not in triu_map:
            triu_map[k] = np.triu_indices(k, k=1)
        ii, jj = triu_map[k]

        lp = l_pre_s[a:b]
        lq = l_post_s[a:b]
        lsp = l_sp_s[a:b]
        xyz = xyz_s[a:b]
        dxyz = xyz[ii] - xyz[jj]
        out_de[j] = float(np.median(np.sqrt(np.sum(dxyz * dxyz, axis=1))))
        out_dl_pre[j] = float(np.median(np.abs(lp[ii] - lp[jj])))
        out_dl_post[j] = float(np.median(np.abs(lq[ii] - lq[jj])))
        out_mean_lp[j] = float(np.mean(lp))

        if bool(np.all(np.isfinite(lsp))) and float(np.median(np.abs(lsp[ii] - lsp[jj]))) >= 0.0:
            dl_sp = float(np.median(np.abs(lsp[ii] - lsp[jj])))
            cs = comp_s[a:b]
            has_ax = bool(np.any(cs == "axon"))
            has_de = bool(np.any(cs == "dendrite"))
            all_ax = bool(np.all(cs == "axon"))
            if all_ax:
                n_pure_ax += 1
                err = abs(out_dl_pre[j] - dl_sp)
                if err > max_ax_err:
                    max_ax_err = err
            elif has_ax and has_de:
                mixed_errs.append(abs(out_dl_pre[j] - dl_sp))

        if k >= 4:
            out_var_lp[j] = float(np.var(lp, ddof=1))
            out_var_lq[j] = float(np.var(lq, ddof=1))
            out_var_sum[j] = float(np.var(lp + lq, ddof=1))
            out_cov[j] = float(np.cov(lp, lq, ddof=1)[0, 1])

    cdf = pd.DataFrame({
        "pre": out_pre, "post": out_post, "k": out_k,
        "dl_pre": out_dl_pre, "dl_post": out_dl_post, "de": out_de, "mean_lp": out_mean_lp,
        "pre_has_soma": out_pre_soma, "post_has_soma": out_post_soma,
        "cls": [cls_map.get(int(x), "unclassified") for x in out_pre],
        "h_pre": [hemi_map.get(int(x), "U") for x in out_pre],
        "h_post": [hemi_map.get(int(x), "U") for x in out_post],
        "var_lp": out_var_lp, "var_lq": out_var_lq, "var_sum": out_var_sum, "cov_pq": out_cov,
    })

    med_dl_pre_all = float(cdf[cdf["pre_has_soma"]]["dl_pre"].median())
    med_dl_post_all = float(cdf[cdf["post_has_soma"]]["dl_post"].median())
    med_de_all = float(cdf[cdf["pre_has_soma"]]["de"].median())

    h1 = cdf[
        cdf["pre_has_soma"]
        & (cdf["cls"] != "unclassified")
        & (cdf["dl_pre"] > 1e-6)
        & (cdf["de"] > 1e-6)
        & (cdf["mean_lp"] > 1e-6)
    ].copy()
    cls_n = h1.groupby("cls")["pre"].nunique()
    valid_cls = sorted(cls_n[cls_n >= 10].index.tolist())
    h1 = h1[h1["cls"].isin(valid_cls)].reset_index(drop=True)

    y = np.log2(h1["dl_pre"].to_numpy())
    l2_de = np.log2(h1["de"].to_numpy())
    l2_k = np.log2(h1["k"].to_numpy())
    l2_lp = np.log2(h1["mean_lp"].to_numpy())
    dummies = np.column_stack([(h1["cls"] == c).to_numpy(dtype=float) for c in valid_cls[1:]])

    def rsq_and_beta(X: np.ndarray) -> tuple[np.ndarray, float]:
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1.0 - float(np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2))
        return b, r2

    _, r2_m0 = rsq_and_beta(np.column_stack([np.ones(len(h1)), dummies]))
    _, r2_m1 = rsq_and_beta(np.column_stack([np.ones(len(h1)), dummies, l2_k, l2_lp]))
    _, r2_no = rsq_and_beta(np.column_stack([np.ones(len(h1)), l2_de, l2_k, l2_lp]))
    b_m2, r2_m2 = rsq_and_beta(np.column_stack([np.ones(len(h1)), dummies, l2_de, l2_k, l2_lp]))
    beta_de_m2 = float(b_m2[1 + len(valid_cls) - 1])
    collapse_pct = 100.0 * (1.0 - max(0.0, r2_m2 - r2_no) / r2_m0)

    cls_cell_meds = {
        c: round(float(h1[h1["cls"] == c].groupby("pre")["dl_pre"].median().median()), 3)
        for c in valid_cls
    }
    min_dl = min(cls_cell_meds.values())
    max_dl = max(cls_cell_meds.values())

    h4 = cdf[
        cdf["pre_has_soma"]
        & cdf["post_has_soma"]
        & (cdf["k"] >= 4)
        & ((cdf["var_lp"] + cdf["var_lq"]) > 1e-9)
        & (cdf["var_sum"] > 1e-9)
    ].copy()
    h4["rho_cov"] = (2.0 * h4["cov_pq"]) / (h4["var_lp"] + h4["var_lq"])
    denom_r = np.sqrt(np.maximum(h4["var_lp"] * h4["var_lq"], 0.0))
    valid_r = denom_r > 1e-9
    r_pear = (h4.loc[valid_r, "cov_pq"] / denom_r[valid_r]).to_numpy()
    bimod_pct = 100.0 * float(np.mean(np.abs(r_pear) > 0.80))

    ipsi = h4[h4["h_pre"].isin(["L", "R", "left", "right"]) & (h4["h_pre"] == h4["h_post"])]
    contra = h4[h4["h_pre"].isin(["L", "R", "left", "right"]) & h4["h_post"].isin(["L", "R", "left", "right"]) & (h4["h_pre"] != h4["h_post"])]

    per_pre = cdf[(cdf["dl_pre"] > 1e-6) & (cdf["de"] > 1e-6)].groupby("pre")["dl_pre"].agg(lambda s: float(np.log2(np.median(s)))).to_dict()

    def lr_spearman(col_name: str) -> tuple[int, float]:
        seen = set(); xs, ys = [], []
        for _, row in neurons.iterrows():
            sk = int(row["skeleton_id"])
            pt = int(row[col_name]) if pd.notna(row[col_name]) else -1
            if pt <= 0 or sk in seen or pt in seen:
                continue
            seen.add(sk); seen.add(pt)
            if sk in per_pre and pt in per_pre:
                h_sk = hemi_map.get(sk, "U")
                if h_sk in ("R", "right"):
                    xs.append(per_pre[pt]); ys.append(per_pre[sk])
                else:
                    xs.append(per_pre[sk]); ys.append(per_pre[pt])
        return len(xs), float(stats.spearmanr(xs, ys).statistic)

    n_lr_s, rho_lr_s = lr_spearman("pair_partner_strict")
    n_lr_e, rho_lr_e = lr_spearman("pair_partner_extended")

    checks = [
        ("nNeuronsTotal", f"{n_tot:,}", macros["nNeuronsTotal"]),
        ("nNeuronsSoma", f"{n_soma:,}", macros["nNeuronsSoma"]),
        ("nNeuronsSplit", f"{n_split:,}", macros["nNeuronsSplit"]),
        ("nRawLinks", f"{n_raw:,}", macros["nRawLinks"]),
        ("nUniqueTBars", f"{n_uniq:,}", macros["nUniqueTBars"]),
        ("nDupTwigs", f"{n_dup:,}", macros["nDupTwigs"]),
        ("nMultiConn", f"{n_multi:,}", macros["nMultiConn"]),
        ("nHighKConn", f"{n_highk:,}", macros["nHighKConn"]),
        ("medDLPreAll", f"{med_dl_pre_all:.2f}", macros["medDLPreAll"]),
        ("medDLPostAll", f"{med_dl_post_all:.2f}", macros["medDLPostAll"]),
        ("medDEAll", f"{med_de_all:.2f}", macros["medDEAll"]),
        ("nPureAxonCancel", f"{n_pure_ax:,}", macros["nPureAxonCancel"]),
        ("nMixedSplit", f"{len(mixed_errs):,}", macros["nMixedSplit"]),
        ("medMixedDiff", f"{np.median(mixed_errs):.2f}", macros["medMixedDiff"]),
        ("hOneN", f"{len(h1):,}", macros["hOneN"]),
        ("hOneG", f"{h1['pre'].nunique():,}", macros["hOneG"]),
        ("hOneClasses", f"{len(valid_cls)}", macros["hOneClasses"]),
        ("hOneBetaDE", f"{beta_de_m2:.3f}", macros["hOneBetaDE"]),
        ("hOneRTwoMZero", f"{r2_m0:.4f}", macros["hOneRTwoMZero"]),
        ("hOneRTwoMOne", f"{r2_m1:.4f}", macros["hOneRTwoMOne"]),
        ("hOneRTwoNoCls", f"{r2_no:.4f}", macros["hOneRTwoNoCls"]),
        ("hOneRTwoMTwo", f"{r2_m2:.4f}", macros["hOneRTwoMTwo"]),
        ("hOneCollapsePct", f"{collapse_pct:.1f}", macros["hOneCollapsePct"]),
        ("minClsDL", f"{min_dl:.2f}", macros["minClsDL"]),
        ("maxClsDL", f"{max_dl:.2f}", macros["maxClsDL"]),
        ("clsRawFold", f"{max_dl / min_dl:.2f}", macros["clsRawFold"]),
        ("hFourN", f"{len(h4):,}", macros["hFourN"]),
        ("hFourG", f"{h4['pre'].nunique():,}", macros["hFourG"]),
        ("hFourRhoMean", f"{h4['rho_cov'].mean():+.3f}", macros["hFourRhoMean"]),
        ("fupBimodalPct", f"{bimod_pct:.1f}", macros["fupBimodalPct"]),
        ("fupIpsiN", f"{len(ipsi):,}", macros["fupIpsiN"]),
        ("fupIpsiRho", f"{ipsi['rho_cov'].mean():+.3f}", macros["fupIpsiRho"]),
        ("fupContraN", f"{len(contra):,}", macros["fupContraN"]),
        ("fupContraRho", f"{contra['rho_cov'].mean():+.3f}", macros["fupContraRho"]),
        ("fupDeltaRho", f"{contra['rho_cov'].mean() - ipsi['rho_cov'].mean():+.3f}", macros["fupDeltaRho"]),
        ("hFivePairs", f"{n_lr_s}", macros["hFivePairs"]),
        ("hFiveRho", f"{rho_lr_s:.3f}", macros["hFiveRho"]),
        ("hFiveExtPairs", f"{n_lr_e}", macros["hFiveExtPairs"]),
        ("hFiveExtRho", f"{rho_lr_e:.3f}", macros["hFiveExtRho"]),
    ]
    lines = [f"Paper 5 independent COI=0 verification: max_pure_axon_trunk_cancel_err_um = {max_ax_err:.12f}"]
    for name, got, exp in checks:
        assert got == exp, f"MISMATCH on {name}: got {got} != numbers.tex {exp}"
        lines.append(f"PASS {name}: independent={got} == numbers.tex={exp}")
    lines.append(f"ALL {len(checks)}/{len(checks)} PAPER 5 INDEPENDENT MACRO CHECKS PASSED (0 DISCREPANCIES).")
    report = chr(10).join(lines) + chr(10)
    assert chr(36) not in report
    (HERE / "verification.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
