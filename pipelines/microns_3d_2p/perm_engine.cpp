#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>

extern "C" {

// Stratified residual permutation test for partial correlation.
// xr and yr are ALREADY zero-mean within-model residuals (or rank residuals) of length n.
// strata[0..n-1] are integer stratum IDs in [0..n_strata-1].
// Returns two-sided Phipson-Smyth p-value and writes observed r, null_mean, null_sd to out_stats[3].
void stratified_perm_corr(
    const double* xr,
    const double* yr,
    const int32_t* strata,
    int32_t n,
    int32_t n_strata,
    int32_t n_perm,
    uint64_t seed,
    double* out_stats
) {
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    double mx = 0.0, my = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        mx += xr[i];
        my += yr[i];
    }
    mx /= (double)n;
    my /= (double)n;
    std::vector<double> x0(n), y0(n);
    for (int32_t i = 0; i < n; ++i) {
        x0[i] = xr[i] - mx;
        y0[i] = yr[i] - my;
        sxx += x0[i] * x0[i];
        syy += y0[i] * y0[i];
        sxy += x0[i] * y0[i];
    }
    double denom = std::sqrt(sxx * syy);
    if (denom < 1e-15) {
        out_stats[0] = 0.0;
        out_stats[1] = 0.0;
        out_stats[2] = 0.0;
        out_stats[3] = 1.0;
        out_stats[4] = 1.0;
        return;
    }
    double r_obs = sxy / denom;
    double abs_obs = std::abs(r_obs);

    std::vector<std::vector<int32_t>> groups(n_strata);
    for (int32_t i = 0; i < n; ++i) {
        int32_t s = strata[i];
        if (s >= 0 && s < n_strata) groups[s].push_back(i);
    }

    int64_t ge_two = 0;
    int64_t le_one = 0; // for one-sided r_perm <= r_obs (suppression hypothesis)
    double sum_r = 0.0, sum_r2 = 0.0;

    #pragma omp parallel reduction(+:ge_two,le_one,sum_r,sum_r2)
    {
        std::vector<int32_t> perm_idx;
        #pragma omp for schedule(static)
        for (int32_t b = 0; b < n_perm; ++b) {
            std::mt19937_64 rng(seed + 1315423911ULL * (uint64_t)(b + 1));
            double dot = 0.0;
            for (int32_t s = 0; s < n_strata; ++s) {
                const auto& g = groups[s];
                size_t m = g.size();
                if (m == 0) continue;
                if (m == 1) {
                    dot += x0[g[0]] * y0[g[0]];
                    continue;
                }
                perm_idx = g;
                for (size_t k = m - 1; k > 0; --k) {
                    std::uniform_int_distribution<size_t> dist(0, k);
                    size_t j = dist(rng);
                    std::swap(perm_idx[k], perm_idx[j]);
                }
                for (size_t k = 0; k < m; ++k) {
                    dot += x0[g[k]] * y0[perm_idx[k]];
                }
            }
            // Note: permuting within strata can slightly shift global mean if stratum means of y0 != 0,
            // so x0 should be centered within each stratum or globally; exact denom if centered within stratum!
            double rp = dot / denom;
            sum_r += rp;
            sum_r2 += rp * rp;
            if (std::abs(rp) >= abs_obs - 1e-15) ge_two += 1;
            if (rp <= r_obs + 1e-15) le_one += 1;
        }
    }
    double mean_null = sum_r / (double)n_perm;
    double var_null = std::max(0.0, (sum_r2 / (double)n_perm) - mean_null * mean_null);
    out_stats[0] = r_obs;
    out_stats[1] = mean_null;
    out_stats[2] = std::sqrt(var_null);
    out_stats[3] = (double)(ge_two + 1) / (double)(n_perm + 1); // two-sided p_perm
    out_stats[4] = (double)(le_one + 1) / (double)(n_perm + 1); // one-sided left p_perm (suppression)
}

// Within-stratum QAP / Mantel node-label permutation for pairwise tables!
// n_pairs pairs (u_i, v_i) with residualized pair predictor x_pair[0..n_pairs-1],
// and dense scan-level residualized correlation Lookup: scan_offset[s], scan_n[s], corr_flat[...]
void qap_node_perm_pairs(
    const int32_t* pair_scan,
    const int32_t* pair_i_local,
    const int32_t* pair_j_local,
    const double* x_pair,
    int32_t n_pairs,
    const int32_t* scan_offsets,
    const int32_t* scan_sizes,
    const int32_t* node_strata,
    const double* scan_corr_matrices,
    int32_t n_scans,
    int32_t n_perm,
    uint64_t seed,
    double* out_stats
) {
    // Compute observed correlation between x_pair and y_obs
    double mx = 0.0, my = 0.0;
    std::vector<double> y_obs(n_pairs);
    for (int32_t p = 0; p < n_pairs; ++p) {
        int32_t s = pair_scan[p];
        int32_t sz = scan_sizes[s];
        int32_t off = scan_offsets[s];
        double yv = scan_corr_matrices[off + pair_i_local[p] * sz + pair_j_local[p]];
        y_obs[p] = yv;
        mx += x_pair[p];
        my += yv;
    }
    mx /= (double)n_pairs;
    my /= (double)n_pairs;
    std::vector<double> x0(n_pairs);
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int32_t p = 0; p < n_pairs; ++p) {
        x0[p] = x_pair[p] - mx;
        double dy = y_obs[p] - my;
        sxx += x0[p] * x0[p];
        syy += dy * dy;
        sxy += x0[p] * dy;
    }
    double denom0 = std::sqrt(sxx * syy);
    if (denom0 < 1e-15) {
        out_stats[0] = 0.0; out_stats[1] = 0.0; out_stats[2] = 0.0; out_stats[3] = 1.0; out_stats[4] = 1.0;
        return;
    }
    double r_obs = sxy / denom0;
    double abs_obs = std::abs(r_obs);

    // Build per-scan, per-layer node buckets for QAP permutation
    // node_strata has length sum(scan_sizes)
    std::vector<int32_t> node_off(n_scans, 0);
    for (int32_t s = 1; s < n_scans; ++s) node_off[s] = node_off[s-1] + scan_sizes[s-1];

    int64_t ge_two = 0, le_one = 0;
    double sum_r = 0.0, sum_r2 = 0.0;

    #pragma omp parallel reduction(+:ge_two,le_one,sum_r,sum_r2)
    {
        std::vector<std::vector<int32_t>> scan_perm(n_scans);
        for (int32_t s = 0; s < n_scans; ++s) scan_perm[s].resize(scan_sizes[s]);

        #pragma omp for schedule(static)
        for (int32_t b = 0; b < n_perm; ++b) {
            std::mt19937_64 rng(seed + 2654435761ULL * (uint64_t)(b + 1));
            for (int32_t s = 0; s < n_scans; ++s) {
                int32_t sz = scan_sizes[s];
                int32_t noff = node_off[s];
                for (int32_t i = 0; i < sz; ++i) scan_perm[s][i] = i;
                // Group by layer stratum in [0..7]
                std::vector<int32_t> buckets[8];
                for (int32_t i = 0; i < sz; ++i) {
                    int32_t st = node_strata[noff + i];
                    if (st >= 0 && st < 8) buckets[st].push_back(i);
                }
                for (int st = 0; st < 8; ++st) {
                    auto& bk = buckets[st];
                    if (bk.size() < 2) continue;
                    std::vector<int32_t> shuf = bk;
                    for (size_t k = shuf.size() - 1; k > 0; --k) {
                        std::uniform_int_distribution<size_t> d(0, k);
                        std::swap(shuf[k], shuf[d(rng)]);
                    }
                    for (size_t k = 0; k < bk.size(); ++k) scan_perm[s][bk[k]] = shuf[k];
                }
            }
            double sum_yp = 0.0, sum_yp2 = 0.0, dot = 0.0;
            for (int32_t p = 0; p < n_pairs; ++p) {
                int32_t s = pair_scan[p];
                int32_t sz = scan_sizes[s];
                int32_t off = scan_offsets[s];
                int32_t pi = scan_perm[s][pair_i_local[p]];
                int32_t pj = scan_perm[s][pair_j_local[p]];
                double yv = scan_corr_matrices[off + pi * sz + pj];
                sum_yp += yv;
                sum_yp2 += yv * yv;
                dot += x0[p] * yv;
            }
            double myp = sum_yp / (double)n_pairs;
            double syyp = std::max(1e-15, sum_yp2 - (double)n_pairs * myp * myp);
            double rp = dot / std::sqrt(sxx * syyp);
            sum_r += rp;
            sum_r2 += rp * rp;
            if (std::abs(rp) >= abs_obs - 1e-15) ge_two += 1;
            if (rp <= r_obs + 1e-15) le_one += 1;
        }
    }
    double mean_null = sum_r / (double)n_perm;
    double var_null = std::max(0.0, (sum_r2 / (double)n_perm) - mean_null * mean_null);
    out_stats[0] = r_obs;
    out_stats[1] = mean_null;
    out_stats[2] = std::sqrt(var_null);
    out_stats[3] = (double)(ge_two + 1) / (double)(n_perm + 1);
    out_stats[4] = (double)(le_one + 1) / (double)(n_perm + 1);
}

} // extern C
