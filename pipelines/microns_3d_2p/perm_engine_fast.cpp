#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>

extern "C" {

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
    for (int32_t i = 0; i < n; ++i) { mx += xr[i]; my += yr[i]; }
    mx /= (double)n; my /= (double)n;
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
        out_stats[0]=0.0; out_stats[1]=0.0; out_stats[2]=0.0; out_stats[3]=1.0; out_stats[4]=1.0;
        return;
    }
    double r_obs = sxy / denom;
    double abs_obs = std::abs(r_obs);

    // Flatten groups into contiguous array so zero heap allocs inside OpenMP!
    std::vector<int32_t> counts(n_strata, 0);
    for (int32_t i = 0; i < n; ++i) {
        int32_t s = strata[i];
        if (s >= 0 && s < n_strata) counts[s]++;
    }
    std::vector<int32_t> offs(n_strata + 1, 0);
    for (int32_t s = 0; s < n_strata; ++s) offs[s + 1] = offs[s] + counts[s];
    std::vector<int32_t> cur = offs;
    std::vector<int32_t> flat_idx(offs[n_strata]);
    for (int32_t i = 0; i < n; ++i) {
        int32_t s = strata[i];
        if (s >= 0 && s < n_strata) flat_idx[cur[s]++] = i;
    }
    // Pre-order x_ord and y_ord by stratum for cache-contiguous L1 speed!
    int32_t m_tot = offs[n_strata];
    std::vector<double> x_ord(m_tot), y_ord(m_tot);
    for (int32_t k = 0; k < m_tot; ++k) {
        x_ord[k] = x0[flat_idx[k]];
        y_ord[k] = y0[flat_idx[k]];
    }

    int64_t ge_two = 0, le_one = 0;
    double sum_r = 0.0, sum_r2 = 0.0;

    #pragma omp parallel reduction(+:ge_two,le_one,sum_r,sum_r2)
    {
        std::vector<double> y_buf(m_tot);
        #pragma omp for schedule(static)
        for (int32_t b = 0; b < n_perm; ++b) {
            // Fast SplitMix64 PRNG!
            uint64_t st = seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(b + 1);
            auto next_u64 = [&st]() -> uint64_t {
                uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            };
            std::copy(y_ord.begin(), y_ord.end(), y_buf.begin());
            double dot = 0.0;
            for (int32_t s = 0; s < n_strata; ++s) {
                int32_t a = offs[s], e = offs[s + 1];
                int32_t len = e - a;
                if (len <= 0) continue;
                for (int32_t k = len - 1; k > 0; --k) {
                    int32_t j = (int32_t)(next_u64() % (uint64_t)(k + 1));
                    std::swap(y_buf[a + k], y_buf[a + j]);
                }
                for (int32_t k = a; k < e; ++k) dot += x_ord[k] * y_buf[k];
            }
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
    out_stats[3] = (double)(ge_two + 1) / (double)(n_perm + 1);
    out_stats[4] = (double)(le_one + 1) / (double)(n_perm + 1);
}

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
    double mx = 0.0, my = 0.0;
    std::vector<double> y_obs(n_pairs);
    for (int32_t p = 0; p < n_pairs; ++p) {
        int32_t s = pair_scan[p];
        int32_t sz = scan_sizes[s];
        double yv = scan_corr_matrices[scan_offsets[s] + pair_i_local[p] * sz + pair_j_local[p]];
        y_obs[p] = yv;
        mx += x_pair[p];
        my += yv;
    }
    mx /= (double)n_pairs; my /= (double)n_pairs;
    std::vector<double> x0(n_pairs);
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int32_t p = 0; p < n_pairs; ++p) {
        x0[p] = x_pair[p] - mx;
        double dy = y_obs[p] - my;
        sxx += x0[p] * x0[p]; syy += dy * dy; sxy += x0[p] * dy;
    }
    double denom0 = std::sqrt(sxx * syy);
    if (denom0 < 1e-15) {
        out_stats[0]=0.0; out_stats[1]=0.0; out_stats[2]=0.0; out_stats[3]=1.0; out_stats[4]=1.0;
        return;
    }
    double r_obs = sxy / denom0;
    double abs_obs = std::abs(r_obs);

    std::vector<int32_t> node_off(n_scans, 0);
    for (int32_t s = 1; s < n_scans; ++s) node_off[s] = node_off[s-1] + scan_sizes[s-1];
    // Precompute buckets outside OpenMP!
    std::vector<std::vector<std::vector<int32_t>>> all_buckets(n_scans, std::vector<std::vector<int32_t>>(8));
    for (int32_t s = 0; s < n_scans; ++s) {
        for (int32_t i = 0; i < scan_sizes[s]; ++i) {
            int32_t st = node_strata[node_off[s] + i];
            if (st >= 0 && st < 8) all_buckets[s][st].push_back(i);
        }
    }

    int64_t ge_two = 0, le_one = 0;
    double sum_r = 0.0, sum_r2 = 0.0;

    #pragma omp parallel reduction(+:ge_two,le_one,sum_r,sum_r2)
    {
        std::vector<std::vector<int32_t>> scan_perm(n_scans);
        for (int32_t s = 0; s < n_scans; ++s) scan_perm[s].resize(scan_sizes[s]);
        std::vector<int32_t> shuf;
        shuf.reserve(4096);

        #pragma omp for schedule(static)
        for (int32_t b = 0; b < n_perm; ++b) {
            uint64_t st_rng = seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(b + 1);
            auto next_u64 = [&st_rng]() -> uint64_t {
                uint64_t z = (st_rng += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            };
            for (int32_t s = 0; s < n_scans; ++s) {
                for (int32_t i = 0; i < scan_sizes[s]; ++i) scan_perm[s][i] = i;
                for (int st = 0; st < 8; ++st) {
                    const auto& bk = all_buckets[s][st];
                    if (bk.size() < 2) continue;
                    shuf.assign(bk.begin(), bk.end());
                    for (size_t k = shuf.size() - 1; k > 0; --k) {
                        size_t j = (size_t)(next_u64() % (uint64_t)(k + 1));
                        std::swap(shuf[k], shuf[j]);
                    }
                    for (size_t k = 0; k < bk.size(); ++k) scan_perm[s][bk[k]] = shuf[k];
                }
            }
            double sum_yp = 0.0, sum_yp2 = 0.0, dot = 0.0;
            for (int32_t p = 0; p < n_pairs; ++p) {
                int32_t s = pair_scan[p];
                int32_t sz = scan_sizes[s];
                int32_t pi = scan_perm[s][pair_i_local[p]];
                int32_t pj = scan_perm[s][pair_j_local[p]];
                double yv = scan_corr_matrices[scan_offsets[s] + pi * sz + pj];
                sum_yp += yv; sum_yp2 += yv * yv; dot += x0[p] * yv;
            }
            double myp = sum_yp / (double)n_pairs;
            double syyp = std::max(1e-15, sum_yp2 - (double)n_pairs * myp * myp);
            double rp = dot / std::sqrt(sxx * syyp);
            sum_r += rp; sum_r2 += rp * rp;
            if (std::abs(rp) >= abs_obs - 1e-15) ge_two += 1;
            if (rp <= r_obs + 1e-15) le_one += 1;
        }
    }
    double mean_null = sum_r / (double)n_perm;
    double var_null = std::max(0.0, (sum_r2 / (double)n_perm) - mean_null * mean_null);
    out_stats[0] = r_obs; out_stats[1] = mean_null; out_stats[2] = std::sqrt(var_null);
    out_stats[3] = (double)(ge_two + 1) / (double)(n_perm + 1);
    out_stats[4] = (double)(le_one + 1) / (double)(n_perm + 1);
}

} // extern C
