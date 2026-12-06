#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>

extern "C" {
void compute_ccg_120(const double* pre, int n_pre, const double* post, int n_post, int64_t* out_bins) {
    for (int b = 0; b < 120; ++b) out_bins[b] = 0;
    int j_lo = 0;
    for (int i = 0; i < n_pre; ++i) {
        double ti = pre[i];
        double t_min = ti - 0.015, t_max = ti + 0.015;
        while (j_lo < n_post && post[j_lo] < t_min) ++j_lo;
        for (int j = j_lo; j < n_post; ++j) {
            double tj = post[j];
            if (tj >= t_max) break;
            double dt = tj - ti;
            if (std::fabs(dt) <= 0.00025) continue;
            int bin = static_cast<int>((dt + 0.015) * 4000.0);
            if (bin >= 0 && bin < 120) out_bins[bin]++;
        }
    }
}

// Exact continuous-time O(1) 5ms-bucket-indexed 1,000 Stark & Abeles jitters with 4-thread OpenMP!
void stark_abeles_1000_exact_omp(
    const double* pre, int n_pre, const double* post, int n_post,
    int n_jitters, uint64_t seed, double* out_null_21
) {
    if (n_pre == 0 || n_post == 0) {
        for (int i = 0; i < n_jitters * 21; ++i) out_null_21[i] = 0.0;
        return;
    }
    int max_b = static_cast<int>(std::max(pre[n_pre - 1], post[n_post - 1]) * 200.0) + 8;
    std::vector<int> b_start(max_b + 1, n_post);
    for (int j = n_post - 1; j >= 0; --j) {
        int b = static_cast<int>(post[j] * 200.0);
        if (b >= 0 && b <= max_b) b_start[b] = j;
    }
    for (int b = max_b - 1; b >= 0; --b) {
        if (b_start[b] > b_start[b + 1]) b_start[b] = b_start[b + 1];
    }

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < n_jitters; ++p) {
        std::mt19937_64 rng(seed + static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL);
        std::uniform_real_distribution<double> uni(0.0, 0.005);
        double* row = out_null_21 + p * 21;
        for (int k = 0; k < 21; ++k) row[k] = 0.0;
        for (int i = 0; i < n_pre; ++i) {
            double ti = std::floor(pre[i] * 200.0) * 0.005 + uni(rng);
            double t_min = ti + 0.00075;
            double t_max = ti + 0.00600;
            int sb = static_cast<int>(t_min * 200.0);
            if (sb < 0) sb = 0;
            if (sb > max_b) continue;
            for (int j = b_start[sb]; j < n_post; ++j) {
                double tj = post[j];
                if (tj >= t_max) break;
                if (tj >= t_min) {
                    int bin = static_cast<int>((tj - t_min) * 4000.0);
                    if (bin >= 0 && bin < 21) row[bin] += 1.0;
                }
            }
        }
    }
}
}
