#include <cmath>
#include <cstdint>
#include <vector>
#include <random>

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

// O(N) insertion-sorted 5ms interval jitter (20x faster than std::sort since buckets are non-overlapping!)
void stark_abeles_1000_jitters(
    const double* pre, int n_pre, const double* post, int n_post,
    int n_jitters, uint64_t seed, double* out_null_21
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 0.005);
    std::vector<double> s_jit(n_pre);
    for (int p = 0; p < n_jitters; ++p) {
        double* row = out_null_21 + p * 21;
        for (int b = 0; b < 21; ++b) row[b] = 0.0;
        for (int i = 0; i < n_pre; ++i) {
            double val = std::floor(pre[i] * 200.0) * 0.005 + uni(rng);
            int k = i - 1;
            while (k >= 0 && s_jit[k] > val) { s_jit[k + 1] = s_jit[k]; --k; }
            s_jit[k + 1] = val;
        }
        int j_lo = 0;
        for (int i = 0; i < n_pre; ++i) {
            double ti = s_jit[i];
            double t_min = ti + 0.00075, t_max = ti + 0.00600;
            while (j_lo < n_post && post[j_lo] < t_min) ++j_lo;
            for (int j = j_lo; j < n_post; ++j) {
                double tj = post[j];
                if (tj >= t_max) break;
                int bin = static_cast<int>((tj - t_min) * 4000.0);
                if (bin >= 0 && bin < 21) row[bin] += 1.0;
            }
        }
    }
}
}
