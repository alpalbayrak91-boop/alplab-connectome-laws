#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline uint32_t bounded(uint32_t n) {
        return static_cast<uint32_t>((static_cast<unsigned __int128>(next()) * n) >> 64);
    }
};

struct PermStat {
    double obs = 0.0;
    double null_mean = 0.0;
    double null_sd = 0.0;
    double fold_over_null = 0.0;
    double z = 0.0;
    double p_ge = 1.0;
    double p_le = 1.0;
    int n_ge = 0;
    int n_le = 0;
};

static PermStat summarize(double obs, const std::vector<double>& vals) {
    PermStat st;
    st.obs = obs;
    int P = static_cast<int>(vals.size());
    double sum = 0.0;
    int nge = 0, nle = 0;
    for (double v : vals) {
        sum += v;
        if (v >= obs - 1e-15) nge++;
        if (v <= obs + 1e-15) nle++;
    }
    st.null_mean = sum / P;
    double var = 0.0;
    for (double v : vals) {
        double d = v - st.null_mean;
        var += d * d;
    }
    st.null_sd = std::sqrt(var / std::max(1, P - 1));
    st.fold_over_null = (st.null_mean > 1e-15) ? (obs / st.null_mean) : 0.0;
    st.z = (st.null_sd > 1e-15) ? ((obs - st.null_mean) / st.null_sd) : 0.0;
    st.n_ge = nge;
    st.n_le = nle;
    st.p_ge = (nge + 1.0) / (P + 1.0);
    st.p_le = (nle + 1.0) / (P + 1.0);
    return st;
}

int main(int argc, char** argv) {
    int NPERM = (argc > 1) ? std::atoi(argv[1]) : 1000;
    std::ifstream in("exp1_cpp_input.bin", std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open exp1_cpp_input.bin\n";
        return 1;
    }
    int32_t hdr[2];
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int32_t N = hdr[0], E5 = hdr[1];
    std::cout << "Loaded header: N=" << N << ", E5=" << E5 << ", NPERM=" << NPERM << std::endl;

    std::vector<float> x(N), y(N), z(N);
    std::vector<int32_t> sblock(N), fblock(N), pre_class(N), is_pure_bg(N);
    std::vector<double> din1(N), din5(N);
    in.read(reinterpret_cast<char*>(x.data()), N * sizeof(float));
    in.read(reinterpret_cast<char*>(y.data()), N * sizeof(float));
    in.read(reinterpret_cast<char*>(z.data()), N * sizeof(float));
    in.read(reinterpret_cast<char*>(sblock.data()), N * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(fblock.data()), N * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(pre_class.data()), N * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(is_pure_bg.data()), N * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(din1.data()), N * sizeof(double));
    in.read(reinterpret_cast<char*>(din5.data()), N * sizeof(double));

    const char* mod_names[6] = {"OCT", "DA", "SER", "TYR", "MOD_ALL", "FAST"};
    std::vector<std::vector<double>> Pin1(6, std::vector<double>(N));
    std::vector<std::vector<double>> Pin5(6, std::vector<double>(N));
    for (int m = 0; m < 6; ++m) in.read(reinterpret_cast<char*>(Pin1[m].data()), N * sizeof(double));
    for (int m = 0; m < 6; ++m) in.read(reinterpret_cast<char*>(Pin5[m].data()), N * sizeof(double));

    std::vector<int32_t> u5(E5), v5(E5);
    std::vector<double> w5(E5);
    in.read(reinterpret_cast<char*>(u5.data()), E5 * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(v5.data()), E5 * sizeof(int32_t));
    in.read(reinterpret_cast<char*>(w5.data()), E5 * sizeof(double));

    int32_t num_targets = 0;
    in.read(reinterpret_cast<char*>(&num_targets), sizeof(int32_t));
    std::vector<std::string> tnames(num_targets);
    std::vector<std::vector<int32_t>> tidx(num_targets);
    std::vector<std::vector<uint8_t>> tmask(num_targets, std::vector<uint8_t>(N, 0));
    for (int t = 0; t < num_targets; ++t) {
        int32_t th[2];
        in.read(reinterpret_cast<char*>(th), sizeof(th));
        tnames[t].resize(th[0]);
        in.read(&tnames[t][0], th[0]);
        tidx[t].resize(th[1]);
        in.read(reinterpret_cast<char*>(tidx[t].data()), th[1] * sizeof(int32_t));
        for (int32_t id : tidx[t]) tmask[t][id] = 1;
    }
    in.close();

    struct CellKey {
        int32_t fb, gx, gy, gz;
        bool operator==(const CellKey& o) const {
            return fb == o.fb && gx == o.gx && gy == o.gy && gz == o.gz;
        }
    };
    struct CellHash {
        size_t operator()(const CellKey& k) const {
            uint64_t h = static_cast<uint64_t>(k.fb) * 1000003ULL;
            h ^= static_cast<uint64_t>(k.gx + 10000) * 9176ULL;
            h ^= static_cast<uint64_t>(k.gy + 10000) * 104729ULL;
            h ^= static_cast<uint64_t>(k.gz + 10000) * 1299709ULL;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<CellKey, std::vector<int32_t>, CellHash> grid;
    grid.reserve(N / 4);
    for (int i = 0; i < N; ++i) {
        int32_t gx = static_cast<int32_t>(std::floor(x[i] / 30.0f));
        int32_t gy = static_cast<int32_t>(std::floor(y[i] / 30.0f));
        int32_t gz = static_cast<int32_t>(std::floor(z[i] / 30.0f));
        grid[{fblock[i], gx, gy, gz}].push_back(i);
    }

    auto dist2 = [&](int32_t a, int32_t b) -> float {
        float dx = x[a] - x[b], dy = y[a] - y[b], dz = z[a] - z[b];
        return dx * dx + dy * dy + dz * dz;
    };

    // ==========================================================================
    // NULL-2 (1,000 Perms on BOTH syn>=1 and syn>=5): 30 um Spatial + Fine-Block
    // + Matched Postsynaptic Degree (|log(d_in'/d_in)| <= 0.35) Non-Target Pool
    // ==========================================================================
    auto run_null2 = [&](bool use_syn5) {
        const auto& din = use_syn5 ? din5 : din1;
        const auto& Pin = use_syn5 ? Pin5 : Pin1;
        std::vector<double> log_din(N, -1e9);
        for (int i = 0; i < N; ++i) if (din[i] > 0) log_din[i] = std::log(din[i]);

        std::vector<std::vector<PermStat>> stats(num_targets, std::vector<PermStat>(5));
        std::vector<double> fallback_frac(num_targets, 0.0);

        for (int t = 0; t < num_targets; ++t) {
            std::vector<int32_t> active_t;
            for (int32_t j : tidx[t]) if (din[j] > 0) active_t.push_back(j);
            int nt = static_cast<int>(active_t.size());
            if (nt == 0) continue;

            std::vector<std::vector<int32_t>> pools(nt);
            int fb_cnt = 0;
            #pragma omp parallel for reduction(+:fb_cnt) schedule(dynamic, 32)
            for (int qi = 0; qi < nt; ++qi) {
                int32_t j = active_t[qi];
                int32_t gx = static_cast<int32_t>(std::floor(x[j] / 30.0f));
                int32_t gy = static_cast<int32_t>(std::floor(y[j] / 30.0f));
                int32_t gz = static_cast<int32_t>(std::floor(z[j] / 30.0f));
                std::vector<int32_t> cand;
                bool require_pure = (t <= 4);
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            auto it = grid.find({fblock[j], gx + dx, gy + dy, gz + dz});
                            if (it == grid.end()) continue;
                            for (int32_t c : it->second) {
                                if (tmask[t][c] || din[c] <= 0) continue;
                                if (require_pure && !is_pure_bg[c]) continue;
                                if (dist2(j, c) <= 900.0f && std::abs(log_din[c] - log_din[j]) <= 0.35) {
                                    cand.push_back(c);
                                }
                            }
                        }
                    }
                }
                if (cand.size() < 5) {
                    fb_cnt++;
                    cand.clear();
                    for (int dx = -2; dx <= 2; ++dx) {
                        for (int dy = -2; dy <= 2; ++dy) {
                            for (int dz = -2; dz <= 2; ++dz) {
                                auto it = grid.find({fblock[j], gx + dx, gy + dy, gz + dz});
                                if (it == grid.end()) continue;
                                for (int32_t c : it->second) {
                                    if (tmask[t][c] || din[c] <= 0) continue;
                                    if (require_pure && !is_pure_bg[c]) continue;
                                    if (dist2(j, c) <= 3600.0f && std::abs(log_din[c] - log_din[j]) <= 0.60) {
                                        cand.push_back(c);
                                    }
                                }
                            }
                        }
                    }
                }
                if (cand.empty()) {
                    for (int c = 0; c < N; ++c) {
                        if (!tmask[t][c] && din[c] > 0 && fblock[c] == fblock[j] && std::abs(log_din[c] - log_din[j]) <= 0.75) {
                            if (!require_pure || is_pure_bg[c]) cand.push_back(c);
                        }
                    }
                }
                if (cand.empty()) cand.push_back(j);
                pools[qi] = std::move(cand);
            }
            fallback_frac[t] = static_cast<double>(fb_cnt) / nt;

            double obs_fast = 0.0;
            for (int32_t j : active_t) obs_fast += Pin[5][j];
            double obs_m[5] = {0, 0, 0, 0, 0};
            for (int m = 0; m < 5; ++m) {
                for (int32_t j : active_t) obs_m[m] += Pin[m][j];
                obs_m[m] /= std::max(obs_fast, 1e-12);
            }

            std::vector<std::vector<double>> null_vals(5, std::vector<double>(NPERM, 0.0));
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < NPERM; ++p) {
                Rng64 rng(0x123456789ABCDEF0ULL + static_cast<uint64_t>(t) * 100003ULL + static_cast<uint64_t>(p) * 99991ULL + (use_syn5 ? 777ULL : 111ULL));
                double nf = 0.0;
                double nm[5] = {0, 0, 0, 0, 0};
                for (int qi = 0; qi < nt; ++qi) {
                    const auto& pl = pools[qi];
                    int32_t c = pl[rng.bounded(static_cast<uint32_t>(pl.size()))];
                    nf += Pin[5][c];
                    for (int m = 0; m < 5; ++m) nm[m] += Pin[m][c];
                }
                for (int m = 0; m < 5; ++m) {
                    null_vals[m][p] = nm[m] / std::max(nf, 1e-12);
                }
            }
            for (int m = 0; m < 5; ++m) {
                stats[t][m] = summarize(obs_m[m], null_vals[m]);
            }
        }
        return std::make_pair(stats, fallback_frac);
    };

    double t_start = omp_get_wtime();
    auto [null2_syn1, fb_syn1] = run_null2(false);
    auto [null2_syn5, fb_syn5] = run_null2(true);
    std::cout << "Finished Null-2 (syn>=1 & syn>=5, " << NPERM << " perms) in " << (omp_get_wtime() - t_start) << "s" << std::endl;

    // ==========================================================================
    // Build CSR incoming-edge table for syn>=5 + 30 um + fine_block + degree
    // matched neighbor pools for O(1) exact-degree Maslov-Sneppen swaps (Null-1)
    // ==========================================================================
    t_start = omp_get_wtime();
    std::vector<double> log_din5(N, -1e9);
    for (int i = 0; i < N; ++i) if (din5[i] > 0) log_din5[i] = std::log(din5[i]);

    std::vector<int32_t> in_deg(N, 0);
    for (int e = 0; e < E5; ++e) in_deg[v5[e]]++;
    std::vector<int32_t> in_off(N + 1, 0);
    for (int i = 0; i < N; ++i) in_off[i + 1] = in_off[i] + in_deg[i];
    std::vector<int32_t> base_in_edges(E5), base_edge_slot(E5), fill_ptr(in_off.begin(), in_off.begin() + N);
    for (int e = 0; e < E5; ++e) {
        int32_t v = v5[e];
        int32_t pos = fill_ptr[v]++;
        base_in_edges[pos] = e;
        base_edge_slot[e] = pos;
    }

    std::vector<int32_t> mod_edges;
    for (int e = 0; e < E5; ++e) {
        int c = pre_class[u5[e]];
        if (c >= 1 && c <= 4) mod_edges.push_back(e);
    }
    int EM = static_cast<int>(mod_edges.size());

    // Precompute <=30 um + same fine_block + |log(din5'/din5)|<=0.35 neighbors for ALL active postsynaptic neurons!
    std::vector<int32_t> active_nodes;
    for (int i = 0; i < N; ++i) if (in_deg[i] > 0) active_nodes.push_back(i);
    std::vector<std::vector<int32_t>> node_nbrs(N);
    #pragma omp parallel for schedule(dynamic, 128)
    for (size_t ai = 0; ai < active_nodes.size(); ++ai) {
        int32_t v = active_nodes[ai];
        int32_t gx = static_cast<int32_t>(std::floor(x[v] / 30.0f));
        int32_t gy = static_cast<int32_t>(std::floor(y[v] / 30.0f));
        int32_t gz = static_cast<int32_t>(std::floor(z[v] / 30.0f));
        std::vector<int32_t> nb;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = grid.find({fblock[v], gx + dx, gy + dy, gz + dz});
                    if (it == grid.end()) continue;
                    for (int32_t c : it->second) {
                        if (c != v && in_deg[c] > 0 && dist2(v, c) <= 900.0f && std::abs(log_din5[c] - log_din5[v]) <= 0.35)
                            nb.push_back(c);
                    }
                }
        node_nbrs[v] = std::move(nb);
    }
    std::cout << "Built CSR & 30um neighbor pools for " << active_nodes.size() << " nodes (EM=" << EM
              << ") in " << (omp_get_wtime() - t_start) << "s" << std::endl;

    // Observed ratios on syn>=5
    std::vector<std::vector<double>> obs_syn5(num_targets, std::vector<double>(5, 0.0));
    for (int t = 0; t < num_targets; ++t) {
        double of = 0.0;
        for (int32_t j : tidx[t]) if (din5[j] > 0) of += Pin5[5][j];
        for (int m = 0; m < 5; ++m) {
            double om = 0.0;
            for (int32_t j : tidx[t]) if (din5[j] > 0) om += Pin5[m][j];
            obs_syn5[t][m] = om / std::max(of, 1e-12);
        }
    }

    // ==========================================================================
    // NULL-1 (1,000 Perms): Whole-Brain Exact-Degree + 30 um + Fine-Block
    // Maslov-Sneppen Edge Swaps (10 full sweeps over all modulator edges +
    // 1,500,000 whole-brain random swaps per permutation!)
    // ==========================================================================
    t_start = omp_get_wtime();
    std::vector<std::vector<std::vector<double>>> null1_vals(
        num_targets, std::vector<std::vector<double>>(5, std::vector<double>(NPERM, 0.0)));
    uint64_t total_accepted_swaps = 0;

    #pragma omp parallel reduction(+:total_accepted_swaps)
    {
        std::vector<int32_t> v_cur(E5);
        std::vector<int32_t> cur_in(E5);
        std::vector<int32_t> cur_slot(E5);
        std::vector<double> new_din(N);
        std::vector<double> acc_mod[6];
        for (int m = 0; m < 6; ++m) acc_mod[m].resize(N, 0.0);

        auto try_swap_edge = [&](int32_t e1, Rng64& rng) -> bool {
            int32_t va = v_cur[e1];
            const auto& nb = node_nbrs[va];
            if (nb.empty()) return false;
            int32_t vb = nb[rng.bounded(static_cast<uint32_t>(nb.size()))];
            int32_t deg_b = in_deg[vb];
            int32_t slot_b = in_off[vb] + static_cast<int32_t>(rng.bounded(static_cast<uint32_t>(deg_b)));
            int32_t e2 = cur_in[slot_b];
            int32_t ua = u5[e1], ub = u5[e2];
            if (ua == vb || ub == va || ua == ub) return false;
            double w1 = w5[e1], w2 = w5[e2];
            double nd_a = new_din[va] - w1 + w2;
            double nd_b = new_din[vb] - w2 + w1;
            if (nd_a <= 1.0 || nd_b <= 1.0) return false;
            if (std::abs(std::log(nd_a) - log_din5[va]) > 0.40 || std::abs(std::log(nd_b) - log_din5[vb]) > 0.40) return false;
            // Execute O(1) swap
            int32_t slot_a = cur_slot[e1];
            v_cur[e1] = vb;
            v_cur[e2] = va;
            cur_in[slot_a] = e2;
            cur_in[slot_b] = e1;
            cur_slot[e1] = slot_b;
            cur_slot[e2] = slot_a;
            new_din[va] = nd_a;
            new_din[vb] = nd_b;
            return true;
        };

        #pragma omp for schedule(dynamic, 4)
        for (int p = 0; p < NPERM; ++p) {
            std::copy(v5.begin(), v5.end(), v_cur.begin());
            std::copy(base_in_edges.begin(), base_in_edges.end(), cur_in.begin());
            std::copy(base_edge_slot.begin(), base_edge_slot.end(), cur_slot.begin());
            std::copy(din5.begin(), din5.end(), new_din.begin());
            Rng64 rng(0xCAFEBABE12345678ULL + static_cast<uint64_t>(p) * 1000003ULL);
            uint64_t acc = 0;
            // 1,500,000 whole-brain background local swaps + 10 full sweeps over all modulator edges!
            for (int s = 0; s < 1500000; ++s) {
                int32_t e1 = static_cast<int32_t>(rng.bounded(static_cast<uint32_t>(E5)));
                if (try_swap_edge(e1, rng)) acc++;
            }
            for (int sw = 0; sw < 10; ++sw) {
                for (int i = 0; i < EM; ++i) {
                    if (try_swap_edge(mod_edges[i], rng)) acc++;
                }
            }
            total_accepted_swaps += acc;

            for (int m = 0; m < 6; ++m) std::fill(acc_mod[m].begin(), acc_mod[m].end(), 0.0);
            for (int e = 0; e < E5; ++e) {
                int c = pre_class[u5[e]];
                if (c == 0) continue;
                int32_t vv = v_cur[e];
                double pij = w5[e] / std::max(new_din[vv], 1.0);
                if (c == 5) {
                    acc_mod[5][vv] += pij;
                } else {
                    acc_mod[c - 1][vv] += pij;
                    acc_mod[4][vv] += pij;
                }
            }
            for (int t = 0; t < num_targets; ++t) {
                double nf = 0.0;
                for (int32_t j : tidx[t]) if (new_din[j] > 0) nf += acc_mod[5][j];
                double denom = std::max(nf, 1e-12);
                for (int m = 0; m < 5; ++m) {
                    double nm = 0.0;
                    for (int32_t j : tidx[t]) if (new_din[j] > 0) nm += acc_mod[m][j];
                    null1_vals[t][m][p] = nm / denom;
                }
            }
        }
    }
    std::vector<std::vector<PermStat>> null1_syn5(num_targets, std::vector<PermStat>(5));
    for (int t = 0; t < num_targets; ++t)
        for (int m = 0; m < 5; ++m)
            null1_syn5[t][m] = summarize(obs_syn5[t][m], null1_vals[t][m]);

    double mean_swaps = static_cast<double>(total_accepted_swaps) / NPERM;
    std::cout << "Finished Null-1 (" << NPERM << " perms, mean accepted 30um+block+degree swaps/perm="
              << mean_swaps << ") in " << (omp_get_wtime() - t_start) << "s" << std::endl;

    // ==========================================================================
    // NULL-3 (1,000 Perms on syn>=5): Postsynaptic 30 um + Fine-Block + Degree
    // Matched Modulator Bouton Redraw
    // ==========================================================================
    t_start = omp_get_wtime();
    std::vector<std::vector<std::vector<double>>> null3_vals(
        num_targets, std::vector<std::vector<double>>(5, std::vector<double>(NPERM, 0.0)));

    #pragma omp parallel
    {
        std::vector<double> acc_m[5];
        for (int m = 0; m < 5; ++m) acc_m[m].resize(N, 0.0);
        #pragma omp for schedule(static)
        for (int p = 0; p < NPERM; ++p) {
            for (int m = 0; m < 5; ++m) std::fill(acc_m[m].begin(), acc_m[m].end(), 0.0);
            Rng64 rng(0xFEEDFACE87654321ULL + static_cast<uint64_t>(p) * 7919ULL);
            for (int i = 0; i < EM; ++i) {
                int32_t e = mod_edges[i];
                int32_t v = v5[e];
                const auto& nb = node_nbrs[v];
                int32_t vp = nb.empty() ? v : nb[rng.bounded(static_cast<uint32_t>(nb.size()))];
                int c = pre_class[u5[e]];
                double pij = w5[e] / std::max(din5[vp], 1.0);
                acc_m[c - 1][vp] += pij;
                acc_m[4][vp] += pij;
            }
            for (int t = 0; t < num_targets; ++t) {
                double of = 0.0;
                for (int32_t j : tidx[t]) if (din5[j] > 0) of += Pin5[5][j];
                double denom = std::max(of, 1e-12);
                for (int m = 0; m < 5; ++m) {
                    double nm = 0.0;
                    for (int32_t j : tidx[t]) if (din5[j] > 0) nm += acc_m[m][j];
                    null3_vals[t][m][p] = nm / denom;
                }
            }
        }
    }
    std::vector<std::vector<PermStat>> null3_syn5(num_targets, std::vector<PermStat>(5));
    for (int t = 0; t < num_targets; ++t)
        for (int m = 0; m < 5; ++m)
            null3_syn5[t][m] = summarize(obs_syn5[t][m], null3_vals[t][m]);
    std::cout << "Finished Null-3 (" << NPERM << " perms, EM=" << EM << ") in " << (omp_get_wtime() - t_start) << "s" << std::endl;

    std::ofstream out("exp1_1000perm_results.json");
    out << "{\n  \"n_perm\": " << NPERM << ",\n  \"mean_accepted_swaps_null1\": " << mean_swaps
        << ",\n  \"mod_edges_syn5\": " << EM << ",\n  \"results\": {\n";
    auto write_stat = [&](const PermStat& s) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "{\"obs_ratio\": %.8f, \"null_mean\": %.8f, \"null_sd\": %.8f, \"fold_enrichment\": %.6f, \"z_score\": %.4f, \"p_enrich\": %.6f, \"p_deplete\": %.6f, \"n_ge\": %d, \"n_le\": %d}",
            s.obs, s.null_mean, s.null_sd, s.fold_over_null, s.z, s.p_ge, s.p_le, s.n_ge, s.n_le);
        out << buf;
    };
    for (int t = 0; t < num_targets; ++t) {
        out << "    \"" << tnames[t] << "\": {\n";
        out << "      \"fallback_frac_syn1\": " << fb_syn1[t] << ",\n";
        out << "      \"fallback_frac_syn5\": " << fb_syn5[t] << ",\n";
        const char* null_keys[4] = {"Null1_EdgeSwap_syn5", "Null2_MatchedTarget_syn1", "Null2_MatchedTarget_syn5", "Null3_BoutonRedraw_syn5"};
        const std::vector<std::vector<PermStat>>* null_ptrs[4] = {&null1_syn5, &null2_syn1, &null2_syn5, &null3_syn5};
        for (int nk = 0; nk < 4; ++nk) {
            out << "      \"" << null_keys[nk] << "\": {\n";
            for (int m = 0; m < 5; ++m) {
                out << "        \"" << mod_names[m] << "\": ";
                write_stat((*null_ptrs[nk])[t][m]);
                out << (m < 4 ? ",\n" : "\n");
            }
            out << "      }" << (nk < 3 ? ",\n" : "\n");
        }
        out << "    }" << (t < num_targets - 1 ? ",\n" : "\n");
    }
    out << "  }\n}\n";
    out.close();
    std::cout << "Wrote exp1_1000perm_results.json successfully!" << std::endl;
    return 0;
}
