// src/quditstim_v01.cpp — C ABI shared library + standalone AVX2 multi-thread CLI benchmark
//
// Build CLI (Linux/GCC or Clang):
//   g++ -O3 -std=c++20 -march=native -mavx2 -mbmi -pthread -Iinclude -DQUDITSTIM_BUILD_CLI src/quditstim_v01.cpp -o quditstim_bench
// Build shared lib (Linux):
//   g++ -O3 -std=c++20 -march=native -mavx2 -mbmi -fPIC -shared -pthread -Iinclude src/quditstim_v01.cpp -o libquditstim.so

#include "quditstim_core.hpp"
#include <fstream>
#include <iomanip>
#include <mutex>

#if defined(_WIN32)
#define QS_EXPORT extern "C" __declspec(dllexport)
#else
#define QS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct CodeRegistry {
    std::mutex mtx;
    std::vector<quditstim::CSSCodeF3> codes;
    int add(quditstim::CSSCodeF3 &&c) {
        std::lock_guard<std::mutex> lk(mtx);
        int id = int(codes.size());
        codes.push_back(std::move(c));
        return id;
    }
    const quditstim::CSSCodeF3 &get(int id) {
        std::lock_guard<std::mutex> lk(mtx);
        return codes.at(size_t(id));
    }
};
CodeRegistry &registry() {
    static CodeRegistry reg;
    return reg;
}
} // namespace

struct QuditSimOutC {
    uint64_t shots;
    uint64_t fails_corr;
    uint64_t acc_ps;
    uint64_t fails_ps;
    double seconds;
    int audit_unf_z;
    int audit_col_z;
    int audit_unf_x;
    int audit_col_x;
    int has_avx2;
};

QS_EXPORT int qs_self_test_f3_arithmetic() {
    using namespace quditstim;
    // Exhaustive check of all 9 pairs (a, b) in F_3^2 across lane 0..255
    auto make_const = [](int v) -> Trit256 {
        Mask256 lo = (v == 1) ? Mask256::all_ones() : Mask256::zero();
        Mask256 hi = (v == 2) ? Mask256::all_ones() : Mask256::zero();
        return load_trit256(lo, hi);
    };
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            Trit256 ta = make_const(a), tb = make_const(b);
            Trit256 sum = add3(ta, tb);
            Trit256 dif = sub3(ta, tb);
            Mask256 slo, shi, dlo, dhi;
            store_trit256(sum, slo, shi);
            store_trit256(dif, dlo, dhi);
            for (int lane = 0; lane < 256; ++lane) {
                if (get_lane_trit(slo, shi, lane) != (a + b) % 3) return 1;
                if (get_lane_trit(dlo, dhi, lane) != (a - b + 3) % 3) return 2;
            }
        }
    }
    return 0;
}

QS_EXPORT int qs_create_builtin(int code_type) {
    using namespace quditstim;
    switch (code_type) {
        case 0: return registry().add(make_pg23_13_1_4());
        case 1: return registry().add(make_golay_11_1_5());
        case 2: return registry().add(make_hamming_13_7_3());
        case 3: return registry().add(make_rotated_surface(3));
        case 4: return registry().add(make_rotated_surface(5));
        default: return -1;
    }
}

QS_EXPORT int qs_create_custom_css(int n, int mz, int mx, int k, int d,
                                   const int32_t *Hz_flat, const int32_t *Hx_flat,
                                   const int32_t *Lx_flat, const int32_t *Lz_flat,
                                   int n_flags, int auto_opt) {
    using namespace quditstim;
    CSSCodeF3 cd;
    cd.name = "Custom [[" + std::to_string(n) + "," + std::to_string(k) + "," + std::to_string(d) + "]]_3";
    cd.n = n; cd.k = k; cd.d = d;
    cd.z_stabs.H.assign(mz, std::vector<int>(n, 0));
    cd.x_stabs.H.assign(mx, std::vector<int>(n, 0));
    cd.Lx.assign(k, std::vector<int>(n, 0));
    cd.Lz.assign(k, std::vector<int>(n, 0));
    for (int r = 0; r < mz; ++r) for (int c = 0; c < n; ++c) cd.z_stabs.H[r][c] = ((Hz_flat[r*n+c]%3)+3)%3;
    for (int r = 0; r < mx; ++r) for (int c = 0; c < n; ++c) cd.x_stabs.H[r][c] = ((Hx_flat[r*n+c]%3)+3)%3;
    for (int r = 0; r < k; ++r) for (int c = 0; c < n; ++c) {
        cd.Lx[r][c] = ((Lx_flat[r*n+c]%3)+3)%3;
        cd.Lz[r][c] = ((Lz_flat[r*n+c]%3)+3)%3;
    }
    cd.z_stabs.n_flags = n_flags;
    cd.x_stabs.n_flags = n_flags;
    cd.build_decoders_and_compile_flags(auto_opt != 0);
    return registry().add(std::move(cd));
}

QS_EXPORT void qs_run_sim(int code_id, double p, int n_cycles, uint64_t shots,
                          int confirm_mode, int n_threads, uint64_t seed, QuditSimOutC *out) {
    using namespace quditstim;
    const auto &cd = registry().get(code_id);
    SimResult r = run_multiround_sim(cd, p, n_cycles, shots, static_cast<ConfirmMode>(confirm_mode), n_threads, seed);
    out->shots = r.shots;
    out->fails_corr = r.fails_corr;
    out->acc_ps = r.acc_ps;
    out->fails_ps = r.fails_ps;
    out->seconds = r.seconds;
    out->audit_unf_z = cd.audit.unflagged_1f_z_fails;
    out->audit_col_z = cd.audit.flagged_1f_z_cols;
    out->audit_unf_x = cd.audit.unflagged_1f_x_fails;
    out->audit_col_x = cd.audit.flagged_1f_x_cols;
    out->has_avx2 = QUDITSTIM_HAS_AVX2;
}

#ifdef QUDITSTIM_BUILD_CLI
int main(int argc, char **argv) {
    using namespace quditstim;
    uint64_t base_shots = 8192000ULL;
    int hw_threads = std::max(1u, std::thread::hardware_concurrency());
    std::string json_out_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--shots" && i + 1 < argc) base_shots = std::stoull(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) hw_threads = std::stoi(argv[++i]);
        else if (arg == "--json" && i + 1 < argc) json_out_path = argv[++i];
    }

    if (qs_self_test_f3_arithmetic() != 0) {
        std::cerr << "[FATAL] F_3 bit-sliced arithmetic self-test FAILED!\n";
        return 1;
    }

    std::cout << "====================================================================================================\n";
    std::cout << "QuditStim v0.1 | SIMD=" << (QUDITSTIM_HAS_AVX2 ? "AVX2 256-way" : "SWAR 64-way")
              << " | Threads=" << hw_threads << " | F_3 6-op Bit-Sliced Pauli-Frame Engine\n";
    std::cout << "====================================================================================================\n";

    std::vector<CSSCodeF3> suite;
    suite.push_back(make_pg23_13_1_4());
    suite.push_back(make_golay_11_1_5());
    suite.push_back(make_hamming_13_7_3());
    suite.push_back(make_rotated_surface(3));
    suite.push_back(make_rotated_surface(5));

    std::cout << "\n[1] AUTOMATIC FLAG-FT COMPILER — EXHAUSTIVE 1-FAULT AUDIT (ALL 2-QUTRIT GATES):\n";
    std::cout << "  " << std::left << std::setw(26) << "Code"
              << " | Flg | Unf-Z | Col-Z | Unf-X | Col-X | Status\n";
    std::cout << "  -------------------------------------------------------------------------------------\n";
    bool all_audit_ok = true;
    for (const auto &c : suite) {
        bool ok = (c.audit.unflagged_1f_z_fails == 0 && c.audit.flagged_1f_z_cols == 0 &&
                   c.audit.unflagged_1f_x_fails == 0 && c.audit.flagged_1f_x_cols == 0);
        all_audit_ok = all_audit_ok && ok;
        std::cout << "  " << std::left << std::setw(26) << c.name
                  << " | " << std::right << std::setw(3) << c.z_stabs.n_flags
                  << " | " << std::setw(5) << c.audit.unflagged_1f_z_fails
                  << " | " << std::setw(5) << c.audit.flagged_1f_z_cols
                  << " | " << std::setw(5) << c.audit.unflagged_1f_x_fails
                  << " | " << std::setw(5) << c.audit.flagged_1f_x_cols
                  << " | " << (ok ? "PASS (d_circ >= 3)" : "FAIL") << "\n";
    }
    if (!all_audit_ok) return 2;

    std::cout << "\n[2] CONFIRMATION MODE ABLATION ON PG(2,3) [[13,1,4]]_3 (2 cycles, " << base_shots << " shots/pt):\n";
    std::cout << "  Confirm Mode         |   p=3e-4 (p_L) |   p=6e-4 (p_L) |   p=1e-3 (p_L) | alpha | Pref C=pL/2p^2 | Mshots/s\n";
    std::cout << "  -----------------------------------------------------------------------------------------------------------\n";
    const std::array<std::pair<const char*, ConfirmMode>, 3> modes = {{
        {"FullBare            ", ConfirmMode::FullBare},
        {"TargetedBare        ", ConfirmMode::TargetedBare},
        {"TargetedFlagged     ", ConfirmMode::TargetedFlagged},
    }};
    for (auto [mname, cm] : modes) {
        auto r1 = run_multiround_sim(suite[0], 3e-4, 2, base_shots, cm, hw_threads, 101);
        auto r2 = run_multiround_sim(suite[0], 6e-4, 2, base_shots, cm, hw_threads, 102);
        auto r3 = run_multiround_sim(suite[0], 1e-3, 2, base_shots, cm, hw_threads, 103);
        double alpha = std::log(r3.p_L_corr() / std::max(r1.p_L_corr(), 1e-12)) / std::log(1e-3 / 3e-4);
        double pref = r1.p_L_corr() / (2.0 * 3e-4 * 3e-4);
        std::cout << "  " << mname
                  << " | " << std::scientific << std::setprecision(3) << std::setw(14) << r1.p_L_corr()
                  << " | " << std::setw(14) << r2.p_L_corr()
                  << " | " << std::setw(14) << r3.p_L_corr()
                  << " | " << std::fixed << std::setprecision(2) << std::setw(5) << alpha
                  << " | " << std::setw(14) << std::setprecision(0) << pref
                  << " | " << std::setprecision(1) << std::setw(8) << r1.mshots_per_sec() << "\n";
    }

    std::cout << "\n[3] MULTI-ROUND BENCHMARK SUITE (2 FT cycles, TargetedBare, AVX2 " << hw_threads << " threads):\n";
    std::cout << "  " << std::left << std::setw(26) << "Code"
              << " |  p=3e-4 p_L |  p=1e-3 p_L | alpha | PS @1e-3 (fails/acc, accept) | Mshots/s (p=3e-4)\n";
    std::cout << "  ---------------------------------------------------------------------------------------------------------------\n";

    struct RowSummary {
        std::string name;
        int n_flags;
        double p3e4, p6e4, p1e3, p2e3, alpha, ps_accept, mshots_2cyc, mshots_1cyc;
        uint64_t ps_fails, ps_acc;
    };
    std::vector<RowSummary> rows;

    for (size_t i = 0; i < suite.size(); ++i) {
        uint64_t sh = base_shots;
        auto r1 = run_multiround_sim(suite[i], 3e-4, 2, sh, ConfirmMode::TargetedBare, hw_threads, 200 + i);
        auto r2 = run_multiround_sim(suite[i], 6e-4, 2, sh, ConfirmMode::TargetedBare, hw_threads, 250 + i);
        auto r3 = run_multiround_sim(suite[i], 1e-3, 2, sh, ConfirmMode::TargetedBare, hw_threads, 300 + i);
        auto r4 = run_multiround_sim(suite[i], 2e-3, 2, sh, ConfirmMode::TargetedBare, hw_threads, 350 + i);
        double alpha = std::log(r3.p_L_corr() / std::max(r1.p_L_corr(), 1e-12)) / std::log(1e-3 / 3e-4);
        std::cout << "  " << std::left << std::setw(26) << suite[i].name
                  << " | " << std::scientific << std::setprecision(2) << std::setw(11) << r1.p_L_corr()
                  << " | " << std::setw(11) << r3.p_L_corr()
                  << " | " << std::fixed << std::setprecision(2) << std::setw(5) << alpha
                  << " | " << std::setw(3) << r3.fails_ps << "/" << std::setw(7) << r3.acc_ps
                  << " (" << std::setw(5) << std::setprecision(1) << r3.accept_pct() << "%)"
                  << "       | " << std::setw(8) << std::setprecision(1) << r1.mshots_per_sec() << "\n";
        rows.push_back({suite[i].name, suite[i].z_stabs.n_flags, r1.p_L_corr(), r2.p_L_corr(), r3.p_L_corr(), r4.p_L_corr(),
                        alpha, r3.accept_pct(), r1.mshots_per_sec(), 0.0, r3.fails_ps, r3.acc_ps});
    }

    uint64_t peak_shots = base_shots * 2ULL;
    std::cout << "\n[4] PEAK THROUGHPUT AVX2 + " << hw_threads << " THREADS (" << peak_shots << " shots, 1 FT cycle @ p=3e-4):\n";
    for (size_t idx = 0; idx < suite.size(); ++idx) {
        uint64_t psh = peak_shots;
        auto rp = run_multiround_sim(suite[idx], 3e-4, 1, psh, ConfirmMode::TargetedBare, hw_threads, 900 + idx);
        rows[idx].mshots_1cyc = rp.mshots_per_sec();
        std::cout << "  " << std::left << std::setw(26) << suite[idx].name
                  << ": " << std::fixed << std::setprecision(2) << std::setw(7) << rp.mshots_per_sec()
                  << " Mshots/s  (" << std::setprecision(3) << rp.seconds << "s)\n";
    }

    if (!json_out_path.empty()) {
        std::ofstream jf(json_out_path);
        jf << "{\n  \"simd\": \"" << (QUDITSTIM_HAS_AVX2 ? "AVX2_256way" : "SWAR_64way") << "\",\n"
           << "  \"threads\": " << hw_threads << ",\n"
           << "  \"base_shots\": " << base_shots << ",\n"
           << "  \"codes\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto &rw = rows[i];
            jf << "    {\"name\": \"" << rw.name << "\", \"flags\": " << rw.n_flags
               << ", \"p3e4\": " << std::scientific << std::setprecision(16) << rw.p3e4
               << ", \"p6e4\": " << rw.p6e4
               << ", \"p1e3\": " << rw.p1e3
               << ", \"p2e3\": " << rw.p2e3
               << ", \"alpha\": " << std::fixed << std::setprecision(3) << rw.alpha
               << ", \"ps_fails\": " << rw.ps_fails
               << ", \"ps_acc\": " << rw.ps_acc
               << ", \"ps_accept_pct\": " << std::setprecision(2) << rw.ps_accept
               << ", \"mshots_2cyc\": " << rw.mshots_2cyc
               << ", \"mshots_1cyc\": " << rw.mshots_1cyc << "}"
               << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
        std::cout << "\n[OK] Benchmark JSON written to: " << json_out_path << "\n";
    }
    return 0;
}
#endif
