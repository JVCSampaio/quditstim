#pragma once
// =============================================================================
// QuditStim v0.1 — Bit-Sliced SIMD (AVX2 256-way / SWAR 64-way) F_3 Pauli-Frame
// Simulator & Automatic Flag-FT Compiler for Qutrit CSS Quantum Error Correction
//
// Highlights:
//   - Bit-sliced F_3 arithmetic (lo, hi bitplanes: 0=(0,0), 1=(1,0), 2=(0,1)):
//       * Negation / multiply-by-2 (-a == 2a mod 3): 0 instructions (swap lo, hi).
//       * Addition (a + b) mod 3: 6 bitwise ops (classic finite-field bit-slicing,
//         e.g. M4RIE, mapped here to 256-way AVX2 vpxor/vpor/vpandn Pauli frames).
//   - Automatic Flag-FT compiler (0, 1, or 2 flag qutrits per stabilizer):
//       * Automatic +1/+2 CSUM interleaving (raises [[13,1,4]]_3 d_PS to 4).
//       * Exhaustive 1-fault circuit verification (all prep, 2-qutrit 80-Pauli
//         CSUM gates, flag gates, and readout faults) + automatic permutation search.
//   - Multi-round Chao-Reichardt protocols:
//       * ConfirmMode::FullBare        (all X+Z stabs bare when anything triggers)
//       * ConfirmMode::TargetedBare    (only triggered X or Z sector re-measured bare)
//       * ConfirmMode::TargetedFlagged (only triggered sector re-measured with flags)
//   - Built-in verified F_3 CSS benchmark suite:
//       1) PG(2,3) [[13, 1, 4]]_3     (1 flag, interleaved CSUMs, Clifford transversal)
//       2) Golay   [[11, 1, 5]]_3     (1 flag, d=5, t=2 errors correctable)
//       3) Hamming [[13, 7, 3]]_3     (2 flags, rate 7/13, compiler-optimized orders)
//       4) Surface [[9, 1, 3]]_3      (0 flags, anti-hook N/Z schedule)
//       5) Surface [[25, 1, 5]]_3     (0 flags, anti-hook N/Z schedule, d=5!)
// =============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define QUDITSTIM_HAS_AVX2 1
#else
#define QUDITSTIM_HAS_AVX2 0
#endif

namespace quditstim {

// -----------------------------------------------------------------------------
// Fast xoshiro256** PRNG + Geometric Skip Sampler
// -----------------------------------------------------------------------------
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed = 0x123456789abcdef0ULL) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        uint64_t res = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline double next_f64() { return (next() >> 11) * (1.0 / 9007199254740992.0); }

    // Samples 64-bit Bernoulli(p) mask in O(64*p) expected time using geometric skip
    inline uint64_t sample_mask64(double p, double inv_log1mp) {
        if (p <= 0.0) return 0ULL;
        uint64_t mask = 0ULL;
        int pos = -1;
        while (true) {
            double u = next_f64();
            if (u <= 0.0) u = 1e-18;
            int skip = int(std::floor(std::log(u) * inv_log1mp));
            pos += 1 + skip;
            if (pos >= 64) break;
            mask |= (1ULL << pos);
        }
        return mask;
    }

    // 100%-exact 256-lane Bernoulli(p) sampler: skips 100% of std::log() calls when no lane fires!
    inline bool sample_mask256(double p_none256, double inv_log1mp, uint64_t out[4]) {
        double v = next_f64();
        if (v <= p_none256) return false;
        if (v <= 0.0) v = 1e-18;
        out[0] = out[1] = out[2] = out[3] = 0ULL;
        int pos = int(std::floor(std::log(v) * inv_log1mp));
        while (pos < 256) {
            out[pos >> 6] |= (1ULL << (pos & 63));
            double u = next_f64();
            if (u <= 0.0) u = 1e-18;
            pos += 1 + int(std::floor(std::log(u) * inv_log1mp));
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// 256-Way SIMD Bit-Sliced F_3 Word (AVX2 native or 4x uint64_t portable fallback)
// -----------------------------------------------------------------------------
struct Mask256 {
    uint64_t w[4] = {0, 0, 0, 0};
    static inline Mask256 all_ones() { return {~0ULL, ~0ULL, ~0ULL, ~0ULL}; }
    static inline Mask256 zero() { return {0, 0, 0, 0}; }
    inline bool any() const { return (w[0] | w[1] | w[2] | w[3]) != 0ULL; }
    inline int popcount() const {
        return std::popcount(w[0]) + std::popcount(w[1])
             + std::popcount(w[2]) + std::popcount(w[3]);
    }
    inline Mask256 operator&(const Mask256 &o) const { return {w[0]&o.w[0], w[1]&o.w[1], w[2]&o.w[2], w[3]&o.w[3]}; }
    inline Mask256 operator|(const Mask256 &o) const { return {w[0]|o.w[0], w[1]|o.w[1], w[2]|o.w[2], w[3]|o.w[3]}; }
    inline Mask256 operator~() const { return {~w[0], ~w[1], ~w[2], ~w[3]}; }
    inline Mask256 &operator|=(const Mask256 &o) { w[0]|=o.w[0]; w[1]|=o.w[1]; w[2]|=o.w[2]; w[3]|=o.w[3]; return *this; }
    inline Mask256 &operator&=(const Mask256 &o) { w[0]&=o.w[0]; w[1]&=o.w[1]; w[2]&=o.w[2]; w[3]&=o.w[3]; return *this; }
    inline void set_bit(int lane) { w[lane >> 6] |= (1ULL << (lane & 63)); }
    inline bool get_bit(int lane) const { return (w[lane >> 6] >> (lane & 63)) & 1ULL; }
};

struct alignas(32) Trit256 {
#if QUDITSTIM_HAS_AVX2
    __m256i lo;
    __m256i hi;
    static inline Trit256 zero() { return {_mm256_setzero_si256(), _mm256_setzero_si256()}; }
#else
    uint64_t lo[4];
    uint64_t hi[4];
    static inline Trit256 zero() { return {{0,0,0,0}, {0,0,0,0}}; }
#endif
};

static inline Trit256 add3(const Trit256 &a, const Trit256 &b) {
#if QUDITSTIM_HAS_AVX2
    // 6 AVX2 instructions for 256 parallel F_3 additions!
    __m256i s0 = _mm256_xor_si256(a.lo, b.lo);
    __m256i s1 = _mm256_xor_si256(a.hi, b.hi);
    __m256i r0 = _mm256_andnot_si256(s1, _mm256_or_si256(s0, a.hi));
    __m256i r1 = _mm256_andnot_si256(s0, _mm256_or_si256(s1, a.lo));
    return {r0, r1};
#else
    Trit256 r;
    for (int i = 0; i < 4; ++i) {
        uint64_t s0 = a.lo[i] ^ b.lo[i];
        uint64_t s1 = a.hi[i] ^ b.hi[i];
        r.lo[i] = (s0 | a.hi[i]) & ~s1;
        r.hi[i] = (s1 | a.lo[i]) & ~s0;
    }
    return r;
#endif
}

static inline Trit256 neg3(const Trit256 &a) {
    return {a.hi, a.lo}; // 0 instructions!
}

static inline Trit256 sub3(const Trit256 &a, const Trit256 &b) {
    return add3(a, neg3(b));
}

static inline Trit256 mask_trit(const Trit256 &a, const Mask256 &m) {
#if QUDITSTIM_HAS_AVX2
    __m256i mv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(m.w));
    return {_mm256_and_si256(a.lo, mv), _mm256_and_si256(a.hi, mv)};
#else
    Trit256 r;
    for (int i = 0; i < 4; ++i) { r.lo[i] = a.lo[i] & m.w[i]; r.hi[i] = a.hi[i] & m.w[i]; }
    return r;
#endif
}

static inline Mask256 nonzero_mask(const Trit256 &a) {
    Mask256 out;
#if QUDITSTIM_HAS_AVX2
    __m256i nz = _mm256_or_si256(a.lo, a.hi);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out.w), nz);
#else
    for (int i = 0; i < 4; ++i) out.w[i] = a.lo[i] | a.hi[i];
#endif
    return out;
}

static inline Trit256 load_trit256(const Mask256 &lo_m, const Mask256 &hi_m) {
#if QUDITSTIM_HAS_AVX2
    return {
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lo_m.w)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(hi_m.w))
    };
#else
    Trit256 r;
    for (int i = 0; i < 4; ++i) { r.lo[i] = lo_m.w[i]; r.hi[i] = hi_m.w[i]; }
    return r;
#endif
}

static inline void store_trit256(const Trit256 &t, Mask256 &lo_m, Mask256 &hi_m) {
#if QUDITSTIM_HAS_AVX2
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(lo_m.w), t.lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(hi_m.w), t.hi);
#else
    for (int i = 0; i < 4; ++i) { lo_m.w[i] = t.lo[i]; hi_m.w[i] = t.hi[i]; }
#endif
}

static inline int get_lane_trit(const Mask256 &lo_m, const Mask256 &hi_m, int lane) {
    int wi = lane >> 6, bi = lane & 63;
    if ((lo_m.w[wi] >> bi) & 1ULL) return 1;
    if ((hi_m.w[wi] >> bi) & 1ULL) return 2;
    return 0;
}

// -----------------------------------------------------------------------------
// Linear Algebra Helpers over F_3
// -----------------------------------------------------------------------------
inline int rank_mod3(std::vector<std::vector<int>> A) {
    int R = int(A.size());
    if (R == 0) return 0;
    int C = int(A[0].size());
    int r = 0;
    for (int c = 0; c < C && r < R; ++c) {
        int piv = -1;
        for (int i = r; i < R; ++i) if (A[i][c] % 3 != 0) { piv = i; break; }
        if (piv < 0) continue;
        std::swap(A[r], A[piv]);
        if (A[r][c] % 3 == 2) for (int j = 0; j < C; ++j) A[r][j] = (A[r][j] * 2) % 3;
        for (int i = 0; i < R; ++i) if (i != r && A[i][c] % 3 != 0) {
            int f = A[i][c] % 3;
            for (int j = 0; j < C; ++j) A[i][j] = (A[i][j] - f * A[r][j] + 9) % 3;
        }
        ++r;
    }
    return r;
}

inline std::vector<std::vector<int>> nullspace_mod3(std::vector<std::vector<int>> A) {
    int R = int(A.size()), C = int(A[0].size());
    std::vector<int> pivs;
    int r = 0;
    for (int c = 0; c < C && r < R; ++c) {
        int piv = -1;
        for (int i = r; i < R; ++i) if (A[i][c] % 3 != 0) { piv = i; break; }
        if (piv < 0) continue;
        std::swap(A[r], A[piv]);
        if (A[r][c] % 3 == 2) for (int j = 0; j < C; ++j) A[r][j] = (A[r][j] * 2) % 3;
        for (int i = 0; i < R; ++i) if (i != r && A[i][c] % 3 != 0) {
            int f = A[i][c] % 3;
            for (int j = 0; j < C; ++j) A[i][j] = (A[i][j] - f * A[r][j] + 9) % 3;
        }
        pivs.push_back(c); ++r;
    }
    std::vector<int> frees;
    for (int c = 0; c < C; ++c)
        if (std::find(pivs.begin(), pivs.end(), c) == pivs.end()) frees.push_back(c);
    std::vector<std::vector<int>> N(frees.size(), std::vector<int>(C, 0));
    for (size_t i = 0; i < frees.size(); ++i) {
        N[i][frees[i]] = 1;
        for (size_t pr = 0; pr < pivs.size(); ++pr)
            N[i][pivs[pr]] = (3 - (A[pr][frees[i]] % 3)) % 3;
    }
    return N;
}

// -----------------------------------------------------------------------------
// Generic Ternary CSS Code + Automatic Flag-FT Compiler
// -----------------------------------------------------------------------------
enum class ConfirmMode : int {
    FullBare        = 0,  // Re-measure ALL X+Z stabilizers bare if anything triggers
    TargetedBare    = 1,  // Re-measure ONLY the triggered X or Z sector bare
    TargetedFlagged = 2,  // Re-measure ONLY the triggered sector with flags
};

struct SectorData {
    // Checks errors of one Pauli type (e.g. Z-stabs detect X errors; X-stabs detect Z errors)
    int m = 0;                              // number of stabilizers
    int n = 0;                              // number of data qutrits
    std::vector<std::vector<int>> H;        // [m][n] entries in {0,1,2}
    std::vector<std::vector<int>> ord;      // [m][wt] CSUM qutrit schedule
    std::vector<std::vector<int>> gval;     // [m][wt] nonzero coefficients along ord
    int n_flags = 0;                        // 0, 1, or 2 flags per stabilizer
    std::vector<uint8_t> dense_filled;
    bool dense_mld = false;                 // true if m <= 6 (3^m <= 729 exact MLD table)
    int n_syn = 1;
    std::vector<int> pow3;

    // Dense exact MLD table: [n_syn * n] (when dense_mld == true)
    std::vector<int8_t> corr_base;
    // Flag-conditioned dense tables: key = (r * 8 + f_code - 1), where f_code in 1..2 (1-flag) or 1..8 (2-flag)
    std::vector<std::vector<int8_t>> ft_tables;

    // Sparse exact weight<=2 lookup table (for large m like Surface d=5 where m=12!)
    std::unordered_map<uint64_t, std::vector<int8_t>> sparse_mld;

    inline uint64_t syndrome_id(const int8_t *v) const {
        uint64_t s = 0;
        for (int r = 0; r < m; ++r) {
            int acc = 0;
            for (size_t k = 0; k < ord[r].size(); ++k) acc += gval[r][k] * v[ord[r][k]];
            s = s * 3ULL + uint64_t(acc % 3);
        }
        return s;
    }

    // Returns true when the correction has the requested syndrome.
    inline bool decode_base(uint64_t syn, int8_t *out) const {
        if (syn == 0) { std::memset(out, 0, n); return true; }
        if (dense_mld) {
            std::memcpy(out, corr_base.data() + syn * n, n);
            return dense_filled[syn] != 0;
        }
        auto it = sparse_mld.find(syn);
        if (it != sparse_mld.end()) {
            std::memcpy(out, it->second.data(), n);
            return true;
        }
        // Fast greedy min-syndrome-weight fallback for weight >= 3 errors in large codes (e.g. d=5 surface)
        std::memset(out, 0, n);
        int cur_s[32];
        uint64_t tmp = syn;
        for (int r = m - 1; r >= 0; --r) { cur_s[r] = int(tmp % 3); tmp /= 3; }
        for (int step = 0; step < 5; ++step) {
            int cur_wt = 0;
            for (int r = 0; r < m; ++r) cur_wt += (cur_s[r] != 0);
            if (cur_wt == 0) return true;
            int best_q = -1, best_a = 0, best_wt = cur_wt;
            for (int q = 0; q < n; ++q) {
                for (int a = 1; a <= 2; ++a) {
                    int w = 0;
                    for (int r = 0; r < m; ++r) {
                        int nv = (cur_s[r] - a * H[r][q] + 9) % 3;
                        w += (nv != 0);
                    }
                    if (w < best_wt) { best_wt = w; best_q = q; best_a = a; }
                }
            }
            if (best_q < 0) return false;
            out[best_q] = int8_t((out[best_q] + best_a) % 3);
            for (int r = 0; r < m; ++r) cur_s[r] = (cur_s[r] - best_a * H[r][best_q] + 9) % 3;
        }
        return std::all_of(cur_s, cur_s + m, [](int value) { return value == 0; });
    }

    inline void decode_flagged(int flag_r, int flag_code, uint64_t syn, int8_t *out) const {
        if (dense_mld && flag_r >= 0 && flag_code > 0) {
            size_t tid = size_t(flag_r) * 8 + size_t(flag_code - 1);
            if (tid < ft_tables.size() && !ft_tables[tid].empty()) {
                std::memcpy(out, ft_tables[tid].data() + syn * n, n);
                return;
            }
        }
        decode_base(syn, out);
    }
};

struct AuditReport {
    int unflagged_1f_z_fails = 0;
    int flagged_1f_z_cols = 0;
    int unflagged_1f_x_fails = 0;
    int flagged_1f_x_cols = 0;
};

struct CSSCodeF3 {
    std::string name;
    int n = 0;
    int k = 0;
    int d = 0;
    // Z-stabs detect X errors (and their hooks generate Z errors!)
    // X-stabs detect Z errors (and their hooks generate X errors!)
    SectorData z_stabs; // H_Z (measures X syndrome)
    SectorData x_stabs; // H_X (measures Z syndrome)
    std::vector<std::vector<int>> Lx; // [k][n] logical X (commutes with H_Z, anticommutes with L_Z)
    std::vector<std::vector<int>> Lz; // [k][n] logical Z (commutes with H_X, anticommutes with L_X)
    AuditReport audit;

    void build_decoders_and_compile_flags(bool auto_optimize_orders = true) {
        auto init_sector = [&](SectorData &sec, const std::vector<std::vector<int>> &H_mat, int nf,
                               const std::vector<std::vector<int>> *custom_ord) {
            sec.m = int(H_mat.size());
            sec.n = n;
            sec.H = H_mat;
            sec.n_flags = nf;
            sec.ord.resize(sec.m);
            sec.gval.resize(sec.m);
            for (int r = 0; r < sec.m; ++r) {
                if (custom_ord && !(*custom_ord)[r].empty()) {
                    sec.ord[r] = (*custom_ord)[r];
                } else {
                    // Default automatic +1/+2 interleaving (prevents contiguous same-sign hooks!)
                    std::vector<int> p1, p2;
                    for (int c = 0; c < n; ++c) {
                        if (H_mat[r][c] == 1) p1.push_back(c);
                        else if (H_mat[r][c] == 2) p2.push_back(c);
                    }
                    size_t mx = std::max(p1.size(), p2.size());
                    for (size_t i = 0; i < mx; ++i) {
                        if (i < p1.size()) sec.ord[r].push_back(p1[i]);
                        if (i < p2.size()) sec.ord[r].push_back(p2[i]);
                    }
                }
                sec.gval[r].clear();
                for (int q : sec.ord[r]) sec.gval[r].push_back(H_mat[r][q]);
            }
            sec.pow3.resize(sec.m);
            int p = 1;
            for (int r = sec.m - 1; r >= 0; --r) { sec.pow3[r] = p; p *= 3; }
            sec.dense_mld = (sec.m <= 6);
            if (sec.dense_mld) {
                sec.n_syn = p;
                sec.corr_base.assign(size_t(sec.n_syn) * n, 0);
                auto &filled = sec.dense_filled;
                filled.assign(sec.n_syn, 0);
                filled[0] = 1;
                int n_fill = 1;
                std::vector<int8_t> e(n, 0);
                auto try_add = [&]() {
                    uint64_t s = sec.syndrome_id(e.data());
                    if (!filled[s]) {
                        filled[s] = 1;
                        std::memcpy(sec.corr_base.data() + s * n, e.data(), n);
                        ++n_fill;
                    }
                };
                // Weight 1
                for (int i = 0; i < n; ++i)
                    for (int a = 1; a <= 2; ++a) { e[i] = int8_t(a); try_add(); e[i] = 0; }
                // Weight 2
                for (int i = 0; i < n && n_fill < sec.n_syn; ++i)
                    for (int j = i + 1; j < n && n_fill < sec.n_syn; ++j)
                        for (int a = 1; a <= 2; ++a) for (int b = 1; b <= 2; ++b) {
                            e[i] = int8_t(a); e[j] = int8_t(b); try_add(); e[i] = e[j] = 0;
                        }
                // Weight 3
                for (int i = 0; i < n && n_fill < sec.n_syn; ++i)
                    for (int j = i + 1; j < n && n_fill < sec.n_syn; ++j)
                        for (int kk = j + 1; kk < n && n_fill < sec.n_syn; ++kk)
                            for (int a = 1; a <= 2; ++a) for (int b = 1; b <= 2; ++b) for (int c = 1; c <= 2; ++c) {
                                e[i]=int8_t(a); e[j]=int8_t(b); e[kk]=int8_t(c); try_add();
                                e[i]=e[j]=e[kk]=0;
                            }
            } else {
                // Sparse exact lookup for all weight 1 and weight 2 errors (exact for d <= 5!)
                sec.sparse_mld.clear();
                std::vector<int8_t> e(n, 0);
                for (int i = 0; i < n; ++i)
                    for (int a = 1; a <= 2; ++a) {
                        e[i] = int8_t(a);
                        uint64_t s = sec.syndrome_id(e.data());
                        if (!sec.sparse_mld.count(s)) sec.sparse_mld[s] = e;
                        e[i] = 0;
                    }
                for (int i = 0; i < n; ++i)
                    for (int j = i + 1; j < n; ++j)
                        for (int a = 1; a <= 2; ++a) for (int b = 1; b <= 2; ++b) {
                            e[i] = int8_t(a); e[j] = int8_t(b);
                            uint64_t s = sec.syndrome_id(e.data());
                            if (!sec.sparse_mld.count(s)) sec.sparse_mld[s] = e;
                            e[i] = e[j] = 0;
                        }
            }
        };

        // Keep any pre-set custom schedules if already populated
        std::vector<std::vector<int>> custom_z = z_stabs.ord;
        std::vector<std::vector<int>> custom_x = x_stabs.ord;
        init_sector(z_stabs, z_stabs.H, z_stabs.n_flags, custom_z.empty() ? nullptr : &custom_z);
        init_sector(x_stabs, x_stabs.H, x_stabs.n_flags, custom_x.empty() ? nullptr : &custom_x);

        // Compile Flag-FT tables and audit 1-faults for BOTH sectors!
        // Z-stabs produce Z-hooks (checked by x_stabs & Lx); X-stabs produce X-hooks (checked by z_stabs & Lz).
        compile_sector_flags(true,  auto_optimize_orders, audit.unflagged_1f_z_fails, audit.flagged_1f_z_cols);
        compile_sector_flags(false, auto_optimize_orders, audit.unflagged_1f_x_fails, audit.flagged_1f_x_cols);
    }

    // Checks if residual error v has any nontrivial logical component against L_mat
    inline bool has_logical(const std::vector<std::vector<int>> &L_mat, const int8_t *v) const {
        for (const auto &row : L_mat) {
            int dot = 0;
            for (int q = 0; q < n; ++q) dot += row[q] * v[q];
            if (dot % 3 != 0) return true;
        }
        return false;
    }

    // Enumerates ALL 1-fault events on stabilizer r of `meas_sec` (is_z_stab=true -> Z-hooks; false -> X-hooks)
    struct FaultEvent { int f_code; std::vector<int8_t> err; };

    std::vector<FaultEvent> enumerate_1faults(bool is_z_stab, int r, const std::vector<int> &ord_r) const {
        const SectorData &meas = is_z_stab ? z_stabs : x_stabs;
        int w = int(ord_r.size());
        int nf = (w >= 4) ? meas.n_flags : 0;
        std::vector<FaultEvent> evts;

        auto sim_one = [&](int site, int d1, int d2) {
            std::vector<int8_t> ed(n, 0);
            int a = 0, f1 = 0, f2 = 0;
            int sgn = is_z_stab ? 2 : 1; // -1 mod 3 == 2 for Z-hooks; +1 for X-hooks
            int s_f_on = is_z_stab ? 2 : 1;
            int s_f_off = is_z_stab ? 1 : 2;
            // For 2-flag (weight 9): F1 spans G1..G5, F2 spans G4..G7 (overlapping intervals!)
            int f1_on_after = 0;
            int f2_on_after = (nf == 2) ? (w / 3) : -1;
            int f1_off_after = (nf == 2) ? ((2 * w) / 3 - 1) : (w - 2);
            int f2_off_after = (nf == 2) ? (w - 2) : -1;

            int cur_site = 0;
            if (nf >= 1) { if (site == cur_site) f1 = d1; ++cur_site; }
            if (nf == 2) { if (site == cur_site) f2 = d1; ++cur_site; }

            for (int idx = 0; idx < w; ++idx) {
                int q = ord_r[idx];
                int gq = meas.H[r][q];
                ed[q] = int8_t((ed[q] + sgn * gq * a) % 3);
                if (site == cur_site) {
                    if (is_z_stab) { ed[q] = int8_t((ed[q] + d1) % 3); a = (a + d2) % 3; }
                    else           { a = (a + d1) % 3; ed[q] = int8_t((ed[q] + d2) % 3); }
                }
                ++cur_site;

                if (nf >= 1 && idx == f1_on_after) {
                    f1 = (f1 + s_f_on * a) % 3;
                    if (site == cur_site) {
                        if (is_z_stab) { f1 = (f1 + d1) % 3; a = (a + d2) % 3; }
                        else           { a = (a + d1) % 3; f1 = (f1 + d2) % 3; }
                    }
                    ++cur_site;
                }
                if (nf == 2 && idx == f2_on_after) {
                    f2 = (f2 + s_f_on * a) % 3;
                    if (site == cur_site) {
                        if (is_z_stab) { f2 = (f2 + d1) % 3; a = (a + d2) % 3; }
                        else           { a = (a + d1) % 3; f2 = (f2 + d2) % 3; }
                    }
                    ++cur_site;
                }
                if (nf >= 1 && idx == f1_off_after) {
                    f1 = (f1 + s_f_off * a) % 3;
                    if (site == cur_site) {
                        if (is_z_stab) { f1 = (f1 + d1) % 3; a = (a + d2) % 3; }
                        else           { a = (a + d1) % 3; f1 = (f1 + d2) % 3; }
                    }
                    ++cur_site;
                }
                if (nf == 2 && idx == f2_off_after) {
                    f2 = (f2 + s_f_off * a) % 3;
                    if (site == cur_site) {
                        if (is_z_stab) { f2 = (f2 + d1) % 3; a = (a + d2) % 3; }
                        else           { a = (a + d1) % 3; f2 = (f2 + d2) % 3; }
                    }
                    ++cur_site;
                }
            }
            if (nf >= 1) { if (site == cur_site) f1 = (f1 + d1) % 3; ++cur_site; }
            if (nf == 2) { if (site == cur_site) f2 = (f2 + d1) % 3; ++cur_site; }

            int f_code = (nf == 2) ? (f1 + 3 * f2) : f1; // 0 if clean, 1..2 (1-flag) or 1..8 (2-flag)
            evts.push_back({f_code, std::move(ed)});
        };

        int n_2q_sites = w + (nf >= 1 ? 2 : 0) + (nf == 2 ? 2 : 0);
        int total_sites = nf + n_2q_sites + nf;
        for (int st = 0; st < total_sites; ++st) {
            bool is_1q = (st < nf) || (st >= nf + n_2q_sites);
            if (is_1q) {
                for (int a = 1; a <= 2; ++a) sim_one(st, a, 0);
            } else {
                for (int d1 = 0; d1 <= 2; ++d1)
                    for (int d2 = 0; d2 <= 2; ++d2)
                        if (d1 || d2) sim_one(st, d1, d2);
            }
        }
        return evts;
    }

    void compile_sector_flags(bool is_z_stab, bool auto_opt, int &unf_fails, int &flg_cols) {
        SectorData &meas = is_z_stab ? z_stabs : x_stabs;
        SectorData &chk  = is_z_stab ? x_stabs : z_stabs;
        const auto &L_chk = is_z_stab ? Lx : Lz;

        unf_fails = 0; flg_cols = 0;
        if (chk.dense_mld) chk.ft_tables.assign(size_t(meas.m) * 8, {});

        Rng opt_rng(1337ULL + (is_z_stab ? 17ULL : 91ULL));

        for (int r = 0; r < meas.m; ++r) {
            auto score_order = [&](const std::vector<int> &ord_r, int &u_f, int &f_c) {
                u_f = 0; f_c = 0;
                auto evts = enumerate_1faults(is_z_stab, r, ord_r);
                std::vector<int8_t> dec(n), diff(n);
                std::unordered_map<uint64_t, std::vector<int8_t>> seen_by_f[9];
                for (const auto &ev : evts) {
                    uint64_t s = chk.syndrome_id(ev.err.data());
                    if (ev.f_code == 0) {
                        chk.decode_base(s, dec.data());
                        for (int q = 0; q < n; ++q) diff[q] = int8_t((ev.err[q] - dec[q] + 3) % 3);
                        if (has_logical(L_chk, diff.data())) ++u_f;
                    } else {
                        auto &mp = seen_by_f[ev.f_code];
                        auto it = mp.find(s);
                        if (it != mp.end()) {
                            for (int q = 0; q < n; ++q) diff[q] = int8_t((ev.err[q] - it->second[q] + 3) % 3);
                            if (has_logical(L_chk, diff.data())) ++f_c;
                        } else {
                            mp[s] = ev.err;
                        }
                    }
                }
            };

            int uf = 0, fc = 0;
            score_order(meas.ord[r], uf, fc);
            if (auto_opt && (uf > 0 || fc > 0) && meas.n_flags > 0) {
                std::vector<int> best_ord = meas.ord[r];
                int best_bad = uf + fc;
                for (int trial = 0; trial < 400 && best_bad > 0; ++trial) {
                    std::vector<int> cand = best_ord;
                    // Fisher-Yates shuffle
                    for (int i = int(cand.size()) - 1; i > 0; --i)
                        std::swap(cand[i], cand[opt_rng.next() % (i + 1)]);
                    int u2, f2;
                    score_order(cand, u2, f2);
                    if (u2 + f2 < best_bad) {
                        best_bad = u2 + f2;
                        best_ord = cand;
                        uf = u2; fc = f2;
                    }
                }
                meas.ord[r] = best_ord;
                meas.gval[r].clear();
                for (int q : best_ord) meas.gval[r].push_back(meas.H[r][q]);
            }
            unf_fails += uf;
            flg_cols += fc;

            // Populate dense flag lookup tables in chk (used when meas stabilizer r triggers flag f_code!)
            if (chk.dense_mld && meas.n_flags > 0) {
                auto evts = enumerate_1faults(is_z_stab, r, meas.ord[r]);
                int max_fc = (meas.n_flags == 2) ? 8 : 2;
                for (int fc_i = 1; fc_i <= max_fc; ++fc_i) {
                    size_t tid = size_t(r) * 8 + size_t(fc_i - 1);
                    chk.ft_tables[tid] = chk.corr_base;
                }
                for (const auto &ev : evts) {
                    if (ev.f_code == 0) continue;
                    size_t tid = size_t(r) * 8 + size_t(ev.f_code - 1);
                    uint64_t s = chk.syndrome_id(ev.err.data());
                    std::memcpy(chk.ft_tables[tid].data() + s * n, ev.err.data(), n);
                }
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Built-in Verified F_3 CSS Benchmark Codes
// -----------------------------------------------------------------------------
inline CSSCodeF3 make_pg23_13_1_4() {
    std::vector<std::array<int, 3>> pts;
    for (int a = -1; a <= 1; ++a)
      for (int b = -1; b <= 1; ++b)
        for (int c = -1; c <= 1; ++c) {
            if (!a && !b && !c) continue;
            std::array<int, 3> p{a, b, c}, np{-a, -b, -c};
            if (p < np) pts.push_back(p);
        }
    std::sort(pts.begin(), pts.end());
    std::vector<std::vector<int>> M(13, std::vector<int>(13, 0));
    for (int r = 0; r < 13; ++r)
        for (int c = 0; c < 13; ++c) {
            int dot = pts[r][0]*pts[c][0] + pts[r][1]*pts[c][1] + pts[r][2]*pts[c][2];
            if (((dot % 3) + 3) % 3 == 0) M[r][c] = 1;
        }
    auto Hraw = nullspace_mod3(M);
    std::vector<std::vector<int>> H6;
    for (int code = 1; code < 729 && H6.size() < 6; ++code) {
        std::vector<int> w(13, 0);
        int tmp = code;
        for (int i = 0; i < 6; ++i) {
            int c = tmp % 3; tmp /= 3;
            if (c) for (int j = 0; j < 13; ++j) w[j] = (w[j] + c * Hraw[i][j]) % 3;
        }
        int wt = 0; for (int v : w) wt += (v != 0);
        if (wt != 6) continue;
        auto cand = H6; cand.push_back(w);
        if (rank_mod3(cand) > int(H6.size())) H6.push_back(w);
    }
    CSSCodeF3 cd;
    cd.name = "PG(2,3) [[13,1,4]]_3";
    cd.n = 13; cd.k = 1; cd.d = 4;
    cd.z_stabs.H = H6; cd.z_stabs.n_flags = 1;
    cd.x_stabs.H = H6; cd.x_stabs.n_flags = 1;
    cd.Lx = {M[0]}; cd.Lz = {M[0]};
    cd.build_decoders_and_compile_flags(true);
    return cd;
}

inline CSSCodeF3 make_golay_11_1_5() {
    int A[6][6] = {
        {0,1,1,1,1,1}, {1,0,1,2,2,1}, {1,1,0,1,2,2},
        {1,2,1,0,1,2}, {1,2,2,1,0,1}, {1,1,2,2,1,0}
    };
    std::vector<std::vector<int>> G11(6, std::vector<int>(11, 0));
    for (int r = 0; r < 6; ++r) {
        G11[r][r] = 1;
        for (int c = 0; c < 5; ++c) G11[r][6 + c] = A[r][c];
    }
    auto Hraw = nullspace_mod3(G11); // (5, 11)
    std::vector<std::vector<int>> H5;
    for (int code = 1; code < 243 && H5.size() < 5; ++code) {
        std::vector<int> w(11, 0);
        int tmp = code;
        for (int i = 0; i < 5; ++i) {
            int c = tmp % 3; tmp /= 3;
            if (c) for (int j = 0; j < 11; ++j) w[j] = (w[j] + c * Hraw[i][j]) % 3;
        }
        int wt = 0; for (int v : w) wt += (v != 0);
        if (wt != 6) continue;
        auto cand = H5; cand.push_back(w);
        if (rank_mod3(cand) > int(H5.size())) H5.push_back(w);
    }
    // Weight-5 logical in rowspace(G11)
    std::vector<int> Lx(11, 0), Lz(11, 0);
    for (int code = 1; code < 729; ++code) {
        std::vector<int> w(11, 0);
        int tmp = code;
        for (int i = 0; i < 6; ++i) {
            int c = tmp % 3; tmp /= 3;
            if (c) for (int j = 0; j < 11; ++j) w[j] = (w[j] + c * G11[i][j]) % 3;
        }
        int wt = 0; for (int v : w) wt += (v != 0);
        if (wt == 5) {
            Lx = w;
            for (int j = 0; j < 11; ++j) Lz[j] = (2 * w[j]) % 3;
            break;
        }
    }
    CSSCodeF3 cd;
    cd.name = "Golay [[11,1,5]]_3";
    cd.n = 11; cd.k = 1; cd.d = 5;
    cd.z_stabs.H = H5; cd.z_stabs.n_flags = 1;
    cd.x_stabs.H = H5; cd.x_stabs.n_flags = 1;
    cd.Lx = {Lx}; cd.Lz = {Lz};
    cd.build_decoders_and_compile_flags(true);
    return cd;
}

inline CSSCodeF3 make_hamming_13_7_3() {
    std::vector<std::array<int, 3>> pts;
    for (int a = -1; a <= 1; ++a)
      for (int b = -1; b <= 1; ++b)
        for (int c = -1; c <= 1; ++c) {
            if (!a && !b && !c) continue;
            std::array<int, 3> p{a, b, c}, np{-a, -b, -c};
            if (p < np) pts.push_back(p);
        }
    std::sort(pts.begin(), pts.end());
    std::vector<std::vector<int>> H3(3, std::vector<int>(13, 0));
    for (int c = 0; c < 13; ++c)
        for (int r = 0; r < 3; ++r) H3[r][c] = (pts[c][r] + 3) % 3;
    auto C10 = nullspace_mod3(H3);
    std::vector<std::vector<int>> L7, cur = H3;
    for (const auto &row : C10) {
        auto cand = cur; cand.push_back(row);
        if (rank_mod3(cand) > int(cur.size())) { L7.push_back(row); cur = cand; }
    }
    CSSCodeF3 cd;
    cd.name = "Hamming [[13,7,3]]_3";
    cd.n = 13; cd.k = 7; cd.d = 3;
    cd.z_stabs.H = H3; cd.z_stabs.n_flags = 2;
    cd.x_stabs.H = H3; cd.x_stabs.n_flags = 2;
    cd.Lx = L7; cd.Lz = L7;
    cd.build_decoders_and_compile_flags(true);
    return cd;
}

inline CSSCodeF3 make_rotated_surface(int d) {
    int n = d * d;
    std::vector<std::vector<int>> Hx, Hz, ox, oz;
    for (int r = 0; r < d - 1; ++r) {
        for (int c = 0; c < d - 1; ++c) {
            int tl = r*d+c, tr = r*d+c+1, bl = (r+1)*d+c, br = (r+1)*d+c+1;
            std::vector<int> row(n, 0);
            if ((r + c) % 2 == 0) {
                row[tl] = 1; row[tr] = 2; row[bl] = 2; row[br] = 1;
                Hx.push_back(row);
                ox.push_back({tl, bl, tr, br}); // VERTICAL tail -> safe against horizontal L_X!
            } else {
                row[tl] = 1; row[tr] = 1; row[bl] = 1; row[br] = 1;
                Hz.push_back(row);
                oz.push_back({tl, tr, bl, br}); // HORIZONTAL tail -> safe against vertical L_Z!
            }
        }
    }
    for (int c = 0; c < d - 1; ++c) {
        std::vector<int> row(n, 0);
        if (c % 2 == 0) {
            row[c] = 1; row[c + 1] = 1; Hz.push_back(row); oz.push_back({c, c + 1});
        } else {
            row[(d-1)*d+c] = 1; row[(d-1)*d+c+1] = 1; Hz.push_back(row); oz.push_back({(d-1)*d+c, (d-1)*d+c+1});
        }
    }
    for (int r = 0; r < d - 1; ++r) {
        std::vector<int> row(n, 0);
        if (r % 2 == 1) {
            row[r*d] = 1; row[(r+1)*d] = 2; Hx.push_back(row); ox.push_back({r*d, (r+1)*d});
        } else {
            row[r*d+(d-1)] = 1; row[(r+1)*d+(d-1)] = 2; Hx.push_back(row); ox.push_back({r*d+(d-1), (r+1)*d+(d-1)});
        }
    }
    std::vector<int> Lx(n, 0), Lz(n, 0);
    for (int c = 0; c < d; ++c) Lx[c] = (c % 2 == 0) ? 1 : 2;
    for (int r = 0; r < d; ++r) Lz[r * d] = 1;

    CSSCodeF3 cd;
    cd.name = "Surface d=" + std::to_string(d) + " [[" + std::to_string(n) + ",1," + std::to_string(d) + "]]_3";
    cd.n = n; cd.k = 1; cd.d = d;
    cd.z_stabs.H = Hz; cd.z_stabs.ord = oz; cd.z_stabs.n_flags = 0;
    cd.x_stabs.H = Hx; cd.x_stabs.ord = ox; cd.x_stabs.n_flags = 0;
    cd.Lx = {Lx}; cd.Lz = {Lz};
    cd.build_decoders_and_compile_flags(false);
    return cd;
}

// -----------------------------------------------------------------------------
// 256-Way AVX2 Circuit-Level Multi-Round Simulator (80-Pauli 2-Qutrit Noise)
// -----------------------------------------------------------------------------
struct SimResult {
    uint64_t shots = 0;
    uint64_t fails_corr = 0;
    uint64_t acc_ps = 0;
    uint64_t fails_ps = 0;
    double seconds = 0.0;
    double p_L_corr() const { return double(fails_corr) / double(std::max<uint64_t>(shots, 1)); }
    double p_L_ps() const { return (acc_ps > 0) ? (double(fails_ps) / double(acc_ps)) : 0.0; }
    double accept_pct() const { return 100.0 * double(acc_ps) / double(std::max<uint64_t>(shots, 1)); }
    double mshots_per_sec() const { return (double(shots) / 1e6) / std::max(seconds, 1e-9); }
};

static inline void inject_2q_256(Trit256 &xc, Trit256 &zc, Trit256 &xt, Trit256 &zt,
                                 const Mask256 &active, double p_none256, double inv_l, Rng &rng) {
    Mask256 m;
    if (!rng.sample_mask256(p_none256, inv_l, m.w)) return;
    m &= active;
    if (!m.any()) return;
    Mask256 dx1_l{}, dx1_h{}, dz1_l{}, dz1_h{}, dx2_l{}, dx2_h{}, dz2_l{}, dz2_h{};
    for (int w = 0; w < 4; ++w) {
        uint64_t mm = m.w[w];
        while (mm) {
            int bit = std::countr_zero(mm); mm &= (mm - 1);
            uint64_t b = 1ULL << bit;
            uint32_t code = 1 + uint32_t(rng.next() % 80);
            uint32_t c1 = (code / 27) % 3, c2 = (code / 9) % 3, c3 = (code / 3) % 3, c4 = code % 3;
            if (c1 == 1) dx1_l.w[w] |= b; else if (c1 == 2) dx1_h.w[w] |= b;
            if (c2 == 1) dz1_l.w[w] |= b; else if (c2 == 2) dz1_h.w[w] |= b;
            if (c3 == 1) dx2_l.w[w] |= b; else if (c3 == 2) dx2_h.w[w] |= b;
            if (c4 == 1) dz2_l.w[w] |= b; else if (c4 == 2) dz2_h.w[w] |= b;
        }
    }
    xc = add3(xc, load_trit256(dx1_l, dx1_h));
    zc = add3(zc, load_trit256(dz1_l, dz1_h));
    xt = add3(xt, load_trit256(dx2_l, dx2_h));
    zt = add3(zt, load_trit256(dz2_l, dz2_h));
}

static inline void inject_1q_256(Trit256 &v, const Mask256 &active, double p_none256, double inv_l, Rng &rng) {
    Mask256 m;
    if (!rng.sample_mask256(p_none256, inv_l, m.w)) return;
    m &= active;
    if (!m.any()) return;
    Mask256 lo{}, hi{};
    for (int w = 0; w < 4; ++w) {
        if (!m.w[w]) continue;
        uint64_t r = rng.next();
        lo.w[w] = m.w[w] & r;
        hi.w[w] = m.w[w] & ~r;
    }
    v = add3(v, load_trit256(lo, hi));
}

static inline void apply_csum256(Trit256 &xc, Trit256 &zc, Trit256 &xt, Trit256 &zt,
                                 int cval, const Mask256 &active, bool full_active,
                                 double p, double inv_l, Rng &rng) {
    if (full_active) {
        if (cval == 1) { xt = add3(xt, xc); zc = sub3(zc, zt); }
        else           { xt = add3(xt, neg3(xc)); zc = add3(zc, zt); }
    } else {
        Trit256 xc_m = mask_trit(xc, active);
        Trit256 zt_m = mask_trit(zt, active);
        if (cval == 1) { xt = add3(xt, xc_m); zc = sub3(zc, zt_m); }
        else           { xt = add3(xt, neg3(xc_m)); zc = add3(zc, zt_m); }
    }
    inject_2q_256(xc, zc, xt, zt, active, p, inv_l, rng);
}

struct SectorRoundOut {
    std::vector<Trit256> syn;     // [m]
    Mask256 syn_nz = Mask256::zero();
    Mask256 flag_nz = Mask256::zero();
    int8_t flag_r[256];
    int8_t flag_code[256];
};

static inline void run_sector_round256(const SectorData &sec, bool is_z_stab,
                                       std::vector<Trit256> &ex, std::vector<Trit256> &ez,
                                       bool use_flags, const Mask256 &active, bool full_active,
                                       double p, double inv_l, Rng &rng, SectorRoundOut &out) {
    out.syn.assign(sec.m, Trit256::zero());
    out.syn_nz = Mask256::zero();
    out.flag_nz = Mask256::zero();
    if (!active.any()) return;
    std::memset(out.flag_r, -1, 256);
    std::memset(out.flag_code, 0, 256);
    Mask256 has_flag = Mask256::zero();

    for (int r = 0; r < sec.m; ++r) {
        int w = int(sec.ord[r].size());
        int nf = (use_flags && w >= 4) ? sec.n_flags : 0;
        int f1_on_after = 0;
        int f2_on_after = (nf == 2) ? (w / 3) : -1;
        int f1_off_after = (nf == 2) ? ((2 * w) / 3 - 1) : (w - 2);
        int f2_off_after = (nf == 2) ? (w - 2) : -1;

        Trit256 ax = Trit256::zero(), az = Trit256::zero();
        Trit256 f1x = Trit256::zero(), f1z = Trit256::zero();
        Trit256 f2x = Trit256::zero(), f2z = Trit256::zero();

        if (is_z_stab) {
            inject_1q_256(ax, active, p, inv_l, rng);
            if (nf >= 1) inject_1q_256(f1z, active, p, inv_l, rng);
            if (nf == 2) inject_1q_256(f2z, active, p, inv_l, rng);
        } else {
            inject_1q_256(az, active, p, inv_l, rng);
            if (nf >= 1) inject_1q_256(f1x, active, p, inv_l, rng);
            if (nf == 2) inject_1q_256(f2x, active, p, inv_l, rng);
        }

        for (int idx = 0; idx < w; ++idx) {
            int q = sec.ord[r][idx], gq = sec.gval[r][idx];
            if (is_z_stab) apply_csum256(ex[q], ez[q], ax, az, gq, active, full_active, p, inv_l, rng);
            else           apply_csum256(ax, az, ex[q], ez[q], gq, active, full_active, p, inv_l, rng);

            if (nf >= 1 && idx == f1_on_after) {
                if (is_z_stab) apply_csum256(f1x, f1z, ax, az, 1, active, full_active, p, inv_l, rng);
                else           apply_csum256(ax, az, f1x, f1z, 1, active, full_active, p, inv_l, rng);
            }
            if (nf == 2 && idx == f2_on_after) {
                if (is_z_stab) apply_csum256(f2x, f2z, ax, az, 1, active, full_active, p, inv_l, rng);
                else           apply_csum256(ax, az, f2x, f2z, 1, active, full_active, p, inv_l, rng);
            }
            if (nf >= 1 && idx == f1_off_after) {
                if (is_z_stab) apply_csum256(f1x, f1z, ax, az, 2, active, full_active, p, inv_l, rng);
                else           apply_csum256(ax, az, f1x, f1z, 2, active, full_active, p, inv_l, rng);
            }
            if (nf == 2 && idx == f2_off_after) {
                if (is_z_stab) apply_csum256(f2x, f2z, ax, az, 2, active, full_active, p, inv_l, rng);
                else           apply_csum256(ax, az, f2x, f2z, 2, active, full_active, p, inv_l, rng);
            }
        }

        if (is_z_stab) {
            inject_1q_256(ax, active, p, inv_l, rng);
            out.syn[r] = full_active ? ax : mask_trit(ax, active);
            out.syn_nz |= nonzero_mask(out.syn[r]);
        } else {
            inject_1q_256(az, active, p, inv_l, rng);
            Trit256 naz = neg3(az);
            out.syn[r] = full_active ? naz : mask_trit(naz, active);
            out.syn_nz |= nonzero_mask(out.syn[r]);
        }

        if (nf >= 1) {
            Trit256 &m1 = is_z_stab ? f1z : f1x;
            inject_1q_256(m1, active, p, inv_l, rng);
            Mask256 nz1 = nonzero_mask(m1) & active;
            Mask256 nz2 = Mask256::zero();
            if (nf == 2) {
                Trit256 &m2 = is_z_stab ? f2z : f2x;
                inject_1q_256(m2, active, p, inv_l, rng);
                nz2 = nonzero_mask(m2) & active;
            }
            Mask256 mf = nz1 | nz2;
            out.flag_nz |= mf;
            Mask256 newly = mf & (~has_flag);
            if (newly.any()) {
                has_flag |= newly;
                Mask256 m1_l, m1_h, m2_l{}, m2_h{};
                store_trit256(m1, m1_l, m1_h);
                if (nf == 2) store_trit256(is_z_stab ? f2z : f2x, m2_l, m2_h);
                for (int wi = 0; wi < 4; ++wi) {
                    uint64_t mm = newly.w[wi];
                    while (mm) {
                        int b = std::countr_zero(mm); mm &= (mm - 1);
                        int lane = (wi << 6) | b;
                        int v1 = get_lane_trit(m1_l, m1_h, lane);
                        int v2 = (nf == 2) ? get_lane_trit(m2_l, m2_h, lane) : 0;
                        out.flag_r[lane] = int8_t(r);
                        out.flag_code[lane] = int8_t(v1 + 3 * v2);
                    }
                }
            }
        }
    }
}

static inline uint64_t extract_syn_lane(const std::vector<Mask256> &slo, const std::vector<Mask256> &shi, int lane) {
    uint64_t id = 0;
    for (size_t r = 0; r < slo.size(); ++r) {
        id = id * 3ULL + uint64_t(get_lane_trit(slo[r], shi[r], lane));
    }
    return id;
}

inline SimResult run_multiround_sim(const CSSCodeF3 &code, double p, int n_cycles,
                                    uint64_t total_shots, ConfirmMode cmode,
                                    int n_threads = 0, uint64_t seed = 20261209ULL) {
    if (n_threads <= 0) n_threads = std::max(1u, std::thread::hardware_concurrency());
    uint64_t total_batches = (total_shots + 255ULL) / 256ULL;
    total_shots = total_batches * 256ULL;

    std::vector<uint64_t> th_fc(n_threads, 0), th_ap(n_threads, 0), th_fp(n_threads, 0);
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        uint64_t b_beg = (total_batches * uint64_t(tid)) / uint64_t(n_threads);
        uint64_t b_end = (total_batches * uint64_t(tid + 1)) / uint64_t(n_threads);
        Rng rng(seed ^ (0x9e3779b97f4a7c15ULL * uint64_t(tid + 1)));
        double inv_l = (p > 0.0 && p < 1.0) ? (1.0 / std::log(1.0 - p)) : 0.0;
        double p_none256 = (p <= 0.0) ? 2.0 : ((p >= 1.0) ? -1.0 : std::pow(1.0 - p, 256.0));

        int n = code.n, mz = code.z_stabs.m, mx = code.x_stabs.m;
        std::vector<Trit256> ex(n), ez(n);
        std::vector<Mask256> sx_lo(mz), sx_hi(mz), sz_lo(mx), sz_hi(mx);
        std::vector<Mask256> ex_lo(n), ex_hi(n), ez_lo(n), ez_hi(n);
        std::vector<Mask256> cx_lo(n), cx_hi(n), cz_lo(n), cz_hi(n);
        std::vector<int8_t> dec_buf(n), res_buf(n);
        SectorRoundOut rz1, rx1, rz2, rx2;
        uint64_t fc = 0, ap = 0, fp = 0;

        for (uint64_t b = b_beg; b < b_end; ++b) {
            std::fill(ex.begin(), ex.end(), Trit256::zero());
            std::fill(ez.begin(), ez.end(), Trit256::zero());
            Mask256 clean_ps = Mask256::all_ones();

            for (int cyc = 0; cyc < n_cycles; ++cyc) {
                run_sector_round256(code.z_stabs, true,  ex, ez, true, Mask256::all_ones(), true, p_none256, inv_l, rng, rz1);
                run_sector_round256(code.x_stabs, false, ex, ez, true, Mask256::all_ones(), true, p_none256, inv_l, rng, rx1);

                Mask256 any_trig = rz1.syn_nz | rx1.syn_nz | rz1.flag_nz | rx1.flag_nz;
                clean_ps &= (~any_trig);

                if (any_trig.any()) {
                    // X-errors are checked by z_stabs (and caused by x_stabs hooks -> rx1.flag_nz!)
                    // Z-errors are checked by x_stabs (and caused by z_stabs hooks -> rz1.flag_nz!)
                    Mask256 need_x_conf = (cmode == ConfirmMode::FullBare) ? any_trig : (rz1.syn_nz | rx1.flag_nz);
                    Mask256 need_z_conf = (cmode == ConfirmMode::FullBare) ? any_trig : (rx1.syn_nz | rz1.flag_nz);
                    bool conf_flags = (cmode == ConfirmMode::TargetedFlagged);

                    if (need_x_conf.any()) {
                        run_sector_round256(code.z_stabs, true, ex, ez, conf_flags, need_x_conf, false, p_none256, inv_l, rng, rz2);
                        for (int r = 0; r < mz; ++r) store_trit256(rz2.syn[r], sx_lo[r], sx_hi[r]);
                        for (int q = 0; q < n; ++q) { cx_lo[q] = Mask256::zero(); cx_hi[q] = Mask256::zero(); }
                        for (int wi = 0; wi < 4; ++wi) {
                            uint64_t mm = need_x_conf.w[wi];
                            while (mm) {
                                int bit = std::countr_zero(mm); mm &= (mm - 1);
                                int lane = (wi << 6) | bit;
                                uint64_t sx2 = extract_syn_lane(sx_lo, sx_hi, lane);
                                code.z_stabs.decode_flagged(rx1.flag_r[lane], rx1.flag_code[lane], sx2, dec_buf.data());
                                for (int q = 0; q < n; ++q) {
                                    if (dec_buf[q] == 1) cx_lo[q].w[wi] |= (1ULL << bit);
                                    else if (dec_buf[q] == 2) cx_hi[q].w[wi] |= (1ULL << bit);
                                }
                            }
                        }
                        for (int q = 0; q < n; ++q) ex[q] = sub3(ex[q], load_trit256(cx_lo[q], cx_hi[q]));
                    }
                    if (need_z_conf.any()) {
                        run_sector_round256(code.x_stabs, false, ex, ez, conf_flags, need_z_conf, false, p_none256, inv_l, rng, rx2);
                        for (int r = 0; r < mx; ++r) store_trit256(rx2.syn[r], sz_lo[r], sz_hi[r]);
                        for (int q = 0; q < n; ++q) { cz_lo[q] = Mask256::zero(); cz_hi[q] = Mask256::zero(); }
                        for (int wi = 0; wi < 4; ++wi) {
                            uint64_t mm = need_z_conf.w[wi];
                            while (mm) {
                                int bit = std::countr_zero(mm); mm &= (mm - 1);
                                int lane = (wi << 6) | bit;
                                uint64_t sz2 = extract_syn_lane(sz_lo, sz_hi, lane);
                                code.x_stabs.decode_flagged(rz1.flag_r[lane], rz1.flag_code[lane], sz2, dec_buf.data());
                                for (int q = 0; q < n; ++q) {
                                    if (dec_buf[q] == 1) cz_lo[q].w[wi] |= (1ULL << bit);
                                    else if (dec_buf[q] == 2) cz_hi[q].w[wi] |= (1ULL << bit);
                                }
                            }
                        }
                        for (int q = 0; q < n; ++q) ez[q] = sub3(ez[q], load_trit256(cz_lo[q], cz_hi[q]));
                    }
                }
            }

            // Final exact syndrome + logical check across 256 lanes in parallel!
            Mask256 nz_x = Mask256::zero(), nz_z = Mask256::zero();
            for (int r = 0; r < mz; ++r) {
                Trit256 acc = Trit256::zero();
                for (size_t k = 0; k < code.z_stabs.ord[r].size(); ++k) {
                    int q = code.z_stabs.ord[r][k];
                    acc = add3(acc, (code.z_stabs.gval[r][k] == 1) ? ex[q] : neg3(ex[q]));
                }
                store_trit256(acc, sx_lo[r], sx_hi[r]);
                nz_x |= nonzero_mask(acc);
            }
            for (int r = 0; r < mx; ++r) {
                Trit256 acc = Trit256::zero();
                for (size_t k = 0; k < code.x_stabs.ord[r].size(); ++k) {
                    int q = code.x_stabs.ord[r][k];
                    acc = add3(acc, (code.x_stabs.gval[r][k] == 1) ? ez[q] : neg3(ez[q]));
                }
                store_trit256(acc, sz_lo[r], sz_hi[r]);
                nz_z |= nonzero_mask(acc);
            }
            Mask256 nz_any = nz_x | nz_z;

            // Fast path for lanes with zero final syndrome
            Mask256 zero_syn = ~nz_any;
            Mask256 log_nz = Mask256::zero();
            for (const auto &row : code.Lz) {
                Trit256 lx = Trit256::zero();
                for (int q = 0; q < n; ++q) if (row[q]) lx = add3(lx, (row[q] == 1) ? ex[q] : neg3(ex[q]));
                log_nz |= nonzero_mask(lx);
            }
            for (const auto &row : code.Lx) {
                Trit256 lz = Trit256::zero();
                for (int q = 0; q < n; ++q) if (row[q]) lz = add3(lz, (row[q] == 1) ? ez[q] : neg3(ez[q]));
                log_nz |= nonzero_mask(lz);
            }
            Mask256 zero_fail = zero_syn & log_nz;
            fc += uint64_t(zero_fail.popcount());

            Mask256 ps_acc = clean_ps & zero_syn;
            ap += uint64_t(ps_acc.popcount());
            fp += uint64_t((ps_acc & zero_fail).popcount());

            // Slow path only for lanes with nonzero final syndrome
            if (nz_any.any()) {
                for (int q = 0; q < n; ++q) {
                    store_trit256(ex[q], ex_lo[q], ex_hi[q]);
                    store_trit256(ez[q], ez_lo[q], ez_hi[q]);
                }
                for (int wi = 0; wi < 4; ++wi) {
                    uint64_t mm = nz_any.w[wi];
                    while (mm) {
                        int bit = std::countr_zero(mm); mm &= (mm - 1);
                        int lane = (wi << 6) | bit;
                        bool failed = false;
                        uint64_t sx = extract_syn_lane(sx_lo, sx_hi, lane);
                        const bool recovered_sx = code.z_stabs.decode_base(sx, dec_buf.data());
                        for (int q = 0; q < n; ++q)
                            res_buf[q] = int8_t((get_lane_trit(ex_lo[q], ex_hi[q], lane) - dec_buf[q] + 3) % 3);
                        failed = !recovered_sx || code.has_logical(code.Lz, res_buf.data());
                        if (!failed) {
                            uint64_t sz = extract_syn_lane(sz_lo, sz_hi, lane);
                            const bool recovered_sz = code.x_stabs.decode_base(sz, dec_buf.data());
                            for (int q = 0; q < n; ++q)
                                res_buf[q] = int8_t((get_lane_trit(ez_lo[q], ez_hi[q], lane) - dec_buf[q] + 3) % 3);
                            failed = !recovered_sz || code.has_logical(code.Lx, res_buf.data());
                        }
                        if (failed) ++fc;
                    }
                }
            }
        }
        th_fc[tid] = fc; th_ap[tid] = ap; th_fp[tid] = fp;
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto &th : pool) th.join();

    SimResult res;
    res.shots = total_shots;
    for (int t = 0; t < n_threads; ++t) {
        res.fails_corr += th_fc[t];
        res.acc_ps += th_ap[t];
        res.fails_ps += th_fp[t];
    }
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace quditstim
