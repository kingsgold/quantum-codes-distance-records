// ============================================================================
// r10/gpu/engine_r10.cu — X06 qLDPC Round 10 Primary Search & Fresh Recert
// Turing sm_75 (Tesla T4, 15 GiB GDDR6, 4.0 MiB L2) exact 128-bit syndrome
// engine supporting D in {8, 9, 10, 11, 12}, r <= 128, n <= 255, uniform
// GL_r(F_2) & GL_{r4}(F_4) scramblers, L3+R2 dynamic 1-pass radix + 2.0 MiB L2
// open-addressed dedup, L3+R3 tiled SMEM + 2.5 MiB L2 256-bit Blocked Bloom
// with Two-Level S_5, and {bin, f4par_binexp, f4_full} expurgation modes.
// ============================================================================

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cg = cooperative_groups;

#define CUDA_CHECK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        std::cerr << "CUDA_ERR " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(e_) << "\n" << std::flush; \
        std::exit(99); \
    } \
} while (0)

#define HARD_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "HARD_ASSERT_FAIL " << __FILE__ << ":" << __LINE__ << ": " \
                  << (msg) << "\n" << std::flush; \
        std::exit(95); \
    } \
} while (0)

// ---------------- Typed sm_75 streaming cache-hint wrappers ----------------
__device__ __forceinline__ uint64_t ldcs_u64(const uint64_t* p) {
#if defined(__CUDA_ARCH__)
    return (uint64_t)__ldcs(reinterpret_cast<const unsigned long long*>(p));
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    return (uint32_t)__ldcs(reinterpret_cast<const unsigned int*>(p));
#else
    return *p;
#endif
}

__device__ __forceinline__ uint8_t ldcs_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    return (uint8_t)__ldcs(reinterpret_cast<const unsigned char*>(p));
#else
    return *p;
#endif
}

__device__ __forceinline__ void stcs_u64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
    __stcs(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v);
#else
    *p = v;
#endif
}

__device__ __forceinline__ uint64_t ldg_u64(const uint64_t* p) {
#if defined(__CUDA_ARCH__)
    return (uint64_t)__ldg(reinterpret_cast<const unsigned long long*>(p));
#else
    return *p;
#endif
}

// ---------------- 128-bit Syndrome Representation & Prefix/Suffix -----------
struct SynEntry {
    uint64_t lo;
    uint64_t hi;
};

__constant__ SynEntry d_syn[256][4];

struct SynKeyCmp {
    __host__ __device__ __forceinline__ bool operator()(const SynEntry& a, const SynEntry& b) const {
        return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
    }
};

__host__ __device__ __forceinline__ SynEntry syn_xor(SynEntry a, SynEntry b) {
    return {a.lo ^ b.lo, a.hi ^ b.hi};
}

__host__ __device__ __forceinline__ bool syn_eq(SynEntry a, SynEntry b) {
    return (a.lo == b.lo) && (a.hi == b.hi);
}

__host__ __device__ __forceinline__ bool syn_is_zero(SynEntry a) {
    return (a.lo | a.hi) == 0ULL;
}

// Low p bits prefix (0 <= p <= 30). Branch on p == 0 avoids shift UB (Seat 3 H6).
__host__ __device__ __forceinline__ uint32_t syn_prefix(SynEntry s, int p) {
    return (p == 0) ? 0u : (uint32_t)(s.lo & ((1ULL << p) - 1ULL));
}

// Upper (r - p) bits suffix in uint64_t (requires r - p <= 64; B4/StageB enforce <=62 / <=56).
__host__ __device__ __forceinline__ uint64_t syn_suffix64(SynEntry s, int p) {
    return (p == 0) ? s.lo : ((s.lo >> p) | (s.hi << (64 - p)));
}

// Exact full 128-bit syndrome reconstruction from (pref, suff, p) (Seat 3 B5).
__host__ __device__ __forceinline__ SynEntry syn_reconstruct(uint32_t pref, uint64_t suff, int p) {
    if (p == 0) return {suff, 0ULL};
    uint64_t lo = (uint64_t)pref | (suff << p);
    uint64_t hi = suff >> (64 - p);
    return {lo, hi};
}

// Bit-parallel multiplication by omega in F_4 on 32 2-bit pairs (a + b*omega -> b + (a^b)*omega):
// 00 -> 00, 01 (1) -> 10 (2), 10 (2) -> 11 (3), 11 (3) -> 01 (1).
__host__ __device__ __forceinline__ uint64_t omega_mul_64(uint64_t w) {
    uint64_t a = w & 0x5555555555555555ULL;
    uint64_t b = (w >> 1) & 0x5555555555555555ULL;
    return b | ((a ^ b) << 1);
}

__host__ __device__ __forceinline__ SynEntry omega_mul_syn(SynEntry s) {
    return {omega_mul_64(s.lo), omega_mul_64(s.hi)};
}

// Canonical F_4 prefix check for even p: bk == 0 OR highest nonzero 2-bit digit == 01 (value 1).
__host__ __device__ __forceinline__ bool is_f4_canonical_prefix(uint32_t bk) {
    if (bk == 0u) return true;
#if defined(__CUDA_ARCH__)
    int msb = 31 - __clz((int)bk);
#else
    int msb = 31 - __builtin_clz(bk);
#endif
    int pair_shift = msb & ~1;
    return ((bk >> pair_shift) & 3u) == 1u;
}

__host__ __device__ __forceinline__ uint64_t mix64_fast(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t mix128_fast(SynEntry s) {
    uint64_t a = mix64_fast(s.lo ^ 0x243f6a8885a308d3ULL);
    uint64_t b = mix64_fast(s.hi ^ 0x13198a2e03707344ULL);
    return mix64_fast(a ^ (b * 0x9e3779b97f4a7c15ULL));
}

// ---------------- Packed <=5-Pauli Descriptor & Pauli Struct ----------------
__host__ __device__ static inline uint64_t pack_p(
    int wt,
    int i0, int p0,
    int i1 = 0, int p1 = 0,
    int i2 = 0, int p2 = 0,
    int i3 = 0, int p3 = 0,
    int i4 = 0, int p4 = 0) {
    int last = (wt == 1) ? i0 : (wt == 2 ? i1 : (wt == 3 ? i2 : (wt == 4 ? i3 : i4)));
    return (uint64_t)i0 | ((uint64_t)i1 << 8) | ((uint64_t)i2 << 16)
         | ((uint64_t)i3 << 24) | ((uint64_t)i4 << 32)
         | ((uint64_t)p0 << 40) | ((uint64_t)p1 << 42) | ((uint64_t)p2 << 44)
         | ((uint64_t)p3 << 46) | ((uint64_t)p4 << 48)
         | ((uint64_t)wt << 50) | ((uint64_t)last << 53);
}

__host__ __device__ static inline int pk_wt(uint64_t pk) { return (int)((pk >> 50) & 7ULL); }
__host__ __device__ static inline int pk_first(uint64_t pk) { return (int)(pk & 0xFFULL); }
__host__ __device__ static inline int pk_last(uint64_t pk) { return (int)((pk >> 53) & 0xFFULL); }

__host__ __device__ static inline uint32_t pack_desc3(int j0, int j1, int j2, int p0, int p1, int p2) {
    uint32_t pm = (uint32_t)(p0 | (p1 << 2) | (p2 << 4));
    return (uint32_t)j0 | ((uint32_t)j1 << 8) | ((uint32_t)j2 << 16) | (pm << 24);
}

struct HitPair {
    uint64_t pk_l;
    uint64_t pk_r;
};

struct Hit11 {
    uint64_t pk5;
    uint32_t desc_l3;
    uint32_t desc_r3;
};

struct Hit9 {
    uint64_t pk4;
    uint32_t desc_l2;
    uint32_t desc_r3;
};

struct Pauli {
    uint64_t x[4]{}, z[4]{};
    void clear() { std::memset(this, 0, sizeof(*this)); }
    void flip_x(int i) { x[i >> 6] ^= 1ULL << (i & 63); }
    void flip_z(int i) { z[i >> 6] ^= 1ULL << (i & 63); }
    int get_p(int i) const {
        return (int)(((x[i >> 6] >> (i & 63)) & 1ULL) | (((z[i >> 6] >> (i & 63)) & 1ULL) << 1));
    }
    void set_p(int i, int p) {
        uint64_t m = 1ULL << (i & 63);
        if (p & 1) x[i >> 6] |= m; else x[i >> 6] &= ~m;
        if (p & 2) z[i >> 6] |= m; else z[i >> 6] &= ~m;
    }
    void xor_with(const Pauli& o) {
        for (int w = 0; w < 4; w++) { x[w] ^= o.x[w]; z[w] ^= o.z[w]; }
    }
    bool symp(const Pauli& o) const {
        uint64_t a = 0;
        for (int w = 0; w < 4; w++) a ^= (x[w] & o.z[w]) ^ (z[w] & o.x[w]);
        return __builtin_parityll(a) != 0;
    }
    int weight() const {
        int c = 0;
        for (int w = 0; w < 4; w++) c += __builtin_popcountll(x[w] | z[w]);
        return c;
    }
    bool is_zero() const {
        uint64_t a = 0;
        for (int w = 0; w < 4; w++) a |= x[w] | z[w];
        return a == 0ULL;
    }
    bool operator==(const Pauli& o) const {
        for (int w = 0; w < 4; w++) if (x[w] != o.x[w] || z[w] != o.z[w]) return false;
        return true;
    }
    bool operator<(const Pauli& o) const {
        for (int w = 0; w < 4; w++) {
            if (x[w] != o.x[w]) return x[w] < o.x[w];
            if (z[w] != o.z[w]) return z[w] < o.z[w];
        }
        return false;
    }
};

// Multiply Pauli by omega in F_4: (x, z) -> (z, x ^ z), i.e. 1(X)->2(Z)->3(Y)->1(X).
static inline Pauli omega_pauli(const Pauli& P) {
    Pauli R;
    for (int w = 0; w < 4; w++) {
        R.x[w] = P.z[w];
        R.z[w] = P.x[w] ^ P.z[w];
    }
    return R;
}

// Multiply Pauli by omega^2 in F_4: (x, z) -> (x ^ z, x), i.e. 1(X)->3(Y)->2(Z)->1(X).
static inline Pauli omega2_pauli(const Pauli& P) {
    Pauli R;
    for (int w = 0; w < 4; w++) {
        R.x[w] = P.x[w] ^ P.z[w];
        R.z[w] = P.x[w];
    }
    return R;
}

// Canonicalize nonzero Pauli under {1, omega, omega^2} so lowest-index nonzero qubit is X (p == 1).
static inline Pauli canonicalize_f4_orbit(const Pauli& P) {
    for (int w = 0; w < 4; w++) {
        uint64_t nz = P.x[w] | P.z[w];
        if (nz) {
            int bit = __builtin_ctzll(nz);
            int q = (w << 6) + bit;
            int p = P.get_p(q);
            if (p == 1) return P;
            if (p == 2) return omega2_pauli(P); // omega^2 * omega = 1
            return omega_pauli(P);              // omega * omega^2 = 1
        }
    }
    return P;
}

static inline void unpack_into(uint64_t pk, Pauli& P) {
    if (!pk) return;
    int wt = pk_wt(pk);
    for (int t = 0; t < wt; t++) {
        int idx = (int)((pk >> (t * 8)) & 0xFFULL);
        int p = (int)((pk >> (40 + t * 2)) & 3ULL);
        P.set_p(idx, p);
    }
}

static inline void unpack_desc3_into(uint32_t d, Pauli& P) {
    int j0 = (int)(d & 0xFFu);
    int j1 = (int)((d >> 8) & 0xFFu);
    int j2 = (int)((d >> 16) & 0xFFu);
    uint32_t pm = d >> 24;
    P.set_p(j0, (int)(pm & 3u));
    P.set_p(j1, (int)((pm >> 2) & 3u));
    P.set_p(j2, (int)((pm >> 4) & 3u));
}

static inline void unpack_desc2_into(uint32_t d, Pauli& P) {
    int j0 = (int)(d & 0xFFu);
    int j1 = (int)((d >> 8) & 0xFFu);
    uint32_t pm = d >> 16;
    P.set_p(j0, (int)(pm & 3u));
    P.set_p(j1, (int)((pm >> 2) & 3u));
}

static inline uint64_t binom(int n, int k) {
    if (k < 0 || k > n) return 0ULL;
    if (k == 0 || k == n) return 1ULL;
    if (k > n - k) k = n - k;
    unsigned __int128 r = 1;
    for (int i = 1; i <= k; i++) {
        r = (r * (unsigned __int128)(n - i + 1)) / (unsigned __int128)i;
    }
    return (uint64_t)r;
}

static inline std::string to_hex_row(const uint64_t words[4], int n) {
    static const char* hx = "0123456789abcdef";
    int nhex = (n + 3) / 4;
    std::string s(nhex, '0');
    for (int i = 0; i < nhex; i++) {
        int nib = 0;
        for (int b = 0; b < 4; b++) {
            int c = i * 4 + b;
            if (c < n && ((words[c >> 6] >> (c & 63)) & 1ULL)) nib |= (1 << b);
        }
        s[i] = hx[nib];
    }
    return s;
}

// ---------------- F_4 Arithmetic & Uniform GL_r(F_2) / GL_{r4}(F_4) ---------
// Elements of F_4: 0, 1, 2 (omega), 3 (omega^2 = 1 + omega).
static constexpr uint8_t F4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static constexpr uint8_t F4_INV[4] = {0, 1, 3, 2};
static constexpr uint8_t F4_CONJ[4] = {0, 1, 3, 2}; // x -> x^2

static inline bool syn_get_bit(const SynEntry& s, int b) {
    return (b < 64) ? (((s.lo >> b) & 1ULL) != 0ULL) : (((s.hi >> (b - 64)) & 1ULL) != 0ULL);
}

static inline void syn_set_bit(SynEntry& s, int b) {
    if (b < 64) s.lo |= (1ULL << b);
    else s.hi |= (1ULL << (b - 64));
}

static inline void syn_flip_bit(SynEntry& s, int b) {
    if (b < 64) s.lo ^= (1ULL << b);
    else s.hi ^= (1ULL << (b - 64));
}

static inline SynEntry mask_syn_r(SynEntry s, int r) {
    if (r <= 0) return {0ULL, 0ULL};
    if (r < 64) return {s.lo & ((1ULL << r) - 1ULL), 0ULL};
    if (r == 64) return {s.lo, 0ULL};
    if (r < 128) return {s.lo, s.hi & ((1ULL << (r - 64)) - 1ULL)};
    return s;
}

static inline int syn_first_bit(const SynEntry& s) {
    if (s.lo) return __builtin_ctzll(s.lo);
    if (s.hi) return 64 + __builtin_ctzll(s.hi);
    return -1;
}

// Multiply two r x r binary matrices (stored by rows in SynEntry[0..r-1]) and check == I_r.
static bool verify_bin_inv_128(int r, const std::vector<SynEntry>& M, const std::vector<SynEntry>& Minv) {
    if ((int)M.size() != r || (int)Minv.size() != r) return false;
    for (int i = 0; i < r; i++) {
        SynEntry prod{0ULL, 0ULL};
        for (int k = 0; k < r; k++) {
            if (syn_get_bit(M[i], k)) prod = syn_xor(prod, Minv[k]);
        }
        SynEntry id_i{0ULL, 0ULL};
        syn_set_bit(id_i, i);
        if (!syn_eq(prod, id_i)) return false;
    }
    return true;
}

// Uniform M in GL_r(F_2) via row-by-row linear-independence rejection sampling (Seat 3 H1: NEVER L*U!).
static void sample_uniform_glr_f2(
    int r, std::mt19937_64& rng,
    std::vector<SynEntry>& M_rows, std::vector<SynEntry>& Minv_rows) {
    HARD_ASSERT(r >= 1 && r <= 128, "sample_uniform_glr_f2: r out of [1, 128]");
    M_rows.assign(r, {0ULL, 0ULL});
    std::vector<SynEntry> basis;
    std::vector<int> pivs;
    basis.reserve(r);
    pivs.reserve(r);
    for (int i = 0; i < r; i++) {
        while (true) {
            SynEntry cand = mask_syn_r({rng(), (r > 64) ? rng() : 0ULL}, r);
            SynEntry rem = cand;
            for (size_t k = 0; k < basis.size(); k++) {
                if (syn_get_bit(rem, pivs[k])) rem = syn_xor(rem, basis[k]);
            }
            int fb = syn_first_bit(rem);
            if (fb >= 0) {
                M_rows[i] = cand;
                for (size_t k = 0; k < basis.size(); k++) {
                    if (syn_get_bit(basis[k], fb)) basis[k] = syn_xor(basis[k], rem);
                }
                basis.push_back(rem);
                pivs.push_back(fb);
                break;
            }
        }
    }
    // Explicit Gauss-Jordan over F_2 on [M | I_r] to compute M_inv.
    std::vector<SynEntry> A = M_rows;
    Minv_rows.assign(r, {0ULL, 0ULL});
    for (int i = 0; i < r; i++) syn_set_bit(Minv_rows[i], i);
    for (int col = 0; col < r; col++) {
        int piv = -1;
        for (int row = col; row < r; row++) {
            if (syn_get_bit(A[row], col)) { piv = row; break; }
        }
        HARD_ASSERT(piv >= 0, "sample_uniform_glr_f2: singular matrix in Gauss-Jordan");
        std::swap(A[col], A[piv]);
        std::swap(Minv_rows[col], Minv_rows[piv]);
        for (int row = 0; row < r; row++) {
            if (row != col && syn_get_bit(A[row], col)) {
                A[row] = syn_xor(A[row], A[col]);
                Minv_rows[row] = syn_xor(Minv_rows[row], Minv_rows[col]);
            }
        }
    }
    HARD_ASSERT(verify_bin_inv_128(r, M_rows, Minv_rows), "M * M_inv != I_r over F_2");
    HARD_ASSERT(verify_bin_inv_128(r, Minv_rows, M_rows), "M_inv * M != I_r over F_2");
}

// Uniform M in GL_{r4}(F_4) via row-by-row F_4 rejection sampling, expanded to 2*r4 x 2*r4 binary
// using (a, b) <-> a + b*omega: 1 -> [[1,0],[0,1]], omega -> [[0,1],[1,1]], omega^2 -> [[1,1],[1,0]].
static void sample_uniform_glr_f4(
    int r4, std::mt19937_64& rng,
    std::vector<SynEntry>& M_bin_rows, std::vector<SynEntry>& Minv_bin_rows) {
    HARD_ASSERT(r4 >= 1 && r4 <= 64, "sample_uniform_glr_f4: r4 out of [1, 64]");
    std::vector<std::vector<uint8_t>> M4(r4, std::vector<uint8_t>(r4, 0));
    std::vector<std::vector<uint8_t>> basis;
    std::vector<int> pivs;
    for (int i = 0; i < r4; i++) {
        while (true) {
            std::vector<uint8_t> cand(r4, 0);
            uint64_t rnd = 0;
            for (int j = 0; j < r4; j++) {
                if ((j & 31) == 0) rnd = rng();
                cand[j] = (uint8_t)((rnd >> ((j & 31) * 2)) & 3ULL);
            }
            std::vector<uint8_t> rem = cand;
            for (size_t k = 0; k < basis.size(); k++) {
                uint8_t c = rem[pivs[k]];
                if (c) {
                    for (int j = 0; j < r4; j++) rem[j] ^= F4_MUL[c][basis[k][j]];
                }
            }
            int pcol = -1;
            for (int j = 0; j < r4; j++) if (rem[j] != 0) { pcol = j; break; }
            if (pcol >= 0) {
                M4[i] = cand;
                uint8_t inv = F4_INV[rem[pcol]];
                for (int j = 0; j < r4; j++) rem[j] = F4_MUL[inv][rem[j]];
                for (size_t k = 0; k < basis.size(); k++) {
                    uint8_t c = basis[k][pcol];
                    if (c) {
                        for (int j = 0; j < r4; j++) basis[k][j] ^= F4_MUL[c][rem[j]];
                    }
                }
                basis.push_back(std::move(rem));
                pivs.push_back(pcol);
                break;
            }
        }
    }
    // Gauss-Jordan over F_4 on [M4 | I_{r4}] and assert M4 * M4_inv == I_{r4}.
    std::vector<std::vector<uint8_t>> A = M4;
    std::vector<std::vector<uint8_t>> M4_inv(r4, std::vector<uint8_t>(r4, 0));
    for (int i = 0; i < r4; i++) M4_inv[i][i] = 1;
    for (int col = 0; col < r4; col++) {
        int piv = -1;
        for (int row = col; row < r4; row++) if (A[row][col] != 0) { piv = row; break; }
        HARD_ASSERT(piv >= 0, "sample_uniform_glr_f4: singular F_4 matrix");
        std::swap(A[col], A[piv]);
        std::swap(M4_inv[col], M4_inv[piv]);
        uint8_t inv = F4_INV[A[col][col]];
        for (int j = 0; j < r4; j++) {
            A[col][j] = F4_MUL[inv][A[col][j]];
            M4_inv[col][j] = F4_MUL[inv][M4_inv[col][j]];
        }
        for (int row = 0; row < r4; row++) {
            if (row != col && A[row][col] != 0) {
                uint8_t c = A[row][col];
                for (int j = 0; j < r4; j++) {
                    A[row][j] ^= F4_MUL[c][A[col][j]];
                    M4_inv[row][j] ^= F4_MUL[c][M4_inv[col][j]];
                }
            }
        }
    }
    for (int i = 0; i < r4; i++) {
        for (int j = 0; j < r4; j++) {
            uint8_t acc = 0;
            for (int k = 0; k < r4; k++) acc ^= F4_MUL[M4[i][k]][M4_inv[k][j]];
            HARD_ASSERT(acc == (i == j ? 1 : 0), "M4 * M4_inv != I_{r4} over F_4");
        }
    }
    auto expand_f4_mat = [&](const std::vector<std::vector<uint8_t>>& F, std::vector<SynEntry>& B) {
        B.assign(2 * r4, {0ULL, 0ULL});
        for (int i = 0; i < r4; i++) {
            for (int j = 0; j < r4; j++) {
                uint8_t m = F[i][j];
                if (m == 1) {
                    syn_set_bit(B[2 * i],     2 * j);
                    syn_set_bit(B[2 * i + 1], 2 * j + 1);
                } else if (m == 2) { // omega: (a, b) -> (b, a ^ b)
                    syn_set_bit(B[2 * i],     2 * j + 1);
                    syn_set_bit(B[2 * i + 1], 2 * j);
                    syn_set_bit(B[2 * i + 1], 2 * j + 1);
                } else if (m == 3) { // omega^2: (a, b) -> (a ^ b, a)
                    syn_set_bit(B[2 * i],     2 * j);
                    syn_set_bit(B[2 * i],     2 * j + 1);
                    syn_set_bit(B[2 * i + 1], 2 * j);
                }
            }
        }
    };
    expand_f4_mat(M4, M_bin_rows);
    expand_f4_mat(M4_inv, Minv_bin_rows);
    HARD_ASSERT(verify_bin_inv_128(2 * r4, M_bin_rows, Minv_bin_rows), "M_bin * Minv_bin != I_r");
}

// Compute unscrambled raw syndrome table from stabilizer rows H[0..r-1].
static void build_raw_syn_from_H(int n, const std::vector<Pauli>& H, SynEntry raw_syn[256][4]) {
    int r = (int)H.size();
    HARD_ASSERT(r >= 1 && r <= 128 && n >= 1 && n <= 255, "build_raw_syn_from_H: bad (n, r)");
    std::memset(raw_syn, 0, sizeof(SynEntry) * 256 * 4);
    for (int q = 0; q < n; q++) {
        SynEntry s1{0ULL, 0ULL}, s2{0ULL, 0ULL};
        for (int i = 0; i < r; i++) {
            int p = H[i].get_p(q);
            // p=1 (X=(1,0)): symp((x,z), (1,0)) = z (bit 1 of p)
            // p=2 (Z=(0,1)): symp((x,z), (0,1)) = x (bit 0 of p)
            if (p & 2) syn_set_bit(s1, i);
            if (p & 1) syn_set_bit(s2, i);
        }
        raw_syn[q][1] = s1;
        raw_syn[q][2] = s2;
        raw_syn[q][3] = syn_xor(s1, s2);
    }
}

// Apply r x r binary scrambler M_rows: scr_v[i] = <M_rows[i], raw_v> over F_2.
static inline SynEntry apply_mat_128(int r, const std::vector<SynEntry>& M_rows, SynEntry v) {
    SynEntry out{0ULL, 0ULL};
    for (int i = 0; i < r; i++) {
        uint64_t p_lo = M_rows[i].lo & v.lo;
        uint64_t p_hi = M_rows[i].hi & v.hi;
        if (__builtin_parityll(p_lo ^ p_hi)) syn_set_bit(out, i);
    }
    return out;
}

static void scramble_syn_table(
    int n, int r, const std::vector<SynEntry>& M_rows,
    const SynEntry raw_syn[256][4], SynEntry scr_syn[256][4]) {
    std::memset(scr_syn, 0, sizeof(SynEntry) * 256 * 4);
    for (int q = 0; q < n; q++) {
        scr_syn[q][1] = apply_mat_128(r, M_rows, raw_syn[q][1]);
        scr_syn[q][2] = apply_mat_128(r, M_rows, raw_syn[q][2]);
        scr_syn[q][3] = syn_xor(scr_syn[q][1], scr_syn[q][2]);
    }
}

// Host RREF basis over F_2^{2n} for Pauli rowspace membership & rank verification.
struct PauliRREF {
    std::vector<Pauli> basis;
    std::vector<int> piv_bit; // 0..255 for x, 256..511 for z

    static inline bool get_bit512(const Pauli& P, int b) {
        if (b < 256) return ((P.x[b >> 6] >> (b & 63)) & 1ULL) != 0ULL;
        int bz = b - 256;
        return ((P.z[bz >> 6] >> (bz & 63)) & 1ULL) != 0ULL;
    }
    static inline int first_bit512(const Pauli& P) {
        for (int w = 0; w < 4; w++) if (P.x[w]) return (w << 6) + __builtin_ctzll(P.x[w]);
        for (int w = 0; w < 4; w++) if (P.z[w]) return 256 + (w << 6) + __builtin_ctzll(P.z[w]);
        return -1;
    }
    bool contains(Pauli P) const {
        for (size_t k = 0; k < basis.size(); k++) {
            if (get_bit512(P, piv_bit[k])) P.xor_with(basis[k]);
        }
        return P.is_zero();
    }
    bool insert(Pauli P) {
        for (size_t k = 0; k < basis.size(); k++) {
            if (get_bit512(P, piv_bit[k])) P.xor_with(basis[k]);
        }
        int fb = first_bit512(P);
        if (fb < 0) return false;
        for (size_t k = 0; k < basis.size(); k++) {
            if (get_bit512(basis[k], fb)) basis[k].xor_with(P);
        }
        basis.push_back(P);
        piv_bit.push_back(fb);
        return true;
    }
};

// Hard F_4 equivariance gate on H:
// 1. r > 0 and r % 2 == 0
// 2. All rows commute: H[i].symp(H[j]) == 0
// 3. Full binary rank r
// 4. For EVERY row H[i], omega_pauli(H[i]) in rs_{F_2}(H)
// 5. Produces paired basis H_paired where H_paired[2*t + 1] == omega2_pauli(H_paired[2*t])
//    spanning the EXACT same rowspace rs_{F_2}(H) so s(Z_q) == omega_mul_syn(s(X_q))!
static bool verify_and_pair_f4_code(int n, const std::vector<Pauli>& H, std::vector<Pauli>& H_paired) {
    (void)n;
    int r = (int)H.size();
    H_paired.clear();
    if (r <= 0 || (r & 1) != 0 || r > 128) return false;
    for (int i = 0; i < r; i++) {
        for (int j = i; j < r; j++) {
            if (H[i].symp(H[j])) return false;
        }
    }
    PauliRREF full_rref;
    for (int i = 0; i < r; i++) {
        if (!full_rref.insert(H[i])) return false; // rank-deficient H
    }
    for (int i = 0; i < r; i++) {
        if (!full_rref.contains(omega_pauli(H[i]))) return false;
    }
    PauliRREF paired_rref;
    H_paired.reserve(r);
    for (int i = 0; i < r; i++) {
        if (!paired_rref.contains(H[i])) {
            Pauli u = H[i];
            Pauli v = omega2_pauli(u);
            if (!full_rref.contains(v)) return false;
            if (!paired_rref.insert(u)) return false;
            if (!paired_rref.insert(v)) return false;
            H_paired.push_back(u);
            H_paired.push_back(v);
        }
    }
    if ((int)H_paired.size() != r) return false;
    for (int i = 0; i < r; i++) {
        if (!paired_rref.contains(H[i])) return false;
    }
    return true;
}

// Direct scrambled d_syn F_4 equivariance hard gate (Seat 3 B1 & H5).
static bool verify_scrambled_f4_syn(int n, int r, const SynEntry scr_syn[256][4]) {
    if (r <= 0 || (r & 1) != 0 || r > 128) return false;
    for (int q = 0; q < n; q++) {
        SynEntry exp2 = omega_mul_syn(scr_syn[q][1]);
        SynEntry exp3 = syn_xor(scr_syn[q][1], scr_syn[q][2]);
        if (!syn_eq(scr_syn[q][2], exp2)) return false;
        if (!syn_eq(scr_syn[q][3], exp3)) return false;
    }
    return true;
}

// ============================================================================
// PART 2: 256-bit L2 Blocked Bloom (2-IMUL64 Mixer) & Stage A (b=4,5) Kernels
// ============================================================================

static constexpr uint32_t HT_SLOTS      = 262144u; // 2.0 MiB uint64_t L2 HT
static constexpr uint32_t HT_MASK       = HT_SLOTS - 1u;
static constexpr uint32_t HT_OVF_THRESH = 183500u; // 0.70 * 262,144 (Seat 3 B2)
static constexpr uint64_t HT_EMPTY      = ~0ULL;   // bits 63:62 == 11 (Seat 3 B4)
static constexpr uint64_t HT_DUP_TAG    = 1ULL << 62; // bits 63:62 == 01

struct TripleIdx {
    uint8_t i0, i1, i2, pad;
};

struct PairIdx {
    uint8_t i0, i1;
};

// ---------------- 2-IMUL64 Bijective 128-bit Mixer & 256-bit Blocked Bloom --
// Seat 3 H2: NEVER raw fib64! Exact 2-IMUL64 bijective mixer from Section 3.1.
__host__ __device__ __forceinline__ uint64_t bloom_hash_h1(uint64_t suff) {
    uint64_t x = suff + 0x9e3779b97f4a7c15ULL;
    uint64_t h1 = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return h1 ^ (h1 >> 27);
}

__host__ __device__ __forceinline__ uint64_t bloom_hash_h2_from_h1(uint64_t h1) {
    uint64_t h2 = h1 * 0x94d049bb133111ebULL;
    return h2 ^ (h2 >> 31);
}

__host__ __device__ __forceinline__ void bloom_hash_128(uint64_t suff, uint64_t& h1, uint64_t& h2) {
    h1 = bloom_hash_h1(suff);
    h2 = bloom_hash_h2_from_h1(h1);
}

__device__ __forceinline__ uint64_t bb_mask64(uint64_t h, int kw) {
    uint64_t m = (1ULL << (h & 63ULL))
               | (1ULL << ((h >> 6) & 63ULL))
               | (1ULL << ((h >> 12) & 63ULL));
    if (kw >= 4) m |= (1ULL << ((h >> 18) & 63ULL));
    return m;
}

__device__ __forceinline__ uint64_t bb_block_idx(uint64_t h1, uint64_t nblocks, int pow2_shift) {
#if defined(__CUDA_ARCH__)
    return (pow2_shift > 0) ? (h1 >> pow2_shift) : __umul64hi(h1, nblocks);
#else
    return (pow2_shift > 0) ? (h1 >> pow2_shift)
                            : (uint64_t)(((unsigned __int128)h1 * (unsigned __int128)nblocks) >> 64);
#endif
}

__device__ __forceinline__ void bb_insert_2imul(
    uint64_t* __restrict__ bb, uint64_t nblocks, int pow2_shift, int kw, uint64_t suff) {
    uint64_t h1, h2;
    bloom_hash_128(suff, h1, h2);
    uint64_t bi = bb_block_idx(h1, nblocks, pow2_shift);
    uint64_t base = bi << 2;
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base]),     (unsigned long long)bb_mask64(h1, kw));
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base + 1]), (unsigned long long)bb_mask64(h1 >> 24, kw));
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base + 2]), (unsigned long long)bb_mask64(h2, kw));
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base + 3]), (unsigned long long)bb_mask64(h2 >> 24, kw));
}

__device__ __forceinline__ bool bb_query_2imul(
    const uint64_t* __restrict__ bb, uint64_t nblocks, int pow2_shift, int kw, uint64_t suff) {
    uint64_t h1 = bloom_hash_h1(suff);
    uint64_t bi = bb_block_idx(h1, nblocks, pow2_shift);
    uint64_t base = bi << 2;
    uint64_t m0 = bb_mask64(h1, kw);
    if ((ldg_u64(&bb[base]) & m0) != m0) return false;
    uint64_t m1 = bb_mask64(h1 >> 24, kw);
    if ((ldg_u64(&bb[base + 1]) & m1) != m1) return false;
    uint64_t h2 = bloom_hash_h2_from_h1(h1);
    uint64_t m2 = bb_mask64(h2, kw);
    if ((ldg_u64(&bb[base + 2]) & m2) != m2) return false;
    uint64_t m3 = bb_mask64(h2 >> 24, kw);
    return (ldg_u64(&bb[base + 3]) & m3) == m3;
}

// 128-bit SynEntry dynamic power-of-2 Blocked Bloom (2.0 MiB L2 up to 128 MiB DRAM) for Stage A Pass 2
__device__ __forceinline__ void bb128_insert_p2(
    uint64_t* __restrict__ bb, uint64_t p2_bb_mask, SynEntry s) {
    uint64_t seed = mix128_fast(s);
    uint64_t bi   = (seed >> 40) & p2_bb_mask;
    uint64_t h1, h2;
    bloom_hash_128(seed, h1, h2);
    uint64_t base = bi << 2;
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base]),     (unsigned long long)bb_mask64(h1, 4));
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base + 1]), (unsigned long long)bb_mask64(h1 >> 24, 4));
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base + 2]), (unsigned long long)bb_mask64(h2, 4));
    atomicOr(reinterpret_cast<unsigned long long*>(&bb[base + 3]), (unsigned long long)bb_mask64(h2 >> 24, 4));
}

__device__ __forceinline__ bool bb128_query_p2(
    const uint64_t* __restrict__ bb, uint64_t p2_bb_mask, SynEntry s) {
    uint64_t seed = mix128_fast(s);
    uint64_t bi   = (seed >> 40) & p2_bb_mask;
    uint64_t base = bi << 2;
    uint64_t h1   = bloom_hash_h1(seed);
    uint64_t m0   = bb_mask64(h1, 4);
    if ((ldg_u64(&bb[base]) & m0) != m0) return false;
    uint64_t m1   = bb_mask64(h1 >> 24, 4);
    if ((ldg_u64(&bb[base + 1]) & m1) != m1) return false;
    uint64_t h2   = bloom_hash_h2_from_h1(h1);
    uint64_t m2   = bb_mask64(h2, 4);
    if ((ldg_u64(&bb[base + 2]) & m2) != m2) return false;
    uint64_t m3   = bb_mask64(h2 >> 24, 4);
    return (ldg_u64(&bb[base + 3]) & m3) == m3;
}

// ---------------- Stage A Bucket Emission Kernels (L3+R2, L2+R2, L2+R1) -----
// Emit S_5 keys for bucket `bk` via L3 (0<=i0<i1<i2<=n-3) + R2 (3<=i3<i4<=n-1, sorted by i3 DESC).
__global__ void emit_s5_l3r2_bucket_kernel(
    uint32_t total_l3, const TripleIdx* __restrict__ l3_triples,
    int p, uint32_t bk,
    const uint32_t* __restrict__ r2_off,
    const uint64_t* __restrict__ r2_suff,
    const uint8_t*  __restrict__ r2_first,
    uint64_t* __restrict__ raw_keys,
    unsigned long long* __restrict__ raw_cnt,
    unsigned long long raw_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l3) return;
    uint32_t t_id = tid / 27u;
    uint32_t rem  = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;

    TripleIdx tr = l3_triples[t_id];
    SynEntry sL = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    uint32_t pref_L = syn_prefix(sL, p);
    uint64_t suff_L = syn_suffix64(sL, p);
    uint32_t pref_R = bk ^ pref_L;

    uint32_t beg = r2_off[pref_R];
    uint32_t end = r2_off[pref_R + 1u];
    uint8_t i2 = tr.i2;

    uint64_t buf[8];
    int bcnt = 0;
    for (uint32_t idx = beg; idx < end; idx++) {
        uint8_t i3 = r2_first[idx];
        if (i3 <= i2) break; // R2 sorted by i3 DESCENDING!
        buf[bcnt++] = suff_L ^ r2_suff[idx];
        if (bcnt == 8) {
            unsigned long long pos = atomicAdd(raw_cnt, 8ULL);
            if (pos + 8ULL <= raw_cap) {
                #pragma unroll
                for (int k = 0; k < 8; k++) raw_keys[pos + k] = buf[k];
            } else {
                for (int k = 0; k < 8; k++) if (pos + k < raw_cap) raw_keys[pos + k] = buf[k];
            }
            bcnt = 0;
        }
    }
    if (bcnt > 0) {
        unsigned long long pos = atomicAdd(raw_cnt, (unsigned long long)bcnt);
        for (int k = 0; k < bcnt; k++) {
            if (pos + (unsigned long long)k < raw_cap) raw_keys[pos + k] = buf[k];
        }
    }
}

// Emit S_4 (via L2+R2) or S_3 (via L2+R1) keys for bucket `bk` (R sorted by first_R DESC).
__global__ void emit_l2r_bucket_kernel(
    uint32_t total_l2, const PairIdx* __restrict__ l2_pairs,
    int p, uint32_t bk,
    const uint32_t* __restrict__ r_off,
    const uint64_t* __restrict__ r_suff,
    const uint8_t*  __restrict__ r_first,
    uint64_t* __restrict__ raw_keys,
    unsigned long long* __restrict__ raw_cnt,
    unsigned long long raw_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l2) return;
    uint32_t p_id = tid / 9u;
    uint32_t rem  = tid - p_id * 9u;
    int p0 = (int)(rem % 3u) + 1;
    int p1 = (int)(rem / 3u) + 1;

    PairIdx pr = l2_pairs[p_id];
    SynEntry sL = syn_xor(d_syn[pr.i0][p0], d_syn[pr.i1][p1]);
    uint32_t pref_L = syn_prefix(sL, p);
    uint64_t suff_L = syn_suffix64(sL, p);
    uint32_t pref_R = bk ^ pref_L;

    uint32_t beg = r_off[pref_R];
    uint32_t end = r_off[pref_R + 1u];
    uint8_t i1 = pr.i1;

    uint64_t buf[8];
    int bcnt = 0;
    for (uint32_t idx = beg; idx < end; idx++) {
        if (r_first[idx] <= i1) break;
        buf[bcnt++] = suff_L ^ r_suff[idx];
        if (bcnt == 8) {
            unsigned long long pos = atomicAdd(raw_cnt, 8ULL);
            for (int k = 0; k < 8; k++) if (pos + k < raw_cap) raw_keys[pos + k] = buf[k];
            bcnt = 0;
        }
    }
    if (bcnt > 0) {
        unsigned long long pos = atomicAdd(raw_cnt, (unsigned long long)bcnt);
        for (int k = 0; k < bcnt; k++) if (pos + k < raw_cap) raw_keys[pos + k] = buf[k];
    }
}

// ---------------- 1-Pass Radix Scatter & 2.0 MiB L2 Open-Addressed Dedup ----
__device__ __forceinline__ uint32_t compute_sub_id(uint64_t suff, int radix_bits) {
    uint64_t h = mix64_fast(suff);
    return (uint32_t)(h >> (64 - radix_bits));
}

__global__ void hist_radix_sub_kernel(
    uint64_t N, const uint64_t* __restrict__ raw_keys,
    int radix_bits, uint32_t num_sub, uint32_t* __restrict__ d_hist) {
    extern __shared__ uint32_t s_hist[];
    for (uint32_t i = threadIdx.x; i < num_sub; i += blockDim.x) s_hist[i] = 0u;
    __syncthreads();

    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        uint32_t sub = compute_sub_id(raw_keys[i], radix_bits);
        atomicAdd(&s_hist[sub], 1u);
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < num_sub; i += blockDim.x) {
        uint32_t c = s_hist[i];
        if (c > 0u) atomicAdd(&d_hist[i], c);
    }
}

__global__ void scatter_radix_sub_kernel(
    uint64_t N, const uint64_t* __restrict__ raw_keys,
    int radix_bits, uint64_t* __restrict__ d_cursor,
    uint64_t* __restrict__ scat_keys) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint64_t v = raw_keys[i];
    uint32_t sub = compute_sub_id(v, radix_bits);
    unsigned long long pos = atomicAdd(reinterpret_cast<unsigned long long*>(&d_cursor[sub]), 1ULL);
    scat_keys[pos] = v;
}

__device__ __forceinline__ void l2_ht_insert_one(
    uint64_t suff, uint32_t bk, int p,
    uint64_t* __restrict__ ht,
    SynEntry* __restrict__ d_dups,
    unsigned long long* __restrict__ d_dup_cnt,
    unsigned long long dup_cap,
    unsigned int* __restrict__ d_zero_flag) {
    if (bk == 0u && suff == 0ULL) {
        atomicExch(d_zero_flag, 1u);
    }
    // Use low 18 bits of mix64_fast(suff) — disjoint from top 10..12 bits used for sub_id!
    uint32_t sl = (uint32_t)(mix64_fast(suff) & (uint64_t)HT_MASK);
    while (true) {
        uint64_t cur = ht[sl];
        if (cur == HT_EMPTY) {
            uint64_t prev = (uint64_t)atomicCAS(
                reinterpret_cast<unsigned long long*>(&ht[sl]),
                (unsigned long long)HT_EMPTY,
                (unsigned long long)suff);
            if (prev == HT_EMPTY) break;
            cur = prev;
        }
        if (cur == (suff | HT_DUP_TAG)) {
            break; // Duplicate already emitted!
        }
        if (cur == suff) {
            uint64_t prev = (uint64_t)atomicCAS(
                reinterpret_cast<unsigned long long*>(&ht[sl]),
                (unsigned long long)suff,
                (unsigned long long)(suff | HT_DUP_TAG));
            if (prev == suff) {
                unsigned long long pos = atomicAdd(d_dup_cnt, 1ULL);
                if (pos < dup_cap) {
                    d_dups[pos] = syn_reconstruct(bk, suff, p);
                }
            }
            break;
        }
        sl = (sl + 1u) & HT_MASK;
    }
}

// Single-launch cooperative L2 HT dedup across all non-overflow sub-buckets of bucket `bk`.
__global__ void l2_ht_dedup_coop_kernel(
    uint32_t num_sub, const uint64_t* __restrict__ sub_off,
    const uint64_t* __restrict__ scat_keys,
    uint32_t bk, int p,
    uint64_t* __restrict__ d_l2_ht,
    SynEntry* __restrict__ d_dups,
    unsigned long long* __restrict__ d_dup_cnt,
    unsigned long long dup_cap,
    unsigned int* __restrict__ d_zero_flag) {
    cg::grid_group grid = cg::this_grid();
    uint32_t gtid    = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gstride = gridDim.x * blockDim.x;

    for (uint32_t sub = 0; sub < num_sub; sub++) {
        uint64_t beg = sub_off[sub];
        uint64_t end = sub_off[sub + 1u];
        uint64_t cnt = end - beg;
        if (cnt == 0ULL || cnt > (uint64_t)HT_OVF_THRESH) continue;

        for (uint32_t idx = gtid; idx < HT_SLOTS; idx += gstride) {
            d_l2_ht[idx] = HT_EMPTY;
        }
        grid.sync();

        for (uint64_t i = beg + gtid; i < end; i += gstride) {
            l2_ht_insert_one(scat_keys[i], bk, p, d_l2_ht, d_dups, d_dup_cnt, dup_cap, d_zero_flag);
        }
        grid.sync();
    }
}

// Non-cooperative fallback kernels (if prop.cooperativeLaunch == 0)
__global__ void l2_ht_clear_kernel(uint64_t* __restrict__ d_l2_ht) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < HT_SLOTS) d_l2_ht[idx] = HT_EMPTY;
}

__global__ void l2_ht_dedup_sub_kernel(
    uint64_t cnt, const uint64_t* __restrict__ keys,
    uint32_t bk, int p,
    uint64_t* __restrict__ d_l2_ht,
    SynEntry* __restrict__ d_dups,
    unsigned long long* __restrict__ d_dup_cnt,
    unsigned long long dup_cap,
    unsigned int* __restrict__ d_zero_flag) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    l2_ht_insert_one(keys[i], bk, p, d_l2_ht, d_dups, d_dup_cnt, dup_cap, d_zero_flag);
}

// Sorted duplicate collector for sub-buckets exceeding 70% L2 HT load (Seat 3 B2 / T6).
__global__ void collect_dups_sorted_sub_kernel(
    uint64_t cnt, const uint64_t* __restrict__ sorted_keys,
    uint32_t bk, int p,
    SynEntry* __restrict__ d_dups,
    unsigned long long* __restrict__ d_dup_cnt,
    unsigned long long dup_cap,
    unsigned int* __restrict__ d_zero_flag) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    uint64_t k = sorted_keys[i];
    if (bk == 0u && k == 0ULL) {
        atomicExch(d_zero_flag, 1u);
    }
    // Emit unique duplicate syndrome ONCE at the second element of each run!
    if (i > 0ULL && sorted_keys[i - 1ULL] == k && (i == 1ULL || sorted_keys[i - 2ULL] != k)) {
        unsigned long long pos = atomicAdd(d_dup_cnt, 1ULL);
        if (pos < dup_cap) {
            d_dups[pos] = syn_reconstruct(bk, k, p);
        }
    }
}

// ---------------- Stage A Pass 2 (Dynamic 128-bit Blocked Bloom + Exact Dup HT + Scan) ---
__global__ void build_pass2_filter_kernel(
    uint64_t dup_cnt, const SynEntry* __restrict__ d_dups,
    uint64_t* __restrict__ d_p2_bb, uint64_t p2_bb_mask,
    uint32_t* __restrict__ d_dup_idx, uint64_t ht_mask) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dup_cnt) return;
    SynEntry s = d_dups[i];
    bb128_insert_p2(d_p2_bb, p2_bb_mask, s);
    uint64_t sl = mix128_fast(s) & ht_mask;
    uint32_t tag = (uint32_t)(i + 1ULL);
    while (true) {
        uint32_t prev = atomicCAS(&d_dup_idx[sl], 0u, tag);
        if (prev == 0u) break;
        if (syn_eq(d_dups[prev - 1u], s)) break;
        sl = (sl + 1ULL) & ht_mask;
    }
}

__device__ __forceinline__ bool pass2_matches(
    SynEntry s, int zf, int has_dups, int f4_skip, int p_stageA,
    const uint64_t* __restrict__ d_p2_bb, uint64_t p2_bb_mask,
    const SynEntry* __restrict__ d_dups,
    const uint32_t* __restrict__ d_dup_idx, uint64_t ht_mask) {
    if (syn_is_zero(s)) return zf != 0;
    if (!has_dups) return false;
    if (f4_skip && !is_f4_canonical_prefix(syn_prefix(s, p_stageA))) return false;
    if (!bb128_query_p2(d_p2_bb, p2_bb_mask, s)) return false;
    uint64_t sl = mix128_fast(s) & ht_mask;
    while (true) {
#if defined(__CUDA_ARCH__)
        uint32_t idx = __ldg(&d_dup_idx[sl]);
#else
        uint32_t idx = d_dup_idx[sl];
#endif
        if (idx == 0u) return false;
        if (syn_eq(d_dups[idx - 1u], s)) return true;
        sl = (sl + 1ULL) & ht_mask;
    }
}

__global__ void filter_wt12_pass2_kernel(
    int n, int zf, int has_dups, int f4_skip, int p_stageA,
    const uint64_t* __restrict__ d_p2_bb, uint64_t p2_bb_mask,
    const SynEntry* __restrict__ d_dups,
    const uint32_t* __restrict__ d_dup_idx, uint64_t ht_mask,
    SynEntry* __restrict__ p2k, uint64_t* __restrict__ p2v,
    unsigned long long* __restrict__ p2_cnt, unsigned long long p2_cap) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n * 3) return;
    int a = tid / 3;
    int pa = (tid % 3) + 1;
    SynEntry sa = d_syn[a][pa];
    if (pass2_matches(sa, zf, has_dups, f4_skip, p_stageA, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_mask)) {
        unsigned long long pos = atomicAdd(p2_cnt, 1ULL);
        if (pos < p2_cap) { p2k[pos] = sa; p2v[pos] = pack_p(1, a, pa); }
    }
    for (int b = a + 1; b < n; b++) {
        for (int pb = 1; pb <= 3; pb++) {
            SynEntry sb = syn_xor(sa, d_syn[b][pb]);
            if (pass2_matches(sb, zf, has_dups, f4_skip, p_stageA, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_mask)) {
                unsigned long long pos = atomicAdd(p2_cnt, 1ULL);
                if (pos < p2_cap) { p2k[pos] = sb; p2v[pos] = pack_p(2, a, pa, b, pb); }
            }
        }
    }
}

__global__ void filter_wt3_pass2_kernel(
    uint32_t total_t3, const TripleIdx* __restrict__ triples3,
    int zf, int has_dups, int f4_skip, int p_stageA,
    const uint64_t* __restrict__ d_p2_bb, uint64_t p2_bb_mask,
    const SynEntry* __restrict__ d_dups,
    const uint32_t* __restrict__ d_dup_idx, uint64_t ht_mask,
    SynEntry* __restrict__ p2k, uint64_t* __restrict__ p2v,
    unsigned long long* __restrict__ p2_cnt, unsigned long long p2_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_t3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples3[t_id];
    SynEntry s = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    if (pass2_matches(s, zf, has_dups, f4_skip, p_stageA, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_mask)) {
        unsigned long long pos = atomicAdd(p2_cnt, 1ULL);
        if (pos < p2_cap) { p2k[pos] = s; p2v[pos] = pack_p(3, tr.i0, p0, tr.i1, p1, tr.i2, p2); }
    }
}

__global__ void filter_wt4_pass2_kernel(
    int n, uint32_t total_t3, const TripleIdx* __restrict__ triples_n1,
    int zf, int has_dups, int f4_skip, int p_stageA,
    const uint64_t* __restrict__ d_p2_bb, uint64_t p2_bb_mask,
    const SynEntry* __restrict__ d_dups,
    const uint32_t* __restrict__ d_dup_idx, uint64_t ht_mask,
    SynEntry* __restrict__ p2k, uint64_t* __restrict__ p2v,
    unsigned long long* __restrict__ p2_cnt, unsigned long long p2_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_t3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples_n1[t_id];
    SynEntry s2 = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    for (int i3 = (int)tr.i2 + 1; i3 < n; i3++) {
        #pragma unroll
        for (int p3 = 1; p3 <= 3; p3++) {
            SynEntry s = syn_xor(s2, d_syn[i3][p3]);
            if (pass2_matches(s, zf, has_dups, f4_skip, p_stageA, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_mask)) {
                unsigned long long pos = atomicAdd(p2_cnt, 1ULL);
                if (pos < p2_cap) {
                    p2k[pos] = s;
                    p2v[pos] = pack_p(4, tr.i0, p0, tr.i1, p1, tr.i2, p2, i3, p3);
                }
            }
        }
    }
}

__global__ void filter_wt5_pass2_kernel(
    int n, uint32_t total_t3, const TripleIdx* __restrict__ triples_n2,
    int zf, int has_dups, int f4_skip, int p_stageA,
    const uint64_t* __restrict__ d_p2_bb, uint64_t p2_bb_mask,
    const SynEntry* __restrict__ d_dups,
    const uint32_t* __restrict__ d_dup_idx, uint64_t ht_mask,
    SynEntry* __restrict__ p2k, uint64_t* __restrict__ p2v,
    unsigned long long* __restrict__ p2_cnt, unsigned long long p2_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_t3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples_n2[t_id];
    SynEntry s2 = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    for (int i3 = (int)tr.i2 + 1; i3 < n - 1; i3++) {
        for (int p3 = 1; p3 <= 3; p3++) {
            SynEntry s3 = syn_xor(s2, d_syn[i3][p3]);
            for (int i4 = i3 + 1; i4 < n; i4++) {
                #pragma unroll
                for (int p4 = 1; p4 <= 3; p4++) {
                    SynEntry s = syn_xor(s3, d_syn[i4][p4]);
                    if (pass2_matches(s, zf, has_dups, f4_skip, p_stageA, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_mask)) {
                        unsigned long long pos = atomicAdd(p2_cnt, 1ULL);
                        if (pos < p2_cap) {
                            p2k[pos] = s;
                            p2v[pos] = pack_p(5, tr.i0, p0, tr.i1, p1, tr.i2, p2, i3, p3, i4, p4);
                        }
                    }
                }
            }
        }
    }
}

__global__ void scan_sorted_runs_128_kernel(
    uint64_t N, int b,
    const SynEntry* __restrict__ keys, const uint64_t* __restrict__ vals,
    HitPair* __restrict__ hits, unsigned long long* __restrict__ hit_cnt,
    unsigned long long hit_cap) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    SynEntry k = keys[i];
    if (syn_is_zero(k)) {
        unsigned long long pos = atomicAdd(hit_cnt, 1ULL);
        if (pos < hit_cap) hits[pos] = {vals[i], 0ULL};
    }
    if (i > 0ULL && syn_eq(keys[i - 1ULL], k)) return;
    uint64_t j = i + 1ULL;
    while (j < N && syn_eq(keys[j], k)) j++;
    if (j - i < 2ULL) return;
    for (uint64_t u = i; u < j; u++) {
        uint64_t pu = vals[u];
        if (pk_wt(pu) != b) continue;
        int lu = pk_last(pu);
        for (uint64_t v = i; v < j; v++) {
            if (u == v) continue;
            uint64_t pv = vals[v];
            if (lu < pk_first(pv)) {
                unsigned long long pos = atomicAdd(hit_cnt, 1ULL);
                if (pos < hit_cap) hits[pos] = {pu, pv};
            }
        }
    }
}

// ============================================================================
// PART 3: Stage B Kernels (Bucketed SoA L3/R3, Two-Level S_5, Tiled SMEM Probe)
// ============================================================================

// ---------------- Fast Counting-Sort Bucketing for L3 (j7 ASC) & R3 (j8 DESC)
__global__ void count_l3_bins_kernel(
    uint32_t total_l3, const TripleIdx* __restrict__ triples,
    int p, uint32_t* __restrict__ bin_cnt) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples[t_id];
    SynEntry sL = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    uint32_t pref = syn_prefix(sL, p);
    uint32_t bin  = (pref << 8) | (uint32_t)tr.i2; // sorted by j7 = tr.i2 ASCENDING
    atomicAdd(&bin_cnt[bin], 1u);
}

__global__ void scatter_l3_soa_kernel(
    uint32_t total_l3, const TripleIdx* __restrict__ triples,
    int p, int with_desc, uint32_t* __restrict__ bin_cur,
    uint64_t* __restrict__ l3_suff,
    uint8_t*  __restrict__ l3_last,
    uint8_t*  __restrict__ l3_first,
    uint32_t* __restrict__ l3_desc) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples[t_id];
    SynEntry sL = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    uint32_t pref = syn_prefix(sL, p);
    uint64_t suff = syn_suffix64(sL, p);
    uint32_t bin  = (pref << 8) | (uint32_t)tr.i2;
    uint32_t pos  = atomicAdd(&bin_cur[bin], 1u);
    l3_suff[pos]  = suff;
    l3_last[pos]  = tr.i2; // j7
    l3_first[pos] = tr.i0; // j5 (Seat 3 B6: carry BOTH j5 and j7!)
    if (with_desc) l3_desc[pos] = pack_desc3(tr.i0, tr.i1, tr.i2, p0, p1, p2);
}

__global__ void count_l2_bins_kernel(
    uint32_t total_l2, const PairIdx* __restrict__ pairs,
    int p, uint32_t* __restrict__ bin_cnt) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l2) return;
    uint32_t p_id = tid / 9u, rem = tid - p_id * 9u;
    int p0 = (int)(rem % 3u) + 1;
    int p1 = (int)(rem / 3u) + 1;
    PairIdx pr = pairs[p_id];
    SynEntry sL = syn_xor(d_syn[pr.i0][p0], d_syn[pr.i1][p1]);
    uint32_t pref = syn_prefix(sL, p);
    uint32_t bin  = (pref << 8) | (uint32_t)pr.i1; // sorted by last_L = j5 ASCENDING
    atomicAdd(&bin_cnt[bin], 1u);
}

__global__ void scatter_l2_soa_kernel(
    uint32_t total_l2, const PairIdx* __restrict__ pairs,
    int p, int with_desc, uint32_t* __restrict__ bin_cur,
    uint64_t* __restrict__ l2_suff,
    uint8_t*  __restrict__ l2_last,
    uint8_t*  __restrict__ l2_first,
    uint32_t* __restrict__ l2_desc) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l2) return;
    uint32_t p_id = tid / 9u, rem = tid - p_id * 9u;
    int p0 = (int)(rem % 3u) + 1;
    int p1 = (int)(rem / 3u) + 1;
    PairIdx pr = pairs[p_id];
    SynEntry sL = syn_xor(d_syn[pr.i0][p0], d_syn[pr.i1][p1]);
    uint32_t pref = syn_prefix(sL, p);
    uint64_t suff = syn_suffix64(sL, p);
    uint32_t bin  = (pref << 8) | (uint32_t)pr.i1;
    uint32_t pos  = atomicAdd(&bin_cur[bin], 1u);
    l2_suff[pos]  = suff;
    l2_last[pos]  = pr.i1;
    l2_first[pos] = pr.i0;
    if (with_desc) {
        uint32_t pm = (uint32_t)(p0 | (p1 << 2));
        l2_desc[pos] = (uint32_t)pr.i0 | ((uint32_t)pr.i1 << 8) | (pm << 16);
    }
}

__global__ void count_r3_bins_kernel(
    uint32_t total_r3, const TripleIdx* __restrict__ triples,
    int p, uint32_t* __restrict__ bin_cnt) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_r3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples[t_id];
    SynEntry sR = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    uint32_t pref = syn_prefix(sR, p);
    uint32_t bin  = (pref << 8) | (uint32_t)(255u - tr.i0); // sorted by j8 = tr.i0 DESCENDING
    atomicAdd(&bin_cnt[bin], 1u);
}

__global__ void scatter_r3_soa_kernel(
    uint32_t total_r3, const TripleIdx* __restrict__ triples,
    int p, int with_desc, uint32_t* __restrict__ bin_cur,
    uint64_t* __restrict__ r3_suff,
    uint8_t*  __restrict__ r3_first,
    uint32_t* __restrict__ r3_desc) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_r3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples[t_id];
    SynEntry sR = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    uint32_t pref = syn_prefix(sR, p);
    uint64_t suff = syn_suffix64(sR, p);
    uint32_t bin  = (pref << 8) | (uint32_t)(255u - tr.i0);
    uint32_t pos  = atomicAdd(&bin_cur[bin], 1u);
    r3_suff[pos]  = suff;
    r3_first[pos] = tr.i0; // j8
    if (with_desc) r3_desc[pos] = pack_desc3(tr.i0, tr.i1, tr.i2, p0, p1, p2);
}

__global__ void extract_pref_offsets_kernel(
    uint32_t num_pref, const uint32_t* __restrict__ bin_off, uint32_t* __restrict__ pref_off) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= num_pref) pref_off[i] = bin_off[i << 8];
}

// Fallback sort-based bucketing for p > 15 (where (1<<p)*256 > 8M bins)
__global__ void gen_lr3_sortkey_kernel(
    uint32_t total, const TripleIdx* __restrict__ triples,
    int p, int is_r3, uint32_t* __restrict__ keys, uint32_t* __restrict__ perm) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples[t_id];
    SynEntry s = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    uint32_t pref = syn_prefix(s, p);
    uint32_t ord  = is_r3 ? (uint32_t)(255u - tr.i0) : (uint32_t)tr.i2;
    keys[tid] = (pref << 8) | ord;
    perm[tid] = tid;
}

__global__ void materialize_lr3_perm_kernel(
    uint32_t total, const TripleIdx* __restrict__ triples,
    const uint32_t* __restrict__ perm, int p, int is_r3, int with_desc,
    uint64_t* __restrict__ out_suff,
    uint8_t*  __restrict__ out_primary,
    uint8_t*  __restrict__ out_secondary,
    uint32_t* __restrict__ out_desc) {
    uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= total) return;
    uint32_t tid = perm[pos];
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples[t_id];
    SynEntry s = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    out_suff[pos] = syn_suffix64(s, p);
    if (is_r3) {
        out_primary[pos] = tr.i0;
    } else {
        out_primary[pos]   = tr.i2;
        out_secondary[pos] = tr.i0;
    }
    if (with_desc) out_desc[pos] = pack_desc3(tr.i0, tr.i1, tr.i2, p0, p1, p2);
}

__global__ void bsearch_pref_offsets_kernel(
    uint32_t num_pref, uint32_t total, const uint32_t* __restrict__ sorted_keys,
    uint32_t* __restrict__ pref_off) {
    uint32_t pref = blockIdx.x * blockDim.x + threadIdx.x;
    if (pref > num_pref) return;
    if (pref == num_pref) { pref_off[pref] = total; return; }
    uint32_t needle = pref << 8;
    uint32_t lo = 0u, hi = total;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (sorted_keys[mid] < needle) lo = mid + 1u;
        else hi = mid;
    }
    pref_off[pref] = lo;
}

// ---------------- Two-Level S_5 (D=12) & S_4 (D=10) Coarse Emit & Fine Scatter
__global__ void emit_s5_coarse_kernel(
    uint32_t total_l3, const TripleIdx* __restrict__ s5_l3,
    int p, int p2, uint32_t cbk, int with_pk,
    const uint32_t* __restrict__ r2_off,
    const uint64_t* __restrict__ r2_suff,
    const uint16_t* __restrict__ r2_fpref,
    const uint8_t*  __restrict__ r2_first,
    const uint8_t*  __restrict__ r2_last,
    const uint8_t*  __restrict__ r2_pmask,
    uint64_t* __restrict__ raw_key_j4,
    uint16_t* __restrict__ raw_fbk,
    uint64_t* __restrict__ raw_pk5,
    unsigned long long* __restrict__ raw_cnt,
    unsigned long long raw_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2v = (int)(rem / 3u) + 1;

    TripleIdx tr = s5_l3[t_id];
    SynEntry sL = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2v]);
    uint32_t pref_L  = syn_prefix(sL, p);
    uint32_t cpref_L = pref_L >> p2;
    uint16_t fpref_L = (uint16_t)(pref_L & ((1u << p2) - 1u));
    uint64_t suff_L  = syn_suffix64(sL, p);
    uint32_t cpref_R = cbk ^ cpref_L;

    uint32_t beg = r2_off[cpref_R];
    uint32_t end = r2_off[cpref_R + 1u];
    uint8_t j2 = tr.i2;

    for (uint32_t idx = beg; idx < end; idx++) {
        uint8_t j3 = r2_first[idx];
        if (j3 <= j2) break; // sorted by j3 DESCENDING
        uint8_t j4 = r2_last[idx];
        uint64_t suff = suff_L ^ r2_suff[idx];
        uint16_t fbk  = fpref_L ^ r2_fpref[idx];
        unsigned long long pos = atomicAdd(raw_cnt, 1ULL);
        if (pos < raw_cap) {
            raw_key_j4[pos] = (suff << 8) | (uint64_t)j4;
            raw_fbk[pos]    = fbk;
            if (with_pk) {
                uint8_t pm = r2_pmask[idx];
                raw_pk5[pos] = pack_p(5, tr.i0, p0, tr.i1, p1, tr.i2, p2v, j3, pm & 3, j4, (pm >> 2) & 3);
            }
        }
    }
}

__global__ void emit_s4_coarse_kernel(
    uint32_t total_l2, const PairIdx* __restrict__ s4_l2,
    int p, int p2, uint32_t cbk, int with_pk,
    const uint32_t* __restrict__ r2_off,
    const uint64_t* __restrict__ r2_suff,
    const uint16_t* __restrict__ r2_fpref,
    const uint8_t*  __restrict__ r2_first,
    const uint8_t*  __restrict__ r2_last,
    const uint8_t*  __restrict__ r2_pmask,
    uint64_t* __restrict__ raw_key_j3,
    uint16_t* __restrict__ raw_fbk,
    uint64_t* __restrict__ raw_pk4,
    unsigned long long* __restrict__ raw_cnt,
    unsigned long long raw_cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_l2) return;
    uint32_t p_id = tid / 9u, rem = tid - p_id * 9u;
    int p0 = (int)(rem % 3u) + 1;
    int p1 = (int)(rem / 3u) + 1;

    PairIdx pr = s4_l2[p_id];
    SynEntry sL = syn_xor(d_syn[pr.i0][p0], d_syn[pr.i1][p1]);
    uint32_t pref_L  = syn_prefix(sL, p);
    uint32_t cpref_L = pref_L >> p2;
    uint16_t fpref_L = (uint16_t)(pref_L & ((1u << p2) - 1u));
    uint64_t suff_L  = syn_suffix64(sL, p);
    uint32_t cpref_R = cbk ^ cpref_L;

    uint32_t beg = r2_off[cpref_R];
    uint32_t end = r2_off[cpref_R + 1u];
    uint8_t j1 = pr.i1;

    for (uint32_t idx = beg; idx < end; idx++) {
        uint8_t j2 = r2_first[idx];
        if (j2 <= j1) break;
        uint8_t j3 = r2_last[idx];
        uint64_t suff = suff_L ^ r2_suff[idx];
        uint16_t fbk  = fpref_L ^ r2_fpref[idx];
        unsigned long long pos = atomicAdd(raw_cnt, 1ULL);
        if (pos < raw_cap) {
            raw_key_j3[pos] = (suff << 8) | (uint64_t)j3;
            raw_fbk[pos]    = fbk;
            if (with_pk) {
                uint8_t pm = r2_pmask[idx];
                raw_pk4[pos] = pack_p(4, pr.i0, p0, pr.i1, p1, j2, pm & 3, j3, (pm >> 2) & 3);
            }
        }
    }
}

__global__ void hist_u16_bins_kernel(
    uint64_t N, const uint16_t* __restrict__ fbk_arr, uint32_t* __restrict__ hist) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    atomicAdd(&hist[(uint32_t)fbk_arr[i]], 1u);
}

__global__ void scatter_s5_fine_kernel(
    uint64_t N, int with_pk,
    const uint64_t* __restrict__ raw_key,
    const uint16_t* __restrict__ raw_fbk,
    const uint64_t* __restrict__ raw_pk,
    uint64_t* __restrict__ d_cursor,
    uint64_t* __restrict__ scat_key,
    uint64_t* __restrict__ scat_pk) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t fbk = (uint32_t)raw_fbk[i];
    unsigned long long pos = atomicAdd(reinterpret_cast<unsigned long long*>(&d_cursor[fbk]), 1ULL);
    scat_key[pos] = raw_key[i];
    if (with_pk) scat_pk[pos] = raw_pk[i];
}

__global__ void build_bloom_s5_slice_kernel(
    uint32_t cnt, const uint64_t* __restrict__ s5_slice,
    uint64_t* __restrict__ d_bb, uint64_t nblocks, int pow2_shift, int kw) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    uint64_t suff = s5_slice[i] >> 8;
    bb_insert_2imul(d_bb, nblocks, pow2_shift, kw, suff);
}

// ---------------- Stage B Tiled SMEM L3+R3 Probe Kernel (Seat 3 H3 & B6) ----
// Fixed TILE_SZ = 256 SMEM R-tiling, 128-thread 2D CTA (32 L-lanes x 4 R-lanes),
// 8 pref_L pairs per CTA; loads L3 & R3 strictly via __ldcs(), probes L2 Blocked
// Bloom via __ldg(), stores candidates via __stcs(), early-breaks when j8 <= j7.
static constexpr uint32_t STAGEB_CTA_THREADS   = 128u;
static constexpr uint32_t STAGEB_PREFS_PER_CTA = 8u;

__global__ void probe_stageB_tiled_kernel(
    uint32_t num_pref, uint32_t bk, int recert_only,
    const uint32_t* __restrict__ l_off,
    const uint64_t* __restrict__ l_suff_arr,
    const uint8_t*  __restrict__ l_last_arr,
    const uint8_t*  __restrict__ l_first_arr,
    const uint32_t* __restrict__ r_off,
    const uint64_t* __restrict__ r_suff_arr,
    const uint8_t*  __restrict__ r_first_arr,
    const uint64_t* __restrict__ d_bb, uint64_t nblocks, int pow2_shift, int kw,
    uint64_t* __restrict__ d_cand_suff_j5,
    uint64_t* __restrict__ d_cand_lr,
    unsigned long long* __restrict__ d_cand_cnt,
    unsigned long long cand_cap,
    unsigned long long* __restrict__ d_vis_cnt) {
    constexpr uint32_t TILE_SZ   = 256u;
    constexpr uint32_t L_SUBTILE = 32u;
    constexpr uint32_t R_LANES   = 4u;

    __shared__ uint64_t s_r_suff[TILE_SZ];
    __shared__ uint8_t  s_r_first[TILE_SZ];
    __shared__ uint8_t  s_tile_min_j7;
    __shared__ unsigned long long s_cta_vis;

    uint32_t tid   = threadIdx.x; // 0..127
    uint32_t tid_l = tid & 31u;   // 0..31
    uint32_t tid_r = tid >> 5;    // 0..3
    if (tid == 0u) s_cta_vis = 0ULL;
    __syncthreads();

    unsigned long long local_vis = 0ULL;
    uint32_t pref_base = blockIdx.x * STAGEB_PREFS_PER_CTA;

    for (uint32_t pk = 0u; pk < STAGEB_PREFS_PER_CTA; pk++) {
        uint32_t pref_L = pref_base + pk;
        if (pref_L >= num_pref) break;
        uint32_t pref_R = bk ^ pref_L;

        uint32_t l_beg = l_off[pref_L];
        uint32_t l_end = l_off[pref_L + 1u];
        uint32_t r_beg = r_off[pref_R];
        uint32_t r_end = r_off[pref_R + 1u];
        if (l_beg >= l_end || r_beg >= r_end) continue;

        for (uint32_t l_base = l_beg; l_base < l_end; l_base += L_SUBTILE) {
            uint32_t l_idx = l_base + tid_l;
            bool has_l = (l_idx < l_end);
            uint64_t l_suff  = 0ULL;
            uint8_t  l_last  = 255u;
            uint8_t  l_first = 0u;
            if (has_l) {
                l_suff  = ldcs_u64(&l_suff_arr[l_idx]);
                l_last  = ldcs_u8(&l_last_arr[l_idx]);
                l_first = ldcs_u8(&l_first_arr[l_idx]);
            }
            if (tid == 0u) s_tile_min_j7 = l_last; // L sorted ASCENDING by l_last!
            __syncthreads();
            uint8_t tile_min_j7 = s_tile_min_j7;

            for (uint32_t r_base = r_beg; r_base < r_end; r_base += TILE_SZ) {
                uint32_t r_rem = r_end - r_base;
                uint32_t r_cnt = (r_rem < TILE_SZ) ? r_rem : TILE_SZ;
                if (tid < r_cnt) {
                    uint32_t r_idx0 = r_base + tid;
                    s_r_suff[tid]   = ldcs_u64(&r_suff_arr[r_idx0]);
                    s_r_first[tid]  = ldcs_u8(&r_first_arr[r_idx0]);
                }
                uint32_t tid2 = tid + STAGEB_CTA_THREADS;
                if (tid2 < r_cnt) {
                    uint32_t r_idx1 = r_base + tid2;
                    s_r_suff[tid2]  = ldcs_u64(&r_suff_arr[r_idx1]);
                    s_r_first[tid2] = ldcs_u8(&r_first_arr[r_idx1]);
                }
                __syncthreads();

                // R sorted DESCENDING by r_first (j8): if max j8 in tile <= min j7 in L sub-tile, all remaining R tiles fail!
                if (s_r_first[0] <= tile_min_j7) {
                    __syncthreads();
                    break;
                }
                if (has_l) {
                    for (uint32_t b = tid_r; b < r_cnt; b += R_LANES) {
                        uint8_t j8 = s_r_first[b];
                        if (j8 <= l_last) break;
                        local_vis++;
                        uint64_t target_suff = l_suff ^ s_r_suff[b];
                        if (bb_query_2imul(d_bb, nblocks, pow2_shift, kw, target_suff)) {
                            unsigned long long pos = atomicAdd(d_cand_cnt, 1ULL);
                            if (pos < cand_cap) {
                                stcs_u64(&d_cand_suff_j5[pos], (target_suff << 8) | (uint64_t)l_first);
                                if (!recert_only) {
                                    uint64_t lr = (uint64_t)l_idx | ((uint64_t)(r_base + b) << 32);
                                    stcs_u64(&d_cand_lr[pos], lr);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (local_vis > 0ULL) atomicAdd(&s_cta_vis, local_vis);
    __syncthreads();
    if (tid == 0u && s_cta_vis > 0ULL && d_vis_cnt != nullptr) {
        atomicAdd(d_vis_cnt, s_cta_vis);
    }
}

// ---------------- Stage B Verification Kernels Against Sorted S_5[bk] -------
// Seat 3 B7 / T5:
// - recert_only == true: sorted ascending by (suff << 8) | j4 -> lower_bound gives min(j4)!
__global__ void verify_stageB_recert_kernel(
    uint32_t cc, const uint64_t* __restrict__ d_cand_suff_j5,
    uint32_t s5_cnt, const uint64_t* __restrict__ s5_slice,
    unsigned int* __restrict__ d_hit_flag) {
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= cc) return;
    if (*d_hit_flag) return;
    uint64_t cval = d_cand_suff_j5[cid];
    uint64_t target_suff = cval >> 8;
    uint8_t  j5 = (uint8_t)(cval & 0xFFULL);

    uint64_t needle = target_suff << 8;
    uint32_t lo = 0u, hi = s5_cnt;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (s5_slice[mid] < needle) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < s5_cnt) {
        uint64_t kv = s5_slice[lo];
        if ((kv >> 8) == target_suff && (uint8_t)(kv & 0xFFULL) < j5) {
            atomicExch(d_hit_flag, 1u);
        }
    }
}

// - recert_only == false: NO dedup of S_5[bk]! Iterates ALL matching A with A.suff == B.suff && A.j4 < B.j5!
__global__ void verify_stageB_search_kernel(
    uint32_t cc,
    const uint64_t* __restrict__ d_cand_suff_j5,
    const uint64_t* __restrict__ d_cand_lr,
    const uint32_t* __restrict__ d_l_desc,
    const uint32_t* __restrict__ d_r_desc,
    uint32_t s5_cnt,
    const uint64_t* __restrict__ s5_slice,
    const uint64_t* __restrict__ s5_pk_slice,
    Hit11* __restrict__ d_hits11,
    unsigned long long* __restrict__ d_hit11_cnt,
    unsigned long long hit11_cap) {
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= cc) return;
    uint64_t cval = d_cand_suff_j5[cid];
    uint64_t target_suff = cval >> 8;
    uint8_t  j5 = (uint8_t)(cval & 0xFFULL);

    uint64_t needle = target_suff << 8;
    uint32_t lo = 0u, hi = s5_cnt;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (s5_slice[mid] < needle) lo = mid + 1u;
        else hi = mid;
    }
    if (lo >= s5_cnt || (s5_slice[lo] >> 8) != target_suff) return;

    uint64_t lr = d_cand_lr[cid];
    uint32_t l_idx  = (uint32_t)(lr & 0xFFFFFFFFULL);
    uint32_t r_idx  = (uint32_t)(lr >> 32);
    uint32_t l_desc = d_l_desc[l_idx];
    uint32_t r_desc = d_r_desc[r_idx];

    for (uint32_t idx = lo; idx < s5_cnt; idx++) {
        uint64_t kv = s5_slice[idx];
        if ((kv >> 8) != target_suff) break;
        uint8_t j4 = (uint8_t)(kv & 0xFFULL);
        if (j4 >= j5) break; // j4 sorted ASCENDING
        unsigned long long hpos = atomicAdd(d_hit11_cnt, 1ULL);
        if (hpos < hit11_cap) {
            d_hits11[hpos] = {s5_pk_slice[idx], l_desc, r_desc};
        }
    }
}

// ---------------- Clean Exact Fallback Kernels for D = 8 (b = 3, 3 + 4) -----
__global__ void gen_s123_128_kernel(
    int n, uint32_t total_t3, const TripleIdx* __restrict__ triples3,
    SynEntry* __restrict__ out_k, uint64_t* __restrict__ out_v,
    unsigned long long* __restrict__ out_cnt, unsigned long long cap) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (uint32_t)(n * 3)) {
        int a = (int)(tid / 3u);
        int pa = (int)(tid % 3u) + 1;
        SynEntry sa = d_syn[a][pa];
        unsigned long long pos1 = atomicAdd(out_cnt, 1ULL);
        if (pos1 < cap) { out_k[pos1] = sa; out_v[pos1] = pack_p(1, a, pa); }
        for (int b = a + 1; b < n; b++) {
            for (int pb = 1; pb <= 3; pb++) {
                SynEntry sb = syn_xor(sa, d_syn[b][pb]);
                unsigned long long pos2 = atomicAdd(out_cnt, 1ULL);
                if (pos2 < cap) { out_k[pos2] = sb; out_v[pos2] = pack_p(2, a, pa, b, pb); }
            }
        }
    }
    if (tid < total_t3) {
        uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
        int p0 = (int)(rem % 3u) + 1; rem /= 3u;
        int p1 = (int)(rem % 3u) + 1;
        int p2 = (int)(rem / 3u) + 1;
        TripleIdx tr = triples3[t_id];
        SynEntry s3 = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
        unsigned long long pos3 = atomicAdd(out_cnt, 1ULL);
        if (pos3 < cap) { out_k[pos3] = s3; out_v[pos3] = pack_p(3, tr.i0, p0, tr.i1, p1, tr.i2, p2); }
    }
}

__global__ void gen_s3_only_128_kernel(
    uint32_t total_t3, const TripleIdx* __restrict__ triples3,
    SynEntry* __restrict__ out_k, uint64_t* __restrict__ out_v,
    uint64_t* __restrict__ d_bb) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_t3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = triples3[t_id];
    SynEntry s3 = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    out_k[tid] = s3;
    out_v[tid] = pack_p(3, tr.i0, p0, tr.i1, p1, tr.i2, p2);
    bb128_insert_p2(d_bb, 65535ULL, s3);
}

__global__ void probe_wt4_d8_128_kernel(
    int n, uint32_t total_t3, const TripleIdx* __restrict__ r_triples,
    uint32_t s3_cnt, const SynEntry* __restrict__ s3_k, const uint64_t* __restrict__ s3_v,
    const uint64_t* __restrict__ d_bb,
    HitPair* __restrict__ hits, unsigned long long* __restrict__ hit_cnt,
    unsigned long long hit_cap, unsigned long long* __restrict__ vis_cnt) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_t3) return;
    uint32_t t_id = tid / 27u, rem = tid - t_id * 27u;
    int p0 = (int)(rem % 3u) + 1; rem /= 3u;
    int p1 = (int)(rem % 3u) + 1;
    int p2 = (int)(rem / 3u) + 1;
    TripleIdx tr = r_triples[t_id];
    SynEntry s2 = syn_xor(syn_xor(d_syn[tr.i0][p0], d_syn[tr.i1][p1]), d_syn[tr.i2][p2]);
    unsigned long long lvis = 0ULL;
    for (int i3 = (int)tr.i2 + 1; i3 < n; i3++) {
        for (int p3 = 1; p3 <= 3; p3++) {
            SynEntry s = syn_xor(s2, d_syn[i3][p3]);
            lvis++;
            if (!bb128_query_p2(d_bb, 65535ULL, s)) continue;
            uint32_t lo = 0u, hi = s3_cnt;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                SynEntry mk = s3_k[mid];
                if (mk.hi < s.hi || (mk.hi == s.hi && mk.lo < s.lo)) lo = mid + 1u;
                else hi = mid;
            }
            for (uint32_t idx = lo; idx < s3_cnt && syn_eq(s3_k[idx], s); idx++) {
                uint64_t pl = s3_v[idx];
                if (pk_last(pl) < (int)tr.i0) {
                    unsigned long long pos = atomicAdd(hit_cnt, 1ULL);
                    if (pos < hit_cap) hits[pos] = {pl, pack_p(4, tr.i0, p0, tr.i1, p1, tr.i2, p2, i3, p3)};
                }
            }
        }
    }
    if (lvis > 0ULL && vis_cnt) atomicAdd(vis_cnt, lvis);
}

// ============================================================================
// PART 4: Host Builders, Exact GPU Orchestrator (D=8..12), and --l2bench
// ============================================================================

struct EnumConfig {
    bool   recert_only      = false;
    bool   f4_skip          = false;
    double bloom_mib        = 3.0;
    int    force_p_stageA   = -1;
    int    force_radix_bits = -1;
    int    force_p_stageB   = -1;
    bool   test_stageB_only = false;
};

struct EnumStats {
    double       stageA_s           = 0.0;
    double       lr_s               = 0.0;
    double       probe_s            = 0.0;
    double       s5_s               = 0.0;
    double       ver_s              = 0.0;
    double       tot_s              = 0.0;
    uint64_t     vis_chk            = 0ULL;
    uint64_t     stageA_emitted_0   = 0ULL;
    uint64_t     stageA_emitted_nz  = 0ULL;
    uint64_t     stageA_dup_cnt     = 0ULL;
    uint64_t     stageB_s5_0        = 0ULL;
    uint64_t     stageB_s5_nz       = 0ULL;
    uint64_t     stageB_probes      = 0ULL;
    uint64_t     stageB_cands       = 0ULL;
    uint64_t     ovf_sub_fallbacks  = 0ULL;
    unsigned int zero_flag          = 0u;
    int          p_stageA           = 0;
    int          radix_bits         = 0;
    int          p_stageB           = 0;
    int          p1_stageB          = 0;
    int          p2_stageB          = 0;
    int          kw_stageB          = 0;
};

static std::vector<TripleIdx> build_triples_host(int lo_idx, int hi_idx_inclusive) {
    std::vector<TripleIdx> out;
    int span = hi_idx_inclusive - lo_idx + 1;
    if (span < 3) return out;
    out.reserve((size_t)binom(span, 3));
    for (int i0 = lo_idx; i0 <= hi_idx_inclusive - 2; i0++) {
        for (int i1 = i0 + 1; i1 <= hi_idx_inclusive - 1; i1++) {
            for (int i2 = i1 + 1; i2 <= hi_idx_inclusive; i2++) {
                out.push_back({(uint8_t)i0, (uint8_t)i1, (uint8_t)i2, 0u});
            }
        }
    }
    return out;
}

static std::vector<PairIdx> build_pairs_host(int lo_idx, int hi_idx_inclusive) {
    std::vector<PairIdx> out;
    int span = hi_idx_inclusive - lo_idx + 1;
    if (span < 2) return out;
    out.reserve((size_t)binom(span, 2));
    for (int i0 = lo_idx; i0 <= hi_idx_inclusive - 1; i0++) {
        for (int i1 = i0 + 1; i1 <= hi_idx_inclusive; i1++) {
            out.push_back({(uint8_t)i0, (uint8_t)i1});
        }
    }
    return out;
}

// Build R2 (lo_idx <= a < b <= hi_idx_inclusive) bucketed by p-bit prefix, sorted by `a` DESCENDING!
// Iterating `a` from hi-1 down to lo naturally places every bucket in `a` DESCENDING order in O(|R2|)!
struct HostBucketedR {
    std::vector<uint32_t> off;
    std::vector<uint64_t> suff;
    std::vector<uint8_t>  first;
};

static HostBucketedR build_bucketed_r2_desc_host(
    int lo_idx, int hi_idx_inclusive, int p, const SynEntry scr_syn[256][4]) {
    HostBucketedR R;
    uint32_t nbk = 1u << p;
    R.off.assign(nbk + 1u, 0u);
    int span = hi_idx_inclusive - lo_idx + 1;
    if (span < 2) return R;
    size_t tot = (size_t)binom(span, 2) * 9ULL;
    R.suff.resize(tot);
    R.first.resize(tot);

    std::vector<uint32_t> cnt(nbk, 0u);
    for (int a = hi_idx_inclusive - 1; a >= lo_idx; a--) {
        for (int b = a + 1; b <= hi_idx_inclusive; b++) {
            for (int pa = 1; pa <= 3; pa++) {
                SynEntry sa = scr_syn[a][pa];
                for (int pb = 1; pb <= 3; pb++) {
                    SynEntry s = syn_xor(sa, scr_syn[b][pb]);
                    cnt[syn_prefix(s, p)]++;
                }
            }
        }
    }
    uint32_t acc = 0u;
    for (uint32_t k = 0; k < nbk; k++) { R.off[k] = acc; acc += cnt[k]; }
    R.off[nbk] = acc;
    std::vector<uint32_t> cur(R.off.begin(), R.off.begin() + nbk);

    for (int a = hi_idx_inclusive - 1; a >= lo_idx; a--) {
        for (int b = a + 1; b <= hi_idx_inclusive; b++) {
            for (int pa = 1; pa <= 3; pa++) {
                SynEntry sa = scr_syn[a][pa];
                for (int pb = 1; pb <= 3; pb++) {
                    SynEntry s = syn_xor(sa, scr_syn[b][pb]);
                    uint32_t pref = syn_prefix(s, p);
                    uint32_t pos  = cur[pref]++;
                    R.suff[pos]   = syn_suffix64(s, p);
                    R.first[pos]  = (uint8_t)a;
                }
            }
        }
    }
    return R;
}

static HostBucketedR build_bucketed_r1_desc_host(
    int lo_idx, int hi_idx_inclusive, int p, const SynEntry scr_syn[256][4]) {
    HostBucketedR R;
    uint32_t nbk = 1u << p;
    R.off.assign(nbk + 1u, 0u);
    if (hi_idx_inclusive < lo_idx) return R;
    size_t tot = (size_t)(hi_idx_inclusive - lo_idx + 1) * 3ULL;
    R.suff.resize(tot);
    R.first.resize(tot);
    std::vector<uint32_t> cnt(nbk, 0u);
    for (int a = hi_idx_inclusive; a >= lo_idx; a--) {
        for (int pa = 1; pa <= 3; pa++) cnt[syn_prefix(scr_syn[a][pa], p)]++;
    }
    uint32_t acc = 0u;
    for (uint32_t k = 0; k < nbk; k++) { R.off[k] = acc; acc += cnt[k]; }
    R.off[nbk] = acc;
    std::vector<uint32_t> cur(R.off.begin(), R.off.begin() + nbk);
    for (int a = hi_idx_inclusive; a >= lo_idx; a--) {
        for (int pa = 1; pa <= 3; pa++) {
            SynEntry s = scr_syn[a][pa];
            uint32_t pref = syn_prefix(s, p);
            uint32_t pos  = cur[pref]++;
            R.suff[pos]   = syn_suffix64(s, p);
            R.first[pos]  = (uint8_t)a;
        }
    }
    return R;
}

static HostBucketedR build_bucketed_s12_host(int n, int p, const SynEntry scr_syn[256][4]) {
    HostBucketedR R;
    uint32_t nbk = 1u << p;
    R.off.assign(nbk + 1u, 0u);
    size_t tot = (size_t)n * 3ULL + (size_t)binom(n, 2) * 9ULL;
    R.suff.resize(tot);
    std::vector<uint32_t> cnt(nbk, 0u);
    for (int a = 0; a < n; a++) {
        for (int pa = 1; pa <= 3; pa++) {
            SynEntry sa = scr_syn[a][pa];
            cnt[syn_prefix(sa, p)]++;
            for (int b = a + 1; b < n; b++) {
                for (int pb = 1; pb <= 3; pb++) {
                    cnt[syn_prefix(syn_xor(sa, scr_syn[b][pb]), p)]++;
                }
            }
        }
    }
    uint32_t acc = 0u;
    for (uint32_t k = 0; k < nbk; k++) { R.off[k] = acc; acc += cnt[k]; }
    R.off[nbk] = acc;
    std::vector<uint32_t> cur(R.off.begin(), R.off.begin() + nbk);
    for (int a = 0; a < n; a++) {
        for (int pa = 1; pa <= 3; pa++) {
            SynEntry sa = scr_syn[a][pa];
            uint32_t p1 = syn_prefix(sa, p);
            R.suff[cur[p1]++] = syn_suffix64(sa, p);
            for (int b = a + 1; b < n; b++) {
                for (int pb = 1; pb <= 3; pb++) {
                    SynEntry sb = syn_xor(sa, scr_syn[b][pb]);
                    uint32_t p2 = syn_prefix(sb, p);
                    R.suff[cur[p2]++] = syn_suffix64(sb, p);
                }
            }
        }
    }
    return R;
}

struct HostCoarseR2 {
    std::vector<uint32_t> off;
    std::vector<uint64_t> suff;
    std::vector<uint16_t> fpref;
    std::vector<uint8_t>  first;
    std::vector<uint8_t>  last;
    std::vector<uint8_t>  pmask;
};

static HostCoarseR2 build_coarse_r2_desc_host(
    int lo_idx, int hi_idx_inclusive, int p, int p1, int p2, const SynEntry scr_syn[256][4]) {
    HostCoarseR2 R;
    uint32_t ncbk = 1u << p1;
    uint32_t fmask = (1u << p2) - 1u;
    R.off.assign(ncbk + 1u, 0u);
    int span = hi_idx_inclusive - lo_idx + 1;
    if (span < 2) return R;
    size_t tot = (size_t)binom(span, 2) * 9ULL;
    R.suff.resize(tot);
    R.fpref.resize(tot);
    R.first.resize(tot);
    R.last.resize(tot);
    R.pmask.resize(tot);

    std::vector<uint32_t> cnt(ncbk, 0u);
    for (int a = hi_idx_inclusive - 1; a >= lo_idx; a--) {
        for (int b = a + 1; b <= hi_idx_inclusive; b++) {
            for (int pa = 1; pa <= 3; pa++) {
                SynEntry sa = scr_syn[a][pa];
                for (int pb = 1; pb <= 3; pb++) {
                    uint32_t pref = syn_prefix(syn_xor(sa, scr_syn[b][pb]), p);
                    cnt[pref >> p2]++;
                }
            }
        }
    }
    uint32_t acc = 0u;
    for (uint32_t k = 0; k < ncbk; k++) { R.off[k] = acc; acc += cnt[k]; }
    R.off[ncbk] = acc;
    std::vector<uint32_t> cur(R.off.begin(), R.off.begin() + ncbk);

    for (int a = hi_idx_inclusive - 1; a >= lo_idx; a--) {
        for (int b = a + 1; b <= hi_idx_inclusive; b++) {
            for (int pa = 1; pa <= 3; pa++) {
                SynEntry sa = scr_syn[a][pa];
                for (int pb = 1; pb <= 3; pb++) {
                    SynEntry s = syn_xor(sa, scr_syn[b][pb]);
                    uint32_t pref  = syn_prefix(s, p);
                    uint32_t cpref = pref >> p2;
                    uint32_t pos   = cur[cpref]++;
                    R.suff[pos]  = syn_suffix64(s, p);
                    R.fpref[pos] = (uint16_t)(pref & fmask);
                    R.first[pos] = (uint8_t)a;
                    R.last[pos]  = (uint8_t)b;
                    R.pmask[pos] = (uint8_t)(pa | (pb << 2));
                }
            }
        }
    }
    return R;
}

struct DevBucketedR {
    uint32_t* off   = nullptr;
    uint64_t* suff  = nullptr;
    uint8_t*  first = nullptr;

    void upload(const HostBucketedR& h) {
        CUDA_CHECK(cudaMalloc(&off, h.off.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(off, h.off.data(), h.off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (!h.suff.empty()) {
            CUDA_CHECK(cudaMalloc(&suff, h.suff.size() * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpy(suff, h.suff.data(), h.suff.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        }
        if (!h.first.empty()) {
            CUDA_CHECK(cudaMalloc(&first, h.first.size() * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(first, h.first.data(), h.first.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
    }
    void release() {
        if (off)   { cudaFree(off);   off   = nullptr; }
        if (suff)  { cudaFree(suff);  suff  = nullptr; }
        if (first) { cudaFree(first); first = nullptr; }
    }
};

static void canonicalize_and_dedup_W(bool f4_skip, std::vector<Pauli>& out_W) {
    out_W.erase(
        std::remove_if(out_W.begin(), out_W.end(), [](const Pauli& P) { return P.is_zero(); }),
        out_W.end());
    if (!f4_skip) {
        std::sort(out_W.begin(), out_W.end());
        out_W.erase(std::unique(out_W.begin(), out_W.end()), out_W.end());
    } else {
        for (auto& w : out_W) w = canonicalize_f4_orbit(w);
        std::sort(out_W.begin(), out_W.end());
        out_W.erase(std::unique(out_W.begin(), out_W.end()), out_W.end());
        size_t n_orb = out_W.size();
        std::vector<Pauli> expanded;
        expanded.reserve(n_orb * 3ULL);
        for (size_t i = 0; i < n_orb; i++) {
            Pauli w0 = out_W[i];
            Pauli w1 = omega_pauli(w0);
            Pauli w2 = omega2_pauli(w0);
            expanded.push_back(w0);
            expanded.push_back(w1);
            expanded.push_back(w2);
        }
        std::sort(expanded.begin(), expanded.end());
        expanded.erase(std::unique(expanded.begin(), expanded.end()), expanded.end());
        HARD_ASSERT(expanded.size() == n_orb * 3ULL && (expanded.size() % 3ULL) == 0ULL,
                    "F_4 3-way orbit expansion failed |W_0| % 3 == 0 invariant");
        out_W = std::move(expanded);
    }
}

// ---------------- Primary Exact GPU Enumerator (D in {8, 9, 10, 11, 12}) ----
static bool gpu_enumerate_r10(
    int n, int r, int D,
    const SynEntry scr_syn[256][4],
    const EnumConfig& cfg,
    std::vector<Pauli>& out_W,
    EnumStats& st) {
    auto t_start = std::chrono::steady_clock::now();
    st = EnumStats{};
    out_W.clear();

    // 1. Hard parameter & bit-width & F_4 equivariance guards
    if (n < 1 || n > 255 || r < 1 || r > 128 || D < 8 || D > 12) {
        std::cerr << "[GUARD_FAIL bad (n,r,D)=" << n << "," << r << "," << D << "]\n";
        return false;
    }
    for (int q = 0; q < n; q++) {
        for (int c = 1; c <= 3; c++) {
            if (!syn_eq(mask_syn_r(scr_syn[q][c], r), scr_syn[q][c])) {
                std::cerr << "[GUARD_FAIL syn exceeds r bits]\n";
                return false;
            }
        }
        if (!syn_eq(scr_syn[q][3], syn_xor(scr_syn[q][1], scr_syn[q][2]))) {
            std::cerr << "[GUARD_FAIL syn[q][3] != syn[q][1]^syn[q][2]]\n";
            return false;
        }
    }
    if (cfg.f4_skip) {
        if ((r & 1) != 0) {
            std::cerr << "[F4_GATE_REJECT odd r=" << r << "]\n";
            return false;
        }
        if (!verify_scrambled_f4_syn(n, r, scr_syn)) {
            std::cerr << "[F4_GATE_REJECT scrambled d_syn failed omega-equivariance]\n";
            return false;
        }
        if (cfg.force_p_stageA >= 0 && (cfg.force_p_stageA & 1) != 0) {
            std::cerr << "[F4_GATE_REJECT odd force_p_stageA=" << cfg.force_p_stageA << "]\n";
            return false;
        }
        if (cfg.force_p_stageB >= 0 && (cfg.force_p_stageB & 1) != 0) {
            std::cerr << "[F4_GATE_REJECT odd force_p_stageB=" << cfg.force_p_stageB << "]\n";
            return false;
        }
    }
    if ((D == 10 || D == 12) && cfg.force_p_stageB >= 0) {
        if ((r > 64 && cfg.force_p_stageB < 1) || (r - cfg.force_p_stageB > 56) || cfg.force_p_stageB > 22) {
            std::cerr << "[GUARD_FAIL Stage B r=" << r << " p=" << cfg.force_p_stageB
                      << " violates r-p<=56 / p>=1]\n";
            return false;
        }
    }
    if (D >= 9 && cfg.force_p_stageA >= 0) {
        if ((r > 64 && cfg.force_p_stageA < 1) || (r - cfg.force_p_stageA > 62) || cfg.force_p_stageA > 20) {
            std::cerr << "[GUARD_FAIL Stage A r=" << r << " p=" << cfg.force_p_stageA
                      << " violates r-p<=62 / p>=1]\n";
            return false;
        }
    }

    CUDA_CHECK(cudaMemcpyToSymbol(d_syn, scr_syn, sizeof(SynEntry) * 256 * 4));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // 2. Clean Exact D == 8 Path (b = 3, wt 1..6 + wt 7 = 3 + 4)
    if (D == 8) {
        auto tA0 = std::chrono::steady_clock::now();
        uint64_t n_s123 = (uint64_t)n * 3ULL + binom(n, 2) * 9ULL + binom(n, 3) * 27ULL;
        auto tr3 = build_triples_host(0, n - 1);
        TripleIdx* d_tr3 = nullptr;
        if (!tr3.empty()) {
            CUDA_CHECK(cudaMalloc(&d_tr3, tr3.size() * sizeof(TripleIdx)));
            CUDA_CHECK(cudaMemcpy(d_tr3, tr3.data(), tr3.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
        }
        SynEntry* dk = nullptr;
        uint64_t* dv = nullptr;
        unsigned long long* d_cnt = nullptr;
        CUDA_CHECK(cudaMalloc(&dk, std::max<uint64_t>(1ULL, n_s123) * sizeof(SynEntry)));
        CUDA_CHECK(cudaMalloc(&dv, std::max<uint64_t>(1ULL, n_s123) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(unsigned long long)));

        uint32_t tot_t3 = (uint32_t)(tr3.size() * 27ULL);
        uint32_t launch_n = std::max<uint32_t>((uint32_t)(n * 3), tot_t3);
        if (launch_n > 0u) {
            gen_s123_128_kernel<<<(launch_n + 255u) / 256u, 256u>>>(
                n, tot_t3, d_tr3, dk, dv, d_cnt, (unsigned long long)(n_s123 + 16ULL));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        if (d_tr3) cudaFree(d_tr3);

        unsigned long long got = 0ULL;
        CUDA_CHECK(cudaMemcpy(&got, d_cnt, sizeof(got), cudaMemcpyDeviceToHost));
        if (got != n_s123) {
            cudaFree(dk); cudaFree(dv); cudaFree(d_cnt);
            return false;
        }
        thrust::sort_by_key(
            thrust::device,
            thrust::device_pointer_cast(dk),
            thrust::device_pointer_cast(dk + got),
            thrust::device_pointer_cast(dv),
            SynKeyCmp());

        const unsigned long long HIT_CAP = 1ULL << 22;
        HitPair* d_hits = nullptr;
        unsigned long long* d_hcnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hits, HIT_CAP * sizeof(HitPair)));
        CUDA_CHECK(cudaMalloc(&d_hcnt, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_hcnt, 0, sizeof(unsigned long long)));
        if (got > 0ULL) {
            scan_sorted_runs_128_kernel<<<(uint32_t)((got + 255ULL) / 256ULL), 256u>>>(
                got, 3, dk, dv, d_hits, d_hcnt, HIT_CAP);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        cudaFree(dk); cudaFree(dv);

        auto drain_d8_hits = [&]() -> bool {
            unsigned long long hc = 0ULL;
            CUDA_CHECK(cudaMemcpy(&hc, d_hcnt, sizeof(hc), cudaMemcpyDeviceToHost));
            if (hc >= HIT_CAP) return false;
            if (hc > 0ULL) {
                std::vector<HitPair> hh(hc);
                CUDA_CHECK(cudaMemcpy(hh.data(), d_hits, hc * sizeof(HitPair), cudaMemcpyDeviceToHost));
                for (const auto& hp : hh) {
                    Pauli P; P.clear();
                    unpack_into(hp.pk_l, P);
                    unpack_into(hp.pk_r, P);
                    out_W.push_back(P);
                }
                CUDA_CHECK(cudaMemset(d_hcnt, 0, sizeof(unsigned long long)));
            }
            return true;
        };
        bool ok = drain_d8_hits();
        st.vis_chk += n_s123;
        st.stageA_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tA0).count();

        if (ok && n >= 7 && !(cfg.recert_only && !out_W.empty())) {
            auto tB0 = std::chrono::steady_clock::now();
            auto l_tr = build_triples_host(0, n - 5);
            auto r_tr = build_triples_host(3, n - 2);
            uint32_t s3_cnt = (uint32_t)(l_tr.size() * 27ULL);
            uint32_t r3_cnt = (uint32_t)(r_tr.size() * 27ULL);
            if (s3_cnt > 0u && r3_cnt > 0u) {
                TripleIdx *d_ltr = nullptr, *d_rtr = nullptr;
                SynEntry* d_s3k = nullptr;
                uint64_t *d_s3v = nullptr, *d_bb = nullptr;
                unsigned long long* d_vis = nullptr;
                CUDA_CHECK(cudaMalloc(&d_ltr, l_tr.size() * sizeof(TripleIdx)));
                CUDA_CHECK(cudaMalloc(&d_rtr, r_tr.size() * sizeof(TripleIdx)));
                CUDA_CHECK(cudaMemcpy(d_ltr, l_tr.data(), l_tr.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_rtr, r_tr.data(), r_tr.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_s3k, s3_cnt * sizeof(SynEntry)));
                CUDA_CHECK(cudaMalloc(&d_s3v, s3_cnt * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_bb, 65536ULL * 32ULL));
                CUDA_CHECK(cudaMemset(d_bb, 0, 65536ULL * 32ULL));
                CUDA_CHECK(cudaMalloc(&d_vis, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_vis, 0, sizeof(unsigned long long)));

                gen_s3_only_128_kernel<<<(s3_cnt + 255u) / 256u, 256u>>>(s3_cnt, d_ltr, d_s3k, d_s3v, d_bb);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                thrust::sort_by_key(
                    thrust::device,
                    thrust::device_pointer_cast(d_s3k),
                    thrust::device_pointer_cast(d_s3k + s3_cnt),
                    thrust::device_pointer_cast(d_s3v),
                    SynKeyCmp());
                probe_wt4_d8_128_kernel<<<(r3_cnt + 255u) / 256u, 256u>>>(
                    n, r3_cnt, d_rtr, s3_cnt, d_s3k, d_s3v, d_bb, d_hits, d_hcnt, HIT_CAP, d_vis);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                unsigned long long v4 = 0ULL;
                CUDA_CHECK(cudaMemcpy(&v4, d_vis, sizeof(v4), cudaMemcpyDeviceToHost));
                if (v4 != binom(n - 3, 4) * 81ULL) ok = false;
                st.vis_chk += s3_cnt + v4;
                if (!drain_d8_hits()) ok = false;
                cudaFree(d_ltr); cudaFree(d_rtr); cudaFree(d_s3k);
                cudaFree(d_s3v); cudaFree(d_bb); cudaFree(d_vis);
            }
            st.probe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tB0).count();
        }
        cudaFree(d_hits); cudaFree(d_hcnt); cudaFree(d_cnt);
        if (!ok) return false;
        if (!cfg.recert_only) canonicalize_and_dedup_W(false, out_W);
        st.tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return true;
    }

    // 3. Stage A for D in {9, 10, 11, 12}: b = (D - 1) / 2 in {4, 5}
    int b = (D - 1) / 2;
    if (!cfg.test_stageB_only) {
        auto tA0 = std::chrono::steady_clock::now();
        if (cfg.recert_only && n < 2 * b) {
            std::cerr << "[GUARD_FAIL recert_only requires n >= " << (2 * b) << ", got n=" << n << "]\n";
            return false;
        }
        uint64_t ball_s123 = (uint64_t)n * 3ULL + binom(n, 2) * 9ULL + binom(n, 3) * 27ULL;
        uint64_t ball_s4   = binom(n, 4) * 81ULL;
        uint64_t ball_s5   = (b == 5) ? (binom(n, 5) * 243ULL) : 0ULL;
        uint64_t total_ball = cfg.recert_only
            ? ((b == 5) ? ball_s5 : ball_s4)
            : (ball_s123 + ball_s4 + ball_s5);

        size_t free_b = 0, tot_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        uint64_t dup_cap = cfg.recert_only
            ? 4096ULL
            : std::min<uint64_t>(64ULL << 20, (uint64_t)((double)free_b * 0.14 / (double)sizeof(SynEntry)));
        if (!cfg.recert_only && dup_cap < (1ULL << 20)) {
            std::cerr << "[OOM dup_cap=" << dup_cap << "]\n";
            return false;
        }

        SynEntry* d_dups = nullptr;
        unsigned long long* d_dup_cnt = nullptr;
        unsigned int* d_zero_flag = nullptr;
        uint64_t* d_l2_ht = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dups, dup_cap * sizeof(SynEntry)));
        CUDA_CHECK(cudaMalloc(&d_dup_cnt, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_zero_flag, sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&d_l2_ht, (size_t)HT_SLOTS * sizeof(uint64_t)));

        // Upload static L3/L2 index arrays for Stage A
        std::vector<TripleIdx> h_l3_5 = (b == 5) ? build_triples_host(0, n - 3) : std::vector<TripleIdx>{};
        std::vector<PairIdx>   h_l2_4 = (!cfg.recert_only || b == 4) ? build_pairs_host(0, n - 3) : std::vector<PairIdx>{};
        std::vector<PairIdx>   h_l2_3 = (!cfg.recert_only) ? build_pairs_host(0, n - 2) : std::vector<PairIdx>{};

        TripleIdx* d_l3_5 = nullptr;
        PairIdx *d_l2_4 = nullptr, *d_l2_3 = nullptr;
        if (!h_l3_5.empty()) {
            CUDA_CHECK(cudaMalloc(&d_l3_5, h_l3_5.size() * sizeof(TripleIdx)));
            CUDA_CHECK(cudaMemcpy(d_l3_5, h_l3_5.data(), h_l3_5.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
        }
        if (!h_l2_4.empty()) {
            CUDA_CHECK(cudaMalloc(&d_l2_4, h_l2_4.size() * sizeof(PairIdx)));
            CUDA_CHECK(cudaMemcpy(d_l2_4, h_l2_4.data(), h_l2_4.size() * sizeof(PairIdx), cudaMemcpyHostToDevice));
        }
        if (!h_l2_3.empty()) {
            CUDA_CHECK(cudaMalloc(&d_l2_3, h_l2_3.size() * sizeof(PairIdx)));
            CUDA_CHECK(cudaMemcpy(d_l2_3, h_l2_3.data(), h_l2_3.size() * sizeof(PairIdx), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        int p = 0;
        int radix_bits = 10;
        if (cfg.force_p_stageA >= 0) {
            p = cfg.force_p_stageA;
        } else {
            p = (r > 62) ? (r - 62) : 0;
            if (r > 64 && p < 1) p = 1;
            if (cfg.f4_skip && (p & 1)) p++;
            while (p < 18) {
                double mean_bk = (double)total_ball / (double)(1ULL << p);
                double raw_cap_d = mean_bk * 1.22 + 131072.0;
                bool mem_ok = (2.0 * raw_cap_d * 8.0) <= (0.60 * (double)free_b);
                bool sub_ok = (mean_bk / 4096.0) <= (0.50 * (double)HT_SLOTS);
                if (mem_ok && sub_ok) break;
                p += (cfg.f4_skip ? 2 : 1);
            }
        }
        if (r - p > 62 || (r > 64 && p < 1) || (cfg.f4_skip && (p & 1))) {
            cudaFree(d_dups); cudaFree(d_dup_cnt); cudaFree(d_zero_flag); cudaFree(d_l2_ht);
            if (d_l3_5) cudaFree(d_l3_5);
            if (d_l2_4) cudaFree(d_l2_4);
            if (d_l2_3) cudaFree(d_l2_3);
            return false;
        }

        int coop_blocks_per_sm = 0;
        bool use_coop = (prop.cooperativeLaunch != 0);
        if (use_coop) {
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &coop_blocks_per_sm, l2_ht_dedup_coop_kernel, 256, 0));
            if (coop_blocks_per_sm <= 0) use_coop = false;
        }
        int coop_ctas = use_coop ? std::min(prop.multiProcessorCount * coop_blocks_per_sm, 256) : 0;

        bool stageA_done = false;
        bool stageA_ok   = true;
        uint64_t forced_raw_cap_min = 0ULL;
        for (int attempt = 0; attempt < 6 && !stageA_done && stageA_ok; attempt++) {
            double mean_bk = (double)total_ball / (double)(1ULL << p);
            if (cfg.force_radix_bits >= 0) {
                radix_bits = cfg.force_radix_bits;
            } else {
                radix_bits = 12;
                for (int rb : {10, 11, 12}) {
                    if (mean_bk / (double)(1ULL << rb) <= 0.50 * (double)HT_SLOTS) {
                        radix_bits = rb;
                        break;
                    }
                }
            }
            uint32_t num_sub = 1u << radix_bits;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
            uint64_t max_raw_vram = (uint64_t)((double)free_b * 0.62 / 16.0);
            uint64_t floor_raw    = std::min<uint64_t>(total_ball + 1024ULL, 4ULL << 20);
            uint64_t raw_cap      = std::max<uint64_t>(
                (uint64_t)(mean_bk * 1.28 + 262144.0),
                std::max<uint64_t>(floor_raw, forced_raw_cap_min));
            if (raw_cap > max_raw_vram) raw_cap = max_raw_vram;
            if (raw_cap < 16384ULL) { stageA_ok = false; break; }

            CUDA_CHECK(cudaMemset(d_dup_cnt, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_zero_flag, 0, sizeof(unsigned int)));

            HostBucketedR h_r2_5 = (b == 5) ? build_bucketed_r2_desc_host(3, n - 1, p, scr_syn) : HostBucketedR{};
            HostBucketedR h_r2_4 = (!cfg.recert_only || b == 4) ? build_bucketed_r2_desc_host(2, n - 1, p, scr_syn) : HostBucketedR{};
            HostBucketedR h_r1_3 = (!cfg.recert_only) ? build_bucketed_r1_desc_host(2, n - 1, p, scr_syn) : HostBucketedR{};
            HostBucketedR h_s12  = (!cfg.recert_only) ? build_bucketed_s12_host(n, p, scr_syn) : HostBucketedR{};

            DevBucketedR d_r2_5, d_r2_4, d_r1_3;
            if (b == 5) d_r2_5.upload(h_r2_5);
            if (!cfg.recert_only || b == 4) d_r2_4.upload(h_r2_4);
            if (!cfg.recert_only) d_r1_3.upload(h_r1_3);

            uint64_t *d_raw_keys = nullptr, *d_scat_keys = nullptr;
            unsigned long long* d_raw_cnt = nullptr;
            uint32_t* d_sub_hist = nullptr;
            uint64_t *d_sub_off = nullptr, *d_sub_cursor = nullptr;
            CUDA_CHECK(cudaMalloc(&d_raw_keys, raw_cap * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_scat_keys, raw_cap * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_raw_cnt, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_sub_hist, num_sub * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_sub_off, (num_sub + 1u) * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_sub_cursor, num_sub * sizeof(uint64_t)));

            uint64_t emitted_0 = 0ULL, emitted_nz = 0ULL, ovf_fallbacks = 0ULL;
            bool need_retry = false;
            uint32_t nbk = 1u << p;
            std::vector<uint32_t> h_hist(num_sub);
            std::vector<uint64_t> h_off(num_sub + 1u);

            for (uint32_t bk = 0u; bk < nbk; bk++) {
                if (cfg.f4_skip && !is_f4_canonical_prefix(bk)) continue;

                unsigned long long base_s12 = 0ULL;
                if (!cfg.recert_only) {
                    uint32_t sbeg = h_s12.off[bk], send = h_s12.off[bk + 1u];
                    base_s12 = (unsigned long long)(send - sbeg);
                    if (base_s12 > raw_cap) {
                        if (cfg.force_p_stageA >= 0) {
                            if (raw_cap >= max_raw_vram) { stageA_ok = false; break; }
                            forced_raw_cap_min = std::min<uint64_t>(max_raw_vram, std::max<uint64_t>(base_s12 + 65536ULL, raw_cap * 2ULL));
                        }
                        need_retry = true;
                        break;
                    }
                    if (base_s12 > 0ULL) {
                        CUDA_CHECK(cudaMemcpy(
                            d_raw_keys, h_s12.suff.data() + sbeg,
                            base_s12 * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_raw_cnt, &base_s12, sizeof(base_s12), cudaMemcpyHostToDevice));

                if (!cfg.recert_only && !h_l2_3.empty()) {
                    uint32_t tot_l2 = (uint32_t)(h_l2_3.size() * 9ULL);
                    emit_l2r_bucket_kernel<<<(tot_l2 + 255u) / 256u, 256u>>>(
                        tot_l2, d_l2_3, p, bk, d_r1_3.off, d_r1_3.suff, d_r1_3.first,
                        d_raw_keys, d_raw_cnt, raw_cap);
                }
                if ((!cfg.recert_only || b == 4) && !h_l2_4.empty()) {
                    uint32_t tot_l2 = (uint32_t)(h_l2_4.size() * 9ULL);
                    emit_l2r_bucket_kernel<<<(tot_l2 + 255u) / 256u, 256u>>>(
                        tot_l2, d_l2_4, p, bk, d_r2_4.off, d_r2_4.suff, d_r2_4.first,
                        d_raw_keys, d_raw_cnt, raw_cap);
                }
                if (b == 5 && !h_l3_5.empty()) {
                    uint32_t tot_l3 = (uint32_t)(h_l3_5.size() * 27ULL);
                    emit_s5_l3r2_bucket_kernel<<<(tot_l3 + 255u) / 256u, 256u>>>(
                        tot_l3, d_l3_5, p, bk, d_r2_5.off, d_r2_5.suff, d_r2_5.first,
                        d_raw_keys, d_raw_cnt, raw_cap);
                }
                CUDA_CHECK(cudaGetLastError());

                unsigned long long cnt = 0ULL;
                CUDA_CHECK(cudaMemcpy(&cnt, d_raw_cnt, sizeof(cnt), cudaMemcpyDeviceToHost));
                if (cnt > raw_cap) {
                    if (cfg.force_p_stageA >= 0) {
                        if (raw_cap >= max_raw_vram) { stageA_ok = false; break; }
                        forced_raw_cap_min = std::min<uint64_t>(
                            max_raw_vram, std::max<uint64_t>((uint64_t)cnt + 65536ULL, raw_cap * 2ULL));
                    }
                    need_retry = true;
                    break;
                }
                if (bk == 0u) emitted_0 += cnt;
                else emitted_nz += cnt;
                if (cnt == 0ULL) continue;

                // 1-pass radix scatter into `num_sub` sub-buckets
                CUDA_CHECK(cudaMemset(d_sub_hist, 0, num_sub * sizeof(uint32_t)));
                uint32_t hgrid = (uint32_t)std::min<uint64_t>((cnt + 255ULL) / 256ULL, 1024ULL);
                hist_radix_sub_kernel<<<hgrid, 256u, num_sub * sizeof(uint32_t)>>>(
                    cnt, d_raw_keys, radix_bits, num_sub, d_sub_hist);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(h_hist.data(), d_sub_hist, num_sub * sizeof(uint32_t), cudaMemcpyDeviceToHost));

                h_off[0] = 0ULL;
                for (uint32_t s = 0u; s < num_sub; s++) h_off[s + 1u] = h_off[s] + (uint64_t)h_hist[s];
                HARD_ASSERT(h_off[num_sub] == cnt, "Stage A radix histogram sum != cnt");

                CUDA_CHECK(cudaMemcpy(d_sub_off, h_off.data(), (num_sub + 1u) * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_sub_cursor, h_off.data(), num_sub * sizeof(uint64_t), cudaMemcpyHostToDevice));

                scatter_radix_sub_kernel<<<(uint32_t)((cnt + 255ULL) / 256ULL), 256u>>>(
                    cnt, d_raw_keys, radix_bits, d_sub_cursor, d_scat_keys);
                CUDA_CHECK(cudaGetLastError());

                // 2.0 MiB L2 open-addressed HT dedup across all sub-buckets <= 70% load
                if (use_coop) {
                    uint32_t bk_arg = bk;
                    int p_arg = p;
                    unsigned long long cap_arg = dup_cap;
                    void* args[] = {
                        &num_sub, &d_sub_off, &d_scat_keys, &bk_arg, &p_arg,
                        &d_l2_ht, &d_dups, &d_dup_cnt, &cap_arg, &d_zero_flag
                    };
                    CUDA_CHECK(cudaLaunchCooperativeKernel(
                        reinterpret_cast<void*>(l2_ht_dedup_coop_kernel),
                        dim3((uint32_t)coop_ctas), dim3(256u), args, 0, nullptr));
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    for (uint32_t s = 0u; s < num_sub; s++) {
                        uint64_t scnt = h_hist[s];
                        if (scnt == 0ULL || scnt > (uint64_t)HT_OVF_THRESH) continue;
                        l2_ht_clear_kernel<<<HT_SLOTS / 256u, 256u>>>(d_l2_ht);
                        l2_ht_dedup_sub_kernel<<<(uint32_t)((scnt + 255ULL) / 256ULL), 256u>>>(
                            scnt, d_scat_keys + h_off[s], bk, p, d_l2_ht,
                            d_dups, d_dup_cnt, dup_cap, d_zero_flag);
                    }
                    CUDA_CHECK(cudaGetLastError());
                }

                // Fallback to thrust::sort for any sub-bucket > 70% L2 HT capacity (Seat 3 B2 / T6)
                for (uint32_t s = 0u; s < num_sub; s++) {
                    uint64_t scnt = h_hist[s];
                    if (scnt > (uint64_t)HT_OVF_THRESH) {
                        ovf_fallbacks++;
                        uint64_t beg = h_off[s];
                        thrust::sort(
                            thrust::device,
                            thrust::device_pointer_cast(d_scat_keys + beg),
                            thrust::device_pointer_cast(d_scat_keys + beg + scnt));
                        collect_dups_sorted_sub_kernel<<<(uint32_t)((scnt + 255ULL) / 256ULL), 256u>>>(
                            scnt, d_scat_keys + beg, bk, p, d_dups, d_dup_cnt, dup_cap, d_zero_flag);
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            cudaFree(d_raw_keys); cudaFree(d_scat_keys); cudaFree(d_raw_cnt);
            cudaFree(d_sub_hist); cudaFree(d_sub_off); cudaFree(d_sub_cursor);
            d_r2_5.release(); d_r2_4.release(); d_r1_3.release();

            if (!stageA_ok) break;
            if (need_retry) {
                if (cfg.force_p_stageA < 0) {
                    p += (cfg.f4_skip ? 2 : 1);
                    if (p > 20 || r - p > 62) { stageA_ok = false; break; }
                }
                continue;
            }

            uint64_t conserved = cfg.f4_skip ? (emitted_0 + 3ULL * emitted_nz) : (emitted_0 + emitted_nz);
            if (conserved != total_ball) {
                std::cerr << "[STAGE_A_BALL_MISMATCH got=" << conserved << " exp=" << total_ball << "]\n";
                stageA_ok = false;
                break;
            }

            st.p_stageA          = p;
            st.radix_bits        = radix_bits;
            st.stageA_emitted_0  = emitted_0;
            st.stageA_emitted_nz = emitted_nz;
            st.ovf_sub_fallbacks = ovf_fallbacks;
            st.vis_chk          += total_ball;
            stageA_done          = true;
        }

        if (d_l3_5) cudaFree(d_l3_5);
        if (d_l2_4) cudaFree(d_l2_4);
        if (d_l2_3) cudaFree(d_l2_3);
        cudaFree(d_l2_ht);

        if (!stageA_ok || !stageA_done) {
            cudaFree(d_dups); cudaFree(d_dup_cnt); cudaFree(d_zero_flag);
            return false;
        }

        unsigned long long dup_cnt = 0ULL;
        unsigned int zf = 0u;
        CUDA_CHECK(cudaMemcpy(&dup_cnt, d_dup_cnt, sizeof(dup_cnt), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&zf, d_zero_flag, sizeof(zf), cudaMemcpyDeviceToHost));
        cudaFree(d_dup_cnt); cudaFree(d_zero_flag);
        st.stageA_dup_cnt = dup_cnt;
        st.zero_flag      = zf;

        if (dup_cnt == 0ULL && zf == 0u) {
            cudaFree(d_dups);
        } else if (cfg.recert_only) {
            cudaFree(d_dups);
            Pauli marker; marker.clear(); marker.flip_x(0);
            out_W.push_back(marker);
            st.stageA_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tA0).count();
            st.tot_s    = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            return true;
        } else {
            if (dup_cnt > dup_cap) {
                std::cerr << "[DUP_CAP_OVERFLOW " << dup_cnt << " > " << dup_cap << "]\n";
                cudaFree(d_dups);
                return false;
            }
            // Stage A Pass 2: Dynamic 128-bit Blocked Bloom (2.0 MiB L2 up to 128 MiB DRAM) + exact d_dup_idx HT
            uint64_t ht_sz = 1024ULL;
            while (ht_sz < dup_cnt * 2ULL) ht_sz <<= 1;
            uint64_t target_blocks = std::max<uint64_t>(
                65536ULL, std::min<uint64_t>(4ULL << 20, (dup_cnt + 5ULL) / 6ULL));
            uint64_t p2_bb_blocks = 1ULL;
            while (p2_bb_blocks < target_blocks) p2_bb_blocks <<= 1;
            if (p2_bb_blocks > (4ULL << 20)) p2_bb_blocks = (4ULL << 20);
            uint64_t p2_bb_mask  = p2_bb_blocks - 1ULL;
            size_t   p2_bb_bytes = (size_t)(p2_bb_blocks * 32ULL);

            uint64_t* d_p2_bb   = nullptr;
            uint32_t* d_dup_idx = nullptr;
            CUDA_CHECK(cudaMalloc(&d_p2_bb, p2_bb_bytes));
            CUDA_CHECK(cudaMemset(d_p2_bb, 0, p2_bb_bytes));
            CUDA_CHECK(cudaMalloc(&d_dup_idx, ht_sz * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_dup_idx, 0, ht_sz * sizeof(uint32_t)));
            if (dup_cnt > 0ULL) {
                build_pass2_filter_kernel<<<(uint32_t)((dup_cnt + 255ULL) / 256ULL), 256u>>>(
                    dup_cnt, d_dups, d_p2_bb, p2_bb_mask, d_dup_idx, ht_sz - 1ULL);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
            uint64_t p2_cap = std::min<uint64_t>(
                64ULL << 20,
                (uint64_t)((double)free_b * 0.36 / (double)(sizeof(SynEntry) + sizeof(uint64_t))));
            if (p2_cap < (1ULL << 18)) {
                cudaFree(d_p2_bb); cudaFree(d_dup_idx); cudaFree(d_dups);
                return false;
            }
            SynEntry* p2k = nullptr;
            uint64_t* p2v = nullptr;
            unsigned long long* d_p2_cnt = nullptr;
            CUDA_CHECK(cudaMalloc(&p2k, p2_cap * sizeof(SynEntry)));
            CUDA_CHECK(cudaMalloc(&p2v, p2_cap * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_p2_cnt, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_p2_cnt, 0, sizeof(unsigned long long)));

            int has_dups = (dup_cnt > 0ULL) ? 1 : 0;
            int f4_p2    = cfg.f4_skip ? 1 : 0;
            int pA_p2    = st.p_stageA;
            filter_wt12_pass2_kernel<<<(uint32_t)((n * 3 + 255) / 256), 256u>>>(
                n, (int)zf, has_dups, f4_p2, pA_p2, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_sz - 1ULL,
                p2k, p2v, d_p2_cnt, p2_cap);

            auto tr_n0 = build_triples_host(0, n - 1);
            auto tr_n1 = build_triples_host(0, n - 2);
            auto tr_n2 = (b == 5) ? build_triples_host(0, n - 3) : std::vector<TripleIdx>{};

            auto run_triple_filter = [&](const std::vector<TripleIdx>& hv, int which) {
                if (hv.empty()) return;
                TripleIdx* dt = nullptr;
                CUDA_CHECK(cudaMalloc(&dt, hv.size() * sizeof(TripleIdx)));
                CUDA_CHECK(cudaMemcpy(dt, hv.data(), hv.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
                uint32_t tot = (uint32_t)(hv.size() * 27ULL);
                if (which == 3) {
                    filter_wt3_pass2_kernel<<<(tot + 255u) / 256u, 256u>>>(
                        tot, dt, (int)zf, has_dups, f4_p2, pA_p2, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_sz - 1ULL,
                        p2k, p2v, d_p2_cnt, p2_cap);
                } else if (which == 4) {
                    filter_wt4_pass2_kernel<<<(tot + 255u) / 256u, 256u>>>(
                        n, tot, dt, (int)zf, has_dups, f4_p2, pA_p2, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_sz - 1ULL,
                        p2k, p2v, d_p2_cnt, p2_cap);
                } else {
                    filter_wt5_pass2_kernel<<<(tot + 255u) / 256u, 256u>>>(
                        n, tot, dt, (int)zf, has_dups, f4_p2, pA_p2, d_p2_bb, p2_bb_mask, d_dups, d_dup_idx, ht_sz - 1ULL,
                        p2k, p2v, d_p2_cnt, p2_cap);
                }
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                cudaFree(dt);
            };
            run_triple_filter(tr_n0, 3);
            run_triple_filter(tr_n1, 4);
            if (b == 5) run_triple_filter(tr_n2, 5);

            cudaFree(d_p2_bb); cudaFree(d_dup_idx); cudaFree(d_dups);

            unsigned long long p2cnt = 0ULL;
            CUDA_CHECK(cudaMemcpy(&p2cnt, d_p2_cnt, sizeof(p2cnt), cudaMemcpyDeviceToHost));
            cudaFree(d_p2_cnt);
            if (p2cnt > p2_cap) {
                std::cerr << "[P2_CAP_OVERFLOW " << p2cnt << " > " << p2_cap << "]\n";
                cudaFree(p2k); cudaFree(p2v);
                return false;
            }
            if (p2cnt > 0ULL) {
                thrust::sort_by_key(
                    thrust::device,
                    thrust::device_pointer_cast(p2k),
                    thrust::device_pointer_cast(p2k + p2cnt),
                    thrust::device_pointer_cast(p2v),
                    SynKeyCmp());
                const unsigned long long HIT_CAP = 1ULL << 23; // 8M hits
                HitPair* d_hits = nullptr;
                unsigned long long* d_hcnt = nullptr;
                CUDA_CHECK(cudaMalloc(&d_hits, HIT_CAP * sizeof(HitPair)));
                CUDA_CHECK(cudaMalloc(&d_hcnt, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_hcnt, 0, sizeof(unsigned long long)));
                scan_sorted_runs_128_kernel<<<(uint32_t)((p2cnt + 255ULL) / 256ULL), 256u>>>(
                    p2cnt, b, p2k, p2v, d_hits, d_hcnt, HIT_CAP);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                unsigned long long hc = 0ULL;
                CUDA_CHECK(cudaMemcpy(&hc, d_hcnt, sizeof(hc), cudaMemcpyDeviceToHost));
                if (hc >= HIT_CAP) {
                    cudaFree(d_hits); cudaFree(d_hcnt); cudaFree(p2k); cudaFree(p2v);
                    return false;
                }
                if (hc > 0ULL) {
                    std::vector<HitPair> hh(hc);
                    CUDA_CHECK(cudaMemcpy(hh.data(), d_hits, hc * sizeof(HitPair), cudaMemcpyDeviceToHost));
                    out_W.reserve(out_W.size() + hc);
                    for (const auto& hp : hh) {
                        Pauli P; P.clear();
                        unpack_into(hp.pk_l, P);
                        unpack_into(hp.pk_r, P);
                        out_W.push_back(P);
                    }
                }
                cudaFree(d_hits); cudaFree(d_hcnt);
            }
            cudaFree(p2k); cudaFree(p2v);
        }
        st.stageA_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tA0).count();
    }

    // 4. Stage B for Even D in {10, 12}: exact wt == 2b + 1 (D=12: 5 + (3+3); D=10: 4 + (2+3))
    if ((D == 10 || D == 12) && !(cfg.recert_only && !out_W.empty())) {
        int min_n_sb = (D == 12) ? 11 : 9;
        if (n >= min_n_sb) {
            size_t bf_bytes = ((size_t)(cfg.bloom_mib * 1048576.0)) & ~31ULL;
            if (bf_bytes < 32768ULL) bf_bytes = 32768ULL;
            uint64_t nblocks = (uint64_t)(bf_bytes / 32ULL);
            bool is_pow2     = ((nblocks & (nblocks - 1ULL)) == 0ULL);
            int  pow2_shift  = is_pow2 ? (64 - __builtin_ctzll(nblocks)) : 0;

            uint64_t exp_sb = (D == 12)
                ? (binom(n - 6, 5) * 243ULL)
                : (binom(n - 5, 4) * 81ULL);

            int p = 0;
            if (cfg.force_p_stageB >= 0) {
                p = cfg.force_p_stageB;
            } else {
                p = (r > 56) ? (r - 56) : 0;
                if (r > 64 && p < 1) p = 1;
                if (cfg.f4_skip && (p & 1)) p++;
                while (p < 20) {
                    double mean_sb = (double)exp_sb / (double)(1ULL << p);
                    double c_bits  = ((double)nblocks * 256.0) / std::max(1.0, mean_sb);
                    if (c_bits >= 32.0) break;
                    p += (cfg.f4_skip ? 2 : 1);
                }
            }
            if (r - p > 56 || (r > 64 && p < 1) || (cfg.f4_skip && (p & 1)) || p > 22) {
                std::cerr << "[STAGE_B_GUARD_FAIL r=" << r << " p=" << p << "]\n";
                return false;
            }

            // Static index lists for Stage B L, R3, and S_b left half
            std::vector<TripleIdx> h_l3_sb = (D == 12) ? build_triples_host(5, n - 4) : std::vector<TripleIdx>{};
            std::vector<PairIdx>   h_l2_sb = (D == 10) ? build_pairs_host(4, n - 4)   : std::vector<PairIdx>{};
            std::vector<TripleIdx> h_r3_sb = build_triples_host((D == 12) ? 8 : 6, n - 1);
            std::vector<TripleIdx> h_s5_l3 = (D == 12) ? build_triples_host(0, n - 9) : std::vector<TripleIdx>{};
            std::vector<PairIdx>   h_s4_l2 = (D == 10) ? build_pairs_host(0, n - 8)   : std::vector<PairIdx>{};

            uint32_t total_L  = (D == 12) ? (uint32_t)(h_l3_sb.size() * 27ULL) : (uint32_t)(h_l2_sb.size() * 9ULL);
            uint32_t total_R3 = (uint32_t)(h_r3_sb.size() * 27ULL);
            uint32_t total_SL = (D == 12) ? (uint32_t)(h_s5_l3.size() * 27ULL) : (uint32_t)(h_s4_l2.size() * 9ULL);

            TripleIdx *d_l3_idx = nullptr, *d_r3_idx = nullptr, *d_s5_l3_idx = nullptr;
            PairIdx   *d_l2_idx = nullptr, *d_s4_l2_idx = nullptr;
            if (!h_l3_sb.empty()) {
                CUDA_CHECK(cudaMalloc(&d_l3_idx, h_l3_sb.size() * sizeof(TripleIdx)));
                CUDA_CHECK(cudaMemcpy(d_l3_idx, h_l3_sb.data(), h_l3_sb.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
            }
            if (!h_l2_sb.empty()) {
                CUDA_CHECK(cudaMalloc(&d_l2_idx, h_l2_sb.size() * sizeof(PairIdx)));
                CUDA_CHECK(cudaMemcpy(d_l2_idx, h_l2_sb.data(), h_l2_sb.size() * sizeof(PairIdx), cudaMemcpyHostToDevice));
            }
            if (!h_r3_sb.empty()) {
                CUDA_CHECK(cudaMalloc(&d_r3_idx, h_r3_sb.size() * sizeof(TripleIdx)));
                CUDA_CHECK(cudaMemcpy(d_r3_idx, h_r3_sb.data(), h_r3_sb.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
            }
            if (!h_s5_l3.empty()) {
                CUDA_CHECK(cudaMalloc(&d_s5_l3_idx, h_s5_l3.size() * sizeof(TripleIdx)));
                CUDA_CHECK(cudaMemcpy(d_s5_l3_idx, h_s5_l3.data(), h_s5_l3.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
            }
            if (!h_s4_l2.empty()) {
                CUDA_CHECK(cudaMalloc(&d_s4_l2_idx, h_s4_l2.size() * sizeof(PairIdx)));
                CUDA_CHECK(cudaMemcpy(d_s4_l2_idx, h_s4_l2.data(), h_s4_l2.size() * sizeof(PairIdx), cudaMemcpyHostToDevice));
            }

            size_t w_base = out_W.size();
            bool sb_done = false, sb_ok = true;
            uint64_t forced_coarse_cap_min = 0ULL;
            uint64_t forced_cand_cap_min   = 0ULL;

            for (int retry = 0; retry < 6 && !sb_done && sb_ok; retry++) {
                out_W.resize(w_base);
                uint32_t num_pref = 1u << p;
                double mean_sb = (double)exp_sb / (double)num_pref;
                double c_bits  = ((double)nblocks * 256.0) / std::max(1.0, mean_sb);
                int kw = (c_bits >= 40.6) ? 4 : 3;

                // 4a. Build & sort bucketed SoA L (j7/j5 ASC) and R3 (j8/j6 DESC)
                auto tLR0 = std::chrono::steady_clock::now();
                uint32_t *d_l_off = nullptr, *d_r_off = nullptr;
                uint64_t *d_l_suff = nullptr, *d_r_suff = nullptr;
                uint8_t  *d_l_last = nullptr, *d_l_first = nullptr, *d_r_first = nullptr;
                uint32_t *d_l_desc = nullptr, *d_r_desc = nullptr;
                int with_desc = cfg.recert_only ? 0 : 1;

                CUDA_CHECK(cudaMalloc(&d_l_off, (num_pref + 1u) * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_r_off, (num_pref + 1u) * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_l_suff, std::max<uint32_t>(1u, total_L) * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_l_last, std::max<uint32_t>(1u, total_L) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_l_first, std::max<uint32_t>(1u, total_L) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&d_r_suff, std::max<uint32_t>(1u, total_R3) * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_r_first, std::max<uint32_t>(1u, total_R3) * sizeof(uint8_t)));
                if (with_desc) {
                    CUDA_CHECK(cudaMalloc(&d_l_desc, std::max<uint32_t>(1u, total_L) * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&d_r_desc, std::max<uint32_t>(1u, total_R3) * sizeof(uint32_t)));
                }

                if (p <= 15) {
                    uint32_t num_bins = num_pref << 8;
                    uint32_t *d_bcnt = nullptr, *d_boff = nullptr, *d_bcur = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_bcnt, (num_bins + 1u) * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&d_boff, (num_bins + 1u) * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&d_bcur, num_bins * sizeof(uint32_t)));

                    // L
                    CUDA_CHECK(cudaMemset(d_bcnt, 0, (num_bins + 1u) * sizeof(uint32_t)));
                    if (total_L > 0u) {
                        if (D == 12) count_l3_bins_kernel<<<(total_L + 255u) / 256u, 256u>>>(total_L, d_l3_idx, p, d_bcnt);
                        else         count_l2_bins_kernel<<<(total_L + 255u) / 256u, 256u>>>(total_L, d_l2_idx, p, d_bcnt);
                    }
                    thrust::exclusive_scan(
                        thrust::device,
                        thrust::device_pointer_cast(d_bcnt),
                        thrust::device_pointer_cast(d_bcnt + num_bins + 1u),
                        thrust::device_pointer_cast(d_boff));
                    CUDA_CHECK(cudaMemcpy(d_bcur, d_boff, num_bins * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
                    extract_pref_offsets_kernel<<<(num_pref + 256u) / 256u, 256u>>>(num_pref, d_boff, d_l_off);
                    if (total_L > 0u) {
                        if (D == 12) {
                            scatter_l3_soa_kernel<<<(total_L + 255u) / 256u, 256u>>>(
                                total_L, d_l3_idx, p, with_desc, d_bcur, d_l_suff, d_l_last, d_l_first, d_l_desc);
                        } else {
                            scatter_l2_soa_kernel<<<(total_L + 255u) / 256u, 256u>>>(
                                total_L, d_l2_idx, p, with_desc, d_bcur, d_l_suff, d_l_last, d_l_first, d_l_desc);
                        }
                    }

                    // R3
                    CUDA_CHECK(cudaMemset(d_bcnt, 0, (num_bins + 1u) * sizeof(uint32_t)));
                    if (total_R3 > 0u) {
                        count_r3_bins_kernel<<<(total_R3 + 255u) / 256u, 256u>>>(total_R3, d_r3_idx, p, d_bcnt);
                    }
                    thrust::exclusive_scan(
                        thrust::device,
                        thrust::device_pointer_cast(d_bcnt),
                        thrust::device_pointer_cast(d_bcnt + num_bins + 1u),
                        thrust::device_pointer_cast(d_boff));
                    CUDA_CHECK(cudaMemcpy(d_bcur, d_boff, num_bins * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
                    extract_pref_offsets_kernel<<<(num_pref + 256u) / 256u, 256u>>>(num_pref, d_boff, d_r_off);
                    if (total_R3 > 0u) {
                        scatter_r3_soa_kernel<<<(total_R3 + 255u) / 256u, 256u>>>(
                            total_R3, d_r3_idx, p, with_desc, d_bcur, d_r_suff, d_r_first, d_r_desc);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaDeviceSynchronize());
                    cudaFree(d_bcnt); cudaFree(d_boff); cudaFree(d_bcur);
                } else {
                    // Sort-based fallback for p > 15 (only needed on huge D=12 n>120)
                    HARD_ASSERT(D == 12, "p > 15 only reachable for D == 12");
                    auto sort_build_lr3 = [&](uint32_t tot, const TripleIdx* d_idx, int is_r3,
                                              uint32_t* d_off, uint64_t* d_sf, uint8_t* d_pri,
                                              uint8_t* d_sec, uint32_t* d_dsc) {
                        if (tot == 0u) {
                            CUDA_CHECK(cudaMemset(d_off, 0, (num_pref + 1u) * sizeof(uint32_t)));
                            return;
                        }
                        uint32_t *d_sk = nullptr, *d_pm = nullptr;
                        CUDA_CHECK(cudaMalloc(&d_sk, tot * sizeof(uint32_t)));
                        CUDA_CHECK(cudaMalloc(&d_pm, tot * sizeof(uint32_t)));
                        gen_lr3_sortkey_kernel<<<(tot + 255u) / 256u, 256u>>>(tot, d_idx, p, is_r3, d_sk, d_pm);
                        thrust::sort_by_key(
                            thrust::device,
                            thrust::device_pointer_cast(d_sk),
                            thrust::device_pointer_cast(d_sk + tot),
                            thrust::device_pointer_cast(d_pm));
                        materialize_lr3_perm_kernel<<<(tot + 255u) / 256u, 256u>>>(
                            tot, d_idx, d_pm, p, is_r3, with_desc, d_sf, d_pri, d_sec, d_dsc);
                        bsearch_pref_offsets_kernel<<<(num_pref + 256u) / 256u, 256u>>>(num_pref, tot, d_sk, d_off);
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaDeviceSynchronize());
                        cudaFree(d_sk); cudaFree(d_pm);
                    };
                    sort_build_lr3(total_L,  d_l3_idx, 0, d_l_off, d_l_suff, d_l_last,  d_l_first, d_l_desc);
                    sort_build_lr3(total_R3, d_r3_idx, 1, d_r_off, d_r_suff, d_r_first, nullptr,   d_r_desc);
                }
                st.lr_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tLR0).count();

                // 4b. Allocate L2 Blocked Bloom & Candidate buffers
                uint64_t *d_bb = nullptr, *d_cand_suff_j5 = nullptr, *d_cand_lr = nullptr;
                unsigned long long *d_cand_cnt = nullptr, *d_vis_cnt = nullptr, *d_hit11_cnt = nullptr;
                unsigned int* d_hit_flag = nullptr;
                Hit11* d_hits11 = nullptr;

                size_t free_b = 0, tot_b = 0;
                CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
                uint64_t max_cand_vram = (uint64_t)((double)free_b * 0.22 / (double)(cfg.recert_only ? 8 : 16));
                uint64_t cand_cap = std::min<uint64_t>(
                    max_cand_vram,
                    std::max<uint64_t>(8ULL << 20, forced_cand_cap_min));
                if (cand_cap < (1ULL << 17)) cand_cap = (1ULL << 17);
                const uint64_t HIT11_CAP = 1ULL << 21;

                CUDA_CHECK(cudaMalloc(&d_bb, bf_bytes));
                CUDA_CHECK(cudaMalloc(&d_cand_suff_j5, cand_cap * sizeof(uint64_t)));
                if (!cfg.recert_only) {
                    CUDA_CHECK(cudaMalloc(&d_cand_lr, cand_cap * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&d_hits11, HIT11_CAP * sizeof(Hit11)));
                    CUDA_CHECK(cudaMalloc(&d_hit11_cnt, sizeof(unsigned long long)));
                    CUDA_CHECK(cudaMemset(d_hit11_cnt, 0, sizeof(unsigned long long)));
                }
                CUDA_CHECK(cudaMalloc(&d_cand_cnt, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMalloc(&d_vis_cnt, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMalloc(&d_hit_flag, sizeof(unsigned int)));
                CUDA_CHECK(cudaMemset(d_vis_cnt, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_hit_flag, 0, sizeof(unsigned int)));

                // 4c. Choose Two-Level S_5 coarse p1 & fine p2 = p - p1
                CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
                double bytes_per_s5 = cfg.recert_only ? 18.0 : 34.0; // raw(key+fbk[+pk]) + scat(key[+pk])
                int p1 = 0;
                if (p >= 8 && exp_sb > (16ULL << 20)) p1 = 6;
                if (p - p1 > 14) p1 = p - 14;
                if (cfg.f4_skip && (p1 & 1)) p1++;
                if (p1 > p) p1 = p;
                while (p1 < p) {
                    double coarse_cap_d = ((double)exp_sb / (double)(1ULL << p1)) * 1.25 + 65536.0;
                    if (coarse_cap_d * bytes_per_s5 <= 0.58 * (double)free_b && (p - p1) <= 14) break;
                    p1 += (cfg.f4_skip ? 2 : 1);
                }
                if (p1 > p) p1 = p;
                int p2 = p - p1;
                uint32_t num_cbk = 1u << p1;
                uint32_t num_fbk = 1u << p2;

                uint64_t max_coarse_vram = (uint64_t)((double)free_b * 0.62 / bytes_per_s5);
                uint64_t floor_coarse    = std::min<uint64_t>(exp_sb + 1024ULL, 4ULL << 20);
                uint64_t coarse_cap      = std::max<uint64_t>(
                    (uint64_t)(((double)exp_sb / (double)num_cbk) * 1.28 + 131072.0),
                    std::max<uint64_t>(floor_coarse, forced_coarse_cap_min));
                if (coarse_cap > max_coarse_vram) coarse_cap = max_coarse_vram;

                auto tS5_init = std::chrono::steady_clock::now();
                HostCoarseR2 h_cr2 = build_coarse_r2_desc_host(
                    (D == 12) ? 3 : 2, (D == 12) ? (n - 7) : (n - 6), p, p1, p2, scr_syn);

                uint32_t* d_cr2_off   = nullptr;
                uint64_t* d_cr2_suff  = nullptr;
                uint16_t* d_cr2_fpref = nullptr;
                uint8_t  *d_cr2_first = nullptr, *d_cr2_last = nullptr, *d_cr2_pmask = nullptr;
                CUDA_CHECK(cudaMalloc(&d_cr2_off, h_cr2.off.size() * sizeof(uint32_t)));
                CUDA_CHECK(cudaMemcpy(d_cr2_off, h_cr2.off.data(), h_cr2.off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                if (!h_cr2.suff.empty()) {
                    size_t sz = h_cr2.suff.size();
                    CUDA_CHECK(cudaMalloc(&d_cr2_suff,  sz * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&d_cr2_fpref, sz * sizeof(uint16_t)));
                    CUDA_CHECK(cudaMalloc(&d_cr2_first, sz * sizeof(uint8_t)));
                    CUDA_CHECK(cudaMalloc(&d_cr2_last,  sz * sizeof(uint8_t)));
                    CUDA_CHECK(cudaMalloc(&d_cr2_pmask, sz * sizeof(uint8_t)));
                    CUDA_CHECK(cudaMemcpy(d_cr2_suff,  h_cr2.suff.data(),  sz * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_cr2_fpref, h_cr2.fpref.data(), sz * sizeof(uint16_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_cr2_first, h_cr2.first.data(), sz * sizeof(uint8_t),  cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_cr2_last,  h_cr2.last.data(),  sz * sizeof(uint8_t),  cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_cr2_pmask, h_cr2.pmask.data(), sz * sizeof(uint8_t),  cudaMemcpyHostToDevice));
                }

                uint64_t *d_raw_s5_key = nullptr, *d_scat_s5_key = nullptr;
                uint64_t *d_raw_s5_pk  = nullptr, *d_scat_s5_pk  = nullptr;
                uint16_t *d_raw_fbk    = nullptr;
                unsigned long long* d_s5_cnt = nullptr;
                uint32_t* d_fbk_hist   = nullptr;
                uint64_t* d_fbk_cursor = nullptr;

                CUDA_CHECK(cudaMalloc(&d_raw_s5_key,  coarse_cap * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_scat_s5_key, coarse_cap * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_raw_fbk,     coarse_cap * sizeof(uint16_t)));
                if (with_desc) {
                    CUDA_CHECK(cudaMalloc(&d_raw_s5_pk,  coarse_cap * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&d_scat_s5_pk, coarse_cap * sizeof(uint64_t)));
                }
                CUDA_CHECK(cudaMalloc(&d_s5_cnt, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMalloc(&d_fbk_hist, num_fbk * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_fbk_cursor, num_fbk * sizeof(uint64_t)));
                st.s5_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tS5_init).count();

                uint64_t s5_0 = 0ULL, s5_nz = 0ULL, total_cands = 0ULL;
                bool need_retry = false, early_hit = false;
                std::vector<uint32_t> h_fhist(num_fbk);
                std::vector<uint64_t> h_foff(num_fbk + 1u);

                for (uint32_t cbk = 0u; cbk < num_cbk && !need_retry && !early_hit && sb_ok; cbk++) {
                    if (cfg.f4_skip && cbk != 0u && !is_f4_canonical_prefix(cbk)) continue;

                    auto tS5_0 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaMemset(d_s5_cnt, 0, sizeof(unsigned long long)));
                    if (total_SL > 0u) {
                        if (D == 12) {
                            emit_s5_coarse_kernel<<<(total_SL + 255u) / 256u, 256u>>>(
                                total_SL, d_s5_l3_idx, p, p2, cbk, with_desc,
                                d_cr2_off, d_cr2_suff, d_cr2_fpref, d_cr2_first, d_cr2_last, d_cr2_pmask,
                                d_raw_s5_key, d_raw_fbk, d_raw_s5_pk, d_s5_cnt, coarse_cap);
                        } else {
                            emit_s4_coarse_kernel<<<(total_SL + 255u) / 256u, 256u>>>(
                                total_SL, d_s4_l2_idx, p, p2, cbk, with_desc,
                                d_cr2_off, d_cr2_suff, d_cr2_fpref, d_cr2_first, d_cr2_last, d_cr2_pmask,
                                d_raw_s5_key, d_raw_fbk, d_raw_s5_pk, d_s5_cnt, coarse_cap);
                        }
                        CUDA_CHECK(cudaGetLastError());
                    }
                    unsigned long long c_cnt = 0ULL;
                    CUDA_CHECK(cudaMemcpy(&c_cnt, d_s5_cnt, sizeof(c_cnt), cudaMemcpyDeviceToHost));
                    if (c_cnt > coarse_cap) {
                        if (cfg.force_p_stageB >= 0) {
                            if (coarse_cap >= max_coarse_vram) { sb_ok = false; break; }
                            forced_coarse_cap_min = std::min<uint64_t>(
                                max_coarse_vram, std::max<uint64_t>((uint64_t)c_cnt + 65536ULL, coarse_cap * 2ULL));
                        }
                        need_retry = true;
                        break;
                    }

                    if (c_cnt > 0ULL) {
                        CUDA_CHECK(cudaMemset(d_fbk_hist, 0, num_fbk * sizeof(uint32_t)));
                        hist_u16_bins_kernel<<<(uint32_t)((c_cnt + 255ULL) / 256ULL), 256u>>>(
                            c_cnt, d_raw_fbk, d_fbk_hist);
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaMemcpy(h_fhist.data(), d_fbk_hist, num_fbk * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                        h_foff[0] = 0ULL;
                        for (uint32_t f = 0u; f < num_fbk; f++) h_foff[f + 1u] = h_foff[f] + (uint64_t)h_fhist[f];
                        HARD_ASSERT(h_foff[num_fbk] == c_cnt, "Stage B fine radix sum != c_cnt");
                        CUDA_CHECK(cudaMemcpy(d_fbk_cursor, h_foff.data(), num_fbk * sizeof(uint64_t), cudaMemcpyHostToDevice));
                        scatter_s5_fine_kernel<<<(uint32_t)((c_cnt + 255ULL) / 256ULL), 256u>>>(
                            c_cnt, with_desc, d_raw_s5_key, d_raw_fbk, d_raw_s5_pk,
                            d_fbk_cursor, d_scat_s5_key, d_scat_s5_pk);
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaDeviceSynchronize());
                    } else {
                        std::fill(h_fhist.begin(), h_fhist.end(), 0u);
                        std::fill(h_foff.begin(), h_foff.end(), 0ULL);
                    }
                    st.s5_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tS5_0).count();

                    for (uint32_t fbk = 0u; fbk < num_fbk; fbk++) {
                        uint32_t bk = (cbk << p2) | fbk;
                        if (cfg.f4_skip && !is_f4_canonical_prefix(bk)) continue;

                        uint32_t fcnt = h_fhist[fbk];
                        if (bk == 0u) s5_0 += fcnt;
                        else s5_nz += fcnt;
                        if (fcnt == 0u) continue;

                        uint64_t* s5_slice    = d_scat_s5_key + h_foff[fbk];
                        uint64_t* s5_pk_slice = with_desc ? (d_scat_s5_pk + h_foff[fbk]) : nullptr;

                        // Build L2 Blocked Bloom for fine bucket `bk`
                        auto tBB0 = std::chrono::steady_clock::now();
                        CUDA_CHECK(cudaMemset(d_bb, 0, bf_bytes));
                        build_bloom_s5_slice_kernel<<<(fcnt + 255u) / 256u, 256u>>>(
                            fcnt, s5_slice, d_bb, nblocks, pow2_shift, kw);
                        CUDA_CHECK(cudaGetLastError());
                        CUDA_CHECK(cudaDeviceSynchronize());
                        st.s5_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tBB0).count();

                        // Tiled SMEM L3+R3 probe across ALL pref_L in [0, 2^p), pref_R = bk ^ pref_L
                        auto tPr0 = std::chrono::steady_clock::now();
                        CUDA_CHECK(cudaMemset(d_cand_cnt, 0, sizeof(unsigned long long)));
                        uint32_t probe_grid = (num_pref + STAGEB_PREFS_PER_CTA - 1u) / STAGEB_PREFS_PER_CTA;
                        probe_stageB_tiled_kernel<<<probe_grid, STAGEB_CTA_THREADS>>>(
                            num_pref, bk, cfg.recert_only ? 1 : 0,
                            d_l_off, d_l_suff, d_l_last, d_l_first,
                            d_r_off, d_r_suff, d_r_first,
                            d_bb, nblocks, pow2_shift, kw,
                            d_cand_suff_j5, d_cand_lr, d_cand_cnt, cand_cap, d_vis_cnt);
                        CUDA_CHECK(cudaGetLastError());
                        unsigned long long cc = 0ULL;
                        CUDA_CHECK(cudaMemcpy(&cc, d_cand_cnt, sizeof(cc), cudaMemcpyDeviceToHost));
                        st.probe_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tPr0).count();

                        if (cc > cand_cap) {
                            if (cfg.force_p_stageB >= 0) {
                                if (cand_cap >= max_cand_vram) { sb_ok = false; break; }
                                forced_cand_cap_min = std::min<uint64_t>(
                                    max_cand_vram, std::max<uint64_t>((uint64_t)cc + 65536ULL, cand_cap * 2ULL));
                            }
                            need_retry = true;
                            break;
                        }
                        total_cands += cc;
                        if (cc == 0ULL) continue;

                        // Exact verification against sorted S_5[bk] (NO dedup in recert_only == false!)
                        auto tVr0 = std::chrono::steady_clock::now();
                        if (cfg.recert_only) {
                            thrust::sort(
                                thrust::device,
                                thrust::device_pointer_cast(s5_slice),
                                thrust::device_pointer_cast(s5_slice + fcnt));
                            verify_stageB_recert_kernel<<<(uint32_t)((cc + 255ULL) / 256ULL), 256u>>>(
                                (uint32_t)cc, d_cand_suff_j5, fcnt, s5_slice, d_hit_flag);
                            CUDA_CHECK(cudaGetLastError());
                            unsigned int hf = 0u;
                            CUDA_CHECK(cudaMemcpy(&hf, d_hit_flag, sizeof(hf), cudaMemcpyDeviceToHost));
                            st.ver_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tVr0).count();
                            if (hf != 0u) {
                                Pauli marker; marker.clear(); marker.flip_x(0);
                                out_W.push_back(marker);
                                early_hit = true;
                                break;
                            }
                        } else {
                            thrust::sort_by_key(
                                thrust::device,
                                thrust::device_pointer_cast(s5_slice),
                                thrust::device_pointer_cast(s5_slice + fcnt),
                                thrust::device_pointer_cast(s5_pk_slice));
                            verify_stageB_search_kernel<<<(uint32_t)((cc + 255ULL) / 256ULL), 256u>>>(
                                (uint32_t)cc, d_cand_suff_j5, d_cand_lr, d_l_desc, d_r_desc,
                                fcnt, s5_slice, s5_pk_slice, d_hits11, d_hit11_cnt, HIT11_CAP);
                            CUDA_CHECK(cudaGetLastError());
                            unsigned long long h11c = 0ULL;
                            CUDA_CHECK(cudaMemcpy(&h11c, d_hit11_cnt, sizeof(h11c), cudaMemcpyDeviceToHost));
                            if (h11c >= HIT11_CAP) {
                                st.ver_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tVr0).count();
                                sb_ok = false;
                                break;
                            }
                            if (h11c > 0ULL) {
                                std::vector<Hit11> hh(h11c);
                                CUDA_CHECK(cudaMemcpy(hh.data(), d_hits11, h11c * sizeof(Hit11), cudaMemcpyDeviceToHost));
                                for (const auto& h : hh) {
                                    Pauli P; P.clear();
                                    unpack_into(h.pk5, P);
                                    if (D == 12) unpack_desc3_into(h.desc_l3, P);
                                    else         unpack_desc2_into(h.desc_l3, P);
                                    unpack_desc3_into(h.desc_r3, P);
                                    out_W.push_back(P);
                                }
                                CUDA_CHECK(cudaMemset(d_hit11_cnt, 0, sizeof(unsigned long long)));
                            }
                            st.ver_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tVr0).count();
                        }
                    }
                }

                unsigned long long vis_probes = 0ULL;
                CUDA_CHECK(cudaMemcpy(&vis_probes, d_vis_cnt, sizeof(vis_probes), cudaMemcpyDeviceToHost));

                cudaFree(d_raw_s5_key); cudaFree(d_scat_s5_key); cudaFree(d_raw_fbk);
                if (d_raw_s5_pk)  cudaFree(d_raw_s5_pk);
                if (d_scat_s5_pk) cudaFree(d_scat_s5_pk);
                cudaFree(d_s5_cnt); cudaFree(d_fbk_hist); cudaFree(d_fbk_cursor);
                cudaFree(d_cr2_off);
                if (d_cr2_suff)  cudaFree(d_cr2_suff);
                if (d_cr2_fpref) cudaFree(d_cr2_fpref);
                if (d_cr2_first) cudaFree(d_cr2_first);
                if (d_cr2_last)  cudaFree(d_cr2_last);
                if (d_cr2_pmask) cudaFree(d_cr2_pmask);

                cudaFree(d_bb); cudaFree(d_cand_suff_j5);
                if (d_cand_lr)   cudaFree(d_cand_lr);
                if (d_hits11)    cudaFree(d_hits11);
                if (d_hit11_cnt) cudaFree(d_hit11_cnt);
                cudaFree(d_cand_cnt); cudaFree(d_vis_cnt); cudaFree(d_hit_flag);

                cudaFree(d_l_off); cudaFree(d_r_off);
                cudaFree(d_l_suff); cudaFree(d_l_last); cudaFree(d_l_first);
                cudaFree(d_r_suff); cudaFree(d_r_first);
                if (d_l_desc) cudaFree(d_l_desc);
                if (d_r_desc) cudaFree(d_r_desc);

                if (!sb_ok) break;
                if (need_retry) {
                    if (cfg.force_p_stageB < 0) {
                        p += (cfg.f4_skip ? 2 : 1);
                        if (p > 22 || r - p > 56) { sb_ok = false; break; }
                    }
                    continue;
                }
                if (!early_hit) {
                    uint64_t conserved_s5 = cfg.f4_skip ? (s5_0 + 3ULL * s5_nz) : (s5_0 + s5_nz);
                    if (conserved_s5 != exp_sb) {
                        std::cerr << "[STAGE_B_S5_MISMATCH got=" << conserved_s5 << " exp=" << exp_sb << "]\n";
                        sb_ok = false;
                        break;
                    }
                }
                st.p_stageB      = p;
                st.p1_stageB     = p1;
                st.p2_stageB     = p2;
                st.kw_stageB     = kw;
                st.stageB_s5_0   = s5_0;
                st.stageB_s5_nz  = s5_nz;
                st.stageB_probes = vis_probes;
                st.stageB_cands  = total_cands;
                st.vis_chk      += (cfg.f4_skip ? (s5_0 + 3ULL * s5_nz) : (s5_0 + s5_nz)) + vis_probes;
                sb_done          = true;
            }

            if (d_l3_idx)    cudaFree(d_l3_idx);
            if (d_l2_idx)    cudaFree(d_l2_idx);
            if (d_r3_idx)    cudaFree(d_r3_idx);
            if (d_s5_l3_idx) cudaFree(d_s5_l3_idx);
            if (d_s4_l2_idx) cudaFree(d_s4_l2_idx);

            if (!sb_ok || !sb_done) return false;
        }
    }

    if (!cfg.recert_only) {
        canonicalize_and_dedup_W(cfg.f4_skip, out_W);
    }
    st.tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return true;
}

// ---------------- Gate 0 L2-Residency Microbenchmark (--l2bench) ------------
// Measures actual GPU probes/s of 256-bit Blocked Bloom (bloom_mib in {2.0, 2.5, 3.0})
// under concurrent __ldcs() streaming of real L3 and R3 SoA arrays!
static int run_l2bench(int n, int p, double bloom_mib) {
    if (n < 12 || n > 255 || p < 0 || p > 18 || bloom_mib <= 0.0) {
        std::cerr << "Usage: engine_r10 --l2bench <n in 12..255> <p in 0..18> <bloom_mib>\n";
        return 1;
    }
    std::mt19937_64 rng(0x10B10042ULL);
    SynEntry scr_syn[256][4]{};
    int r = std::min(70, p + 54);
    for (int q = 0; q < n; q++) {
        scr_syn[q][1] = mask_syn_r({rng(), rng()}, r);
        scr_syn[q][2] = mask_syn_r({rng(), rng()}, r);
        scr_syn[q][3] = syn_xor(scr_syn[q][1], scr_syn[q][2]);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(d_syn, scr_syn, sizeof(SynEntry) * 256 * 4));

    size_t bf_bytes = ((size_t)(bloom_mib * 1048576.0)) & ~31ULL;
    uint64_t nblocks = (uint64_t)(bf_bytes / 32ULL);
    bool is_pow2     = ((nblocks & (nblocks - 1ULL)) == 0ULL);
    int  pow2_shift  = is_pow2 ? (64 - __builtin_ctzll(nblocks)) : 0;

    uint64_t exp_s5 = binom(n - 6, 5) * 243ULL;
    uint32_t num_pref = 1u << p;
    uint32_t s5_per_bk = (uint32_t)std::max<uint64_t>(
        1024ULL, std::min<uint64_t>(4ULL << 20, exp_s5 / (uint64_t)num_pref));
    double c_bits = ((double)nblocks * 256.0) / (double)s5_per_bk;
    int kw = (c_bits >= 40.6) ? 4 : 3;

    auto h_l3 = build_triples_host(5, n - 4);
    auto h_r3 = build_triples_host(8, n - 1);
    uint32_t tot_lr3 = (uint32_t)(h_l3.size() * 27ULL);

    TripleIdx *d_l3_idx = nullptr, *d_r3_idx = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l3_idx, h_l3.size() * sizeof(TripleIdx)));
    CUDA_CHECK(cudaMalloc(&d_r3_idx, h_r3.size() * sizeof(TripleIdx)));
    CUDA_CHECK(cudaMemcpy(d_l3_idx, h_l3.data(), h_l3.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r3_idx, h_r3.data(), h_r3.size() * sizeof(TripleIdx), cudaMemcpyHostToDevice));

    uint32_t *d_l_off = nullptr, *d_r_off = nullptr;
    uint64_t *d_l_suff = nullptr, *d_r_suff = nullptr;
    uint8_t  *d_l_last = nullptr, *d_l_first = nullptr, *d_r_first = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l_off,   (num_pref + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_r_off,   (num_pref + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_l_suff,  tot_lr3 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_l_last,  tot_lr3 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_l_first, tot_lr3 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_r_suff,  tot_lr3 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_r_first, tot_lr3 * sizeof(uint8_t)));

    if (p <= 15) {
        uint32_t num_bins = num_pref << 8;
        uint32_t *d_bcnt = nullptr, *d_boff = nullptr, *d_bcur = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bcnt, (num_bins + 1u) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_boff, (num_bins + 1u) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_bcur, num_bins * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemset(d_bcnt, 0, (num_bins + 1u) * sizeof(uint32_t)));
        count_l3_bins_kernel<<<(tot_lr3 + 255u) / 256u, 256u>>>(tot_lr3, d_l3_idx, p, d_bcnt);
        thrust::exclusive_scan(thrust::device, thrust::device_pointer_cast(d_bcnt),
                               thrust::device_pointer_cast(d_bcnt + num_bins + 1u),
                               thrust::device_pointer_cast(d_boff));
        CUDA_CHECK(cudaMemcpy(d_bcur, d_boff, num_bins * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        extract_pref_offsets_kernel<<<(num_pref + 256u) / 256u, 256u>>>(num_pref, d_boff, d_l_off);
        scatter_l3_soa_kernel<<<(tot_lr3 + 255u) / 256u, 256u>>>(
            tot_lr3, d_l3_idx, p, 0, d_bcur, d_l_suff, d_l_last, d_l_first, nullptr);

        CUDA_CHECK(cudaMemset(d_bcnt, 0, (num_bins + 1u) * sizeof(uint32_t)));
        count_r3_bins_kernel<<<(tot_lr3 + 255u) / 256u, 256u>>>(tot_lr3, d_r3_idx, p, d_bcnt);
        thrust::exclusive_scan(thrust::device, thrust::device_pointer_cast(d_bcnt),
                               thrust::device_pointer_cast(d_bcnt + num_bins + 1u),
                               thrust::device_pointer_cast(d_boff));
        CUDA_CHECK(cudaMemcpy(d_bcur, d_boff, num_bins * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        extract_pref_offsets_kernel<<<(num_pref + 256u) / 256u, 256u>>>(num_pref, d_boff, d_r_off);
        scatter_r3_soa_kernel<<<(tot_lr3 + 255u) / 256u, 256u>>>(
            tot_lr3, d_r3_idx, p, 0, d_bcur, d_r_suff, d_r_first, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_bcnt); cudaFree(d_boff); cudaFree(d_bcur);
    } else {
        auto sb = [&](const TripleIdx* idx, int is_r, uint32_t* off, uint64_t* sf, uint8_t* pri, uint8_t* sec) {
            uint32_t *sk = nullptr, *pm = nullptr;
            CUDA_CHECK(cudaMalloc(&sk, tot_lr3 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&pm, tot_lr3 * sizeof(uint32_t)));
            gen_lr3_sortkey_kernel<<<(tot_lr3 + 255u) / 256u, 256u>>>(tot_lr3, idx, p, is_r, sk, pm);
            thrust::sort_by_key(thrust::device, thrust::device_pointer_cast(sk),
                                thrust::device_pointer_cast(sk + tot_lr3), thrust::device_pointer_cast(pm));
            materialize_lr3_perm_kernel<<<(tot_lr3 + 255u) / 256u, 256u>>>(
                tot_lr3, idx, pm, p, is_r, 0, sf, pri, sec, nullptr);
            bsearch_pref_offsets_kernel<<<(num_pref + 256u) / 256u, 256u>>>(num_pref, tot_lr3, sk, off);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaFree(sk); cudaFree(pm);
        };
        sb(d_l3_idx, 0, d_l_off, d_l_suff, d_l_last, d_l_first);
        sb(d_r3_idx, 1, d_r_off, d_r_suff, d_r_first, nullptr);
    }
    cudaFree(d_l3_idx); cudaFree(d_r3_idx);

    std::vector<uint64_t> h_s5(s5_per_bk);
    for (uint32_t i = 0; i < s5_per_bk; i++) h_s5[i] = ((rng() & ((1ULL << 54) - 1ULL)) << 8);
    uint64_t *d_s5 = nullptr, *d_bb = nullptr, *d_cand = nullptr;
    unsigned long long *d_ccnt = nullptr, *d_vis = nullptr;
    uint64_t cand_cap = 4ULL << 20;
    CUDA_CHECK(cudaMalloc(&d_s5, s5_per_bk * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_s5, h_s5.data(), s5_per_bk * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_bb, bf_bytes));
    CUDA_CHECK(cudaMemset(d_bb, 0, bf_bytes));
    build_bloom_s5_slice_kernel<<<(s5_per_bk + 255u) / 256u, 256u>>>(
        s5_per_bk, d_s5, d_bb, nblocks, pow2_shift, kw);
    CUDA_CHECK(cudaMalloc(&d_cand, cand_cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_ccnt, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_vis, sizeof(unsigned long long)));

    // Warmup 1 bucket
    uint32_t probe_grid = (num_pref + STAGEB_PREFS_PER_CTA - 1u) / STAGEB_PREFS_PER_CTA;
    CUDA_CHECK(cudaMemset(d_ccnt, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_vis, 0, sizeof(unsigned long long)));
    probe_stageB_tiled_kernel<<<probe_grid, STAGEB_CTA_THREADS>>>(
        num_pref, 0u, 1, d_l_off, d_l_suff, d_l_last, d_l_first,
        d_r_off, d_r_suff, d_r_first, d_bb, nblocks, pow2_shift, kw,
        d_cand, nullptr, d_ccnt, cand_cap, d_vis);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t bench_bks = std::min<uint32_t>(num_pref, 32u);
    if (bench_bks < 1u) bench_bks = 1u;
    CUDA_CHECK(cudaMemset(d_ccnt, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_vis, 0, sizeof(unsigned long long)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (uint32_t bk = 0u; bk < bench_bks; bk++) {
        probe_stageB_tiled_kernel<<<probe_grid, STAGEB_CTA_THREADS>>>(
            num_pref, bk, 1, d_l_off, d_l_suff, d_l_last, d_l_first,
            d_r_off, d_r_suff, d_r_first, d_bb, nblocks, pow2_shift, kw,
            d_cand, nullptr, d_ccnt, cand_cap, d_vis);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    unsigned long long tot_probes = 0ULL, tot_hits = 0ULL;
    CUDA_CHECK(cudaMemcpy(&tot_probes, d_vis, sizeof(tot_probes), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&tot_hits, d_ccnt, sizeof(tot_hits), cudaMemcpyDeviceToHost));
    double sec = (double)ms * 1e-3;
    double gprobes_s = (sec > 0.0) ? ((double)tot_probes / sec * 1e-9) : 0.0;
    double fpr = (tot_probes > 0ULL) ? ((double)tot_hits / (double)tot_probes) : 0.0;

    std::cout << "L2BENCH n=" << n << " p=" << p
              << " bloom_mib=" << std::fixed << std::setprecision(2) << bloom_mib
              << " nblocks=" << nblocks << " pow2=" << (is_pow2 ? 1 : 0)
              << " s5_per_bk=" << s5_per_bk
              << " c_bits=" << std::setprecision(2) << c_bits << " kw=" << kw
              << " bks=" << bench_bks << " probes=" << tot_probes
              << " probe_s=" << std::setprecision(4) << sec
              << " Gprobes_per_s=" << std::setprecision(3) << gprobes_s
              << " fp_rate=" << std::scientific << std::setprecision(3) << fpr
              << "\n" << std::flush;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_s5); cudaFree(d_bb); cudaFree(d_cand); cudaFree(d_ccnt); cudaFree(d_vis);
    cudaFree(d_l_off); cudaFree(d_r_off); cudaFree(d_l_suff);
    cudaFree(d_l_last); cudaFree(d_l_first); cudaFree(d_r_suff); cudaFree(d_r_first);
    return 0;
}

// ============================================================================
// PART 5: Parent Generators & Expurgation Engines (bin, f4par_binexp, f4_full)
// ============================================================================

struct Bits {
    uint64_t w[8]{};
    void clear() { std::memset(this, 0, sizeof(*this)); }
    void flip(int i) { w[i >> 6] ^= 1ULL << (i & 63); }
    void set(int i)  { w[i >> 6] |= 1ULL << (i & 63); }
    bool get(int i) const { return ((w[i >> 6] >> (i & 63)) & 1ULL) != 0ULL; }
    void xor_with(const Bits& o, int nw) { for (int i = 0; i < nw; i++) w[i] ^= o.w[i]; }
    bool is_zero(int nw) const {
        uint64_t a = 0ULL;
        for (int i = 0; i < nw; i++) a |= w[i];
        return a == 0ULL;
    }
};

static bool solve_all_ones(const std::vector<Bits>& A, int d, Bits& sol) {
    int m = (int)A.size(), nw = (d + 63) / 64;
    if (m == 0) { sol.clear(); sol.set(0); return true; }
    std::vector<Bits> mat = A;
    std::vector<uint8_t> rhs(m, 1);
    std::vector<int> piv_col;
    int r = 0;
    for (int col = 0; col < d && r < m; col++) {
        int piv = -1;
        for (int i = r; i < m; i++) if (mat[i].get(col)) { piv = i; break; }
        if (piv == -1) continue;
        std::swap(mat[r], mat[piv]);
        std::swap(rhs[r], rhs[piv]);
        for (int i = 0; i < m; i++) {
            if (i != r && mat[i].get(col)) {
                mat[i].xor_with(mat[r], nw);
                rhs[i] ^= rhs[r];
            }
        }
        piv_col.push_back(col);
        r++;
    }
    for (int i = r; i < m; i++) if (rhs[i]) return false;
    sol.clear();
    for (int i = 0; i < r; i++) if (rhs[i]) sol.set(piv_col[i]);
    return !sol.is_zero(nw);
}

static bool affine_solve_subset(
    const std::vector<Bits>& A, const std::vector<int>& sub, int d,
    Bits& u0, std::vector<Bits>& nullb, bool want_null) {
    int s = (int)sub.size(), nw = (d + 63) / 64;
    std::vector<Bits> mat(s);
    for (int i = 0; i < s; i++) mat[i] = A[sub[i]];
    std::vector<uint8_t> rhs(s, 1);
    std::vector<int> piv_col;
    std::vector<uint8_t> is_piv(d, 0);
    int r = 0;
    for (int col = 0; col < d && r < s; col++) {
        int piv = -1;
        for (int i = r; i < s; i++) if (mat[i].get(col)) { piv = i; break; }
        if (piv == -1) continue;
        std::swap(mat[r], mat[piv]);
        std::swap(rhs[r], rhs[piv]);
        for (int i = 0; i < s; i++) {
            if (i != r && mat[i].get(col)) {
                mat[i].xor_with(mat[r], nw);
                rhs[i] ^= rhs[r];
            }
        }
        piv_col.push_back(col);
        is_piv[col] = 1;
        r++;
    }
    for (int i = r; i < s; i++) if (rhs[i]) return false;
    u0.clear();
    for (int i = 0; i < r; i++) if (rhs[i]) u0.set(piv_col[i]);
    nullb.clear();
    if (want_null) {
        for (int fc = 0; fc < d; fc++) {
            if (is_piv[fc]) continue;
            Bits v; v.clear(); v.set(fc);
            for (int i = 0; i < r; i++) if (mat[i].get(fc)) v.set(piv_col[i]);
            nullb.push_back(v);
        }
    }
    return true;
}

static std::vector<std::pair<int, Bits>> find_best_cuts_hybrid(
    const std::vector<Bits>& A, int d, int restarts, int subset_trials,
    int keep_top, std::mt19937_64& rng) {
    int m = (int)A.size(), nw = (d + 63) / 64, mw = (m + 63) / 64;
    std::vector<std::vector<uint64_t>> cols(d, std::vector<uint64_t>(mw, 0ULL));
    for (int i = 0; i < m; i++) {
        for (int b = 0; b < d; b++) {
            if (A[i].get(b)) cols[b][i >> 6] |= 1ULL << (i & 63);
        }
    }
    auto eval_acc = [&](const Bits& u, std::vector<uint64_t>& acc) -> int {
        std::fill(acc.begin(), acc.end(), 0ULL);
        for (int b = 0; b < d; b++) {
            if (u.get(b)) {
                const auto& cb = cols[b];
                for (int w = 0; w < mw; w++) acc[w] ^= cb[w];
            }
        }
        int h = 0;
        for (int w = 0; w < mw; w++) h += __builtin_popcountll(acc[w]);
        return h;
    };
    std::vector<uint64_t> acc(mw);
    std::vector<int> order(d);
    std::iota(order.begin(), order.end(), 0);
    std::vector<std::pair<int, Bits>> bests;
    auto record = [&](int surv, const Bits& u) {
        if (u.is_zero(nw)) return;
        for (auto& [sv, bu] : bests) {
            if (sv == surv && std::memcmp(&bu, &u, sizeof(Bits)) == 0) return;
        }
        bests.push_back({surv, u});
        std::sort(bests.begin(), bests.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        if ((int)bests.size() > keep_top) bests.resize(keep_top);
    };
    auto hill_climb = [&](Bits& u, int& hits, int max_passes) {
        for (int pass = 0; pass < max_passes; pass++) {
            bool imp = false;
            std::shuffle(order.begin(), order.end(), rng);
            for (int b : order) {
                const auto& cb = cols[b];
                int nh = 0;
                for (int w = 0; w < mw; w++) nh += __builtin_popcountll(acc[w] ^ cb[w]);
                if (nh > hits) {
                    hits = nh;
                    u.flip(b);
                    for (int w = 0; w < mw; w++) acc[w] ^= cb[w];
                    imp = true;
                }
            }
            if (!imp) break;
        }
    };
    for (int rs = 0; rs < restarts; rs++) {
        Bits u; u.clear();
        for (int b = 0; b < d; b++) if (rng() & 1ULL) u.set(b);
        int hits = eval_acc(u, acc);
        hill_climb(u, hits, 35);
        record(m - hits, u);
    }
    if (subset_trials > 0 && m > d) {
        std::vector<int> row_idx(m);
        std::iota(row_idx.begin(), row_idx.end(), 0);
        for (int st = 0; st < subset_trials; st++) {
            int f = 0;
            if (m <= 6 * d) {
                int ch[3] = {0, std::min(16, d / 4), std::min(32, d / 2)};
                f = ch[st % 3];
            } else {
                f = std::min(24, d / 3);
            }
            int s = std::max(1, d - f);
            for (int i = 0; i < s; i++) {
                int j = i + (int)(rng() % (uint64_t)(m - i));
                std::swap(row_idx[i], row_idx[j]);
            }
            std::vector<int> sub(row_idx.begin(), row_idx.begin() + s);
            Bits u0;
            std::vector<Bits> nullb;
            if (!affine_solve_subset(A, sub, d, u0, nullb, f > 0)) continue;
            if (!nullb.empty()) {
                for (const auto& nb : nullb) if (rng() & 1ULL) u0.xor_with(nb, nw);
            }
            int hits = eval_acc(u0, acc);
            if (!nullb.empty() && m <= 6 * d) {
                int nf = (int)nullb.size();
                std::vector<std::vector<uint64_t>> nimg(nf, std::vector<uint64_t>(mw, 0ULL));
                for (int k = 0; k < nf; k++) {
                    for (int b = 0; b < d; b++) {
                        if (nullb[k].get(b)) {
                            for (int w = 0; w < mw; w++) nimg[k][w] ^= cols[b][w];
                        }
                    }
                }
                for (int pass = 0; pass < 8; pass++) {
                    bool imp = false;
                    for (int k = 0; k < nf; k++) {
                        int nh = 0;
                        for (int w = 0; w < mw; w++) nh += __builtin_popcountll(acc[w] ^ nimg[k][w]);
                        if (nh > hits) {
                            hits = nh;
                            u0.xor_with(nullb[k], nw);
                            for (int w = 0; w < mw; w++) acc[w] ^= nimg[k][w];
                            imp = true;
                        }
                    }
                    if (!imp) break;
                }
            }
            hill_climb(u0, hits, 18);
            record(m - hits, u0);
        }
    }
    return bests;
}

struct State {
    std::vector<Pauli> added_H, LX, LZ, W;
    int K() const { return (int)LX.size(); }
};

static State apply_cut(const State& st, const Bits& u) {
    int K = st.K();
    Pauli s; s.clear();
    for (int a = 0; a < K; a++) {
        if (u.get(a))     s.xor_with(st.LX[a]);
        if (u.get(K + a)) s.xor_with(st.LZ[a]);
    }
    int piv = -1;
    bool px = false;
    for (int a = 0; a < K; a++) {
        if (u.get(a))     { piv = a; px = true;  break; }
        if (u.get(K + a)) { piv = a; px = false; break; }
    }
    HARD_ASSERT(piv >= 0, "apply_cut: zero cut vector");
    Pauli v = px ? st.LZ[piv] : st.LX[piv];
    State nxt;
    nxt.added_H = st.added_H;
    nxt.added_H.push_back(s);
    nxt.LX.reserve(K - 1);
    nxt.LZ.reserve(K - 1);
    for (int a = 0; a < K; a++) {
        if (a == piv) continue;
        Pauli lx = st.LX[a];
        if (lx.symp(s)) lx.xor_with(v);
        if (lx.symp(v)) lx.xor_with(s);
        Pauli lz = st.LZ[a];
        if (lz.symp(s)) lz.xor_with(v);
        if (lz.symp(v)) lz.xor_with(s);
        nxt.LX.push_back(lx);
        nxt.LZ.push_back(lz);
    }
    for (const auto& w : st.W) if (!w.symp(s)) nxt.W.push_back(w);
    return nxt;
}

static std::vector<Bits> build_A(const State& st) {
    int K = st.K();
    std::vector<Bits> A;
    A.reserve(st.W.size());
    for (const auto& w : st.W) {
        Bits row; row.clear();
        for (int a = 0; a < K; a++) {
            if (w.symp(st.LX[a])) row.set(a);
            if (w.symp(st.LZ[a])) row.set(K + a);
        }
        A.push_back(row);
    }
    return A;
}

// ---------------- Random Binary & F_4-Linear Hermitian Parent Generators ----
static void generate_binary_parent(
    int n, int K, std::mt19937_64& rng,
    std::vector<Pauli>& H, std::vector<Pauli>& LX, std::vector<Pauli>& LZ) {
    static constexpr int gl2[6][4] = {
        {1,0,0,1},{0,1,1,0},{1,0,1,1},{1,1,0,1},{1,1,1,0},{0,1,1,1}
    };
    int r = n - K;
    H.assign(r, Pauli{});
    LX.assign(K, Pauli{});
    LZ.assign(K, Pauli{});
    for (auto& h : H) h.clear();
    for (auto& x : LX) x.clear();
    for (auto& z : LZ) z.clear();

    std::vector<std::vector<uint8_t>> M1(r, std::vector<uint8_t>(K)), M2(r, std::vector<uint8_t>(K));
    for (int i = 0; i < r; i++) {
        for (int a = 0; a < K; a++) {
            M1[i][a] = (uint8_t)(rng() & 1ULL);
            M2[i][a] = (uint8_t)(rng() & 1ULL);
        }
    }
    std::vector<std::vector<uint8_t>> S11(r, std::vector<uint8_t>(r, 0));
    for (int i = 0; i < r; i++) S11[i][i] = (uint8_t)(rng() & 1ULL);
    for (int i = 0; i < r; i++) {
        for (int j = i + 1; j < r; j++) {
            uint8_t v = (uint8_t)(rng() & 1ULL), cross = 0;
            for (int a = 0; a < K; a++) cross ^= (M1[i][a] & M2[j][a]) ^ (M2[i][a] & M1[j][a]);
            S11[i][j] = v;
            S11[j][i] = v ^ cross;
        }
    }
    for (int i = 0; i < r; i++) {
        H[i].flip_x(i);
        for (int j = 0; j < r; j++) if (S11[i][j]) H[i].flip_z(j);
        for (int a = 0; a < K; a++) {
            if (M1[i][a]) H[i].flip_x(r + a);
            if (M2[i][a]) H[i].flip_z(r + a);
        }
    }
    for (int a = 0; a < K; a++) {
        LX[a].flip_x(r + a);
        LZ[a].flip_z(r + a);
        for (int i = 0; i < r; i++) {
            if (M2[i][a]) LX[a].flip_z(i);
            if (M1[i][a]) LZ[a].flip_z(i);
        }
    }
    for (int q = 0; q < n; q++) {
        int g = (int)(rng() % 6ULL);
        int a = gl2[g][0], b = gl2[g][1], c = gl2[g][2], d = gl2[g][3];
        auto ap = [&](Pauli& P) {
            int p = P.get_p(q), x = p & 1, z = (p >> 1) & 1;
            P.set_p(q, ((a & x) ^ (b & z)) | (((c & x) ^ (d & z)) << 1));
        };
        for (auto& h : H) ap(h);
        for (auto& x : LX) ap(x);
        for (auto& z : LZ) ap(z);
    }
}

static inline uint8_t f4_herm_inner(int n, const std::vector<uint8_t>& u, const std::vector<uint8_t>& v) {
    uint8_t acc = 0;
    for (int q = 0; q < n; q++) acc ^= F4_MUL[u[q]][F4_CONJ[v[q]]];
    return acc;
}

static inline Pauli f4vec_to_pauli(int n, const std::vector<uint8_t>& u) {
    Pauli P; P.clear();
    for (int q = 0; q < n; q++) if (u[q]) P.set_p(q, (int)u[q]);
    return P;
}

static inline std::vector<uint8_t> pauli_to_f4vec(int n, const Pauli& P) {
    std::vector<uint8_t> u(n, 0);
    for (int q = 0; q < n; q++) u[q] = (uint8_t)P.get_p(q);
    return u;
}

// Uniformly random Hermitian self-orthogonal [n, r4]_{F_4} parent via exact Hermitian Gram-Schmidt:
// Produces:
// - H_paired (2*r4 binary stabilizers: H[2t] = pauli(g_t), H[2t+1] = omega2_pauli(H[2t]))
// - LX[0..K-1], LZ[0..K-1] (binary symplectic logical basis, for f4par_binexp)
// - E4[0..K-1] (Hermitian-orthonormal F_4 logical basis <E_a, E_b>_H == delta_{a,b}, for f4_full)
static void generate_f4_hermitian_parent(
    int n, int K, std::mt19937_64& rng,
    std::vector<Pauli>& H_paired,
    std::vector<Pauli>& LX, std::vector<Pauli>& LZ,
    std::vector<std::vector<uint8_t>>& E4) {
    int r = n - K;
    HARD_ASSERT(r >= 2 && (r & 1) == 0 && K >= 0, "generate_f4_hermitian_parent: bad (n, K)");
    int r4 = r / 2;
    int m  = n - r4; // m = r4 + K >= r4

    // Build full m x m Hermitian-orthonormal basis B[0..m-1] over F_4^m (<B[i], B[j]>_H == delta_{i,j})
    std::vector<std::vector<uint8_t>> B(m, std::vector<uint8_t>(m, 0));
    for (int i = 0; i < m; i++) {
        while (true) {
            std::vector<uint8_t> v(m, 0);
            uint64_t rnd = 0;
            for (int j = 0; j < m; j++) {
                if ((j & 31) == 0) rnd = rng();
                v[j] = (uint8_t)((rnd >> ((j & 31) * 2)) & 3ULL);
            }
            std::vector<uint8_t> w = v;
            for (int t = 0; t < i; t++) {
                uint8_t ip = f4_herm_inner(m, v, B[t]);
                if (ip) {
                    for (int j = 0; j < m; j++) w[j] ^= F4_MUL[ip][B[t][j]];
                }
            }
            if (f4_herm_inner(m, w, w) == 1) {
                B[i] = std::move(w);
                break;
            }
        }
    }

    // Random column permutation pi in S_n and random F_4^* phase lambda_q in {1, 2, 3}
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<uint8_t> phase(n, 1);
    for (int q = 0; q < n; q++) phase[q] = (uint8_t)(1 + (rng() % 3ULL));

    H_paired.clear();
    H_paired.reserve(r);
    for (int i = 0; i < r4; i++) {
        std::vector<uint8_t> g(n, 0);
        g[perm[i]] = phase[perm[i]];
        for (int j = 0; j < m; j++) {
            int col = perm[r4 + j];
            g[col] = F4_MUL[B[i][j]][phase[col]];
        }
        Pauli u = f4vec_to_pauli(n, g);
        H_paired.push_back(u);
        H_paired.push_back(omega2_pauli(u));
    }

    LX.assign(K, Pauli{});
    LZ.assign(K, Pauli{});
    E4.assign(K, std::vector<uint8_t>(n, 0));
    for (int a = 0; a < K; a++) {
        std::vector<uint8_t> ea(n, 0);
        for (int j = 0; j < m; j++) {
            int col = perm[r4 + j];
            ea[col] = F4_MUL[B[r4 + a][j]][phase[col]];
        }
        E4[a] = ea;
        LX[a] = f4vec_to_pauli(n, ea);
        LZ[a] = omega2_pauli(LX[a]);
    }
}

// ---------------- Even-F_4-Weight-Preserving (<u,u>_H == 0) F_4 Expurgation -
// Seat 3 Fix H4: Every F_4 cut u in F_4^K MUST satisfy w_{F_4}(u) >= 2 and EVEN
// so <s, s>_H == (w_{F_4}(u) mod 2) == 0!
struct F4State {
    int n = 0;
    std::vector<Pauli> added_H; // always pushed in pairs (s, omega2(s))
    std::vector<std::vector<uint8_t>> E; // K Hermitian-orthonormal F_4 logicals
    std::vector<std::vector<uint8_t>> W_orb; // canonical orbit witnesses (1 per orbit)
    int K() const { return (int)E.size(); }
};

static inline int f4_weight(const std::vector<uint8_t>& u) {
    int w = 0;
    for (uint8_t c : u) if (c != 0) w++;
    return w;
}

static std::vector<std::vector<uint8_t>> build_A_f4(const F4State& st) {
    int K = st.K();
    int m = (int)st.W_orb.size();
    std::vector<std::vector<uint8_t>> A(m, std::vector<uint8_t>(K, 0));
    for (int i = 0; i < m; i++) {
        for (int a = 0; a < K; a++) {
            A[i][a] = f4_herm_inner(st.n, st.E[a], st.W_orb[i]);
        }
    }
    return A;
}

// Exact F_4 subset linear solver: A[sub] * u = rhs over F_4, returning u0 + nullspace basis.
static bool affine_solve_subset_f4(
    const std::vector<std::vector<uint8_t>>& A,
    const std::vector<int>& sub,
    const std::vector<uint8_t>& rhs_in,
    int K,
    std::vector<uint8_t>& u0,
    std::vector<std::vector<uint8_t>>& nullb) {
    int s = (int)sub.size();
    std::vector<std::vector<uint8_t>> mat(s, std::vector<uint8_t>(K, 0));
    std::vector<uint8_t> rhs = rhs_in;
    for (int i = 0; i < s; i++) mat[i] = A[sub[i]];
    std::vector<int> piv_col;
    std::vector<uint8_t> is_piv(K, 0);
    int r = 0;
    for (int col = 0; col < K && r < s; col++) {
        int piv = -1;
        for (int i = r; i < s; i++) if (mat[i][col] != 0) { piv = i; break; }
        if (piv < 0) continue;
        std::swap(mat[r], mat[piv]);
        std::swap(rhs[r], rhs[piv]);
        uint8_t inv = F4_INV[mat[r][col]];
        for (int j = col; j < K; j++) mat[r][j] = F4_MUL[inv][mat[r][j]];
        rhs[r] = F4_MUL[inv][rhs[r]];
        for (int i = 0; i < s; i++) {
            if (i != r && mat[i][col] != 0) {
                uint8_t c = mat[i][col];
                for (int j = col; j < K; j++) mat[i][j] ^= F4_MUL[c][mat[r][j]];
                rhs[i] ^= F4_MUL[c][rhs[r]];
            }
        }
        piv_col.push_back(col);
        is_piv[col] = 1;
        r++;
    }
    for (int i = r; i < s; i++) if (rhs[i] != 0) return false;
    u0.assign(K, 0);
    for (int i = 0; i < r; i++) u0[piv_col[i]] = rhs[i];
    nullb.clear();
    for (int fc = 0; fc < K; fc++) {
        if (is_piv[fc]) continue;
        std::vector<uint8_t> v(K, 0);
        v[fc] = 1;
        for (int i = 0; i < r; i++) {
            if (mat[i][fc] != 0) v[piv_col[i]] = mat[i][fc];
        }
        nullb.push_back(std::move(v));
    }
    return true;
}

static bool kills_all_f4(const std::vector<std::vector<uint8_t>>& A, int K, const std::vector<uint8_t>& u) {
    for (const auto& row : A) {
        uint8_t acc = 0;
        for (int a = 0; a < K; a++) if (u[a]) acc ^= F4_MUL[u[a]][row[a]];
        if (acc == 0) return false;
    }
    return true;
}

// Final-step solver over F_4 enforcing BOTH (A * u)_i != 0 for all i AND w_{F_4}(u) >= 2 EVEN!
static bool solve_all_nonzero_f4_even(
    const std::vector<std::vector<uint8_t>>& A, int K,
    std::mt19937_64& rng, std::vector<uint8_t>& sol) {
    if (K < 2) return false;
    int m = (int)A.size();
    if (m == 0) {
        sol.assign(K, 0);
        sol[0] = 1; sol[1] = 1;
        return true;
    }
    std::vector<int> all_rows(m);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    int tries = (m <= K) ? 160 : 96;
    for (int tr = 0; tr < tries; tr++) {
        std::vector<uint8_t> rhs(m, 1);
        if (tr > 0) {
            for (int i = 0; i < m; i++) rhs[i] = (uint8_t)(1 + (rng() % 3ULL));
        }
        std::vector<uint8_t> u0;
        std::vector<std::vector<uint8_t>> nullb;
        if (!affine_solve_subset_f4(A, all_rows, rhs, K, u0, nullb)) continue;
        int wt0 = f4_weight(u0);
        if (wt0 >= 2 && (wt0 & 1) == 0 && kills_all_f4(A, K, u0)) {
            sol = std::move(u0);
            return true;
        }
        // Search nullspace combinations for even F_4 weight >= 2
        int nf = (int)nullb.size();
        for (int k = 0; k < nf; k++) {
            for (uint8_t c = 1; c <= 3; c++) {
                std::vector<uint8_t> cand = u0;
                for (int a = 0; a < K; a++) cand[a] ^= F4_MUL[c][nullb[k][a]];
                int wt = f4_weight(cand);
                if (wt >= 2 && (wt & 1) == 0 && kills_all_f4(A, K, cand)) {
                    sol = std::move(cand);
                    return true;
                }
            }
        }
        if (nf >= 2) {
            for (int ns = 0; ns < 32; ns++) {
                std::vector<uint8_t> cand = u0;
                for (int k = 0; k < nf; k++) {
                    uint8_t c = (uint8_t)(rng() & 3ULL);
                    if (c) for (int a = 0; a < K; a++) cand[a] ^= F4_MUL[c][nullb[k][a]];
                }
                int wt = f4_weight(cand);
                if (wt >= 2 && (wt & 1) == 0 && kills_all_f4(A, K, cand)) {
                    sol = std::move(cand);
                    return true;
                }
            }
        }
    }
    return false;
}

// Bit-sliced 64-way even-F_4-weight-preserving hybrid beam cut finder (Seat 3 H4)
static std::vector<std::pair<int, std::vector<uint8_t>>> find_best_cuts_f4_even(
    const std::vector<std::vector<uint8_t>>& A, int K,
    int restarts, int subset_trials, int keep_top, std::mt19937_64& rng) {
    std::vector<std::pair<int, std::vector<uint8_t>>> bests;
    if (K < 2) return bests;
    int m  = (int)A.size();
    int mw = (m + 63) / 64;

    // Precompute 64-way bit-sliced F_4 column multiples col_{lo,hi}[a][c][0..mw-1] for c in {0,1,2,3}:
    // c=1: (lo, hi); c=2 (omega): (hi, lo^hi); c=3 (omega^2): (lo^hi, lo).
    std::vector<std::array<std::vector<uint64_t>, 4>> col_lo(K);
    std::vector<std::array<std::vector<uint64_t>, 4>> col_hi(K);
    for (int a = 0; a < K; a++) {
        for (int c = 0; c < 4; c++) {
            col_lo[a][c].assign(mw, 0ULL);
            col_hi[a][c].assign(mw, 0ULL);
        }
    }
    for (int i = 0; i < m; i++) {
        int w = i >> 6;
        uint64_t bit = 1ULL << (i & 63);
        const auto& row = A[i];
        for (int a = 0; a < K; a++) {
            uint8_t v = row[a];
            if (v & 1u) col_lo[a][1][w] |= bit;
            if (v & 2u) col_hi[a][1][w] |= bit;
        }
    }
    for (int a = 0; a < K; a++) {
        for (int w = 0; w < mw; w++) {
            uint64_t lo = col_lo[a][1][w];
            uint64_t hi = col_hi[a][1][w];
            uint64_t xr = lo ^ hi;
            col_lo[a][2][w] = hi;
            col_hi[a][2][w] = xr;
            col_lo[a][3][w] = xr;
            col_hi[a][3][w] = lo;
        }
    }

    std::vector<uint64_t> acc_lo(mw, 0ULL), acc_hi(mw, 0ULL);

    auto eval_vec = [&](const std::vector<uint8_t>& u) -> int {
        std::fill(acc_lo.begin(), acc_lo.end(), 0ULL);
        std::fill(acc_hi.begin(), acc_hi.end(), 0ULL);
        for (int a = 0; a < K; a++) {
            uint8_t c = u[a];
            if (!c) continue;
            const uint64_t* clo = col_lo[a][c].data();
            const uint64_t* chi = col_hi[a][c].data();
            for (int w = 0; w < mw; w++) {
                acc_lo[w] ^= clo[w];
                acc_hi[w] ^= chi[w];
            }
        }
        int hits = 0;
        for (int w = 0; w < mw; w++) hits += __builtin_popcountll(acc_lo[w] | acc_hi[w]);
        return hits;
    };

    auto eval_delta1 = [&](int a, uint8_t diff) -> int {
        const uint64_t* dlo = col_lo[a][diff].data();
        const uint64_t* dhi = col_hi[a][diff].data();
        int nh = 0;
        for (int w = 0; w < mw; w++) {
            nh += __builtin_popcountll((acc_lo[w] ^ dlo[w]) | (acc_hi[w] ^ dhi[w]));
        }
        return nh;
    };

    auto apply_delta1 = [&](int a, uint8_t diff) {
        const uint64_t* dlo = col_lo[a][diff].data();
        const uint64_t* dhi = col_hi[a][diff].data();
        for (int w = 0; w < mw; w++) {
            acc_lo[w] ^= dlo[w];
            acc_hi[w] ^= dhi[w];
        }
    };

    auto eval_delta2 = [&](int a, uint8_t da, int b, uint8_t db) -> int {
        const uint64_t* alo = col_lo[a][da].data();
        const uint64_t* ahi = col_hi[a][da].data();
        const uint64_t* blo = col_lo[b][db].data();
        const uint64_t* bhi = col_hi[b][db].data();
        int nh = 0;
        for (int w = 0; w < mw; w++) {
            nh += __builtin_popcountll((acc_lo[w] ^ alo[w] ^ blo[w]) | (acc_hi[w] ^ ahi[w] ^ bhi[w]));
        }
        return nh;
    };

    auto apply_delta2 = [&](int a, uint8_t da, int b, uint8_t db) {
        const uint64_t* alo = col_lo[a][da].data();
        const uint64_t* ahi = col_hi[a][da].data();
        const uint64_t* blo = col_lo[b][db].data();
        const uint64_t* bhi = col_hi[b][db].data();
        for (int w = 0; w < mw; w++) {
            acc_lo[w] ^= alo[w] ^ blo[w];
            acc_hi[w] ^= ahi[w] ^ bhi[w];
        }
    };

    auto canonicalize_u = [](std::vector<uint8_t> u) -> std::vector<uint8_t> {
        for (uint8_t c : u) {
            if (c != 0) {
                uint8_t inv = F4_INV[c];
                for (auto& x : u) x = F4_MUL[inv][x];
                break;
            }
        }
        return u;
    };

    auto record = [&](int surv, const std::vector<uint8_t>& raw_u) {
        int wt = f4_weight(raw_u);
        if (wt < 2 || (wt & 1) != 0) return;
        auto u = canonicalize_u(raw_u);
        for (const auto& [sv, bu] : bests) {
            if (sv == surv && bu == u) return;
        }
        bests.push_back({surv, std::move(u)});
        std::sort(bests.begin(), bests.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        if ((int)bests.size() > keep_top) bests.resize(keep_top);
    };

    std::vector<int> order(K);
    std::iota(order.begin(), order.end(), 0);

    // Repair an odd-weight or zero vector to closest even-weight >= 2 vector
    auto repair_to_even = [&](std::vector<uint8_t>& u) {
        int wt = f4_weight(u);
        if (wt == 0) {
            int a = (int)(rng() % (uint64_t)K);
            int b = (a + 1 + (int)(rng() % (uint64_t)(K - 1))) % K;
            u[a] = (uint8_t)(1 + (rng() % 3ULL));
            u[b] = (uint8_t)(1 + (rng() % 3ULL));
            return;
        }
        if ((wt & 1) != 0) {
            eval_vec(u);
            int best_hits = -1, best_a = -1;
            uint8_t best_val = 0;
            for (int a = 0; a < K; a++) {
                uint8_t oldv = u[a];
                if (oldv != 0 && wt >= 3) {
                    int nh = eval_delta1(a, oldv);
                    if (nh > best_hits) { best_hits = nh; best_a = a; best_val = 0; }
                } else if (oldv == 0) {
                    for (uint8_t nv = 1; nv <= 3; nv++) {
                        int nh = eval_delta1(a, nv);
                        if (nh > best_hits) { best_hits = nh; best_a = a; best_val = nv; }
                    }
                }
            }
            if (best_a >= 0) u[best_a] = best_val;
            else {
                int b = (u[0] == 0) ? 0 : 1;
                u[b] = 1;
            }
        }
    };

    auto hill_climb_even = [&](std::vector<uint8_t>& u, int& hits, int max_passes) {
        int wt = f4_weight(u);
        for (int pass = 0; pass < max_passes; pass++) {
            bool imp = false;
            std::shuffle(order.begin(), order.end(), rng);
            // Move A: Nonzero-to-nonzero single-coordinate phase mutations (preserves F_4 weight!)
            for (int a : order) {
                uint8_t oldv = u[a];
                if (oldv == 0) continue;
                for (uint8_t nv = 1; nv <= 3; nv++) {
                    if (nv == oldv) continue;
                    uint8_t diff = oldv ^ nv;
                    int nh = eval_delta1(a, diff);
                    if (nh > hits) {
                        hits = nh;
                        u[a] = nv;
                        apply_delta1(a, diff);
                        imp = true;
                        oldv = nv;
                    }
                }
            }
            // Move B: Paired coordinate moves (0,0)->(c1,c2), (nz,nz)->(0,0), (nz,0)->(0,c) (all delta_wt in {-2,0,+2}!)
            for (int idx = 0; idx + 1 < K; idx += 2) {
                int a = order[idx], b = order[idx + 1];
                uint8_t ua = u[a], ub = u[b];
                if (ua != 0 && ub != 0 && wt >= 4) {
                    int nh = eval_delta2(a, ua, b, ub);
                    if (nh > hits) {
                        hits = nh;
                        apply_delta2(a, ua, b, ub);
                        u[a] = 0; u[b] = 0; wt -= 2; imp = true;
                    }
                } else if (ua == 0 && ub == 0) {
                    uint8_t c1 = (uint8_t)(1 + (rng() % 3ULL));
                    uint8_t c2 = (uint8_t)(1 + (rng() % 3ULL));
                    int nh = eval_delta2(a, c1, b, c2);
                    if (nh > hits) {
                        hits = nh;
                        apply_delta2(a, c1, b, c2);
                        u[a] = c1; u[b] = c2; wt += 2; imp = true;
                    }
                } else {
                    int nz_i = (ua != 0) ? a : b;
                    int zr_i = (ua != 0) ? b : a;
                    uint8_t old_nz = u[nz_i];
                    for (uint8_t nv = 1; nv <= 3; nv++) {
                        int nh = eval_delta2(nz_i, old_nz, zr_i, nv);
                        if (nh > hits) {
                            hits = nh;
                            apply_delta2(nz_i, old_nz, zr_i, nv);
                            u[nz_i] = 0; u[zr_i] = nv; imp = true;
                            break;
                        }
                    }
                }
            }
            if (!imp) break;
        }
    };

    for (int rs = 0; rs < restarts; rs++) {
        std::vector<uint8_t> u(K, 0);
        for (int a = 0; a < K; a++) u[a] = (uint8_t)(rng() & 3ULL);
        repair_to_even(u);
        int hits = eval_vec(u);
        hill_climb_even(u, hits, 28);
        record(m - hits, u);
    }

    if (subset_trials > 0 && m > K) {
        std::vector<int> row_idx(m);
        std::iota(row_idx.begin(), row_idx.end(), 0);
        for (int st = 0; st < subset_trials; st++) {
            int f = std::min(8, std::max(1, K / 4));
            int s = std::max(1, K - f);
            for (int i = 0; i < s; i++) {
                int j = i + (int)(rng() % (uint64_t)(m - i));
                std::swap(row_idx[i], row_idx[j]);
            }
            std::vector<int> sub(row_idx.begin(), row_idx.begin() + s);
            std::vector<uint8_t> rhs(s, 1);
            for (int i = 0; i < s; i++) rhs[i] = (uint8_t)(1 + (rng() % 3ULL));
            std::vector<uint8_t> u0;
            std::vector<std::vector<uint8_t>> nullb;
            if (!affine_solve_subset_f4(A, sub, rhs, K, u0, nullb)) continue;
            for (const auto& nb : nullb) {
                uint8_t c = (uint8_t)(rng() & 3ULL);
                if (c) for (int a = 0; a < K; a++) u0[a] ^= F4_MUL[c][nb[a]];
            }
            repair_to_even(u0);
            int hits = eval_vec(u0);
            hill_climb_even(u0, hits, 18);
            record(m - hits, u0);
        }
    }
    return bests;
}

// Exact Hermitian-orthonormality-preserving F_4 cut application:
// Adds (s, omega^2 s) to added_H and reduces K -> K - 2 while preserving <E'_a, E'_b>_H == delta_{a,b}!
static F4State apply_cut_f4(const F4State& st, std::vector<uint8_t> u) {
    int K = st.K();
    int n = st.n;
    int wt = f4_weight(u);
    HARD_ASSERT(wt >= 2 && (wt & 1) == 0, "apply_cut_f4: cut violates even F_4 weight (<u,u>_H == 0)");

    int p = -1, q = -1;
    for (int a = 0; a < K; a++) {
        if (u[a] != 0) {
            if (p < 0) p = a;
            else { q = a; break; }
        }
    }
    HARD_ASSERT(p >= 0 && q > p, "apply_cut_f4: fewer than 2 nonzero coordinates");

    // Normalize u so u[p] == 1, alpha = u[q] in {1, 2, 3}
    uint8_t inv_up = F4_INV[u[p]];
    for (int a = 0; a < K; a++) u[a] = F4_MUL[inv_up][u[a]];
    uint8_t alpha = u[q];

    // s = sum_a u[a] * E[a]
    std::vector<uint8_t> s(n, 0);
    for (int a = 0; a < K; a++) {
        uint8_t ca = u[a];
        if (ca) {
            for (int j = 0; j < n; j++) s[j] ^= F4_MUL[ca][st.E[a][j]];
        }
    }
    HARD_ASSERT(f4_herm_inner(n, s, s) == 0, "apply_cut_f4: <s, s>_H != 0");

    // Isotropic partner P = omega * E[p] + (omega^2 * alpha) * E[q]: <P, P>_H == 0, <P, s>_H == 1!
    uint8_t c_q = F4_MUL[3][alpha];
    std::vector<uint8_t> P(n, 0);
    for (int j = 0; j < n; j++) {
        P[j] = F4_MUL[2][st.E[p][j]] ^ F4_MUL[c_q][st.E[q][j]];
    }
    HARD_ASSERT(f4_herm_inner(n, P, P) == 0 && f4_herm_inner(n, P, s) == 1,
                "apply_cut_f4: isotropic partner identity failed");

    F4State nxt;
    nxt.n = n;
    nxt.added_H = st.added_H;
    Pauli ps = f4vec_to_pauli(n, s);
    nxt.added_H.push_back(ps);
    nxt.added_H.push_back(omega2_pauli(ps));

    nxt.E.reserve(K - 2);
    for (int a = 0; a < K; a++) {
        if (a == p || a == q) continue;
        uint8_t ua_conj = F4_CONJ[u[a]];
        std::vector<uint8_t> ea = st.E[a];
        if (ua_conj) {
            for (int j = 0; j < n; j++) ea[j] ^= F4_MUL[ua_conj][P[j]];
        }
        nxt.E.push_back(std::move(ea));
    }

    for (const auto& w : st.W_orb) {
        if (f4_herm_inner(n, s, w) == 0) nxt.W_orb.push_back(w);
    }
    return nxt;
}

// ============================================================================
// PART 6: --selftest (T1..T8), --bench, and Main Target Search + Fresh Recert
// ============================================================================

// Encode an n-qubit Pauli (n <= 24) as a 2n-bit vector in uint64_t:
// bit 2*q = X-component (p & 1), bit 2*q+1 = Z-component ((p >> 1) & 1).
static uint64_t pauli_to_mask2n(int n, const Pauli& P) {
    uint64_t m = 0ULL;
    for (int q = 0; q < n; q++) {
        int p = P.get_p(q);
        if (p & 1) m |= (1ULL << (2 * q));
        if (p & 2) m |= (1ULL << (2 * q + 1));
    }
    return m;
}

// Build exact linear syndrome table `out_syn` (n <= 24, r <= 128) prescribing:
//   S(targets[t]) == target_syn  for all t = 0..k-1
// and mapping a complementary basis of F_2^{2n} to independent unit bits != first_bit(target_syn).
// Guarantees:
// - If target_syn == 0 (with k == 1): ker(S) == {I, targets[0]}.
// - If target_syn != 0 (with independent targets[0..k-1]): ker(S) == span{targets[0]^targets[t] : t=1..k-1},
//   and S(targets[0]) == ... == S(targets[k-1]) == target_syn!
static void build_prescribed_syn_table(
    int n, int r, const std::vector<Pauli>& targets, SynEntry target_syn,
    SynEntry out_syn[256][4]) {
    int dim = 2 * n;
    HARD_ASSERT(n >= 1 && n <= 24 && dim <= 48, "build_prescribed_syn_table: n out of [1,24]");
    std::vector<uint64_t> basis_vecs;
    std::vector<uint64_t> rref;
    std::vector<int> pivs;

    auto try_add = [&](uint64_t v) -> bool {
        uint64_t rem = v;
        for (size_t i = 0; i < rref.size(); i++) {
            if ((rem >> pivs[i]) & 1ULL) rem ^= rref[i];
        }
        if (rem == 0ULL) return false;
        int fb = __builtin_ctzll(rem);
        for (size_t i = 0; i < rref.size(); i++) {
            if ((rref[i] >> fb) & 1ULL) rref[i] ^= rem;
        }
        rref.push_back(rem);
        pivs.push_back(fb);
        basis_vecs.push_back(v);
        return true;
    };

    int k = (int)targets.size();
    for (int t = 0; t < k; t++) {
        bool indep = try_add(pauli_to_mask2n(n, targets[t]));
        HARD_ASSERT(indep, "build_prescribed_syn_table: targets are linearly dependent");
    }
    for (int b = 0; b < dim; b++) {
        try_add(1ULL << b);
    }
    HARD_ASSERT((int)basis_vecs.size() == dim, "build_prescribed_syn_table: incomplete basis");

    int avoid_bit = syn_first_bit(target_syn);
    int need_indep = dim - k + (avoid_bit >= 0 ? 1 : 0);
    HARD_ASSERT(r >= need_indep, "build_prescribed_syn_table: r too small for exact kernel");

    std::vector<SynEntry> img(dim, {0ULL, 0ULL});
    for (int t = 0; t < k; t++) img[t] = target_syn;
    int next_bit = 0;
    for (int i = k; i < dim; i++) {
        if (next_bit == avoid_bit) next_bit++;
        HARD_ASSERT(next_bit < r, "build_prescribed_syn_table: ran out of syndrome bits");
        syn_set_bit(img[i], next_bit++);
    }

    // Solve for each unit coordinate col in 0..dim-1: express (1ULL << col) = sum_i c_i * basis_vecs[i]
    std::vector<uint64_t> A(dim, 0ULL);
    std::vector<uint64_t> Inv(dim, 0ULL);
    for (int i = 0; i < dim; i++) {
        A[i]   = basis_vecs[i];
        Inv[i] = 1ULL << i;
    }
    for (int col = 0; col < dim; col++) {
        int piv = -1;
        for (int row = col; row < dim; row++) {
            if ((A[row] >> col) & 1ULL) { piv = row; break; }
        }
        HARD_ASSERT(piv >= 0, "build_prescribed_syn_table: singular basis");
        std::swap(A[col], A[piv]);
        std::swap(Inv[col], Inv[piv]);
        for (int row = 0; row < dim; row++) {
            if (row != col && ((A[row] >> col) & 1ULL)) {
                A[row]   ^= A[col];
                Inv[row] ^= Inv[col];
            }
        }
    }
    // Now (1ULL << col) = sum_{i : bit i of Inv[col] == 1} basis_vecs[i]!
    std::memset(out_syn, 0, sizeof(SynEntry) * 256 * 4);
    for (int q = 0; q < n; q++) {
        SynEntry s1{0ULL, 0ULL}, s2{0ULL, 0ULL};
        uint64_t mask1 = Inv[2 * q];
        uint64_t mask2 = Inv[2 * q + 1];
        for (int i = 0; i < dim; i++) {
            if ((mask1 >> i) & 1ULL) s1 = syn_xor(s1, img[i]);
            if ((mask2 >> i) & 1ULL) s2 = syn_xor(s2, img[i]);
        }
        out_syn[q][1] = s1;
        out_syn[q][2] = s2;
        out_syn[q][3] = syn_xor(s1, s2);
    }
}

static Pauli make_pauli_list(const std::vector<std::pair<int, int>>& ops) {
    Pauli P; P.clear();
    for (auto [q, p] : ops) P.set_p(q, p);
    return P;
}

static int run_selftest() {
    std::cout << "[SELFTEST] Starting X06 r10 GPU acceptance suite (T1..T8)...\n" << std::flush;
    std::mt19937_64 rng(0x20261226ULL);

    // ---------------- T1: Intact + Drop-1 Ladder across D in {8, 9, 10, 11, 12}
    {
        int n = 16, r = 32;
        SynEntry full_rank_syn[256][4]{};
        for (int q = 0; q < n; q++) {
            syn_set_bit(full_rank_syn[q][1], 2 * q);
            syn_set_bit(full_rank_syn[q][2], 2 * q + 1);
            full_rank_syn[q][3] = syn_xor(full_rank_syn[q][1], full_rank_syn[q][2]);
        }
        for (int D = 8; D <= 12; D++) {
            std::vector<SynEntry> M, Minv;
            sample_uniform_glr_f2(r, rng, M, Minv);
            SynEntry scr_pure[256][4]{};
            scramble_syn_table(n, r, M, full_rank_syn, scr_pure);

            EnumConfig c_rec; c_rec.recert_only = true;
            EnumConfig c_sch; c_sch.recert_only = false;
            std::vector<Pauli> W_rec, W_sch;
            EnumStats st1, st2;
            HARD_ASSERT(gpu_enumerate_r10(n, r, D, scr_pure, c_rec, W_rec, st1) && W_rec.empty(),
                        "T1 intact recert failed");
            HARD_ASSERT(gpu_enumerate_r10(n, r, D, scr_pure, c_sch, W_sch, st2) && W_sch.empty(),
                        "T1 intact search failed");

            // Drop-1 with unique witness of exact weight D - 1
            std::vector<std::pair<int, int>> ops;
            for (int q = 0; q < D - 1; q++) ops.push_back({q, (q % 3) + 1});
            Pauli W_star = make_pauli_list(ops);
            SynEntry raw_drop[256][4]{}, scr_drop[256][4]{};
            build_prescribed_syn_table(n, r, {W_star}, {0ULL, 0ULL}, raw_drop);
            scramble_syn_table(n, r, M, raw_drop, scr_drop);
            HARD_ASSERT(gpu_enumerate_r10(n, r, D, scr_drop, c_rec, W_rec, st1) && !W_rec.empty(),
                        "T1 drop-1 recert failed to detect witness");
            HARD_ASSERT(gpu_enumerate_r10(n, r, D, scr_drop, c_sch, W_sch, st2)
                        && W_sch.size() == 1ULL && W_sch[0] == W_star,
                        "T1 drop-1 search failed exact witness recovery");
        }
        std::cout << "[PASS T1] D in {8,9,10,11,12} intact + drop-1 ladder\n" << std::flush;
    }

    // ---------------- T2: r=65 (D=11) & r=71 (D=12, p_A=9/62b, p_B=15/56b) MSB Witness + r=72,p=15 Hard Guard
    {
        auto run_msb_case = [&](int D, int r_val, int pA, int pB) {
            int n = 16;
            int wt = D - 1; // 10 for D=11, 11 for D=12
            Pauli W1; W1.clear();
            for (int q = 0; q < wt; q++) W1.set_p(q, 1); // X on 0..wt-1
            Pauli W2; W2.clear();
            int start2 = 16 - wt; // 6..15 for D=11, 5..15 for D=12 -> W1^W2 has weight 16 >= D!
            for (int q = start2; q < 16; q++) W2.set_p(q, (q < wt) ? 2 : 1);
            HARD_ASSERT((int)W1.weight() == wt && (int)W2.weight() == wt, "T2 bad W1/W2 weight");
            Pauli W12 = W1; W12.xor_with(W2);
            HARD_ASSERT(W12.weight() == 16, "T2 W1^W2 weight must exceed D-1");

            // Case 2a: Both W1 and W2 have ONLY MSB bit (r_val - 1) set! So code is PURE (< D) ONLY via MSB!
            SynEntry msb_only{0ULL, 0ULL};
            syn_set_bit(msb_only, r_val - 1);
            SynEntry raw_pure_msb[256][4]{};
            build_prescribed_syn_table(n, r_val, {W1, W2}, msb_only, raw_pure_msb);

            EnumConfig cfg_rec; cfg_rec.recert_only = true;  cfg_rec.force_p_stageA = pA; cfg_rec.force_p_stageB = pB;
            EnumConfig cfg_sch; cfg_sch.recert_only = false; cfg_sch.force_p_stageA = pA; cfg_sch.force_p_stageB = pB;
            std::vector<Pauli> W_out;
            EnumStats st;
            // Test unscrambled (pins MSB literally to bit r_val - 1!)
            HARD_ASSERT(gpu_enumerate_r10(n, r_val, D, raw_pure_msb, cfg_rec, W_out, st) && W_out.empty(),
                        "T2 unscrambled MSB-pure recert false positive");
            HARD_ASSERT(gpu_enumerate_r10(n, r_val, D, raw_pure_msb, cfg_sch, W_out, st) && W_out.empty(),
                        "T2 unscrambled MSB-pure search false positive");

            // Case 2b: W1 has zero syndrome, while W2 differs ONLY in MSB bit (r_val - 1)!
            // Construct by starting from ker == {0, W1, W2, W1^W2} in bits 0..29 and setting bit (r_val-1) = 1 on W2, 0 on W1!
            SynEntry raw_plant[256][4]{};
            build_prescribed_syn_table(n, 31, {W1, W2}, {1ULL << 30, 0ULL}, raw_plant);
            // Move bit 30 to bit (r_val - 1), and clear bit (r_val - 1) on W1 via one coordinate present in W1 \ W2 (q = 0, p = 1)!
            for (int q = 0; q < n; q++) {
                for (int c = 1; c <= 2; c++) {
                    bool b30 = syn_get_bit(raw_plant[q][c], 30);
                    raw_plant[q][c].lo &= ~(1ULL << 30);
                    if (b30) syn_set_bit(raw_plant[q][c], r_val - 1);
                }
                raw_plant[q][3] = syn_xor(raw_plant[q][1], raw_plant[q][2]);
            }
            // Flip bit (r_val - 1) on X_0 (q=0, c=1): W1 has X_0 so S(W1) flips 1->0; W2 has I_0 so S(W2) stays 1 at MSB!
            syn_flip_bit(raw_plant[0][1], r_val - 1);
            raw_plant[0][3] = syn_xor(raw_plant[0][1], raw_plant[0][2]);

            HARD_ASSERT(gpu_enumerate_r10(n, r_val, D, raw_plant, cfg_rec, W_out, st) && !W_out.empty(),
                        "T2 unscrambled planted witness missed in recert");
            HARD_ASSERT(gpu_enumerate_r10(n, r_val, D, raw_plant, cfg_sch, W_out, st)
                        && W_out.size() == 1ULL && W_out[0] == W1,
                        "T2 unscrambled planted witness mismatch in search");

            // Also test with uniform GL_r(F_2) scrambler!
            std::vector<SynEntry> M, Minv;
            sample_uniform_glr_f2(r_val, rng, M, Minv);
            SynEntry scr_plant[256][4]{};
            scramble_syn_table(n, r_val, M, raw_plant, scr_plant);
            HARD_ASSERT(gpu_enumerate_r10(n, r_val, D, scr_plant, cfg_rec, W_out, st) && !W_out.empty(),
                        "T2 scrambled planted witness missed in recert");
            HARD_ASSERT(gpu_enumerate_r10(n, r_val, D, scr_plant, cfg_sch, W_out, st)
                        && W_out.size() == 1ULL && W_out[0] == W1,
                        "T2 scrambled planted witness mismatch in search");
        };
        run_msb_case(11, 65, 3, -1); // r=65, p=3 -> suff=62b
        run_msb_case(12, 71, 9, 15); // r=71, Stage A p=9 (suff=62b), Stage B p=15 (suff=56b)

        // Hard guard check: r = 72, p = 15 (72 - 15 = 57 > 56) MUST fail cleanly!
        SynEntry dummy_syn[256][4]{};
        EnumConfig bad_cfg; bad_cfg.recert_only = true; bad_cfg.force_p_stageA = 10; bad_cfg.force_p_stageB = 15;
        std::vector<Pauli> W_bad; EnumStats st_bad;
        bool bad_ok = gpu_enumerate_r10(16, 72, 12, dummy_syn, bad_cfg, W_bad, st_bad);
        HARD_ASSERT(!bad_ok, "T2 r=72, p=15 hard guard failed to reject");
        std::cout << "[PASS T2] r=65 (D=11) & r=71 (D=12) MSB witnesses + r=72,p=15 hard guard\n" << std::flush;
    }

    // ---------------- T3: suff==0 in bk!=0, wt=3 suff==0 in bk==0, 3-way dup at suff==(1<<62)-1
    {
        // T3-unit: Direct L2 HT sentinel test on {0, 0, 2^62-1, 2^62-1, 2^62-1, 42} in bk=5, p=4
        {
            const uint64_t max62 = (1ULL << 62) - 1ULL;
            uint64_t h_keys[6] = {0ULL, 0ULL, max62, max62, max62, 42ULL};
            uint64_t *d_k = nullptr, *d_ht = nullptr;
            SynEntry* d_dups = nullptr;
            unsigned long long* d_dc = nullptr;
            unsigned int* d_zf = nullptr;
            CUDA_CHECK(cudaMalloc(&d_k, sizeof(h_keys)));
            CUDA_CHECK(cudaMemcpy(d_k, h_keys, sizeof(h_keys), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_ht, (size_t)HT_SLOTS * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_dups, 16 * sizeof(SynEntry)));
            CUDA_CHECK(cudaMalloc(&d_dc, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_zf, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_dc, 0, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_zf, 0, sizeof(unsigned int)));
            l2_ht_clear_kernel<<<HT_SLOTS / 256u, 256u>>>(d_ht);
            l2_ht_dedup_sub_kernel<<<1u, 64u>>>(6ULL, d_k, 5u, 4, d_ht, d_dups, d_dc, 16ULL, d_zf);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned long long dc = 0ULL;
            unsigned int zf = 0u;
            CUDA_CHECK(cudaMemcpy(&dc, d_dc, sizeof(dc), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&zf, d_zf, sizeof(zf), cudaMemcpyDeviceToHost));
            cudaFree(d_k); cudaFree(d_ht); cudaFree(d_dups); cudaFree(d_dc); cudaFree(d_zf);
            HARD_ASSERT(zf == 0u && dc == 2ULL,
                        "T3-unit direct L2 HT sentinel check failed (expected zf==0, dc==2)");
        }

        // T3a: suff == 0 in bk != 0 (n=12, r=32, p=4, bk=5, suff=0) -> C(10,5)/2 = 126 unique S_5 dup syndromes
        int n1 = 12, r1 = 32;
        Pauli U1 = make_pauli_list({{0,1},{1,1},{2,1},{3,1},{4,1}});
        Pauli V1 = make_pauli_list({{5,2},{6,2},{7,2},{8,2},{9,2}});
        Pauli W_uv = U1; W_uv.xor_with(V1);
        SynEntry s_bk5_suff0 = syn_reconstruct(5u, 0ULL, 4);
        SynEntry syn_t3a[256][4]{};
        build_prescribed_syn_table(n1, r1, {U1, V1}, s_bk5_suff0, syn_t3a);
        EnumConfig cfg_r; cfg_r.recert_only = true;  cfg_r.force_p_stageA = 4;
        EnumConfig cfg_s; cfg_s.recert_only = false; cfg_s.force_p_stageA = 4;
        std::vector<Pauli> W; EnumStats st;
        HARD_ASSERT(gpu_enumerate_r10(n1, r1, 11, syn_t3a, cfg_r, W, st)
                    && !W.empty() && st.zero_flag == 0u && st.stageA_dup_cnt == 126ULL,
                    "T3a suff==0 in bk!=0 recert failed");
        HARD_ASSERT(gpu_enumerate_r10(n1, r1, 11, syn_t3a, cfg_s, W, st)
                    && W.size() == 1ULL && W[0] == W_uv,
                    "T3a suff==0 in bk!=0 search failed");

        // T3b: wt=3 suff==0 in bk==0
        Pauli W_wt3 = make_pauli_list({{1,1},{4,2},{9,3}});
        SynEntry syn_t3b[256][4]{};
        build_prescribed_syn_table(n1, r1, {W_wt3}, {0ULL, 0ULL}, syn_t3b);
        HARD_ASSERT(gpu_enumerate_r10(n1, r1, 11, syn_t3b, cfg_r, W, st) && !W.empty(),
                    "T3b wt=3 zero syndrome recert failed");
        HARD_ASSERT(gpu_enumerate_r10(n1, r1, 11, syn_t3b, cfg_s, W, st)
                    && W.size() == 1ULL && W[0] == W_wt3 && st.zero_flag == 1u,
                    "T3b wt=3 zero syndrome search failed");

        // T3c: 3-way dup at suff == (1ULL << 62) - 1 (n=15, r=66, p=4 -> 1 + 3*125 = 376 unique dup syndromes!)
        int n3 = 15, r3 = 66;
        Pauli A1 = make_pauli_list({{0,1},{1,1},{2,1},{3,1},{4,1}});
        Pauli A2 = make_pauli_list({{5,2},{6,2},{7,2},{8,2},{9,2}});
        Pauli A3 = make_pauli_list({{10,3},{11,3},{12,3},{13,3},{14,3}});
        SynEntry s_max62 = syn_reconstruct(5u, (1ULL << 62) - 1ULL, 4);
        SynEntry syn_t3c[256][4]{};
        build_prescribed_syn_table(n3, r3, {A1, A2, A3}, s_max62, syn_t3c);
        HARD_ASSERT(gpu_enumerate_r10(n3, r3, 11, syn_t3c, cfg_s, W, st)
                    && st.stageA_dup_cnt == 376ULL && W.size() == 3ULL,
                    "T3c 3-way dup at (1ULL<<62)-1 failed dup_cnt==376 or |W|==3");
        std::cout << "[PASS T3] Sentinel discipline (suff==0 in bk!=0, wt=3 bk==0, 3-way dup at 2^62-1)\n" << std::flush;
    }

    // ---------------- T4: Split-Boundary Witnesses & D=11 wt in {1, 4, 6, 9}
    {
        int n11 = 14, r11 = 30;
        std::vector<Pauli> d11_cases = {
            make_pauli_list({{0,1},{1,2},{2,3},{n11-2,1},{n11-1,2}}),   // (0,1,2,n-2,n-1)
            make_pauli_list({{0,2},{1,3},{n11-3,1},{n11-2,2},{n11-1,3}}), // (0,1,n-3,n-2,n-1)
            make_pauli_list({{7,3}}),                                    // wt = 1
            make_pauli_list({{0,1},{1,1},{n11-2,2},{n11-1,3}}),          // wt = 4
            make_pauli_list({{0,1},{1,1},{2,1},{3,2},{4,2},{n11-1,3}}),  // wt = 6
            make_pauli_list({{0,1},{1,2},{2,3},{4,1},{5,2},{7,3},{9,1},{n11-2,2},{n11-1,3}}) // wt = 9
        };
        for (const auto& W_exp : d11_cases) {
            SynEntry raw[256][4]{}, scr[256][4]{};
            build_prescribed_syn_table(n11, r11, {W_exp}, {0ULL, 0ULL}, raw);
            std::vector<SynEntry> M, Minv;
            sample_uniform_glr_f2(r11, rng, M, Minv);
            scramble_syn_table(n11, r11, M, raw, scr);
            EnumConfig cr; cr.recert_only = true;
            EnumConfig cs; cs.recert_only = false;
            std::vector<Pauli> W; EnumStats st;
            HARD_ASSERT(gpu_enumerate_r10(n11, r11, 11, scr, cr, W, st) && !W.empty(),
                        "T4 D=11 boundary recert failed");
            HARD_ASSERT(gpu_enumerate_r10(n11, r11, 11, scr, cs, W, st)
                        && W.size() == 1ULL && W[0] == W_exp,
                        "T4 D=11 boundary search failed");
        }

        int n12 = 16, r12 = 34;
        std::vector<Pauli> d12_cases = {
            make_pauli_list({{0,1},{1,1},{2,1},{3,1},{4,1},{5,2},{6,2},{7,2},{8,3},{9,3},{10,3}}),
            make_pauli_list({{n12-11,1},{n12-10,2},{n12-9,3},{n12-8,1},{n12-7,2},
                             {n12-6,3},{n12-5,1},{n12-4,2},{n12-3,3},{n12-2,1},{n12-1,2}}),
            make_pauli_list({{0,1},{1,2},{2,3},{3,1},{4,2},{5,3},{6,1},{n12-4,2},{n12-3,3},{n12-2,1},{n12-1,2}})
        };
        for (const auto& W_exp : d12_cases) {
            SynEntry raw[256][4]{}, scr[256][4]{};
            build_prescribed_syn_table(n12, r12, {W_exp}, {0ULL, 0ULL}, raw);
            std::vector<SynEntry> M, Minv;
            sample_uniform_glr_f2(r12, rng, M, Minv);
            scramble_syn_table(n12, r12, M, raw, scr);
            EnumConfig cr; cr.recert_only = true;
            EnumConfig cs; cs.recert_only = false;
            std::vector<Pauli> W; EnumStats st;
            HARD_ASSERT(gpu_enumerate_r10(n12, r12, 12, scr, cr, W, st) && !W.empty(),
                        "T4 D=12 boundary recert failed");
            HARD_ASSERT(gpu_enumerate_r10(n12, r12, 12, scr, cs, W, st)
                        && W.size() == 1ULL && W[0] == W_exp,
                        "T4 D=12 boundary search failed");
        }
        std::cout << "[PASS T4] Split-boundary witnesses (D=11 wt=1,4,5,6,9 & D=12 5+3+3 boundaries)\n" << std::flush;
    }

    // ---------------- T5: Multiple S_5 Entries Sharing `suff` (B7: min(j4)<j5 & no-dedup in search)
    {
        int n = 20, r = 42;
        Pauli A1 = make_pauli_list({{0,1},{1,1},{2,2},{3,2},{5,1}});   // j4 = 5 <= n-7=13
        Pauli A2 = make_pauli_list({{0,1},{1,1},{2,1},{4,1},{10,1}});  // j4 = 10 <= n-7=13
        Pauli B  = make_pauli_list({{7,1},{8,1},{10,1},{14,2},{15,2},{16,2}}); // j5 = 7 (overlaps A2 at 10!)
        Pauli Bp = make_pauli_list({{11,1},{12,1},{13,1},{17,2},{18,2},{19,2}}); // j5 = 11 > 10 > 5

        SynEntry target_s = syn_reconstruct(3u, 0x123456ULL, 4);

        // Negative Stage-B control: ONLY A2 (j4=10) and B (j5=7) share target_s -> min(j4)=10 >= 7 -> NO wt-11 hit!
        SynEntry syn_neg[256][4]{};
        build_prescribed_syn_table(n, r, {A2, B}, target_s, syn_neg);
        EnumConfig c_sb_rec;
        c_sb_rec.recert_only = true;
        c_sb_rec.test_stageB_only = true;
        c_sb_rec.force_p_stageB = 4;
        std::vector<Pauli> W; EnumStats st;
        HARD_ASSERT(gpu_enumerate_r10(n, r, 12, syn_neg, c_sb_rec, W, st) && W.empty(),
                    "T5 negative control falsely matched j4=10 >= j5=7");

        // Positive T5a: BOTH A1 (j4=5) and A2 (j4=10) share `suff` with B (j5=7) -> min(j4)=5 < 7 -> DETECTED!
        SynEntry syn_posA[256][4]{};
        build_prescribed_syn_table(n, r, {A1, A2, B}, target_s, syn_posA);
        HARD_ASSERT(gpu_enumerate_r10(n, r, 12, syn_posA, c_sb_rec, W, st) && !W.empty(),
                    "T5a recert_only=true failed to detect min(j4)=5 < j5=7");

        // Positive T5b: A1 (j4=5), A2 (j4=10), and B' (j5=11) share `suff` -> search mode emits BOTH A1^B' and A2^B'!
        SynEntry syn_posB[256][4]{};
        build_prescribed_syn_table(n, r, {A1, A2, Bp}, target_s, syn_posB);
        EnumConfig c_sch; c_sch.recert_only = false; c_sch.force_p_stageB = 4;
        HARD_ASSERT(gpu_enumerate_r10(n, r, 12, syn_posB, c_sch, W, st), "T5b search failed");
        Pauli W_a1bp = A1; W_a1bp.xor_with(Bp);
        Pauli W_a2bp = A2; W_a2bp.xor_with(Bp);
        bool has1 = std::find(W.begin(), W.end(), W_a1bp) != W.end();
        bool has2 = std::find(W.begin(), W.end(), W_a2bp) != W.end();
        HARD_ASSERT(has1 && has2, "T5b recert_only=false failed to emit BOTH A1^B' and A2^B'");
        std::cout << "[PASS T5] Multiple S_5 entries sharing suff (min(j4)<j5 & both A1^B', A2^B' emitted)\n" << std::flush;
    }

    // ---------------- T6: Forced L2 HT Sub-Bucket > 70% thrust::sort Fallback
    {
        // n=20, r=18, D=11: total_ball = 4,192,377 (~68K witnesses << HIT_CAP=8M).
        // With p=0, radix_bits=4 (16 sub-buckets), each sub-bucket receives ~262,023 > 183,500 (0.70 * 262,144) keys!
        int n = 20, r = 18;
        std::vector<Pauli> H, LX, LZ;
        generate_binary_parent(n, n - r, rng, H, LX, LZ);
        SynEntry raw[256][4]{}, scr[256][4]{};
        build_raw_syn_from_H(n, H, raw);
        std::vector<SynEntry> M, Minv;
        sample_uniform_glr_f2(r, rng, M, Minv);
        scramble_syn_table(n, r, M, raw, scr);

        EnumConfig c_norm; c_norm.recert_only = false; c_norm.force_p_stageA = 5; c_norm.force_radix_bits = 10;
        EnumConfig c_ovf;  c_ovf.recert_only  = false; c_ovf.force_p_stageA  = 0; c_ovf.force_radix_bits  = 4;
        std::vector<Pauli> W_norm, W_ovf;
        EnumStats st_norm, st_ovf;
        HARD_ASSERT(gpu_enumerate_r10(n, r, 11, scr, c_norm, W_norm, st_norm) && st_norm.ovf_sub_fallbacks == 0ULL,
                    "T6 normal path unexpectedly triggered overflow fallback");
        HARD_ASSERT(gpu_enumerate_r10(n, r, 11, scr, c_ovf, W_ovf, st_ovf) && st_ovf.ovf_sub_fallbacks >= 16ULL,
                    "T6 forced >70% load did not trigger thrust::sort fallback");
        HARD_ASSERT(W_norm == W_ovf && !W_norm.empty(),
                    "T6 thrust::sort fallback W_0 mismatch vs L2 HT dedup");
        std::cout << "[PASS T6] L2 HT >70% sub-bucket thrust::sort fallback (fallbacks="
                  << st_ovf.ovf_sub_fallbacks << ", |W_0|=" << W_ovf.size() << ")\n" << std::flush;
    }

    // ---------------- T7: All 4 F_4 Equivariance Hard-Rejection Checks
    {
        // 7a. Non-F_4 binary code with even r = 8
        std::vector<Pauli> H_bin, LX, LZ, H_paired;
        generate_binary_parent(14, 6, rng, H_bin, LX, LZ);
        HARD_ASSERT(!verify_and_pair_f4_code(14, H_bin, H_paired),
                    "T7a non-F_4 even-r code was not rejected by host RREF F_4 gate");

        // 7b. Odd r = 61
        std::vector<Pauli> H_odd, LXo, LZo;
        generate_binary_parent(62, 1, rng, H_odd, LXo, LZo);
        HARD_ASSERT(!verify_and_pair_f4_code(62, H_odd, H_paired),
                    "T7b odd r=61 not rejected by verify_and_pair_f4_code");
        SynEntry raw_odd[256][4]{};
        build_raw_syn_from_H(62, H_odd, raw_odd);
        EnumConfig c_f4; c_f4.recert_only = true; c_f4.f4_skip = true;
        std::vector<Pauli> W_tmp; EnumStats st_tmp;
        HARD_ASSERT(!gpu_enumerate_r10(62, 61, 11, raw_odd, c_f4, W_tmp, st_tmp),
                    "T7b odd r=61 not rejected by gpu_enumerate_r10(f4_skip=true)");

        // 7c. Binary uniform scrambler M in GL_r(F_2) applied to valid F_4-linear code
        std::vector<Pauli> H_f4, LX4, LZ4;
        std::vector<std::vector<uint8_t>> E4;
        generate_f4_hermitian_parent(14, 6, rng, H_f4, LX4, LZ4, E4);
        HARD_ASSERT(verify_and_pair_f4_code(14, H_f4, H_paired),
                    "T7c valid F_4 Hermitian parent failed verify_and_pair_f4_code");
        SynEntry raw_f4[256][4]{}, scr_bad[256][4]{};
        build_raw_syn_from_H(14, H_paired, raw_f4);
        std::vector<SynEntry> M_bin, Minv_bin;
        sample_uniform_glr_f2(8, rng, M_bin, Minv_bin);
        scramble_syn_table(14, 8, M_bin, raw_f4, scr_bad);
        HARD_ASSERT(!gpu_enumerate_r10(14, 8, 11, scr_bad, c_f4, W_tmp, st_tmp),
                    "T7c binary scrambler M on F_4 code was not rejected");

        // 7d. Odd p = 15 with valid F_4-scrambled F_4 code
        std::vector<SynEntry> M_f4, Minv_f4;
        sample_uniform_glr_f4(4, rng, M_f4, Minv_f4);
        SynEntry scr_good[256][4]{};
        scramble_syn_table(14, 8, M_f4, raw_f4, scr_good);
        EnumConfig c_oddpA = c_f4; c_oddpA.force_p_stageA = 15;
        EnumConfig c_oddpB = c_f4; c_oddpB.force_p_stageB = 15;
        HARD_ASSERT(!gpu_enumerate_r10(14, 8, 11, scr_good, c_oddpA, W_tmp, st_tmp),
                    "T7d odd p=15 Stage A was not rejected");
        HARD_ASSERT(!gpu_enumerate_r10(14, 8, 12, scr_good, c_oddpB, W_tmp, st_tmp),
                    "T7d odd p=15 Stage B was not rejected");
        std::cout << "[PASS T7] All 4 F_4 equivariance hard-rejection checks\n" << std::flush;
    }

    // ---------------- T8: F_4 omega_skip=true vs false Exact W_0 Set Equality & f4_full Smoke Check
    {
        int n = 14, K = 2, r = n - K; // r = 12 (r4 = 6), |C(S)| = 65,536 -> fast & exact across Stage A + Stage B!
        std::vector<Pauli> H_f4, LX4, LZ4, H_paired;
        std::vector<std::vector<uint8_t>> E4;
        generate_f4_hermitian_parent(n, K, rng, H_f4, LX4, LZ4, E4);
        HARD_ASSERT(verify_and_pair_f4_code(n, H_f4, H_paired), "T8 parent F_4 check failed");

        SynEntry raw[256][4]{}, scr[256][4]{};
        build_raw_syn_from_H(n, H_paired, raw);
        std::vector<SynEntry> M4, Minv4;
        sample_uniform_glr_f4(r / 2, rng, M4, Minv4);
        scramble_syn_table(n, r, M4, raw, scr);
        HARD_ASSERT(verify_scrambled_f4_syn(n, r, scr), "T8 scrambled syn equivariance failed");

        for (int D : {11, 12}) {
            EnumConfig c_no;  c_no.recert_only  = false; c_no.f4_skip  = false; c_no.force_p_stageA  = 4; c_no.force_p_stageB  = 4;
            EnumConfig c_yes; c_yes.recert_only = false; c_yes.f4_skip = true;  c_yes.force_p_stageA = 4; c_yes.force_p_stageB = 4;
            std::vector<Pauli> W_no, W_yes;
            EnumStats st_no, st_yes;
            HARD_ASSERT(gpu_enumerate_r10(n, r, D, scr, c_no, W_no, st_no), "T8 f4_skip=false failed");
            HARD_ASSERT(gpu_enumerate_r10(n, r, D, scr, c_yes, W_yes, st_yes), "T8 f4_skip=true failed");
            uint64_t totA = st_no.stageA_emitted_0 + st_no.stageA_emitted_nz;
            HARD_ASSERT(st_yes.stageA_emitted_0 + 3ULL * st_yes.stageA_emitted_nz == totA,
                        "T8 Stage A F_4 conservation failed");
            if (D == 12) {
                uint64_t totB = st_no.stageB_s5_0 + st_no.stageB_s5_nz;
                HARD_ASSERT(st_yes.stageB_s5_0 + 3ULL * st_yes.stageB_s5_nz == totB,
                            "T8 Stage B F_4 conservation failed");
            }
            HARD_ASSERT(!W_yes.empty() && (W_yes.size() % 3ULL) == 0ULL && W_yes == W_no,
                        "T8 W_0(f4_skip=true) != W_0(f4_skip=false)");
        }

        // Verify apply_cut_f4 preserves commutativity & F_4 equivariance on Hfin (K = 4 -> K' = 2)!
        int n_cut = 16, K_cut = 4;
        std::vector<Pauli> Hc, LXc, LZc, Hc_paired;
        std::vector<std::vector<uint8_t>> E4c;
        generate_f4_hermitian_parent(n_cut, K_cut, rng, Hc, LXc, LZc, E4c);
        HARD_ASSERT(verify_and_pair_f4_code(n_cut, Hc, Hc_paired), "T8 cut parent F_4 check failed");
        F4State fst;
        fst.n = n_cut;
        fst.E = E4c;
        std::vector<uint8_t> u_even(K_cut, 0);
        u_even[0] = 2; u_even[2] = 3; // even F_4 weight 2
        F4State fst2 = apply_cut_f4(fst, u_even);
        std::vector<Pauli> H_after = Hc_paired;
        for (const auto& s : fst2.added_H) H_after.push_back(s);
        std::vector<Pauli> H_after_paired;
        HARD_ASSERT(verify_and_pair_f4_code(n_cut, H_after, H_after_paired),
                    "T8 apply_cut_f4 broke F_4 equivariance or commutativity");
        for (int a = 0; a < fst2.K(); a++) {
            for (int b = 0; b < fst2.K(); b++) {
                HARD_ASSERT(f4_herm_inner(n_cut, fst2.E[a], fst2.E[b]) == (a == b ? 1 : 0),
                            "T8 apply_cut_f4 broke Hermitian orthonormality <E'_a, E'_b>_H == delta_{a,b}");
            }
        }
        std::cout << "[PASS T8] F_4 omega_skip=true vs false exact W_0 set equality & f4_full cut invariant\n" << std::flush;
    }

    std::cout << "SELFTEST_R10_PASS\n" << std::flush;
    return 0;
}

// ---------------- --bench Mode ----------------------------------------------
static bool load_code_txt(const std::string& path, int& out_n, int& out_r, std::vector<Pauli>& out_H) {
    std::ifstream cf(path);
    if (!cf.is_open()) return false;
    int rr = 0, nn = 0;
    if (!(cf >> rr >> nn)) return false;
    if (rr < 1 || rr > 128 || nn < 1 || nn > 255) return false;
    out_r = rr;
    out_n = nn;
    out_H.assign(rr, Pauli{});
    for (int i = 0; i < rr; i++) {
        out_H[i].clear();
        std::string xs, zs;
        if (!(cf >> xs >> zs)) return false;
        if ((int)xs.size() < nn || (int)zs.size() < nn) return false;
        for (int q = 0; q < nn; q++) {
            int p = ((xs[q] == '1') ? 1 : 0) | ((zs[q] == '1') ? 2 : 0);
            if (p) out_H[i].set_p(q, p);
        }
    }
    return true;
}

static int run_bench(
    const std::string& path, int D, bool want_f4, double bloom_mib, bool full_enum) {
    int n = 0, r = 0;
    std::vector<Pauli> H;
    if (!load_code_txt(path, n, r, H)) {
        std::cerr << "BENCH_ERR cannot load " << path << "\n";
        return 2;
    }
    std::vector<Pauli> H_use = H;
    if (want_f4) {
        if (!verify_and_pair_f4_code(n, H, H_use)) {
            std::cerr << "BENCH_F4_REJECT " << path << " is NOT F_4-linear!\n";
            return 3;
        }
    }

    SynEntry raw[256][4]{}, scr1[256][4]{}, scr2[256][4]{};
    build_raw_syn_from_H(n, H_use, raw);
    std::mt19937_64 rng1(0xBE4C1001ULL), rng2(0xBE4C2002ULL);
    std::vector<SynEntry> M1, M1inv, M2, M2inv;
    if (want_f4) {
        sample_uniform_glr_f4(r / 2, rng1, M1, M1inv);
        sample_uniform_glr_f4(r / 2, rng2, M2, M2inv);
    } else {
        sample_uniform_glr_f2(r, rng1, M1, M1inv);
        sample_uniform_glr_f2(r, rng2, M2, M2inv);
    }
    scramble_syn_table(n, r, M1, raw, scr1);
    scramble_syn_table(n, r, M2, raw, scr2);

    bool do_enum = (r <= 64) || full_enum;
    bool ok_enum = true;
    std::vector<Pauli> W_enum;
    EnumStats st_enum{};
    if (do_enum) {
        EnumConfig ce;
        ce.recert_only = false;
        ce.f4_skip     = want_f4;
        ce.bloom_mib   = bloom_mib;
        ok_enum = gpu_enumerate_r10(n, r, D, scr1, ce, W_enum, st_enum);
        for (const auto& w : W_enum) {
            int wt = w.weight();
            HARD_ASSERT(wt >= 1 && wt < D, "BENCH_ENUM invalid witness weight");
            for (const auto& h : H) HARD_ASSERT(!w.symp(h), "BENCH_ENUM witness nonzero syndrome");
        }
    }

    EnumConfig cr;
    cr.recert_only = true;
    cr.f4_skip     = want_f4;
    cr.bloom_mib   = bloom_mib;
    std::vector<Pauli> W_rec;
    EnumStats st_rec{};
    bool ok_rec = gpu_enumerate_r10(n, r, D, scr2, cr, W_rec, st_rec);
    bool pure   = ok_rec && W_rec.empty();
    if (do_enum && ok_enum && ok_rec) {
        HARD_ASSERT(pure == W_enum.empty(), "BENCH parity mismatch between enum and recert!");
    }

    std::cout << std::fixed << std::setprecision(3)
              << "BENCH " << path
              << " n=" << n << " r=" << r << " D=" << D
              << " f4_active=" << (want_f4 ? 1 : 0)
              << " bloom_mib=" << std::setprecision(2) << bloom_mib
              << std::setprecision(3)
              << " enum_ran=" << (do_enum ? 1 : 0)
              << " enum_ok=" << (ok_enum ? 1 : 0)
              << " enum_s=" << st_enum.tot_s
              << " hits=" << (do_enum ? (long long)W_enum.size() : (pure ? 0LL : -1LL))
              << " recert_ok=" << (ok_rec ? 1 : 0)
              << " pure=" << (pure ? 1 : 0)
              << " stageA_s=" << st_rec.stageA_s
              << " lr_s=" << st_rec.lr_s
              << " s5_s=" << st_rec.s5_s
              << " probe_s=" << st_rec.probe_s
              << " ver_s=" << st_rec.ver_s
              << " recert_s=" << st_rec.tot_s
              << " tot_s=" << st_rec.tot_s
              << " vis_chk=" << st_rec.vis_chk
              << " pA=" << st_rec.p_stageA
              << " pB=" << st_rec.p_stageB
              << " kw=" << st_rec.kw_stageB
              << "\n" << std::flush;
    return (ok_enum && ok_rec) ? 0 : 2;
}

// ---------------- --recert-only Mode (r11_agy) ------------------------------
static int run_recert_only(const std::string& path, int D, double bloom_mib, uint64_t seed) {
    int n = 0, r = 0;
    std::vector<Pauli> H;
    if (!load_code_txt(path, n, r, H)) {
        std::cerr << "RECERT_ONLY_ERR cannot load " << path << "\n";
        return 2;
    }
    if (D < 8 || D > 12 || n < 1 || n > 255 || r < 1 || r > 128) {
        std::cerr << "RECERT_ONLY_ERR bounds n=" << n << " r=" << r << " D=" << D << "\n";
        return 2;
    }
    for (int i = 0; i < r; i++) {
        for (int j = i; j < r; j++) {
            HARD_ASSERT(!H[i].symp(H[j]), "RECERT_ONLY COMM_BUG on H");
        }
    }
    PauliRREF rref;
    for (int i = 0; i < r; i++) {
        HARD_ASSERT(rref.insert(H[i]), "RECERT_ONLY RANK_BUG on H");
    }
    int k = n - r;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << " VRAM=" << (prop.totalGlobalMem >> 20)
              << "MiB L2=" << (prop.l2CacheSize >> 10) << "KiB coop=" << prop.cooperativeLaunch
              << " bloom_mib=" << std::fixed << std::setprecision(2) << bloom_mib << "\n" << std::flush;

    SynEntry raw[256][4]{}, scr[256][4]{};
    build_raw_syn_from_H(n, H, raw);
    std::mt19937_64 rec_rng(seed);
    std::vector<SynEntry> M_rec, Minv_rec;
    sample_uniform_glr_f2(r, rec_rng, M_rec, Minv_rec);
    scramble_syn_table(n, r, M_rec, raw, scr);

    EnumConfig rcfg;
    rcfg.recert_only = true;
    rcfg.f4_skip     = false;
    rcfg.bloom_mib   = bloom_mib;
    std::vector<Pauli> Wchk;
    EnumStats rst{};
    auto tr0 = std::chrono::steady_clock::now();
    bool ok_rec = gpu_enumerate_r10(n, r, D, scr, rcfg, Wchk, rst);
    double dt_rec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
    bool pure = ok_rec && Wchk.empty();
    long long hits_rep = pure ? 0LL : (Wchk.empty() ? (long long)std::max(1u, rst.zero_flag) : (long long)Wchk.size());

    std::ostringstream jss;
    jss << std::fixed << std::setprecision(3)
        << "{\"file\":\"" << path << "\""
        << ",\"n\":" << n
        << ",\"k\":" << k
        << ",\"r\":" << r
        << ",\"D\":" << D
        << ",\"hits\":" << hits_rep
        << ",\"gpu_recert_pure\":" << (pure ? "true" : "false")
        << ",\"ok_rec\":" << (ok_rec ? "true" : "false")
        << ",\"zero_flag\":" << rst.zero_flag
        << ",\"rec_s\":" << dt_rec
        << ",\"stageA_s\":" << rst.stageA_s
        << ",\"probe_s\":" << rst.probe_s
        << ",\"dup_cnt\":" << rst.stageA_dup_cnt
        << ",\"vis_chk\":" << rst.vis_chk
        << ",\"bloom_mib\":" << std::setprecision(2) << bloom_mib
        << ",\"scrambler_seed\":" << seed
        << ",\"f4_used\":false}";
    std::cout << "RECERT_ONLY_JSON:" << jss.str() << "\n" << std::flush;
    return 0;
}

// ---------------- Main Entrypoint -------------------------------------------
int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc == 5 && std::string(argv[1]) == "--l2bench") {
        return run_l2bench(std::stoi(argv[2]), std::stoi(argv[3]), std::stod(argv[4]));
    }
    if (argc >= 4 && std::string(argv[1]) == "--bench") {
        std::string path = argv[2];
        int D = std::stoi(argv[3]);
        bool want_f4 = false;
        bool full_enum = false;
        double bloom_mib = 3.0;
        for (int i = 4; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--f4") want_f4 = true;
            else if (a == "--full-enum") full_enum = true;
            else if (a == "--bloom-mib" && i + 1 < argc) bloom_mib = std::stod(argv[++i]);
        }
        return run_bench(path, D, want_f4, bloom_mib, full_enum);
    }
    if (argc >= 4 && std::string(argv[1]) == "--recert-only") {
        std::string path = argv[2];
        int D = std::stoi(argv[3]);
        double bloom_mib = 3.0;
        uint64_t seed = 0x51A11E0C12345679ULL;
        bool seed_set = false;
        for (int i = 4; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--bloom-mib" && i + 1 < argc) bloom_mib = std::stod(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) { seed = std::stoull(argv[++i], nullptr, 0); seed_set = true; }
        }
        if (!seed_set) {
            uint64_t ns = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
            seed = ns ^ 0xD1B54A32D192ED03ULL;
        }
        return run_recert_only(path, D, bloom_mib, seed);
    }
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " --selftest\n"
                  << "  " << argv[0] << " --l2bench <n> <p> <bloom_mib>\n"
                  << "  " << argv[0] << " --bench <code.txt> <D> [--f4] [--bloom-mib X] [--full-enum]\n"
                  << "  " << argv[0] << " --recert-only <code.txt> <D> [--bloom-mib X] [--seed <u64>]\n"
                  << "  " << argv[0] << " <targets.txt> <out.jsonl> [--bloom-mib X] [--skip-inline-recert]\n";
        return 1;
    }

    std::string targets_path = argv[1];
    std::string out_path     = "r12_found.jsonl";
    double bloom_mib         = 3.0;
    bool skip_inline_recert  = false;
    int arg_idx = 2;
    if (arg_idx < argc && std::string(argv[arg_idx]).rfind("--", 0) != 0) {
        out_path = argv[arg_idx++];
    }
    while (arg_idx < argc) {
        std::string a = argv[arg_idx++];
        if (a == "--bloom-mib" && arg_idx < argc) {
            bloom_mib = std::stod(argv[arg_idx++]);
        } else if (a == "--skip-inline-recert") {
            skip_inline_recert = true;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << " VRAM=" << (prop.totalGlobalMem >> 20)
              << "MiB L2=" << (prop.l2CacheSize >> 10) << "KiB coop=" << prop.cooperativeLaunch
              << " bloom_mib=" << std::fixed << std::setprecision(2) << bloom_mib << "\n" << std::flush;

    std::ifstream tf(targets_path);
    if (!tf.is_open()) {
        std::cerr << "Cannot open targets file: " << targets_path << "\n";
        return 1;
    }
    std::ofstream of(out_path, std::ios::app);

    std::string line;
    while (std::getline(tf, line)) {
        auto hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
        std::istringstream iss(line);
        int n = 0, D = 0, k_goal = 0, K = 0, q_max = 0, trials = 0, beam = 0, restarts = 0, sub_trials = 0;
        uint64_t seed0 = 0ULL;
        if (!(iss >> n >> D >> k_goal >> K >> q_max >> seed0 >> trials >> beam >> restarts >> sub_trials)) {
            continue;
        }
        std::string mode = "bin";
        if (iss >> mode) {
            if (mode != "bin" && mode != "f4par_binexp" && mode != "f4_full") {
                std::cerr << "[SKIP_BAD_MODE mode=" << mode << "]\n" << std::flush;
                continue;
            }
        }

        int r_par = n - K;
        int r_fin_goal = n - k_goal;
        if (n < 1 || n > 255 || D < 8 || D > 12 || r_par < 1 || r_par > 128 || r_fin_goal > 128 || K < 0 || q_max < 0) {
            std::cout << "[SKIP_BOUNDS n=" << n << " D=" << D << " goal=" << k_goal << " K=" << K << "]\n" << std::flush;
            continue;
        }
        if ((mode == "f4par_binexp" || mode == "f4_full") && (r_par & 1) != 0) {
            std::cout << "[SKIP_F4PAR_ODD_R n=" << n << " K=" << K << " r_par=" << r_par << " mode=" << mode << "]\n" << std::flush;
            continue;
        }
        if (mode == "f4_full" && ((q_max & 1) != 0 || (r_fin_goal & 1) != 0)) {
            std::cout << "[SKIP_F4FULL_PARITY n=" << n << " goal=" << k_goal << " q_max=" << q_max << "]\n" << std::flush;
            continue;
        }

        std::cout << "[START n=" << n << " D=" << D << " goal=" << k_goal
                  << " K=" << K << " q=" << q_max << " mode=" << mode << "]\n" << std::flush;

        bool target_done = false;
        for (int tr = 0; tr < trials && !target_done; tr++) {
            uint64_t seed = seed0 + (uint64_t)tr * 1000003ULL;
            std::mt19937_64 rng(seed);
            auto t0 = std::chrono::steady_clock::now();

            bool use_f4_parent = (mode == "f4par_binexp" || mode == "f4_full");
            std::vector<Pauli> H, LX, LZ;
            std::vector<std::vector<uint8_t>> E4;
            if (use_f4_parent) {
                generate_f4_hermitian_parent(n, K, rng, H, LX, LZ, E4);
                std::vector<Pauli> H_chk;
                HARD_ASSERT(verify_and_pair_f4_code(n, H, H_chk), "F_4 parent failed verify_and_pair_f4_code");
            } else {
                generate_binary_parent(n, K, rng, H, LX, LZ);
            }

            // Sample uniform random scrambler M for search
            uint64_t search_scr_seed = seed ^ 0xA5A55A5AF0F00F0FULL;
            std::mt19937_64 scr_rng(search_scr_seed);
            std::vector<SynEntry> M_scr, Minv_scr;
            if (use_f4_parent) sample_uniform_glr_f4(r_par / 2, scr_rng, M_scr, Minv_scr);
            else               sample_uniform_glr_f2(r_par, scr_rng, M_scr, Minv_scr);

            SynEntry raw_syn[256][4]{}, scr_syn[256][4]{};
            build_raw_syn_from_H(n, H, raw_syn);
            scramble_syn_table(n, r_par, M_scr, raw_syn, scr_syn);

            EnumConfig ecfg;
            ecfg.recert_only = false;
            ecfg.f4_skip     = use_f4_parent;
            ecfg.bloom_mib   = bloom_mib;
            std::vector<Pauli> W;
            EnumStats est{};
            bool eok = gpu_enumerate_r10(n, r_par, D, scr_syn, ecfg, W, est);
            auto t1 = std::chrono::steady_clock::now();
            double dt_gpu = std::chrono::duration<double>(t1 - t0).count();

            if (!eok) {
                // Seat 3 / Prompt hard rule: on single-trial overflow/failure, CONTINUE to next seed (NEVER break!).
                std::cout << "[TRIAL_ENUM_FAIL n=" << n << " D=" << D << " K=" << K
                          << " seed=" << seed << " -> continue]\n" << std::flush;
                continue;
            }

            // Host sanity verification of all returned witnesses in W_0
            for (const auto& w : W) {
                int wt = w.weight();
                HARD_ASSERT(wt >= 1 && wt < D, "WEIGHT_BUG in W_0");
                for (const auto& h : H) HARD_ASSERT(!w.symp(h), "SYN_BUG in W_0");
            }
            if (use_f4_parent) {
                HARD_ASSERT((W.size() % 3ULL) == 0ULL, "F_4 parent |W_0| % 3 != 0");
            }

            int w0 = (int)W.size();
            bool solved = false;
            int best_q = q_max + 1;
            std::vector<Pauli> added_H;
            int min_rem_report = w0;

            if (w0 == 0 && K >= k_goal) {
                solved = true;
                best_q = 0;
                min_rem_report = 0;
            } else if (mode == "bin" || mode == "f4par_binexp") {
                State init;
                init.LX = LX;
                init.LZ = LZ;
                init.W  = std::move(W);
                std::vector<State> cur_beam;
                cur_beam.push_back(std::move(init));
                State sol_st;

                for (int step = 0; step < q_max && !solved; step++) {
                    for (const auto& st : cur_beam) {
                        int d = 2 * st.K();
                        if (d <= 0) continue;
                        if ((int)st.W.size() <= d + 4) {
                            auto A = build_A(st);
                            Bits u;
                            if (solve_all_ones(A, d, u)) {
                                sol_st = apply_cut(st, u);
                                solved = true;
                                best_q = step + 1;
                                break;
                            }
                        }
                    }
                    if (solved || step == q_max - 1) break;
                    int rem_steps = q_max - step;
                    int rs_now = (rem_steps <= 3) ? restarts * 2 : restarts;
                    int st_now = (rem_steps == 2) ? sub_trials * 4 : ((rem_steps == 3) ? sub_trials : (sub_trials / 4));
                    std::vector<std::pair<int, std::pair<int, Bits>>> cands;
                    for (int bi = 0; bi < (int)cur_beam.size(); bi++) {
                        const auto& st = cur_beam[bi];
                        if (st.K() <= 0) continue;
                        auto A = build_A(st);
                        auto cuts = find_best_cuts_hybrid(A, 2 * st.K(), rs_now, st_now, std::max(2, beam / 2), rng);
                        for (auto& [sv, u] : cuts) cands.push_back({sv, {bi, u}});
                    }
                    std::sort(cands.begin(), cands.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                    std::vector<State> nb;
                    for (size_t ci = 0; ci < cands.size() && (int)nb.size() < beam; ci++) {
                        const State& pst = cur_beam[cands[ci].second.first];
                        State nst = apply_cut(pst, cands[ci].second.second);
                        if (nst.W.empty()) {
                            sol_st = std::move(nst);
                            solved = true;
                            best_q = step + 1;
                            break;
                        }
                        nb.push_back(std::move(nst));
                    }
                    if (!solved) cur_beam = std::move(nb);
                }
                if (solved) {
                    added_H = std::move(sol_st.added_H);
                    min_rem_report = 0;
                } else {
                    min_rem_report = cur_beam.empty() ? -1 : (int)cur_beam[0].W.size();
                }
            } else {
                // mode == "f4_full": even-F_4-weight-preserving F_4-linear expurgation (q4_max = q_max / 2 steps)
                int q4_max = q_max / 2;
                F4State init;
                init.n = n;
                init.E = E4;
                // Deduplicate W_0 into w0 / 3 canonical F_4 orbit representatives
                std::vector<Pauli> canon_orbs;
                canon_orbs.reserve(W.size() / 3ULL);
                for (const auto& w : W) {
                    Pauli cw = canonicalize_f4_orbit(w);
                    if (cw == w) canon_orbs.push_back(w);
                }
                HARD_ASSERT(canon_orbs.size() * 3ULL == W.size(), "f4_full canonical orbit count mismatch");
                init.W_orb.reserve(canon_orbs.size());
                for (const auto& cw : canon_orbs) init.W_orb.push_back(pauli_to_f4vec(n, cw));

                std::vector<F4State> cur_beam;
                cur_beam.push_back(std::move(init));
                F4State sol_st;

                for (int step4 = 0; step4 < q4_max && !solved; step4++) {
                    for (const auto& st : cur_beam) {
                        if (st.K() < 2) continue;
                        if ((int)st.W_orb.size() <= st.K() + 4) {
                            auto A = build_A_f4(st);
                            std::vector<uint8_t> u;
                            if (solve_all_nonzero_f4_even(A, st.K(), rng, u)) {
                                sol_st = apply_cut_f4(st, std::move(u));
                                if (sol_st.W_orb.empty()) {
                                    solved = true;
                                    best_q = 2 * (step4 + 1);
                                    break;
                                }
                            }
                        }
                    }
                    if (solved) break;
                    int rem_steps = q4_max - step4;
                    int rs_now = (rem_steps <= 2) ? restarts * 2 : restarts;
                    int st_now = (rem_steps <= 2) ? sub_trials * 2 : (sub_trials / 2);
                    std::vector<std::pair<int, std::pair<int, std::vector<uint8_t>>>> cands;
                    for (int bi = 0; bi < (int)cur_beam.size(); bi++) {
                        const auto& st = cur_beam[bi];
                        if (st.K() < 2) continue;
                        auto A = build_A_f4(st);
                        auto cuts = find_best_cuts_f4_even(A, st.K(), rs_now, st_now, std::max(2, beam / 2), rng);
                        for (auto& [sv, u] : cuts) cands.push_back({sv, {bi, std::move(u)}});
                    }
                    std::sort(cands.begin(), cands.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                    std::vector<F4State> nb;
                    for (size_t ci = 0; ci < cands.size() && (int)nb.size() < beam; ci++) {
                        const F4State& pst = cur_beam[cands[ci].second.first];
                        F4State nst = apply_cut_f4(pst, cands[ci].second.second);
                        if (nst.W_orb.empty()) {
                            sol_st = std::move(nst);
                            solved = true;
                            best_q = 2 * (step4 + 1);
                            break;
                        }
                        nb.push_back(std::move(nst));
                    }
                    if (!solved) cur_beam = std::move(nb);
                }
                if (solved) {
                    added_H = std::move(sol_st.added_H);
                    min_rem_report = 0;
                } else {
                    min_rem_report = cur_beam.empty() ? -1 : (int)(cur_beam[0].W_orb.size() * 3ULL);
                }
            }

            auto t2 = std::chrono::steady_clock::now();
            double dt_exp = std::chrono::duration<double>(t2 - t1).count();

            if (solved && (K - best_q) >= k_goal) {
                int k_fin = K - best_q;
                std::vector<Pauli> Hfin = H;
                for (const auto& s : added_H) Hfin.push_back(s);
                int r_fin = (int)Hfin.size();
                HARD_ASSERT(r_fin == n - k_fin, "r_fin != n - k_fin");

                // Hard commutativity & full-rank verification on Hfin
                for (int i = 0; i < r_fin; i++) {
                    for (int j = i; j < r_fin; j++) {
                        HARD_ASSERT(!Hfin[i].symp(Hfin[j]), "COMM_BUG on Hfin");
                    }
                }
                PauliRREF fin_rref;
                for (int i = 0; i < r_fin; i++) {
                    HARD_ASSERT(fin_rref.insert(Hfin[i]), "RANK_BUG on Hfin");
                }

                // Check whether Hfin is F_4-linear (mandatory for f4_full!)
                std::vector<Pauli> Hfin_paired;
                bool f4_final = verify_and_pair_f4_code(n, Hfin, Hfin_paired);
                if (mode == "f4_full") {
                    HARD_ASSERT(f4_final, "f4_full produced non-F_4-equivariant Hfin!");
                }

                // Fresh GPU re-certification using an INDEPENDENT uniform scrambler M'
                uint64_t recert_scr_seed = (seed * 0x9E3779B97F4A7C15ULL) ^ 0xD1B54A32D192ED03ULL;
                std::mt19937_64 rec_rng(recert_scr_seed);
                bool recert_use_f4 = (mode == "f4_full" && f4_final && (r_fin & 1) == 0);
                std::cout << "[EXP_SOLVED n=" << n << " k=" << k_fin << " D=" << D
                          << " K=" << K << " q=" << best_q << " |W0|=" << w0
                          << " gpu_s=" << std::fixed << std::setprecision(2) << dt_gpu
                          << " exp_s=" << dt_exp
                          << " -> starting inline recert (f4=" << (recert_use_f4 ? 1 : 0) << ")]\n"
                          << std::flush;
                {
                    std::ostringstream css;
                    css << std::fixed << std::setprecision(3)
                        << "{\"n\":" << n
                        << ",\"k\":" << k_fin
                        << ",\"D\":" << D
                        << ",\"K\":" << K
                        << ",\"q\":" << best_q
                        << ",\"w0\":" << w0
                        << ",\"seed\":" << seed
                        << ",\"gpu_s\":" << dt_gpu
                        << ",\"exp_s\":" << dt_exp
                        << ",\"mode\":\"" << mode << "\""
                        << ",\"f4_final\":" << (f4_final ? "true" : "false")
                        << ",\"H_hex\":[";
                    for (size_t i = 0; i < Hfin.size(); i++) {
                        css << "\"" << to_hex_row(Hfin[i].x, n) << "|" << to_hex_row(Hfin[i].z, n) << "\""
                            << (i + 1 < Hfin.size() ? "," : "");
                    }
                    css << "]}";
                    std::cout << "EXP_CAND_JSON:" << css.str() << "\n" << std::flush;
                }
                if (skip_inline_recert) {
                    std::cout << "[SKIP_INLINE_RECERT n=" << n << " k=" << k_fin << " D=" << D
                              << " K=" << K << " q=" << best_q << " seed=" << seed << "]\n" << std::flush;
                    target_done = true;
                    break;
                }
                const std::vector<Pauli>& H_for_recert = recert_use_f4 ? Hfin_paired : Hfin;

                SynEntry fin_raw[256][4]{}, fin_scr[256][4]{};
                build_raw_syn_from_H(n, H_for_recert, fin_raw);
                std::vector<SynEntry> M_rec, Minv_rec;
                if (recert_use_f4) sample_uniform_glr_f4(r_fin / 2, rec_rng, M_rec, Minv_rec);
                else               sample_uniform_glr_f2(r_fin, rec_rng, M_rec, Minv_rec);
                scramble_syn_table(n, r_fin, M_rec, fin_raw, fin_scr);

                EnumConfig rcfg;
                rcfg.recert_only = true;
                rcfg.f4_skip     = recert_use_f4;
                rcfg.bloom_mib   = bloom_mib;
                std::vector<Pauli> Wchk;
                EnumStats rst{};
                auto tr0 = std::chrono::steady_clock::now();
                bool rec_call_ok = gpu_enumerate_r10(n, r_fin, D, fin_scr, rcfg, Wchk, rst);
                double dt_rec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
                bool recert_ok = rec_call_ok && Wchk.empty();

                if (!recert_ok) {
                    std::cerr << "[RECERT_FAIL n=" << n << " k=" << k_fin << " D=" << D
                              << " mode=" << mode << " seed=" << seed << " -> continue]\n" << std::flush;
                    continue;
                }

                std::cout << "FOUND [[" << n << "," << k_fin << ",>=" << D << "]] goal=" << k_goal
                          << " K=" << K << " q=" << best_q << " |W0|=" << w0
                          << " mode=" << mode << " f4_final=" << (f4_final ? 1 : 0)
                          << " gpu_s=" << std::fixed << std::setprecision(2) << dt_gpu
                          << " stA_s=" << est.stageA_s << " probe_s=" << est.probe_s
                          << " dup_cnt=" << est.stageA_dup_cnt
                          << " exp_s=" << dt_exp << " recert=" << recert_ok
                          << " rec_s=" << dt_rec << " seed=" << seed << "\n" << std::flush;

                std::ostringstream jss;
                jss << std::fixed << std::setprecision(3)
                    << "{\"n\":" << n
                    << ",\"k\":" << k_fin
                    << ",\"D\":" << D
                    << ",\"K\":" << K
                    << ",\"q\":" << best_q
                    << ",\"w0\":" << w0
                    << ",\"seed\":" << seed
                    << ",\"gpu_s\":" << dt_gpu
                    << ",\"exp_s\":" << dt_exp
                    << ",\"rec_s\":" << dt_rec
                    << ",\"vis_chk\":" << est.vis_chk
                    << ",\"gpu_recert_pure\":" << (recert_ok ? "true" : "false")
                    << ",\"mode\":\"" << mode << "\""
                    << ",\"f4_final\":" << (f4_final ? "true" : "false")
                    << ",\"scrambler_seed\":" << recert_scr_seed
                    << ",\"bloom_mib\":" << std::setprecision(2) << bloom_mib
                    << ",\"H_hex\":[";
                for (size_t i = 0; i < Hfin.size(); i++) {
                    jss << "\"" << to_hex_row(Hfin[i].x, n) << "|" << to_hex_row(Hfin[i].z, n) << "\""
                        << (i + 1 < Hfin.size() ? "," : "");
                }
                jss << "]}";
                std::string jstr = jss.str();
                of << jstr << "\n";
                of.flush();
                std::cout << "FOUND_JSON:" << jstr << "\n" << std::flush;
                target_done = true;
            } else {
                std::cout << "MISS n=" << n << " D=" << D << " goal=" << k_goal
                          << " K=" << K << " qmax=" << q_max << " mode=" << mode
                          << " |W0|=" << w0 << " min_rem=" << min_rem_report
                          << " gpu_s=" << std::fixed << std::setprecision(2) << dt_gpu
                          << " stA_s=" << est.stageA_s << " probe_s=" << est.probe_s
                          << " dup_cnt=" << est.stageA_dup_cnt
                          << " exp_s=" << dt_exp << "\n" << std::flush;
            }
        }
    }
    return 0;
}
