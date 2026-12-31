// r10/gpu/cert_indep_r10.cu
// X06 qLDPC Round 10 — Independent Zero-Shared-Code GPU Certifier (Engine #2, Seat 2B)
//
// Strictly isolated clean-room implementation from r10/BOARD_SYNTHESIS.md Section 3.2:
//   1. Uniform full-rank scrambler M_2 in GL_r(F_2) (or GL_{r4}(F_4) when F_4 gates pass),
//      explicitly inverted and verified M_2 * M_2^{-1} == I_r.
//   2. Reversed qubit permutation q' = n - 1 - q (mapped back via q = n - 1 - q' on witness output,
//      and host-verified against the original unreversed H matrix).
//   3. Exact uint64_t suffix compression (low p bits prefix, guarded p == 0 shifts, p >= 1 for r > 64,
//      r - p <= 64 for D=11/Stage A sort, r - p <= 56 for 8-bit-packed Stage B S_5, plus Key128 fallback).
//   4. D in {8, 9, 10}: exact ball / canonical split MITM certifiers with conservation checks.
//   5. D = 11 (b = 5): L2 + R3 exact bucket emission (0 <= i0 < i1 <= n-4, 2 <= i2 < i3 < i4 <= n-1,
//      join i1 < i2; L2 sorted by i1 ASC) + CUB DeviceRadixSort::SortKeys + adjacent duplicate count.
//   6. D = 12: Stage A (b = 5 L2+R3+CUB) + Stage B (reversed S_5 + L3 + R3 with Two-Level S_5
//      deduplicating keeping min(j4), 3.0 MiB L2 8-way FP32 Sector Hash Table with SplitMix64,
//      fp==0 -> 1 remap, linear sector probing on overflow, load <= 0.80 & insert_failures == 0,
//      TILE_SZ = 256 SMEM tiling with __ldcs / __ldg / __stcs, and full r-bit exact verification).
//   7. Mandatory F_4 equivariance hard gates (--allow-f4 / --f4-skip) + conservation assertions.
//   8. Chunked GPU witness extractor (find_witness_gpu, --wit-budget-s, --only-witness) + --selftest (T1..T8).

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

// ============================================================================
// Error & Hard-Assertion Macros (never compiled out under -DNDEBUG)
// ============================================================================

#define HARD_ASSERT(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[CERT_INDEP_R10 FATAL] %s:%d: %s (cond: %s)\n",   \
                         __FILE__, __LINE__, (msg), #cond);                         \
            std::fflush(stderr);                                                    \
            std::exit(2);                                                           \
        }                                                                           \
    } while (0)

#define CUDA_OK(call)                                                               \
    do {                                                                            \
        cudaError_t err__ = (call);                                                 \
        if (err__ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "[CERT_INDEP_R10 CUDA ERROR] %s:%d: %s (%s)\n",    \
                         __FILE__, __LINE__, cudaGetErrorString(err__), #call);     \
            std::fflush(stderr);                                                    \
            std::exit(3);                                                           \
        }                                                                           \
    } while (0)

#define CUDA_KERNEL_OK()                                                            \
    do {                                                                            \
        cudaError_t err__ = cudaGetLastError();                                     \
        if (err__ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "[CERT_INDEP_R10 KERNEL ERROR] %s:%d: %s\n",       \
                         __FILE__, __LINE__, cudaGetErrorString(err__));            \
            std::fflush(stderr);                                                    \
            std::exit(3);                                                           \
        }                                                                           \
    } while (0)

// ============================================================================
// Core Syndrome, Key128, Prefix/Suffix & F_4 Primitives
// ============================================================================

// Pauli index convention used throughout cert_indep_r10:
//   0 -> 'I' : (x=0, z=0) <-> 0 in F_4
//   1 -> 'X' : (x=1, z=0) <-> 1 in F_4
//   2 -> 'Y' : (x=1, z=1) <-> 1 + omega = omega^2 in F_4  [s_4(Y) = omega * s_4(X)]
//   3 -> 'Z' : (x=0, z=1) <-> omega in F_4                [s_4(Z) = omega^2 * s_4(X) = s_4(X) ^ s_4(Y)]
static constexpr char PAULI_CHARS[4] = {'I', 'X', 'Y', 'Z'};

struct SynEntry {
    uint64_t lo;
    uint64_t hi;
};

__host__ __device__ __forceinline__ SynEntry syn_zero() {
    return SynEntry{0ULL, 0ULL};
}

__host__ __device__ __forceinline__ SynEntry syn_xor(const SynEntry& a, const SynEntry& b) {
    return SynEntry{a.lo ^ b.lo, a.hi ^ b.hi};
}

__host__ __device__ __forceinline__ bool syn_eq(const SynEntry& a, const SynEntry& b) {
    return a.lo == b.lo && a.hi == b.hi;
}

__host__ __device__ __forceinline__ bool syn_is_zero(const SynEntry& a) {
    return (a.lo | a.hi) == 0ULL;
}

struct Key128 {
    uint64_t lo;
    uint64_t hi;

    __host__ __device__ __forceinline__ bool operator==(const Key128& o) const {
        return lo == o.lo && hi == o.hi;
    }
    __host__ __device__ __forceinline__ bool operator!=(const Key128& o) const {
        return lo != o.lo || hi != o.hi;
    }
    __host__ __device__ __forceinline__ bool operator<(const Key128& o) const {
        return (hi < o.hi) || (hi == o.hi && lo < o.lo);
    }
    __host__ __device__ __forceinline__ Key128 operator^(const Key128& o) const {
        return Key128{lo ^ o.lo, hi ^ o.hi};
    }
};

__host__ __device__ __forceinline__ bool key_is_zero(uint64_t k) {
    return k == 0ULL;
}

__host__ __device__ __forceinline__ bool key_is_zero(const Key128& k) {
    return (k.lo | k.hi) == 0ULL;
}

__host__ __device__ __forceinline__ uint32_t extract_pref(const SynEntry& s, int p) {
    if (p == 0) return 0u;
    return static_cast<uint32_t>(s.lo & ((1ULL << p) - 1ULL));
}

__host__ __device__ __forceinline__ uint64_t extract_suff64(const SynEntry& s, int p) {
    if (p == 0) return s.lo;
    return (s.lo >> p) | (s.hi << (64 - p));
}

__host__ __device__ __forceinline__ Key128 extract_suff128(const SynEntry& s, int p) {
    if (p == 0) return Key128{s.lo, s.hi};
    return Key128{(s.lo >> p) | (s.hi << (64 - p)), s.hi >> p};
}

template <typename KeyT>
__host__ __device__ __forceinline__ KeyT extract_suff_t(const SynEntry& s, int p);

template <>
__host__ __device__ __forceinline__ uint64_t extract_suff_t<uint64_t>(const SynEntry& s, int p) {
    return extract_suff64(s, p);
}

template <>
__host__ __device__ __forceinline__ Key128 extract_suff_t<Key128>(const SynEntry& s, int p) {
    return extract_suff128(s, p);
}

// Multiply 32 packed F_4 elements (2 bits each: bit 2k = a, bit 2k+1 = b for a + b*omega)
// by omega: omega * (a + b*omega) = b + (a ^ b)*omega -> (a', b') = (b, a ^ b).
__host__ __device__ __forceinline__ uint64_t omega_mul64(uint64_t w) {
    uint64_t even_a = w & 0x5555555555555555ULL;
    uint64_t odd_b  = w & 0xAAAAAAAAAAAAAAAAULL;
    uint64_t new_a  = (odd_b >> 1);
    uint64_t new_b  = (even_a << 1) ^ odd_b;
    return new_a | new_b;
}

__host__ __device__ __forceinline__ SynEntry omega_mul_syn(const SynEntry& s) {
    return SynEntry{omega_mul64(s.lo), omega_mul64(s.hi)};
}

// Canonical F_4 prefix representative: bk == 0 OR highest nonzero 2-bit digit equals 0b01 (== 1u).
// Requires p % 2 == 0.
__host__ __device__ __forceinline__ bool is_f4_canonical_pref(uint32_t bk, int p) {
    if (bk == 0u) return true;
    for (int sh = p - 2; sh >= 0; sh -= 2) {
        uint32_t d = (bk >> sh) & 3u;
        if (d != 0u) return d == 1u;
    }
    return true;
}

// Parameter validation guards (explicitly tested in T2 and T7, and enforced in production)
static inline bool validate_stageA_u64_params(int r, int p) {
    if (r < 1 || r > 128) return false;
    if (p < 0 || p > 26) return false;
    if (r > 64 && p < 1) return false;
    if (r - p > 64) return false;
    return true;
}

static inline bool validate_packed_s5_params(int r, int p) {
    if (r < 1 || r > 128) return false;
    if (p < 0 || p > 26) return false;
    if (r > 64 && p < 1) return false;
    if (r - p > 56) return false;
    return true;
}

static inline bool validate_f4_p_host(int p) {
    return (p >= 0) && ((p % 2) == 0);
}

// Exact binomial coefficient C(n, k) in uint64_t (overflow-safe for n <= 255, k <= 12)
static uint64_t comb_u64(int n, int k) {
    if (k < 0 || n < k) return 0ULL;
    if (k == 0 || k == n) return 1ULL;
    if (k > n - k) k = n - k;
    unsigned __int128 res = 1;
    for (int i = 1; i <= k; ++i) {
        res = (res * static_cast<unsigned __int128>(n - k + i)) / static_cast<unsigned __int128>(i);
    }
    HARD_ASSERT(res <= static_cast<unsigned __int128>(~0ULL), "comb_u64 overflow");
    return static_cast<uint64_t>(res);
}

// ============================================================================
// SplitMix64 (Device + Host) & Analytic Inverse (Host, for T6 fp32==0 test)
// ============================================================================

__host__ __device__ __forceinline__ uint64_t splitmix64_stateless(uint64_t x) {
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t inv_xor_rshift(uint64_t y, int shift) {
    uint64_t x = y;
    for (int s = shift; s < 64; s <<= 1) {
        x ^= (x >> s);
    }
    return x;
}

static inline uint64_t inv_splitmix64_host(uint64_t h) {
    uint64_t z = inv_xor_rshift(h, 31);
    z *= 0x319642b2d24d8ec3ULL; // inverse of 0x94d049bb133111eb mod 2^64
    z = inv_xor_rshift(z, 27);
    z *= 0x96de1b173f119089ULL; // inverse of 0xbf58476d1ce4e5b9 mod 2^64
    z = inv_xor_rshift(z, 30);
    return z - 0x9e3779b97f4a7c15ULL;
}

// Independent Host PRNG (xoshiro256** seeded via SplitMix64)
struct Rng64 {
    uint64_t s[4];

    explicit Rng64(uint64_t seed = 0x2b10c0de9a7f35d1ULL) {
        uint64_t cur = seed;
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64_stateless(cur);
            cur += 0x9e3779b97f4a7c15ULL;
        }
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    uint32_t next_u32(uint32_t bound) {
        HARD_ASSERT(bound > 0u, "Rng64 bound == 0");
        return static_cast<uint32_t>(next_u64() % static_cast<uint64_t>(bound));
    }
};

// ============================================================================
// Host Symplectic Bitsets (n <= 255), GF(2) RREF, Code Parser & F_4 Gates
// ============================================================================

struct Bits256 {
    uint64_t w[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    inline int get(int bit) const {
        return static_cast<int>((w[bit >> 6] >> (bit & 63)) & 1ULL);
    }
    inline void set(int bit, int val = 1) {
        uint64_t mask = 1ULL << (bit & 63);
        if (val) w[bit >> 6] |= mask;
        else w[bit >> 6] &= ~mask;
    }
    inline void flip(int bit) {
        w[bit >> 6] ^= (1ULL << (bit & 63));
    }
    inline Bits256 operator^(const Bits256& o) const {
        Bits256 r;
        for (int i = 0; i < 4; ++i) r.w[i] = w[i] ^ o.w[i];
        return r;
    }
    inline Bits256& operator^=(const Bits256& o) {
        for (int i = 0; i < 4; ++i) w[i] ^= o.w[i];
        return *this;
    }
    inline bool is_zero() const {
        return (w[0] | w[1] | w[2] | w[3]) == 0ULL;
    }
    inline bool operator==(const Bits256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
};

struct SympRow {
    Bits256 x;
    Bits256 z;

    inline SympRow operator^(const SympRow& o) const {
        return SympRow{x ^ o.x, z ^ o.z};
    }
    inline SympRow& operator^=(const SympRow& o) {
        x ^= o.x;
        z ^= o.z;
        return *this;
    }
    inline bool is_zero() const {
        return x.is_zero() && z.is_zero();
    }
    inline bool operator==(const SympRow& o) const {
        return x == o.x && z == o.z;
    }
    inline int get_col(int col, int n) const {
        return (col < n) ? x.get(col) : z.get(col - n);
    }
};

static inline int symp_inner(const SympRow& a, const SympRow& b) {
    uint64_t acc = 0ULL;
    for (int i = 0; i < 4; ++i) {
        acc ^= (a.x.w[i] & b.z.w[i]) ^ (a.z.w[i] & b.x.w[i]);
    }
    return __builtin_popcountll(acc) & 1;
}

static inline int symp_weight(const SympRow& a, int n) {
    int wt = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t mask = ~0ULL;
        int lo_q = i * 64;
        if (lo_q >= n) break;
        if (lo_q + 64 > n) mask = (1ULL << (n - lo_q)) - 1ULL;
        wt += __builtin_popcountll((a.x.w[i] | a.z.w[i]) & mask);
    }
    return wt;
}

// Componentwise multiplication by omega on u_q = x_q + z_q * omega:
// omega * (x_q + z_q * omega) = z_q + (x_q ^ z_q) * omega -> (x'_q, z'_q) = (z_q, x_q ^ z_q).
static inline SympRow omega_mul_row(const SympRow& r) {
    SympRow out;
    out.x = r.z;
    out.z = r.x ^ r.z;
    return out;
}

struct RrefBasisSymp {
    int n = 0;
    std::vector<int> piv_col;
    std::vector<SympRow> basis;

    explicit RrefBasisSymp(int n_qubits = 0) : n(n_qubits) {}

    bool contains(SympRow v) const {
        for (size_t i = 0; i < basis.size(); ++i) {
            if (v.get_col(piv_col[i], n)) {
                v ^= basis[i];
            }
        }
        return v.is_zero();
    }

    bool insert(SympRow v) {
        for (size_t i = 0; i < basis.size(); ++i) {
            if (v.get_col(piv_col[i], n)) {
                v ^= basis[i];
            }
        }
        if (v.is_zero()) return false;
        int p = -1;
        for (int c = 0; c < 2 * n; ++c) {
            if (v.get_col(c, n)) {
                p = c;
                break;
            }
        }
        HARD_ASSERT(p >= 0, "RrefBasisSymp internal pivot error");
        for (size_t i = 0; i < basis.size(); ++i) {
            if (basis[i].get_col(p, n)) {
                basis[i] ^= v;
            }
        }
        auto it = std::lower_bound(piv_col.begin(), piv_col.end(), p);
        size_t pos = static_cast<size_t>(it - piv_col.begin());
        piv_col.insert(piv_col.begin() + pos, p);
        basis.insert(basis.begin() + pos, v);
        return true;
    }

    int rank() const {
        return static_cast<int>(basis.size());
    }
};

struct Code {
    int n = 0;
    int k = 0;
    int r = 0;
    std::vector<SympRow> H_orig;     // all rows from input file (unreversed)
    std::vector<SympRow> H_ind;      // r independent rows (unreversed)
    std::vector<SympRow> H_rev;      // r independent rows in reversed q' = n - 1 - q order
    RrefBasisSymp H_orig_rref;       // RREF basis of H_orig (unreversed)
};

static SympRow reverse_symp_row(const SympRow& row, int n) {
    SympRow rev;
    for (int qp = 0; qp < n; ++qp) {
        int q = n - 1 - qp;
        if (row.x.get(q)) rev.x.set(qp, 1);
        if (row.z.get(q)) rev.z.set(qp, 1);
    }
    return rev;
}

static Code finalize_code_from_rows(int n, const std::vector<SympRow>& rows) {
    HARD_ASSERT(n >= 5 && n <= 255, "Code length n must be in [5, 255]");
    HARD_ASSERT(!rows.empty(), "Stabilizer matrix has zero rows");

    for (size_t i = 0; i < rows.size(); ++i) {
        for (size_t j = i + 1; j < rows.size(); ++j) {
            HARD_ASSERT(symp_inner(rows[i], rows[j]) == 0,
                        "Input stabilizer generators do not mutually commute!");
        }
    }

    Code c;
    c.n = n;
    c.H_orig = rows;
    c.H_orig_rref = RrefBasisSymp(n);
    for (const auto& r : rows) {
        if (c.H_orig_rref.insert(r)) {
            c.H_ind.push_back(r);
        }
    }
    c.r = c.H_orig_rref.rank();
    HARD_ASSERT(c.r >= 1 && c.r <= 128, "Code rank r must be in [1, 128]");
    HARD_ASSERT(c.r <= c.n, "Self-orthogonal stabilizer rank r cannot exceed n");
    c.k = c.n - c.r;

    c.H_rev.reserve(c.r);
    for (const auto& r : c.H_ind) {
        c.H_rev.push_back(reverse_symp_row(r, c.n));
    }
    return c;
}

static std::string trim_line_comments(const std::string& raw) {
    std::string s = raw;
    size_t p1 = s.find('#');
    if (p1 != std::string::npos) s.resize(p1);
    size_t p2 = s.find("//");
    if (p2 != std::string::npos) s.resize(p2);
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

// Universal stabilizer text loader: supports Pauli strings (IXYZ/.), [X | Z] binary rows,
// 2n binary symplectic rows, and HX / HZ CSS blocks.
static Code load_code_file(const std::string& path) {
    std::ifstream inf(path);
    HARD_ASSERT(inf.is_open(), ("Failed to open stabilizer file: " + path).c_str());

    std::vector<std::string> lines;
    std::string raw;
    while (std::getline(inf, raw)) {
        std::string s = trim_line_comments(raw);
        if (!s.empty()) lines.push_back(s);
    }
    HARD_ASSERT(!lines.empty(), ("Empty stabilizer file: " + path).c_str());

    // Check for CSS HX / HZ sections first
    bool has_css_headers = false;
    for (const auto& s : lines) {
        if (s == "HX" || s == "HX:" || s == "H_X" || s == "H_X:" ||
            s == "HZ" || s == "HZ:" || s == "H_Z" || s == "H_Z:") {
            has_css_headers = true;
            break;
        }
    }
    if (has_css_headers) {
        int mode = 0; // 1 = HX, 2 = HZ
        int n = -1;
        std::vector<SympRow> rows;
        for (const auto& s : lines) {
            if (s == "HX" || s == "HX:" || s == "H_X" || s == "H_X:") { mode = 1; continue; }
            if (s == "HZ" || s == "HZ:" || s == "H_Z" || s == "H_Z:") { mode = 2; continue; }
            if (mode == 0) continue;
            std::string bits;
            for (char ch : s) {
                if (ch == '0' || ch == '1') bits.push_back(ch);
            }
            if (bits.empty()) continue;
            if (n < 0) n = static_cast<int>(bits.size());
            HARD_ASSERT(static_cast<int>(bits.size()) == n, "Inconsistent CSS row length");
            SympRow row;
            for (int q = 0; q < n; ++q) {
                if (bits[q] == '1') {
                    if (mode == 1) row.x.set(q, 1);
                    else row.z.set(q, 1);
                }
            }
            rows.push_back(row);
        }
        return finalize_code_from_rows(n, rows);
    }

    std::vector<SympRow> pauli_rows;
    int pauli_n = -1;

    struct BinPair { std::string left, right; bool has_pipe; };
    std::vector<BinPair> bin_rows;

    for (const auto& s : lines) {
        // Strip optional brackets, commas, leading +/- sign
        std::string t;
        for (size_t i = 0; i < s.size(); ++i) {
            char ch = s[i];
            if ((i == 0) && (ch == '+' || ch == '-')) continue;
            if (ch == '[' || ch == ']' || ch == ',') continue;
            t.push_back(ch);
        }

        // Check if pipe-separated binary [X | Z]
        size_t pipe_pos = t.find('|');
        if (pipe_pos != std::string::npos) {
            std::string lb, rb;
            bool ok = true;
            for (size_t i = 0; i < pipe_pos; ++i) {
                char c = t[i];
                if (c == '0' || c == '1') lb.push_back(c);
                else if (c != ' ' && c != '\t') ok = false;
            }
            for (size_t i = pipe_pos + 1; i < t.size(); ++i) {
                char c = t[i];
                if (c == '0' || c == '1') rb.push_back(c);
                else if (c != ' ' && c != '\t') ok = false;
            }
            if (ok && !lb.empty() && lb.size() == rb.size()) {
                bin_rows.push_back(BinPair{lb, rb, true});
                continue;
            }
        }

        // Compact non-whitespace characters
        std::string compact;
        for (char c : t) {
            if (c != ' ' && c != '\t') compact.push_back(c);
        }
        if (compact.empty()) continue;

        bool all_pauli = (compact.size() >= 5);
        for (char c : compact) {
            if (c != 'I' && c != 'X' && c != 'Y' && c != 'Z' &&
                c != 'i' && c != 'x' && c != 'y' && c != 'z' && c != '.') {
                all_pauli = false;
                break;
            }
        }
        if (all_pauli) {
            int cur_n = static_cast<int>(compact.size());
            if (pauli_n < 0) pauli_n = cur_n;
            HARD_ASSERT(cur_n == pauli_n, "Inconsistent Pauli string length in stabilizer file");
            SympRow row;
            for (int q = 0; q < cur_n; ++q) {
                char c = compact[q];
                if (c == 'X' || c == 'x') {
                    row.x.set(q, 1);
                } else if (c == 'Z' || c == 'z') {
                    row.z.set(q, 1);
                } else if (c == 'Y' || c == 'y') {
                    row.x.set(q, 1);
                    row.z.set(q, 1);
                }
            }
            pauli_rows.push_back(row);
            continue;
        }

        bool all_bin = (compact.size() >= 10) && ((compact.size() % 2) == 0);
        for (char c : compact) {
            if (c != '0' && c != '1') {
                all_bin = false;
                break;
            }
        }
        if (all_bin) {
            size_t half = compact.size() / 2;
            bin_rows.push_back(BinPair{compact.substr(0, half), compact.substr(half), false});
            continue;
        }
        // Otherwise treat as metadata header line (e.g., "147 89 11" or "n=147 k=89") and skip.
    }

    if (!pauli_rows.empty()) {
        return finalize_code_from_rows(pauli_n, pauli_rows);
    }

    HARD_ASSERT(!bin_rows.empty(), ("No valid stabilizer rows parsed from: " + path).c_str());
    int n = static_cast<int>(bin_rows[0].left.size());
    std::vector<SympRow> xz_rows;
    xz_rows.reserve(bin_rows.size());
    for (const auto& bp : bin_rows) {
        HARD_ASSERT(static_cast<int>(bp.left.size()) == n && static_cast<int>(bp.right.size()) == n,
                    "Inconsistent binary row length in stabilizer file");
        SympRow row;
        for (int q = 0; q < n; ++q) {
            if (bp.left[q] == '1') row.x.set(q, 1);
            if (bp.right[q] == '1') row.z.set(q, 1);
        }
        xz_rows.push_back(row);
    }
    if (!bin_rows[0].has_pipe) {
        bool xz_comm = true;
        for (size_t i = 0; i < xz_rows.size() && xz_comm; ++i) {
            for (size_t j = i + 1; j < xz_rows.size(); ++j) {
                if (symp_inner(xz_rows[i], xz_rows[j]) != 0) { xz_comm = false; break; }
            }
        }
        if (!xz_comm) {
            std::vector<SympRow> il_rows;
            il_rows.reserve(bin_rows.size());
            for (const auto& bp : bin_rows) {
                std::string full = bp.left + bp.right;
                SympRow row;
                for (int q = 0; q < n; ++q) {
                    if (full[2 * q] == '1') row.x.set(q, 1);
                    if (full[2 * q + 1] == '1') row.z.set(q, 1);
                }
                il_rows.push_back(row);
            }
            return finalize_code_from_rows(n, il_rows);
        }
    }
    return finalize_code_from_rows(n, xz_rows);
}

// Host witness verifier on ORIGINAL UNREVERSED H_orig:
//   1. Exact weight == D
//   2. Symplectic commutation with ALL rows of H_orig
//   3. Non-membership in GF(2) rowspace of H_orig
static bool verify_witness_host(const Code& c, int D, const std::string& wit) {
    if (static_cast<int>(wit.size()) != c.n) return false;
    SympRow w;
    int wt = 0;
    for (int q = 0; q < c.n; ++q) {
        char ch = wit[q];
        if (ch == 'I') {
            continue;
        } else if (ch == 'X') {
            w.x.set(q, 1);
            ++wt;
        } else if (ch == 'Y') {
            w.x.set(q, 1);
            w.z.set(q, 1);
            ++wt;
        } else if (ch == 'Z') {
            w.z.set(q, 1);
            ++wt;
        } else {
            return false;
        }
    }
    if (wt != D) return false;
    for (const auto& h : c.H_orig) {
        if (symp_inner(w, h) != 0) return false;
    }
    if (c.H_orig_rref.contains(w)) return false;
    return true;
}

// Host F_4 equivariance gate #1 & #2:
//   - Requires r % 2 == 0
//   - Requires omega * H_i in rs_{F_2}(H) for ALL i in [0..r-1]
//   - Explicitly constructs paired basis H_paired of length r = 2*r4 where H_{2t+1} = omega * H_{2t}.
static bool validate_f4_code_host(const std::vector<SympRow>& H_rows,
                                  int n,
                                  int r,
                                  std::vector<SympRow>* out_paired = nullptr) {
    if (r < 2 || (r % 2) != 0) return false;
    if (static_cast<int>(H_rows.size()) != r) return false;

    RrefBasisSymp full_rref(n);
    for (const auto& h : H_rows) {
        if (!full_rref.insert(h)) return false; // H_rows must be full-rank r
    }
    for (const auto& h : H_rows) {
        SympRow hom = omega_mul_row(h);
        if (!full_rref.contains(hom)) return false;
    }

    // Build paired basis (H_{2t}, H_{2t+1} = omega * H_{2t})
    RrefBasisSymp pair_rref(n);
    std::vector<SympRow> paired;
    paired.reserve(r);
    for (const auto& h : H_rows) {
        if (!pair_rref.contains(h)) {
            SympRow hom = omega_mul_row(h);
            if (!pair_rref.insert(h)) return false;
            if (!pair_rref.insert(hom)) return false;
            paired.push_back(h);
            paired.push_back(hom);
        }
    }
    if (static_cast<int>(paired.size()) != r || pair_rref.rank() != r) return false;
    if (out_paired) *out_paired = std::move(paired);
    return true;
}

// Host F_4 equivariance gate #3 (checked AFTER applying scrambler M_2 to H_paired):
//   - d_syn[q][2] == omega_mul(d_syn[q][1]) AND d_syn[q][3] == d_syn[q][1] ^ d_syn[q][2] for ALL q.
static bool validate_f4_dsyn_host(const SynEntry h_syn[256][4], int n) {
    for (int q = 0; q < n; ++q) {
        if (!syn_is_zero(h_syn[q][0])) return false;
        SynEntry exp2 = omega_mul_syn(h_syn[q][1]);
        SynEntry exp3 = syn_xor(h_syn[q][1], h_syn[q][2]);
        if (!syn_eq(h_syn[q][2], exp2)) return false;
        if (!syn_eq(h_syn[q][3], exp3)) return false;
    }
    return true;
}

// ============================================================================
// Independent Uniform Scramblers M_2 in GL_r(F_2) and GL_{r4}(F_4)
// ============================================================================

struct Bits128 {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    inline int get(int b) const {
        return (b < 64) ? static_cast<int>((lo >> b) & 1ULL)
                        : static_cast<int>((hi >> (b - 64)) & 1ULL);
    }
    inline void set(int b, int v = 1) {
        if (b < 64) {
            if (v) lo |= (1ULL << b);
            else lo &= ~(1ULL << b);
        } else {
            if (v) hi |= (1ULL << (b - 64));
            else hi &= ~(1ULL << (b - 64));
        }
    }
    inline Bits128 operator^(const Bits128& o) const {
        return Bits128{lo ^ o.lo, hi ^ o.hi};
    }
    inline Bits128& operator^=(const Bits128& o) {
        lo ^= o.lo;
        hi ^= o.hi;
        return *this;
    }
    inline bool is_zero() const {
        return (lo | hi) == 0ULL;
    }
    inline int dot_f2(const Bits128& o) const {
        return (__builtin_popcountll(lo & o.lo) + __builtin_popcountll(hi & o.hi)) & 1;
    }
};

struct MatF2 {
    int r = 0;
    std::vector<Bits128> row;

    explicit MatF2(int dim = 0) : r(dim), row(dim) {}

    static MatF2 identity(int dim) {
        MatF2 I(dim);
        for (int i = 0; i < dim; ++i) I.row[i].set(i, 1);
        return I;
    }

    bool operator==(const MatF2& o) const {
        if (r != o.r) return false;
        for (int i = 0; i < r; ++i) {
            if (row[i].lo != o.row[i].lo || row[i].hi != o.row[i].hi) return false;
        }
        return true;
    }
};

static MatF2 mul_mat_f2(const MatF2& A, const MatF2& B) {
    HARD_ASSERT(A.r == B.r, "mul_mat_f2 dimension mismatch");
    int r = A.r;
    MatF2 BT(r);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            if (B.row[i].get(j)) BT.row[j].set(i, 1);
        }
    }
    MatF2 C(r);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            if (A.row[i].dot_f2(BT.row[j])) C.row[i].set(j, 1);
        }
    }
    return C;
}

static bool invert_mat_f2(const MatF2& M, MatF2& M_inv) {
    int r = M.r;
    MatF2 A = M;
    M_inv = MatF2::identity(r);
    for (int col = 0; col < r; ++col) {
        int piv = -1;
        for (int i = col; i < r; ++i) {
            if (A.row[i].get(col)) { piv = i; break; }
        }
        if (piv < 0) return false;
        if (piv != col) {
            std::swap(A.row[piv], A.row[col]);
            std::swap(M_inv.row[piv], M_inv.row[col]);
        }
        for (int i = 0; i < r; ++i) {
            if (i != col && A.row[i].get(col)) {
                A.row[i] ^= A.row[col];
                M_inv.row[i] ^= M_inv.row[col];
            }
        }
    }
    return true;
}

// Uniformly sample M in GL_r(F_2) by drawing uniform rows in F_2^r and rejecting dependent rows.
// Explicitly computes M_inv and asserts M * M_inv == I_r and M_inv * M == I_r.
static void sample_uniform_glr_f2(int r, Rng64& rng, MatF2& M, MatF2& M_inv) {
    HARD_ASSERT(r >= 1 && r <= 128, "sample_uniform_glr_f2 r out of range");
    M = MatF2(r);
    std::vector<Bits128> basis;
    std::vector<int> pivs;
    basis.reserve(r);
    pivs.reserve(r);

    uint64_t lo_mask = (r >= 64) ? ~0ULL : ((1ULL << r) - 1ULL);
    uint64_t hi_mask = (r <= 64) ? 0ULL : ((r == 128) ? ~0ULL : ((1ULL << (r - 64)) - 1ULL));

    for (int i = 0; i < r; ++i) {
        while (true) {
            Bits128 raw{rng.next_u64() & lo_mask, (r > 64) ? (rng.next_u64() & hi_mask) : 0ULL};
            Bits128 red = raw;
            for (size_t k = 0; k < basis.size(); ++k) {
                if (red.get(pivs[k])) red ^= basis[k];
            }
            if (red.is_zero()) continue;
            int p = -1;
            for (int c = 0; c < r; ++c) {
                if (red.get(c)) { p = c; break; }
            }
            HARD_ASSERT(p >= 0, "GL_r(F_2) pivot failure");
            for (size_t k = 0; k < basis.size(); ++k) {
                if (basis[k].get(p)) basis[k] ^= red;
            }
            basis.push_back(red);
            pivs.push_back(p);
            M.row[i] = raw;
            break;
        }
    }

    bool ok = invert_mat_f2(M, M_inv);
    HARD_ASSERT(ok, "Uniform GL_r(F_2) matrix failed inversion");
    MatF2 I = MatF2::identity(r);
    HARD_ASSERT(mul_mat_f2(M, M_inv) == I, "M * M_inv != I_r in GL_r(F_2)");
    HARD_ASSERT(mul_mat_f2(M_inv, M) == I, "M_inv * M != I_r in GL_r(F_2)");
}

// F_4 = {0, 1, 2=omega, 3=omega^2=1+omega} arithmetic tables
static constexpr uint8_t F4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};
static constexpr uint8_t F4_INV[4] = {0, 1, 3, 2};

// Uniformly sample M4 in GL_{r4}(F_4), invert over F_4, assert M4 * M4_inv == I_{r4},
// expand to 2*r4 x 2*r4 binary M_bin, M_bin_inv, and assert M_bin * M_bin_inv == I_{2*r4}.
static void sample_uniform_glr_f4(int r4, Rng64& rng, MatF2& M_bin, MatF2& M_bin_inv) {
    HARD_ASSERT(r4 >= 1 && r4 <= 64, "sample_uniform_glr_f4 r4 out of range");
    std::vector<std::vector<uint8_t>> M4(r4, std::vector<uint8_t>(r4, 0));
    std::vector<std::vector<uint8_t>> basis;
    std::vector<int> pivs;

    for (int i = 0; i < r4; ++i) {
        while (true) {
            std::vector<uint8_t> raw(r4);
            uint64_t rnd = 0ULL;
            for (int j = 0; j < r4; ++j) {
                if ((j & 31) == 0) rnd = rng.next_u64();
                raw[j] = static_cast<uint8_t>((rnd >> (2 * (j & 31))) & 3ULL);
            }
            std::vector<uint8_t> red = raw;
            for (size_t k = 0; k < basis.size(); ++k) {
                uint8_t f = red[pivs[k]];
                if (f != 0) {
                    for (int c = 0; c < r4; ++c) red[c] ^= F4_MUL[f][basis[k][c]];
                }
            }
            int p = -1;
            for (int c = 0; c < r4; ++c) {
                if (red[c] != 0) { p = c; break; }
            }
            if (p < 0) continue; // linearly dependent over F_4
            uint8_t inv_p = F4_INV[red[p]];
            for (int c = 0; c < r4; ++c) red[c] = F4_MUL[inv_p][red[c]];
            for (size_t k = 0; k < basis.size(); ++k) {
                uint8_t f = basis[k][p];
                if (f != 0) {
                    for (int c = 0; c < r4; ++c) basis[k][c] ^= F4_MUL[f][red[c]];
                }
            }
            basis.push_back(red);
            pivs.push_back(p);
            M4[i] = raw;
            break;
        }
    }

    // Invert M4 over F_4 via Gauss-Jordan
    std::vector<std::vector<uint8_t>> A = M4;
    std::vector<std::vector<uint8_t>> Inv4(r4, std::vector<uint8_t>(r4, 0));
    for (int i = 0; i < r4; ++i) Inv4[i][i] = 1;

    for (int col = 0; col < r4; ++col) {
        int piv = -1;
        for (int i = col; i < r4; ++i) {
            if (A[i][col] != 0) { piv = i; break; }
        }
        HARD_ASSERT(piv >= 0, "GL_{r4}(F_4) inversion failed");
        if (piv != col) {
            std::swap(A[piv], A[col]);
            std::swap(Inv4[piv], Inv4[col]);
        }
        uint8_t inv_d = F4_INV[A[col][col]];
        for (int c = 0; c < r4; ++c) {
            A[col][c] = F4_MUL[inv_d][A[col][c]];
            Inv4[col][c] = F4_MUL[inv_d][Inv4[col][c]];
        }
        for (int i = 0; i < r4; ++i) {
            if (i != col && A[i][col] != 0) {
                uint8_t f = A[i][col];
                for (int c = 0; c < r4; ++c) {
                    A[i][c] ^= F4_MUL[f][A[col][c]];
                    Inv4[i][c] ^= F4_MUL[f][Inv4[col][c]];
                }
            }
        }
    }

    // Assert M4 * Inv4 == I_{r4} over F_4
    for (int i = 0; i < r4; ++i) {
        for (int j = 0; j < r4; ++j) {
            uint8_t acc = 0;
            for (int k = 0; k < r4; ++k) acc ^= F4_MUL[M4[i][k]][Inv4[k][j]];
            HARD_ASSERT(acc == ((i == j) ? 1 : 0), "M4 * M4_inv != I_{r4} over F_4");
        }
    }

    // Expand F_4 entry m acting on [a; b] (alpha = a + b*omega):
    //   0 -> [[0,0],[0,0]], 1 -> [[1,0],[0,1]], 2(omega) -> [[0,1],[1,1]], 3(1+omega) -> [[1,1],[1,0]]
    auto expand_f4_to_f2 = [&](const std::vector<std::vector<uint8_t>>& S) {
        MatF2 B(2 * r4);
        for (int i = 0; i < r4; ++i) {
            for (int j = 0; j < r4; ++j) {
                uint8_t m = S[i][j];
                if (m == 1) {
                    B.row[2 * i].set(2 * j, 1);
                    B.row[2 * i + 1].set(2 * j + 1, 1);
                } else if (m == 2) {
                    B.row[2 * i].set(2 * j + 1, 1);
                    B.row[2 * i + 1].set(2 * j, 1);
                    B.row[2 * i + 1].set(2 * j + 1, 1);
                } else if (m == 3) {
                    B.row[2 * i].set(2 * j, 1);
                    B.row[2 * i].set(2 * j + 1, 1);
                    B.row[2 * i + 1].set(2 * j, 1);
                }
            }
        }
        return B;
    };

    M_bin = expand_f4_to_f2(M4);
    M_bin_inv = expand_f4_to_f2(Inv4);
    MatF2 I2 = MatF2::identity(2 * r4);
    HARD_ASSERT(mul_mat_f2(M_bin, M_bin_inv) == I2, "Expanded F_4 M_bin * M_bin_inv != I");
    HARD_ASSERT(mul_mat_f2(M_bin_inv, M_bin) == I2, "Expanded F_4 M_bin_inv * M_bin != I");
}

static void compute_scrambled_dsyn_host(const std::vector<SympRow>& H_use,
                                        int n,
                                        int r,
                                        const MatF2& M_bin,
                                        SynEntry h_syn[256][4]) {
    std::memset(h_syn, 0, sizeof(SynEntry) * 256 * 4);
    HARD_ASSERT(static_cast<int>(H_use.size()) == r && M_bin.r == r, "compute_scrambled_dsyn dim mismatch");

    for (int q = 0; q < n; ++q) {
        Bits128 raw_x, raw_z;
        for (int i = 0; i < r; ++i) {
            // symp((x, z), X=(1,0)) = z; symp((x, z), Z=(0,1)) = x
            if (H_use[i].z.get(q)) raw_x.set(i, 1);
            if (H_use[i].x.get(q)) raw_z.set(i, 1);
        }
        Bits128 scr_x, scr_z;
        for (int i = 0; i < r; ++i) {
            if (M_bin.row[i].dot_f2(raw_x)) scr_x.set(i, 1);
            if (M_bin.row[i].dot_f2(raw_z)) scr_z.set(i, 1);
        }
        h_syn[q][0] = SynEntry{0ULL, 0ULL};
        h_syn[q][1] = SynEntry{scr_x.lo, scr_x.hi}; // X
        h_syn[q][3] = SynEntry{scr_z.lo, scr_z.hi}; // Z
        h_syn[q][2] = syn_xor(h_syn[q][1], h_syn[q][3]); // Y = X * Z up to phase
    }
}

// ============================================================================
// Device Constant Memory, Intrinsics & 3.0 MiB L2 8-Way FP32 Sector Hash Table
// ============================================================================

__constant__ SynEntry d_syn[256][4];

static void upload_dsyn_to_device(const SynEntry h_syn[256][4]) {
    CUDA_OK(cudaMemcpyToSymbol(d_syn, h_syn, sizeof(SynEntry) * 256 * 4));
}

__device__ __forceinline__ uint64_t atomicAddU64(uint64_t* addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long*>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint64_t ldcs_u64(const uint64_t* p) {
    return static_cast<uint64_t>(__ldcs(reinterpret_cast<const unsigned long long*>(p)));
}

__device__ __forceinline__ uint8_t ldcs_u8(const uint8_t* p) {
    return static_cast<uint8_t>(__ldcs(reinterpret_cast<const unsigned char*>(p)));
}

__device__ __forceinline__ void stcs_u64(uint64_t* p, uint64_t v) {
    __stcs(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
}

__device__ __forceinline__ uint64_t block_reduce_sum_u64(uint64_t val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    __shared__ uint64_t warp_sums[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();
    uint64_t total = 0ULL;
    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        total = (lane < nwarps) ? warp_sums[lane] : 0ULL;
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
    }
    return total;
}

// 3.0 MiB L2 8-way FP32 Sector Hash Table:
//   98,304 x 32-byte cache sectors = 786,432 uint32_t slots = 3,145,728 bytes (3.00 MiB).
static constexpr uint32_t HT_SECTORS          = 98304u;
static constexpr uint32_t HT_WAYS             = 8u;
static constexpr uint32_t HT_SLOTS            = HT_SECTORS * HT_WAYS; // 786,432
static constexpr uint32_t HT_MAX_SECTOR_PROBE = 1024u;
static constexpr double   HT_MAX_LOAD_FACTOR  = 0.80;

__host__ __device__ __forceinline__ void ht_hash_u64(uint64_t suff, uint32_t& s0, uint32_t& fp) {
    uint64_t h = splitmix64_stateless(suff);
    uint32_t raw_fp = static_cast<uint32_t>(h);
    fp = (raw_fp == 0u) ? 1u : raw_fp;
    uint32_t hi32 = static_cast<uint32_t>(h >> 32);
#if defined(__CUDA_ARCH__)
    s0 = static_cast<uint32_t>(__umulhi(hi32, HT_SECTORS));
#else
    s0 = static_cast<uint32_t>((static_cast<uint64_t>(hi32) * static_cast<uint64_t>(HT_SECTORS)) >> 32);
#endif
}

__host__ __device__ __forceinline__ void ht_hash_key128(const Key128& k, uint32_t& s0, uint32_t& fp) {
    uint64_t mix = k.lo ^ splitmix64_stateless(k.hi + 0x517cc1b727220a95ULL);
    ht_hash_u64(mix, s0, fp);
}

// Concurrent atomic insert with linear sector probing on 8-way sector overflow:
// Fills lanes 0..7 monotonically; spills to (s + 1) % HT_SECTORS ONLY after lane 7 is observed nonzero.
__device__ __forceinline__ void ht_insert_slot(uint32_t* d_ht,
                                               uint32_t s0,
                                               uint32_t fp,
                                               uint64_t* d_insert_failures) {
    uint32_t s = s0;
    for (uint32_t step = 0u; step < HT_MAX_SECTOR_PROBE; ++step) {
        uint32_t base = s * HT_WAYS;
        for (uint32_t lane = 0u; lane < HT_WAYS; ++lane) {
            uint32_t old = atomicCAS(&d_ht[base + lane], 0u, fp);
            if (old == 0u || old == fp) {
                return;
            }
        }
        s = (s + 1u == HT_SECTORS) ? 0u : (s + 1u);
    }
    atomicAddU64(d_insert_failures, 1ULL);
}

// Read-only L2 probe via two 128-bit __ldg() loads per 32-byte sector:
// By monotonicity of lane 0..7 filling, an item can only have spilled past sector s if sec[7] != 0u.
__device__ __forceinline__ bool ht_probe_slot(const uint32_t* __restrict__ d_ht,
                                              uint32_t s0,
                                              uint32_t fp) {
    uint32_t s = s0;
    for (uint32_t step = 0u; step < HT_MAX_SECTOR_PROBE; ++step) {
        uint32_t base = s * HT_WAYS;
        uint4 v0 = __ldg(reinterpret_cast<const uint4*>(&d_ht[base]));
        uint4 v1 = __ldg(reinterpret_cast<const uint4*>(&d_ht[base + 4u]));
        if (v0.x == fp || v0.y == fp || v0.z == fp || v0.w == fp ||
            v1.x == fp || v1.y == fp || v1.z == fp || v1.w == fp) {
            return true;
        }
        if (v1.w == 0u) {
            return false;
        }
        s = (s + 1u == HT_SECTORS) ? 0u : (s + 1u);
    }
    return true; // Conservative fallback if chain ever reached HT_MAX_SECTOR_PROBE (exact-verified downstream)
}

// ============================================================================
// Common Adjacent-Duplicate Kernel & Free-VRAM Helper
// ============================================================================

template <typename KeyT>
__global__ void count_adjacent_dups_kernel(const KeyT* __restrict__ d_sorted,
                                           uint64_t cnt,
                                           uint64_t* d_dup_hits) {
    uint64_t local_dups = 0ULL;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < cnt;
         idx += stride) {
        if (idx > 0ULL && d_sorted[idx] == d_sorted[idx - 1ULL]) {
            local_dups += 1ULL;
        }
    }
    uint64_t blk = block_reduce_sum_u64(local_dups);
    if (threadIdx.x == 0 && blk > 0ULL) {
        atomicAddU64(d_dup_hits, blk);
    }
}

static size_t query_free_vram() {
    size_t free_b = 0, total_b = 0;
    CUDA_OK(cudaMemGetInfo(&free_b, &total_b));
    return free_b;
}

template <typename KeyT>
static void sort_device_keys(KeyT* d_in,
                             KeyT* d_out,
                             uint64_t cnt,
                             int end_bit,
                             void*& d_cub_temp,
                             size_t& cub_temp_cap,
                             KeyT*& d_sorted_ptr);

template <>
void sort_device_keys<uint64_t>(uint64_t* d_in,
                                uint64_t* d_out,
                                uint64_t cnt,
                                int end_bit,
                                void*& d_cub_temp,
                                size_t& cub_temp_cap,
                                uint64_t*& d_sorted_ptr) {
    if (cnt <= 1ULL) {
        d_sorted_ptr = d_in;
        return;
    }
    HARD_ASSERT(cnt <= 2000000000ULL, "CUB SortKeys item count exceeds int32 limit");
    int eb = std::max(1, std::min(64, end_bit));
    size_t needed = 0;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr, needed, d_in, d_out, static_cast<int>(cnt), 0, eb));
    if (needed > cub_temp_cap) {
        if (d_cub_temp) CUDA_OK(cudaFree(d_cub_temp));
        cub_temp_cap = needed + (1ULL << 20);
        CUDA_OK(cudaMalloc(&d_cub_temp, cub_temp_cap));
    }
    CUDA_OK(cub::DeviceRadixSort::SortKeys(d_cub_temp, needed, d_in, d_out, static_cast<int>(cnt), 0, eb));
    d_sorted_ptr = d_out;
}

template <>
void sort_device_keys<Key128>(Key128* d_in,
                              Key128* /*d_out*/,
                              uint64_t cnt,
                              int /*end_bit*/,
                              void*& /*d_cub_temp*/,
                              size_t& /*cub_temp_cap*/,
                              Key128*& d_sorted_ptr) {
    if (cnt > 1ULL) {
        thrust::device_ptr<Key128> beg = thrust::device_pointer_cast(d_in);
        thrust::sort(thrust::device, beg, beg + cnt);
    }
    d_sorted_ptr = d_in;
}

// ============================================================================
// D = 11 (and D = 12 Stage A): Exact L2 + R3 Bucket Emission + CUB RadixSort
// ============================================================================

struct TripleU8 {
    uint8_t i2, i3, i4, pad;
};

template <typename KeyT>
__global__ void emit_l2_r3_bucket_kernel(const TripleU8* __restrict__ d_r3_triples,
                                         uint32_t num_r3_triples,
                                         const uint32_t* __restrict__ d_l2_off,
                                         const KeyT* __restrict__ d_l2_suff,
                                         const uint8_t* __restrict__ d_l2_last,
                                         int p,
                                         uint32_t bk,
                                         KeyT* __restrict__ d_keys_out,
                                         uint64_t keys_cap,
                                         uint64_t* d_emit_cnt,
                                         uint64_t* d_zero_hits) {
    uint64_t total_r3 = static_cast<uint64_t>(num_r3_triples) * 27ULL;
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_r3) return;

    uint32_t t_idx = static_cast<uint32_t>(tid / 27ULL);
    uint32_t rem   = static_cast<uint32_t>(tid % 27ULL);
    uint32_t p2 = (rem % 3u) + 1u;
    uint32_t p3 = ((rem / 3u) % 3u) + 1u;
    uint32_t p4 = (rem / 9u) + 1u;

    TripleU8 tr = d_r3_triples[t_idx];
    uint8_t i2 = tr.i2;
    SynEntry sr = syn_xor(syn_xor(d_syn[i2][p2], d_syn[tr.i3][p3]), d_syn[tr.i4][p4]);
    uint32_t pref_R = extract_pref(sr, p);
    KeyT     suff_R = extract_suff_t<KeyT>(sr, p);

    uint32_t need_pref_L = bk ^ pref_R;
    uint32_t beg = d_l2_off[need_pref_L];
    uint32_t end = d_l2_off[need_pref_L + 1u];

    KeyT buf[16];
    uint32_t blen = 0u;
    uint64_t zhits = 0ULL;

    for (uint32_t k = beg; k < end; ++k) {
        uint8_t i1 = d_l2_last[k];
        if (i1 >= i2) break; // L2[need_pref_L] is sorted by i1 ASCENDING!
        KeyT suff = suff_R ^ d_l2_suff[k];
        if (bk == 0u && key_is_zero(suff)) {
            zhits += 1ULL;
        }
        buf[blen++] = suff;
        if (blen == 16u) {
            uint64_t base = atomicAddU64(d_emit_cnt, 16ULL);
            if (base + 16ULL <= keys_cap) {
                #pragma unroll
                for (uint32_t m = 0u; m < 16u; ++m) d_keys_out[base + m] = buf[m];
            } else if (base < keys_cap) {
                for (uint32_t m = 0u; m < 16u && base + m < keys_cap; ++m) d_keys_out[base + m] = buf[m];
            }
            blen = 0u;
        }
    }
    if (blen > 0u) {
        uint64_t base = atomicAddU64(d_emit_cnt, static_cast<uint64_t>(blen));
        for (uint32_t m = 0u; m < blen && base + m < keys_cap; ++m) {
            d_keys_out[base + m] = buf[m];
        }
    }
    if (zhits > 0ULL) {
        atomicAddU64(d_zero_hits, zhits);
    }
}

struct Ball5Stats {
    uint64_t hits = 0ULL;
    uint64_t emitted_0 = 0ULL;
    uint64_t emitted_nz = 0ULL;
    int p_used = 0;
};

static int choose_ball5_p(int n, int r, bool f4_used, size_t key_bytes, int min_p_req = 0) {
    uint64_t total_s5 = comb_u64(n, 5) * 243ULL;
    size_t free_vram = query_free_vram();
    double max_two_buf_bytes = 0.62 * static_cast<double>(free_vram);

    int p = std::max(0, min_p_req);
    if (r > 64 && p < 1) p = 1;
    if (f4_used && (p % 2) != 0) ++p;

    while (p < 22) {
        double mean_bk = static_cast<double>(total_s5) / static_cast<double>(1ULL << p);
        double cap_est = (p == 0) ? static_cast<double>(total_s5 + 1024ULL)
                                  : (mean_bk * 1.18 + 65536.0);
        double need_bytes = 2.0 * cap_est * static_cast<double>(key_bytes);
        if (need_bytes <= max_two_buf_bytes && cap_est <= 1700000000.0) {
            break;
        }
        p += (f4_used ? 2 : 1);
    }
    if (f4_used) HARD_ASSERT(validate_f4_p_host(p), "choose_ball5_p produced odd p in F_4 mode");
    return p;
}

template <typename KeyT>
static Ball5Stats certify_ball5_l2_r3_impl(int n,
                                           int r,
                                           const SynEntry h_syn[256][4],
                                           bool f4_used,
                                           bool early_exit_on_hit,
                                           int forced_p = -1) {
    HARD_ASSERT(n >= 10 && n <= 255, "b=5 L2+R3 engine requires n in [10, 255]");
    uint64_t total_s5 = comb_u64(n, 5) * 243ULL;

    int p = (forced_p >= 0) ? forced_p : choose_ball5_p(n, r, f4_used, sizeof(KeyT));
    if (sizeof(KeyT) == sizeof(uint64_t)) {
        HARD_ASSERT(validate_stageA_u64_params(r, p), "Invalid (r, p) for uint64_t b=5 L2+R3 engine");
    }
    if (f4_used) {
        HARD_ASSERT(validate_f4_p_host(p), "Odd p rejected in F_4 b=5 L2+R3 engine");
    }

    // Build R3 triples: 2 <= i2 < i3 < i4 <= n - 1  (|R3_triples| = C(n - 2, 3))
    uint64_t expected_r3_triples = comb_u64(n - 2, 3);
    std::vector<TripleU8> h_r3;
    h_r3.reserve(expected_r3_triples);
    for (int i2 = 2; i2 <= n - 3; ++i2) {
        for (int i3 = i2 + 1; i3 <= n - 2; ++i3) {
            for (int i4 = i3 + 1; i4 <= n - 1; ++i4) {
                h_r3.push_back(TripleU8{static_cast<uint8_t>(i2),
                                        static_cast<uint8_t>(i3),
                                        static_cast<uint8_t>(i4),
                                        0u});
            }
        }
    }
    HARD_ASSERT(h_r3.size() == expected_r3_triples, "R3 triple count mismatch");

    TripleU8* d_r3 = nullptr;
    CUDA_OK(cudaMalloc(&d_r3, h_r3.size() * sizeof(TripleU8)));
    CUDA_OK(cudaMemcpy(d_r3, h_r3.data(), h_r3.size() * sizeof(TripleU8), cudaMemcpyHostToDevice));
    uint32_t num_r3_triples = static_cast<uint32_t>(h_r3.size());
    h_r3.clear();
    h_r3.shrink_to_fit();

    while (true) {
        uint32_t num_bk = 1u << p;
        // Build L2: 0 <= i0 < i1 <= n - 4 (|L2| = C(n - 3, 2) * 9), bucketed by pref_L.
        // Iterating i1 from 1 to n - 4 in the outer loop guarantees L2[pref_L] is sorted by i1 ASCENDING!
        uint64_t total_l2 = comb_u64(n - 3, 2) * 9ULL;
        std::vector<uint32_t> h_l2_off(num_bk + 1u, 0u);
        for (int i1 = 1; i1 <= n - 4; ++i1) {
            for (int i0 = 0; i0 < i1; ++i0) {
                for (int p0 = 1; p0 <= 3; ++p0) {
                    SynEntry s0 = h_syn[i0][p0];
                    for (int p1 = 1; p1 <= 3; ++p1) {
                        SynEntry s01 = syn_xor(s0, h_syn[i1][p1]);
                        h_l2_off[extract_pref(s01, p) + 1u] += 1u;
                    }
                }
            }
        }
        for (uint32_t b = 0u; b < num_bk; ++b) h_l2_off[b + 1u] += h_l2_off[b];
        HARD_ASSERT(h_l2_off[num_bk] == total_l2, "L2 total count mismatch");

        std::vector<uint32_t> cur_off = h_l2_off;
        std::vector<KeyT>     h_l2_suff(total_l2);
        std::vector<uint8_t>  h_l2_last(total_l2);
        for (int i1 = 1; i1 <= n - 4; ++i1) {
            for (int i0 = 0; i0 < i1; ++i0) {
                for (int p0 = 1; p0 <= 3; ++p0) {
                    SynEntry s0 = h_syn[i0][p0];
                    for (int p1 = 1; p1 <= 3; ++p1) {
                        SynEntry s01 = syn_xor(s0, h_syn[i1][p1]);
                        uint32_t pref = extract_pref(s01, p);
                        uint32_t pos  = cur_off[pref]++;
                        h_l2_suff[pos] = extract_suff_t<KeyT>(s01, p);
                        h_l2_last[pos] = static_cast<uint8_t>(i1);
                    }
                }
            }
        }

        uint32_t* d_l2_off  = nullptr;
        KeyT*     d_l2_suff = nullptr;
        uint8_t*  d_l2_last = nullptr;
        CUDA_OK(cudaMalloc(&d_l2_off, (num_bk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l2_suff, std::max<size_t>(1, total_l2) * sizeof(KeyT)));
        CUDA_OK(cudaMalloc(&d_l2_last, std::max<size_t>(1, total_l2) * sizeof(uint8_t)));
        CUDA_OK(cudaMemcpy(d_l2_off, h_l2_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l2_suff, h_l2_suff.data(), total_l2 * sizeof(KeyT), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l2_last, h_l2_last.data(), total_l2 * sizeof(uint8_t), cudaMemcpyHostToDevice));
        h_l2_off.clear(); h_l2_off.shrink_to_fit();
        cur_off.clear();  cur_off.shrink_to_fit();
        h_l2_suff.clear(); h_l2_suff.shrink_to_fit();
        h_l2_last.clear(); h_l2_last.shrink_to_fit();

        size_t free_vram = query_free_vram();
        uint64_t mean_bk = (total_s5 + num_bk - 1ULL) / num_bk;
        uint64_t keys_cap = (p == 0) ? (total_s5 + 1024ULL)
                                     : std::max<uint64_t>(mean_bk + (mean_bk / 5ULL) + 65536ULL,
                                                          std::min<uint64_t>(total_s5 + 1024ULL, 4194304ULL));
        uint64_t max_cap_vram = static_cast<uint64_t>((0.65 * static_cast<double>(free_vram)) /
                                                      (sizeof(KeyT) == sizeof(uint64_t) ? 16.0 : 16.0));
        if (sizeof(KeyT) == sizeof(uint64_t)) {
            max_cap_vram = static_cast<uint64_t>((0.65 * static_cast<double>(free_vram)) / (2.0 * sizeof(KeyT)));
        } else {
            max_cap_vram = static_cast<uint64_t>((0.65 * static_cast<double>(free_vram)) / sizeof(KeyT));
        }
        if (keys_cap > max_cap_vram && max_cap_vram > mean_bk) keys_cap = max_cap_vram;
        if (keys_cap > 1800000000ULL) keys_cap = 1800000000ULL;

        KeyT* d_keys_in  = nullptr;
        KeyT* d_keys_out = nullptr;
        CUDA_OK(cudaMalloc(&d_keys_in, std::max<uint64_t>(1ULL, keys_cap) * sizeof(KeyT)));
        if (sizeof(KeyT) == sizeof(uint64_t)) {
            CUDA_OK(cudaMalloc(&d_keys_out, std::max<uint64_t>(1ULL, keys_cap) * sizeof(KeyT)));
        }

        uint64_t* d_cnts = nullptr; // [0]=emit_cnt, [1]=zero_hits, [2]=dup_hits
        CUDA_OK(cudaMalloc(&d_cnts, 3 * sizeof(uint64_t)));

        void*  d_cub_temp   = nullptr;
        size_t cub_temp_cap = 0;

        Ball5Stats st;
        st.p_used = p;
        bool need_bump_p = false;
        bool stopped_early = false;

        uint64_t total_r3_threads = static_cast<uint64_t>(num_r3_triples) * 27ULL;
        uint32_t emit_grid = static_cast<uint32_t>((total_r3_threads + 255ULL) / 256ULL);

        for (uint32_t bk = 0u; bk < num_bk; ++bk) {
            if (f4_used && !is_f4_canonical_pref(bk, p)) continue;

            CUDA_OK(cudaMemset(d_cnts, 0, 3 * sizeof(uint64_t)));
            if (emit_grid > 0u) {
                emit_l2_r3_bucket_kernel<KeyT><<<emit_grid, 256>>>(
                    d_r3, num_r3_triples, d_l2_off, d_l2_suff, d_l2_last,
                    p, bk, d_keys_in, keys_cap, &d_cnts[0], &d_cnts[1]);
                CUDA_KERNEL_OK();
            }

            uint64_t h_cnts[3] = {0ULL, 0ULL, 0ULL};
            CUDA_OK(cudaMemcpy(h_cnts, d_cnts, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            uint64_t cnt       = h_cnts[0];
            uint64_t zero_hits = h_cnts[1];

            if (cnt > keys_cap) {
                // Single bucket exceeded keys_cap: grow buffer if VRAM permits, else bump p and restart!
                size_t fv = query_free_vram();
                double req_b = (sizeof(KeyT) == sizeof(uint64_t) ? 2.0 : 1.0) *
                               static_cast<double>(cnt + 65536ULL) * sizeof(KeyT);
                if (cnt + 65536ULL <= 1800000000ULL && req_b <= 0.80 * static_cast<double>(fv)) {
                    CUDA_OK(cudaFree(d_keys_in));
                    if (d_keys_out) CUDA_OK(cudaFree(d_keys_out));
                    keys_cap = cnt + 65536ULL;
                    CUDA_OK(cudaMalloc(&d_keys_in, keys_cap * sizeof(KeyT)));
                    if (sizeof(KeyT) == sizeof(uint64_t)) {
                        CUDA_OK(cudaMalloc(&d_keys_out, keys_cap * sizeof(KeyT)));
                    }
                    --bk; // re-emit this bucket with enlarged buffer
                    continue;
                } else {
                    HARD_ASSERT(forced_p < 0, "Forced p caused unrecoverable bucket capacity overflow");
                    need_bump_p = true;
                    break;
                }
            }

            if (bk == 0u) st.emitted_0 += cnt;
            else st.emitted_nz += cnt;

            uint64_t dup_hits = 0ULL;
            if (cnt > 1ULL) {
                KeyT* d_sorted = nullptr;
                sort_device_keys<KeyT>(d_keys_in, d_keys_out, cnt, r - p, d_cub_temp, cub_temp_cap, d_sorted);
                uint32_t dup_grid = static_cast<uint32_t>(std::min<uint64_t>((cnt + 255ULL) / 256ULL, 65535ULL));
                count_adjacent_dups_kernel<KeyT><<<dup_grid, 256>>>(d_sorted, cnt, &d_cnts[2]);
                CUDA_KERNEL_OK();
                CUDA_OK(cudaMemcpy(&dup_hits, &d_cnts[2], sizeof(uint64_t), cudaMemcpyDeviceToHost));
            }

            st.hits += zero_hits + dup_hits;
            if (early_exit_on_hit && st.hits > 0ULL) {
                stopped_early = true;
                break;
            }
        }

        if (d_cub_temp) CUDA_OK(cudaFree(d_cub_temp));
        CUDA_OK(cudaFree(d_cnts));
        if (d_keys_out) CUDA_OK(cudaFree(d_keys_out));
        CUDA_OK(cudaFree(d_keys_in));
        CUDA_OK(cudaFree(d_l2_last));
        CUDA_OK(cudaFree(d_l2_suff));
        CUDA_OK(cudaFree(d_l2_off));

        if (need_bump_p) {
            p += (f4_used ? 2 : 1);
            continue;
        }

        if (!stopped_early) {
            if (f4_used) {
                HARD_ASSERT(st.emitted_0 + 3ULL * st.emitted_nz == total_s5,
                            "b=5 F_4 conservation failure: emitted_0 + 3*emitted_nz != C(n,5)*243");
            } else {
                HARD_ASSERT(st.emitted_0 + st.emitted_nz == total_s5,
                            "b=5 conservation failure: sum_emitted != C(n,5)*243");
            }
        }

        CUDA_OK(cudaFree(d_r3));
        return st;
    }
}

static Ball5Stats certify_ball5_l2_r3(int n,
                                      int r,
                                      const SynEntry h_syn[256][4],
                                      bool f4_used,
                                      bool early_exit_on_hit,
                                      int forced_p = -1) {
    int p_est = (forced_p >= 0) ? forced_p : choose_ball5_p(n, r, f4_used, sizeof(uint64_t));
    if (validate_stageA_u64_params(r, p_est)) {
        return certify_ball5_l2_r3_impl<uint64_t>(n, r, h_syn, f4_used, early_exit_on_hit, p_est);
    }
    return certify_ball5_l2_r3_impl<Key128>(n, r, h_syn, f4_used, early_exit_on_hit, forced_p);
}

// ============================================================================
// D = 12 Stage B: Reversed Two-Level S_5 (min(j4) dedup) + Tiled L3+R3 +
//                 3.0 MiB L2 8-Way FP32 Sector Hash Table + Full r-bit Verify
// ============================================================================

static constexpr uint32_t STAGEB_CTA_THREADS   = 128u; // 2D (32 L-lanes x 4 R-stripes)
static constexpr uint32_t STAGEB_PREFS_PER_CTA = 8u;   // 8 consecutive nonempty pref_L per CTA
static constexpr uint32_t STAGEB_L_TILE        = 32u;
static constexpr uint32_t STAGEB_R_TILE        = 64u;

// Emit coarse super-bucket cbk (top p1 bits of p-bit prefix) of S_5 (0 <= j0 < ... < j4 <= n-7)
// via L2_s5 (0 <= j0 < j1 <= n-10) + R3_s5 (2 <= j2 < j3 < j4 <= n-7, j1 < j2).
// Packs (suff << 8) | j4 into uint64_t and computes fine_idx = pref & ((1u << p2) - 1u).
__global__ void emit_s5_coarse_u64_kernel(const TripleU8* __restrict__ d_r3_s5,
                                          uint32_t num_r3_s5,
                                          const uint32_t* __restrict__ d_l2_cbk_off,
                                          const uint32_t* __restrict__ d_l2_pref,
                                          const uint64_t* __restrict__ d_l2_suff,
                                          const uint8_t* __restrict__ d_l2_last,
                                          int p,
                                          int p2,
                                          uint32_t cbk,
                                          uint64_t* __restrict__ d_raw_packed,
                                          uint16_t* __restrict__ d_raw_fine,
                                          uint64_t raw_cap,
                                          uint64_t* d_raw_cnt,
                                          uint32_t* d_fine_hist) {
    uint64_t total_r3 = static_cast<uint64_t>(num_r3_s5) * 27ULL;
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_r3) return;

    uint32_t t_idx = static_cast<uint32_t>(tid / 27ULL);
    uint32_t rem   = static_cast<uint32_t>(tid % 27ULL);
    uint32_t pa2 = (rem % 3u) + 1u;
    uint32_t pa3 = ((rem / 3u) % 3u) + 1u;
    uint32_t pa4 = (rem / 9u) + 1u;

    TripleU8 tr = d_r3_s5[t_idx];
    uint8_t j2 = tr.i2;
    uint8_t j4 = tr.i4;
    SynEntry sr = syn_xor(syn_xor(d_syn[j2][pa2], d_syn[tr.i3][pa3]), d_syn[j4][pa4]);
    uint32_t pref_R = extract_pref(sr, p);
    uint64_t suff_R = extract_suff64(sr, p);

    uint32_t cbk_R = pref_R >> p2;
    uint32_t need_cbk_L = cbk ^ cbk_R;
    uint32_t beg = d_l2_cbk_off[need_cbk_L];
    uint32_t end = d_l2_cbk_off[need_cbk_L + 1u];
    uint32_t fine_mask = (p2 == 0) ? 0u : ((1u << p2) - 1u);

    uint64_t buf_pk[16];
    uint16_t buf_fn[16];
    uint32_t blen = 0u;

    for (uint32_t k = beg; k < end; ++k) {
        uint8_t j1 = d_l2_last[k];
        if (j1 >= j2) break; // L2_s5[need_cbk_L] is sorted by j1 ASCENDING!
        uint32_t pref = pref_R ^ d_l2_pref[k];
        uint16_t fine = static_cast<uint16_t>(pref & fine_mask);
        uint64_t suff = suff_R ^ d_l2_suff[k];
        atomicAdd(&d_fine_hist[fine], 1u);

        buf_pk[blen] = (suff << 8) | static_cast<uint64_t>(j4);
        buf_fn[blen] = fine;
        ++blen;
        if (blen == 16u) {
            uint64_t base = atomicAddU64(d_raw_cnt, 16ULL);
            for (uint32_t m = 0u; m < 16u && base + m < raw_cap; ++m) {
                d_raw_packed[base + m] = buf_pk[m];
                d_raw_fine[base + m]   = buf_fn[m];
            }
            blen = 0u;
        }
    }
    if (blen > 0u) {
        uint64_t base = atomicAddU64(d_raw_cnt, static_cast<uint64_t>(blen));
        for (uint32_t m = 0u; m < blen && base + m < raw_cap; ++m) {
            d_raw_packed[base + m] = buf_pk[m];
            d_raw_fine[base + m]   = buf_fn[m];
        }
    }
}

__global__ void scatter_s5_fine_u64_kernel(const uint64_t* __restrict__ d_raw_packed,
                                           const uint16_t* __restrict__ d_raw_fine,
                                           uint64_t cnt,
                                           int* __restrict__ d_write_cur,
                                           uint64_t* __restrict__ d_seg_in) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= cnt) return;
    uint16_t fine = d_raw_fine[idx];
    int pos = atomicAdd(&d_write_cur[fine], 1);
    d_seg_in[pos] = d_raw_packed[idx];
}

// Deterministic order-preserving segmented deduplication keeping min(j4):
// Within each sorted segment [beg, end), d_seg_sorted is sorted ascending by (suff << 8) | j4,
// so the FIRST entry of each unique (entry >> 8) run carries min(j4) in its low 8 bits!
__global__ void dedup_s5_segments_u64_kernel(const uint64_t* __restrict__ d_seg_sorted,
                                             const int* __restrict__ d_seg_off,
                                             uint64_t* __restrict__ d_seg_dedup,
                                             uint32_t* __restrict__ d_dedup_cnt) {
    typedef cub::BlockScan<uint32_t, 256> BlockScanU32;
    __shared__ typename BlockScanU32::TempStorage scan_storage;

    uint32_t seg = blockIdx.x;
    uint32_t beg = static_cast<uint32_t>(d_seg_off[seg]);
    uint32_t end = static_cast<uint32_t>(d_seg_off[seg + 1u]);
    uint32_t out_cnt = 0u;

    for (uint32_t base = beg; base < end; base += 256u) {
        uint32_t idx = base + threadIdx.x;
        bool valid = (idx < end);
        uint64_t val = valid ? d_seg_sorted[idx] : 0ULL;
        bool keep = valid && ((idx == beg) || ((val >> 8) != (d_seg_sorted[idx - 1u] >> 8)));

        uint32_t rank = 0u, blk_sum = 0u;
        BlockScanU32(scan_storage).ExclusiveSum(keep ? 1u : 0u, rank, blk_sum);
        __syncthreads();

        if (keep) {
            d_seg_dedup[beg + out_cnt + rank] = val;
        }
        out_cnt += blk_sum;
    }
    if (threadIdx.x == 0) {
        d_dedup_cnt[seg] = out_cnt;
    }
}

__global__ void build_ht_s5_u64_kernel(const uint64_t* __restrict__ d_s5_dedup_slice,
                                       uint32_t n_items,
                                       uint32_t* __restrict__ d_ht,
                                       uint64_t* __restrict__ d_insert_failures) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;
    uint64_t suff = d_s5_dedup_slice[idx] >> 8;
    uint32_t s0, fp;
    ht_hash_u64(suff, s0, fp);
    ht_insert_slot(d_ht, s0, fp, d_insert_failures);
}

// 2D (32 L x 4 R) 128-thread CTA processing 8 consecutive pref_L buckets per CTA:
//   - L3/R3 tiles loaded into SMEM with streaming __ldcs()
//   - 3.0 MiB 8-way FP32 Sector HT probed with __ldg() vectorized uint4 loads
//   - Candidates stored with __stcs() as (suff << 8) | j5
//   - Exact S_6 conservation accumulated across all 8 pref_L via one block_reduce_sum_u64
__global__ void probe_ht_stageB_u64_kernel(const uint32_t* __restrict__ d_nonempty_prefL,
                                           uint32_t num_nonempty_L,
                                           const uint32_t* __restrict__ d_l3_off,
                                           const uint64_t* __restrict__ d_l3_suff,
                                           const uint8_t* __restrict__ d_l3_last,
                                           const uint8_t* __restrict__ d_l3_first,
                                           const uint32_t* __restrict__ d_r3_off,
                                           const uint64_t* __restrict__ d_r3_suff,
                                           const uint8_t* __restrict__ d_r3_first,
                                           const uint32_t* __restrict__ d_ht,
                                           uint32_t bk,
                                           uint64_t* __restrict__ d_cands,
                                           uint32_t cand_cap,
                                           uint32_t* __restrict__ d_cand_cnt,
                                           uint64_t* __restrict__ d_s6_vis) {
    __shared__ uint64_t sm_l3_suff[STAGEB_L_TILE];
    __shared__ uint8_t  sm_l3_last[STAGEB_L_TILE];
    __shared__ uint8_t  sm_l3_first[STAGEB_L_TILE];
    __shared__ uint64_t sm_r3_suff[STAGEB_R_TILE];
    __shared__ uint8_t  sm_r3_first[STAGEB_R_TILE];

    uint32_t tid = threadIdx.x; // 0..127
    uint32_t tx  = tid & 31u;   // 0..31 (L3 lane)
    uint32_t ty  = tid >> 5u;   // 0..3  (R3 stripe)
    uint64_t local_vis = 0ULL;

    uint32_t base_ne = blockIdx.x * STAGEB_PREFS_PER_CTA;
    for (uint32_t k = 0u; k < STAGEB_PREFS_PER_CTA; ++k) {
        uint32_t ne_idx = base_ne + k;
        if (ne_idx >= num_nonempty_L) break; // CTA-uniform break across all 128 threads

        uint32_t pref_L = d_nonempty_prefL[ne_idx];
        uint32_t pref_R = bk ^ pref_L;

        uint32_t l_beg = d_l3_off[pref_L];
        uint32_t l_end = d_l3_off[pref_L + 1u];
        uint32_t r_beg = d_r3_off[pref_R];
        uint32_t r_end = d_r3_off[pref_R + 1u];
        uint32_t nL = l_end - l_beg;
        uint32_t nR = r_end - r_beg;
        if (nL == 0u || nR == 0u) continue; // CTA-uniform continue across all 128 threads

        for (uint32_t tl = 0u; tl < nL; tl += STAGEB_L_TILE) {
            uint32_t cntL = (nL - tl < STAGEB_L_TILE) ? (nL - tl) : STAGEB_L_TILE;
            if (tid < cntL) {
                uint32_t li = l_beg + tl + tid;
                sm_l3_suff[tid]  = ldcs_u64(&d_l3_suff[li]);
                sm_l3_last[tid]  = ldcs_u8(&d_l3_last[li]);
                sm_l3_first[tid] = ldcs_u8(&d_l3_first[li]);
            }
            __syncthreads();

            uint8_t  min_j7_tile = sm_l3_last[0]; // smallest j7 in this L3 tile (sorted ASC)
            bool     validL      = (tx < cntL);
            uint64_t lsuff       = validL ? sm_l3_suff[tx]  : 0ULL;
            uint8_t  j7          = validL ? sm_l3_last[tx]  : 255u;
            uint8_t  j5          = validL ? sm_l3_first[tx] : 0u;

            for (uint32_t tr = 0u; tr < nR; tr += STAGEB_R_TILE) {
                uint32_t cntR = (nR - tr < STAGEB_R_TILE) ? (nR - tr) : STAGEB_R_TILE;
                if (tid < cntR) {
                    uint32_t ri = r_beg + tr + tid;
                    sm_r3_suff[tid]  = ldcs_u64(&d_r3_suff[ri]);
                    sm_r3_first[tid] = ldcs_u8(&d_r3_first[ri]);
                }
                __syncthreads();

                // CTA-uniform early exit: sm_r3_first[0] is largest j8 in this and all remaining R3 tiles
                if (sm_r3_first[0] <= min_j7_tile) {
                    __syncthreads();
                    break;
                }

                if (validL) {
                    for (uint32_t b = ty; b < cntR; b += 4u) {
                        uint8_t j8 = sm_r3_first[b];
                        if (j8 <= j7) break; // R3 sorted DESC by j8!
                        local_vis += 1ULL;
                        uint64_t suff = lsuff ^ sm_r3_suff[b];
                        uint32_t s0, fp;
                        ht_hash_u64(suff, s0, fp);
                        if (ht_probe_slot(d_ht, s0, fp)) {
                            uint32_t slot = atomicAdd(d_cand_cnt, 1u);
                            if (slot < cand_cap) {
                                stcs_u64(&d_cands[slot], (suff << 8) | static_cast<uint64_t>(j5));
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    uint64_t cta_vis = block_reduce_sum_u64(local_vis);
    if (tid == 0u && cta_vis > 0ULL) {
        atomicAddU64(d_s6_vis, cta_vis);
    }
}

// Fast S_6 conservation counter for fine buckets where S_5[bk] is empty (0 HT probes needed):
// For each a in L3[pref_L], binary-searches R3[pref_R] (sorted DESC by j8) for count of j8 > j7.
__global__ void count_s6_empty_s5_kernel(const uint32_t* __restrict__ d_nonempty_prefL,
                                         uint32_t num_nonempty_L,
                                         const uint32_t* __restrict__ d_l3_off,
                                         const uint8_t* __restrict__ d_l3_last,
                                         const uint32_t* __restrict__ d_r3_off,
                                         const uint8_t* __restrict__ d_r3_first,
                                         uint32_t bk,
                                         uint64_t* __restrict__ d_s6_vis) {
    if (blockIdx.x >= num_nonempty_L) return;
    uint32_t pref_L = d_nonempty_prefL[blockIdx.x];
    uint32_t pref_R = bk ^ pref_L;
    uint32_t l_beg = d_l3_off[pref_L];
    uint32_t l_end = d_l3_off[pref_L + 1u];
    uint32_t r_beg = d_r3_off[pref_R];
    uint32_t r_end = d_r3_off[pref_R + 1u];
    uint32_t nR = r_end - r_beg;
    if (l_beg == l_end || nR == 0u) return;

    uint64_t local_vis = 0ULL;
    for (uint32_t li = l_beg + threadIdx.x; li < l_end; li += blockDim.x) {
        uint8_t j7 = d_l3_last[li];
        // Binary search first index pos in [0, nR) where d_r3_first[r_beg + pos] <= j7 (sorted DESC)
        uint32_t lo = 0u, hi = nR;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_r3_first[r_beg + mid] > j7) lo = mid + 1u;
            else hi = mid;
        }
        local_vis += static_cast<uint64_t>(lo);
    }
    uint64_t cta_vis = block_reduce_sum_u64(local_vis);
    if (threadIdx.x == 0u && cta_vis > 0ULL) {
        atomicAddU64(d_s6_vis, cta_vis);
    }
}

// Exact full-r-bit verification of every FP32 hit against deduplicated S_5[bk]:
// Checks (entry >> 8) == cand_suff && min(j4) < cand_j5.
__global__ void verify_stageB_cands_u64_kernel(const uint64_t* __restrict__ d_cands,
                                               const uint32_t* __restrict__ d_cand_cnt,
                                               uint32_t cand_cap,
                                               const uint64_t* __restrict__ d_s5_dedup_slice,
                                               uint32_t n_s5,
                                               uint64_t* __restrict__ d_verified_hits,
                                               uint32_t* __restrict__ d_cand_overflow) {
    uint32_t total = *d_cand_cnt;
    if (total == 0u) return;
    if (total > cand_cap) {
        if (blockIdx.x == 0 && threadIdx.x == 0) *d_cand_overflow = 1u;
        total = cand_cap;
    }
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        uint64_t c = d_cands[idx];
        uint64_t csuff = c >> 8;
        uint8_t  cj5   = static_cast<uint8_t>(c & 0xFFULL);

        uint32_t lo = 0u, hi = n_s5;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            uint64_t msuff = d_s5_dedup_slice[mid] >> 8;
            if (msuff < csuff) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < n_s5 && (d_s5_dedup_slice[lo] >> 8) == csuff) {
            uint8_t min_j4 = static_cast<uint8_t>(d_s5_dedup_slice[lo] & 0xFFULL);
            if (min_j4 < cj5) {
                atomicAddU64(d_verified_hits, 1ULL);
            }
        }
    }
}

struct StageBStats {
    uint64_t hits = 0ULL;
    uint64_t s5_0 = 0ULL;
    uint64_t s5_nz = 0ULL;
    uint64_t s6_0 = 0ULL;
    uint64_t s6_nz = 0ULL;
    int p_used = 0;
    int p1_used = 0;
    int p2_used = 0;
    uint32_t num_cbk = 0u;
    uint32_t cbk_lo = 0u;
    uint32_t cbk_hi = 0u;
    bool partial_range = false;
};

static void choose_stageB_params(int n,
                                 int r,
                                 bool f4_used,
                                 int min_p_req,
                                 int& out_p,
                                 int& out_p1,
                                 int& out_p2) {
    uint64_t total_s5 = comb_u64(n - 6, 5) * 243ULL;
    size_t free_vram = query_free_vram();

    int p = std::max(0, min_p_req);
    if (r > 56 && p < r - 56) p = r - 56;
    if (r > 64 && p < 1) p = 1;
    if (f4_used && (p % 2) != 0) ++p;

    // Target mean load <= 0.55 of 786,432 slots (432,537) so max bucket stays well below 0.80
    const double target_mean = 0.55 * static_cast<double>(HT_SLOTS);
    while (p < 22) {
        double mean_fine = static_cast<double>(total_s5) / static_cast<double>(1ULL << p);
        if (mean_fine <= target_mean) break;
        p += (f4_used ? 2 : 1);
    }
    if (f4_used) HARD_ASSERT(validate_f4_p_host(p), "choose_stageB_params odd p in F_4 mode");

    // Split p = p1 + p2 (in F_4 mode keep p1 and p2 both even so coarse super-buckets also 3x-skip!)
    int step = f4_used ? 2 : 1;
    int p1 = 0;
    while (p1 < p) {
        int p2 = p - p1;
        double mean_coarse = static_cast<double>(total_s5) / static_cast<double>(1ULL << p1);
        double cap_coarse  = mean_coarse * 1.20 + 65536.0;
        // Buffers per coarse super-bucket: d_raw_packed(8B) + d_raw_fine(2B) + d_seg_in(8B) + d_seg_sorted(8B) = 26B
        double bytes_need  = cap_coarse * 26.0;
        if (p2 <= 11 && bytes_need <= 0.52 * static_cast<double>(free_vram) && cap_coarse <= 1500000000.0) {
            break;
        }
        p1 += step;
    }
    if (p1 > p) p1 = p;
    out_p  = p;
    out_p1 = p1;
    out_p2 = p - p1;
}

// Clean Key128 fallback for Stage B when r - p > 56 (e.g., synthetic r > 78..128)
struct S5Entry128 {
    Key128  suff;
    uint8_t j4;
    uint8_t pad[7];
    __host__ __device__ __forceinline__ bool operator<(const S5Entry128& o) const {
        if (suff != o.suff) return suff < o.suff;
        return j4 < o.j4;
    }
};

struct Cand128 {
    Key128  suff;
    uint8_t j5;
    uint8_t pad[7];
};

__global__ void build_ht_s5_128_kernel(const S5Entry128* __restrict__ d_s5,
                                       uint32_t n_items,
                                       uint32_t* __restrict__ d_ht,
                                       uint64_t* __restrict__ d_insert_failures) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;
    uint32_t s0, fp;
    ht_hash_key128(d_s5[idx].suff, s0, fp);
    ht_insert_slot(d_ht, s0, fp, d_insert_failures);
}

__global__ void probe_ht_stageB_128_kernel(const uint32_t* __restrict__ d_nonempty_prefL,
                                           uint32_t num_nonempty_L,
                                           const uint32_t* __restrict__ d_l3_off,
                                           const Key128* __restrict__ d_l3_suff,
                                           const uint8_t* __restrict__ d_l3_last,
                                           const uint8_t* __restrict__ d_l3_first,
                                           const uint32_t* __restrict__ d_r3_off,
                                           const Key128* __restrict__ d_r3_suff,
                                           const uint8_t* __restrict__ d_r3_first,
                                           const uint32_t* __restrict__ d_ht,
                                           uint32_t bk,
                                           Cand128* __restrict__ d_cands,
                                           uint32_t cand_cap,
                                           uint32_t* __restrict__ d_cand_cnt,
                                           uint64_t* __restrict__ d_s6_vis) {
    if (blockIdx.x >= num_nonempty_L) return;
    uint32_t pref_L = d_nonempty_prefL[blockIdx.x];
    uint32_t pref_R = bk ^ pref_L;
    uint32_t l_beg = d_l3_off[pref_L], l_end = d_l3_off[pref_L + 1u];
    uint32_t r_beg = d_r3_off[pref_R], r_end = d_r3_off[pref_R + 1u];
    uint32_t nL = l_end - l_beg, nR = r_end - r_beg;
    if (nL == 0u || nR == 0u) return;

    __shared__ Key128  sm_l3_suff[128];
    __shared__ uint8_t sm_l3_last[128];
    __shared__ uint8_t sm_l3_first[128];
    __shared__ Key128  sm_r3_suff[128];
    __shared__ uint8_t sm_r3_first[128];

    uint32_t tid = threadIdx.x;
    uint64_t local_vis = 0ULL;
    for (uint32_t tl = 0u; tl < nL; tl += 128u) {
        uint32_t cntL = (nL - tl < 128u) ? (nL - tl) : 128u;
        if (tid < cntL) {
            sm_l3_suff[tid]  = d_l3_suff[l_beg + tl + tid];
            sm_l3_last[tid]  = d_l3_last[l_beg + tl + tid];
            sm_l3_first[tid] = d_l3_first[l_beg + tl + tid];
        }
        __syncthreads();
        uint8_t min_j7 = sm_l3_last[0];
        for (uint32_t tr = 0u; tr < nR; tr += 128u) {
            uint32_t cntR = (nR - tr < 128u) ? (nR - tr) : 128u;
            if (tid < cntR) {
                sm_r3_suff[tid]  = d_r3_suff[r_beg + tr + tid];
                sm_r3_first[tid] = d_r3_first[r_beg + tr + tid];
            }
            __syncthreads();
            if (sm_r3_first[0] <= min_j7) { __syncthreads(); break; }
            if (tid < cntL) {
                Key128  ls = sm_l3_suff[tid];
                uint8_t j7 = sm_l3_last[tid];
                uint8_t j5 = sm_l3_first[tid];
                for (uint32_t b = 0u; b < cntR; ++b) {
                    if (sm_r3_first[b] <= j7) break;
                    local_vis += 1ULL;
                    Key128 suff = ls ^ sm_r3_suff[b];
                    uint32_t s0, fp;
                    ht_hash_key128(suff, s0, fp);
                    if (ht_probe_slot(d_ht, s0, fp)) {
                        uint32_t slot = atomicAdd(d_cand_cnt, 1u);
                        if (slot < cand_cap) {
                            d_cands[slot] = Cand128{suff, j5, {0,0,0,0,0,0,0}};
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    uint64_t cta_vis = block_reduce_sum_u64(local_vis);
    if (tid == 0u && cta_vis > 0ULL) atomicAddU64(d_s6_vis, cta_vis);
}

static StageBStats certify_d12_stageB_128(int n,
                                          int r,
                                          const SynEntry h_syn[256][4],
                                          bool f4_used,
                                          int p) {
    HARD_ASSERT(n >= 11 && r <= 128, "StageB128 invalid n/r");
    if (f4_used) HARD_ASSERT(validate_f4_p_host(p), "StageB128 odd p in F_4 mode");
    uint32_t num_bk = 1u << p;
    uint64_t total_s5 = comb_u64(n - 6, 5) * 243ULL;
    uint64_t total_s6 = comb_u64(n - 5, 6) * 729ULL;

    // Build L3 (5..n-4) and R3 (8..n-1)
    uint64_t n_lr3 = comb_u64(n - 8, 3) * 27ULL;
    std::vector<uint32_t> h_l3_off(num_bk + 1u, 0u), h_r3_off(num_bk + 1u, 0u);
    for (int j7 = 7; j7 <= n - 4; ++j7)
        for (int j6 = 6; j6 < j7; ++j6)
            for (int j5 = 5; j5 < j6; ++j5)
                for (int p5 = 1; p5 <= 3; ++p5)
                    for (int p6 = 1; p6 <= 3; ++p6)
                        for (int p7 = 1; p7 <= 3; ++p7)
                            h_l3_off[extract_pref(syn_xor(syn_xor(h_syn[j5][p5], h_syn[j6][p6]), h_syn[j7][p7]), p) + 1u]++;
    for (int j8 = n - 3; j8 >= 8; --j8)
        for (int j9 = j8 + 1; j9 <= n - 2; ++j9)
            for (int j10 = j9 + 1; j10 <= n - 1; ++j10)
                for (int p8 = 1; p8 <= 3; ++p8)
                    for (int p9 = 1; p9 <= 3; ++p9)
                        for (int p10 = 1; p10 <= 3; ++p10)
                            h_r3_off[extract_pref(syn_xor(syn_xor(h_syn[j8][p8], h_syn[j9][p9]), h_syn[j10][p10]), p) + 1u]++;

    std::vector<uint32_t> h_nonempty_L;
    for (uint32_t b = 0u; b < num_bk; ++b) {
        if (h_l3_off[b + 1u] > 0u) h_nonempty_L.push_back(b);
        h_l3_off[b + 1u] += h_l3_off[b];
        h_r3_off[b + 1u] += h_r3_off[b];
    }

    std::vector<uint32_t> curL = h_l3_off, curR = h_r3_off;
    std::vector<Key128> h_l3_suff(n_lr3), h_r3_suff(n_lr3);
    std::vector<uint8_t> h_l3_last(n_lr3), h_l3_first(n_lr3), h_r3_first(n_lr3);
    for (int j7 = 7; j7 <= n - 4; ++j7)
        for (int j6 = 6; j6 < j7; ++j6)
            for (int j5 = 5; j5 < j6; ++j5)
                for (int p5 = 1; p5 <= 3; ++p5)
                    for (int p6 = 1; p6 <= 3; ++p6)
                        for (int p7 = 1; p7 <= 3; ++p7) {
                            SynEntry s = syn_xor(syn_xor(h_syn[j5][p5], h_syn[j6][p6]), h_syn[j7][p7]);
                            uint32_t pos = curL[extract_pref(s, p)]++;
                            h_l3_suff[pos] = extract_suff128(s, p);
                            h_l3_last[pos] = static_cast<uint8_t>(j7);
                            h_l3_first[pos] = static_cast<uint8_t>(j5);
                        }
    for (int j8 = n - 3; j8 >= 8; --j8)
        for (int j9 = j8 + 1; j9 <= n - 2; ++j9)
            for (int j10 = j9 + 1; j10 <= n - 1; ++j10)
                for (int p8 = 1; p8 <= 3; ++p8)
                    for (int p9 = 1; p9 <= 3; ++p9)
                        for (int p10 = 1; p10 <= 3; ++p10) {
                            SynEntry s = syn_xor(syn_xor(h_syn[j8][p8], h_syn[j9][p9]), h_syn[j10][p10]);
                            uint32_t pos = curR[extract_pref(s, p)]++;
                            h_r3_suff[pos] = extract_suff128(s, p);
                            h_r3_first[pos] = static_cast<uint8_t>(j8);
                        }

    // Bucket S_5 on host for fallback (used only when r - p > 56, i.e., r >= 79)
    std::vector<std::vector<S5Entry128>> s5_bk(num_bk);
    for (int j0 = 0; j0 <= n - 11; ++j0)
        for (int j1 = j0 + 1; j1 <= n - 10; ++j1)
            for (int j2 = j1 + 1; j2 <= n - 9; ++j2)
                for (int j3 = j2 + 1; j3 <= n - 8; ++j3)
                    for (int j4 = j3 + 1; j4 <= n - 7; ++j4)
                        for (int p0 = 1; p0 <= 3; ++p0)
                            for (int p1 = 1; p1 <= 3; ++p1)
                                for (int p2 = 1; p2 <= 3; ++p2)
                                    for (int p3 = 1; p3 <= 3; ++p3)
                                        for (int p4 = 1; p4 <= 3; ++p4) {
                                            SynEntry s = syn_xor(syn_xor(syn_xor(syn_xor(
                                                h_syn[j0][p0], h_syn[j1][p1]), h_syn[j2][p2]), h_syn[j3][p3]), h_syn[j4][p4]);
                                            uint32_t bk = extract_pref(s, p);
                                            if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
                                            s5_bk[bk].push_back(S5Entry128{extract_suff128(s, p), static_cast<uint8_t>(j4), {0,0,0,0,0,0,0}});
                                        }

    uint32_t *d_l3_off = nullptr, *d_r3_off = nullptr, *d_neL = nullptr, *d_ht = nullptr, *d_cand_cnt = nullptr;
    Key128 *d_l3_suff = nullptr, *d_r3_suff = nullptr;
    uint8_t *d_l3_last = nullptr, *d_l3_first = nullptr, *d_r3_first = nullptr;
    uint64_t *d_ins_fail = nullptr, *d_s6_vis = nullptr;
    uint32_t cand_cap = 262144u;
    Cand128* d_cands = nullptr;

    CUDA_OK(cudaMalloc(&d_l3_off, (num_bk + 1u) * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_r3_off, (num_bk + 1u) * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_neL, std::max<size_t>(1, h_nonempty_L.size()) * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_l3_suff, std::max<size_t>(1, n_lr3) * sizeof(Key128)));
    CUDA_OK(cudaMalloc(&d_r3_suff, std::max<size_t>(1, n_lr3) * sizeof(Key128)));
    CUDA_OK(cudaMalloc(&d_l3_last, std::max<size_t>(1, n_lr3)));
    CUDA_OK(cudaMalloc(&d_l3_first, std::max<size_t>(1, n_lr3)));
    CUDA_OK(cudaMalloc(&d_r3_first, std::max<size_t>(1, n_lr3)));
    CUDA_OK(cudaMalloc(&d_ht, HT_SLOTS * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_cand_cnt, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_ins_fail, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_s6_vis, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_cands, cand_cap * sizeof(Cand128)));

    CUDA_OK(cudaMemcpy(d_l3_off, h_l3_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_r3_off, h_r3_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (!h_nonempty_L.empty())
        CUDA_OK(cudaMemcpy(d_neL, h_nonempty_L.data(), h_nonempty_L.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_l3_suff, h_l3_suff.data(), n_lr3 * sizeof(Key128), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_r3_suff, h_r3_suff.data(), n_lr3 * sizeof(Key128), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_l3_last, h_l3_last.data(), n_lr3, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_l3_first, h_l3_first.data(), n_lr3, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_r3_first, h_r3_first.data(), n_lr3, cudaMemcpyHostToDevice));

    StageBStats st;
    st.p_used = p; st.p1_used = 0; st.p2_used = p;
    uint32_t num_neL = static_cast<uint32_t>(h_nonempty_L.size());

    for (uint32_t bk = 0u; bk < num_bk; ++bk) {
        if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
        auto& vec = s5_bk[bk];
        if (bk == 0u) st.s5_0 += vec.size(); else st.s5_nz += vec.size();
        std::sort(vec.begin(), vec.end());
        size_t w = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i == 0 || vec[i].suff != vec[i - 1].suff) vec[w++] = vec[i];
        }
        vec.resize(w);
        HARD_ASSERT(static_cast<double>(w) <= HT_MAX_LOAD_FACTOR * HT_SLOTS, "StageB128 HT load > 0.80");

        CUDA_OK(cudaMemset(d_s6_vis, 0, sizeof(uint64_t)));
        if (w == 0) {
            if (num_neL > 0u) {
                count_s6_empty_s5_kernel<<<num_neL, 256>>>(d_neL, num_neL, d_l3_off, d_l3_last, d_r3_off, d_r3_first, bk, d_s6_vis);
                CUDA_KERNEL_OK();
            }
            uint64_t vis = 0ULL;
            CUDA_OK(cudaMemcpy(&vis, d_s6_vis, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (bk == 0u) st.s6_0 += vis; else st.s6_nz += vis;
            continue;
        }

        S5Entry128* d_s5 = nullptr;
        CUDA_OK(cudaMalloc(&d_s5, w * sizeof(S5Entry128)));
        CUDA_OK(cudaMemcpy(d_s5, vec.data(), w * sizeof(S5Entry128), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_ht, 0, HT_SLOTS * sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_cand_cnt, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_ins_fail, 0, sizeof(uint64_t)));

        build_ht_s5_128_kernel<<<static_cast<uint32_t>((w + 255) / 256), 256>>>(d_s5, static_cast<uint32_t>(w), d_ht, d_ins_fail);
        CUDA_KERNEL_OK();
        uint64_t fails = 0ULL;
        CUDA_OK(cudaMemcpy(&fails, d_ins_fail, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        HARD_ASSERT(fails == 0ULL, "StageB128 HT insert failure");

        if (num_neL > 0u) {
            probe_ht_stageB_128_kernel<<<num_neL, 128>>>(
                d_neL, num_neL, d_l3_off, d_l3_suff, d_l3_last, d_l3_first,
                d_r3_off, d_r3_suff, d_r3_first, d_ht, bk, d_cands, cand_cap, d_cand_cnt, d_s6_vis);
            CUDA_KERNEL_OK();
        }
        CUDA_OK(cudaFree(d_s5));

        uint64_t vis = 0ULL;
        uint32_t ccnt = 0u;
        CUDA_OK(cudaMemcpy(&vis, d_s6_vis, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&ccnt, d_cand_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        HARD_ASSERT(ccnt <= cand_cap, "StageB128 candidate buffer overflow");
        if (bk == 0u) st.s6_0 += vis; else st.s6_nz += vis;

        if (ccnt > 0u) {
            std::vector<Cand128> hc(ccnt);
            CUDA_OK(cudaMemcpy(hc.data(), d_cands, ccnt * sizeof(Cand128), cudaMemcpyDeviceToHost));
            for (const auto& c : hc) {
                auto it = std::lower_bound(vec.begin(), vec.end(), S5Entry128{c.suff, 0u, {0,0,0,0,0,0,0}},
                                           [](const S5Entry128& a, const S5Entry128& b) { return a.suff < b.suff; });
                if (it != vec.end() && it->suff == c.suff && it->j4 < c.j5) {
                    st.hits += 1ULL;
                }
            }
        }
        if (st.hits > 0ULL) break;
    }

    if (st.hits == 0ULL) {
        if (f4_used) {
            HARD_ASSERT(st.s5_0 + 3ULL * st.s5_nz == total_s5, "StageB128 F_4 S_5 conservation mismatch");
            HARD_ASSERT(st.s6_0 + 3ULL * st.s6_nz == total_s6, "StageB128 F_4 S_6 conservation mismatch");
        } else {
            HARD_ASSERT(st.s5_0 + st.s5_nz == total_s5, "StageB128 S_5 conservation mismatch");
            HARD_ASSERT(st.s6_0 + st.s6_nz == total_s6, "StageB128 S_6 conservation mismatch");
        }
    }

    CUDA_OK(cudaFree(d_cands));
    CUDA_OK(cudaFree(d_s6_vis));
    CUDA_OK(cudaFree(d_ins_fail));
    CUDA_OK(cudaFree(d_cand_cnt));
    CUDA_OK(cudaFree(d_ht));
    CUDA_OK(cudaFree(d_r3_first));
    CUDA_OK(cudaFree(d_l3_first));
    CUDA_OK(cudaFree(d_l3_last));
    CUDA_OK(cudaFree(d_r3_suff));
    CUDA_OK(cudaFree(d_l3_suff));
    CUDA_OK(cudaFree(d_neL));
    CUDA_OK(cudaFree(d_r3_off));
    CUDA_OK(cudaFree(d_l3_off));
    return st;
}

static StageBStats certify_d12_stageB(int n,
                                      int r,
                                      const SynEntry h_syn[256][4],
                                      bool f4_used,
                                      bool early_exit_on_hit = true,
                                      int forced_p = -1,
                                      int forced_p1 = -1,
                                      int coarse_halves = 1,
                                      int coarse_half = 0) {
    HARD_ASSERT(n >= 11 && n <= 255, "D=12 Stage B requires n in [11, 255]");
    uint64_t total_s5 = comb_u64(n - 6, 5) * 243ULL;
    uint64_t total_s6 = comb_u64(n - 5, 6) * 729ULL;

    int min_p_req = 0;
    while (true) {
        int p = 0, p1 = 0, p2 = 0;
        if (forced_p >= 0) {
            p = forced_p;
            if (forced_p1 >= 0) {
                p1 = forced_p1;
                p2 = p - p1;
            } else {
                int dummy_p = 0;
                choose_stageB_params(n, r, f4_used, p, dummy_p, p1, p2);
                if (dummy_p != p) {
                    p1 = std::max(0, p - 8);
                    if (f4_used && (p1 % 2) != 0) --p1;
                    if (p1 < 0) p1 = 0;
                    p2 = p - p1;
                }
            }
        } else {
            choose_stageB_params(n, r, f4_used, min_p_req, p, p1, p2);
        }

        if (f4_used) {
            HARD_ASSERT(validate_f4_p_host(p), "Stage B F_4 mode requires even p");
        }
        if (!validate_packed_s5_params(r, p)) {
            HARD_ASSERT(forced_p < 0, "Forced (r, p) violates r - p <= 56 for 8-bit-packed S_5");
            return certify_d12_stageB_128(n, r, h_syn, f4_used, std::max(p, f4_used ? 16 : 15));
        }

        uint32_t num_bk   = 1u << p;
        uint32_t num_cbk  = 1u << p1;
        uint32_t num_fine = 1u << p2;

        // 1. Build R3_s5 triples: 2 <= j2 < j3 < j4 <= n - 7 (|R3_s5| = C(n - 8, 3))
        uint64_t n_r3_s5 = comb_u64(n - 8, 3);
        std::vector<TripleU8> h_r3_s5;
        h_r3_s5.reserve(n_r3_s5);
        for (int j2 = 2; j2 <= n - 9; ++j2) {
            for (int j3 = j2 + 1; j3 <= n - 8; ++j3) {
                for (int j4 = j3 + 1; j4 <= n - 7; ++j4) {
                    h_r3_s5.push_back(TripleU8{static_cast<uint8_t>(j2),
                                               static_cast<uint8_t>(j3),
                                               static_cast<uint8_t>(j4),
                                               0u});
                }
            }
        }
        HARD_ASSERT(h_r3_s5.size() == n_r3_s5, "Stage B R3_s5 triple count mismatch");

        // 2. Build L2_s5: 0 <= j0 < j1 <= n - 10 (|L2_s5| = C(n - 9, 2) * 9),
        //    bucketed by cbk_L = pref_L >> p2 and sorted by j1 ASCENDING!
        uint64_t n_l2_s5 = comb_u64(n - 9, 2) * 9ULL;
        std::vector<uint32_t> h_l2_cbk_off(num_cbk + 1u, 0u);
        for (int j1 = 1; j1 <= n - 10; ++j1) {
            for (int j0 = 0; j0 < j1; ++j0) {
                for (int pa0 = 1; pa0 <= 3; ++pa0) {
                    SynEntry s0 = h_syn[j0][pa0];
                    for (int pa1 = 1; pa1 <= 3; ++pa1) {
                        SynEntry s01 = syn_xor(s0, h_syn[j1][pa1]);
                        uint32_t cbk_L = extract_pref(s01, p) >> p2;
                        h_l2_cbk_off[cbk_L + 1u] += 1u;
                    }
                }
            }
        }
        for (uint32_t c = 0u; c < num_cbk; ++c) h_l2_cbk_off[c + 1u] += h_l2_cbk_off[c];
        HARD_ASSERT(h_l2_cbk_off[num_cbk] == n_l2_s5, "Stage B L2_s5 count mismatch");

        std::vector<uint32_t> cur_l2 = h_l2_cbk_off;
        std::vector<uint32_t> h_l2_pref(n_l2_s5);
        std::vector<uint64_t> h_l2_suff(n_l2_s5);
        std::vector<uint8_t>  h_l2_last(n_l2_s5);
        for (int j1 = 1; j1 <= n - 10; ++j1) {
            for (int j0 = 0; j0 < j1; ++j0) {
                for (int pa0 = 1; pa0 <= 3; ++pa0) {
                    SynEntry s0 = h_syn[j0][pa0];
                    for (int pa1 = 1; pa1 <= 3; ++pa1) {
                        SynEntry s01 = syn_xor(s0, h_syn[j1][pa1]);
                        uint32_t pref_L = extract_pref(s01, p);
                        uint32_t pos = cur_l2[pref_L >> p2]++;
                        h_l2_pref[pos] = pref_L;
                        h_l2_suff[pos] = extract_suff64(s01, p);
                        h_l2_last[pos] = static_cast<uint8_t>(j1);
                    }
                }
            }
        }

        // 3. Build L3 (5 <= j5 < j6 < j7 <= n - 4, sorted by j7 ASC per pref_L)
        //    and R3 (8 <= j8 < j9 < j10 <= n - 1, sorted by j8 DESC per pref_R)
        uint64_t n_lr3 = comb_u64(n - 8, 3) * 27ULL;
        std::vector<uint32_t> h_l3_off(num_bk + 1u, 0u);
        std::vector<uint32_t> h_r3_off(num_bk + 1u, 0u);

        for (int j7 = 7; j7 <= n - 4; ++j7) {
            for (int j6 = 6; j6 < j7; ++j6) {
                for (int j5 = 5; j5 < j6; ++j5) {
                    for (int pa7 = 1; pa7 <= 3; ++pa7) {
                        SynEntry s7 = h_syn[j7][pa7];
                        for (int pa6 = 1; pa6 <= 3; ++pa6) {
                            SynEntry s67 = syn_xor(s7, h_syn[j6][pa6]);
                            for (int pa5 = 1; pa5 <= 3; ++pa5) {
                                SynEntry s = syn_xor(s67, h_syn[j5][pa5]);
                                h_l3_off[extract_pref(s, p) + 1u] += 1u;
                            }
                        }
                    }
                }
            }
        }
        for (int j8 = n - 3; j8 >= 8; --j8) {
            for (int j9 = j8 + 1; j9 <= n - 2; ++j9) {
                for (int j10 = j9 + 1; j10 <= n - 1; ++j10) {
                    for (int pa8 = 1; pa8 <= 3; ++pa8) {
                        SynEntry s8 = h_syn[j8][pa8];
                        for (int pa9 = 1; pa9 <= 3; ++pa9) {
                            SynEntry s89 = syn_xor(s8, h_syn[j9][pa9]);
                            for (int pa10 = 1; pa10 <= 3; ++pa10) {
                                SynEntry s = syn_xor(s89, h_syn[j10][pa10]);
                                h_r3_off[extract_pref(s, p) + 1u] += 1u;
                            }
                        }
                    }
                }
            }
        }

        std::vector<uint32_t> h_nonempty_prefL;
        h_nonempty_prefL.reserve(num_bk);
        for (uint32_t b = 0u; b < num_bk; ++b) {
            if (h_l3_off[b + 1u] > 0u) h_nonempty_prefL.push_back(b);
            h_l3_off[b + 1u] += h_l3_off[b];
            h_r3_off[b + 1u] += h_r3_off[b];
        }
        HARD_ASSERT(h_l3_off[num_bk] == n_lr3 && h_r3_off[num_bk] == n_lr3, "Stage B L3/R3 count mismatch");

        std::vector<uint32_t> cur_l3 = h_l3_off;
        std::vector<uint32_t> cur_r3 = h_r3_off;
        std::vector<uint64_t> h_l3_suff(n_lr3), h_r3_suff(n_lr3);
        std::vector<uint8_t>  h_l3_last(n_lr3), h_l3_first(n_lr3), h_r3_first(n_lr3);

        for (int j7 = 7; j7 <= n - 4; ++j7) {
            for (int j6 = 6; j6 < j7; ++j6) {
                for (int j5 = 5; j5 < j6; ++j5) {
                    for (int pa7 = 1; pa7 <= 3; ++pa7) {
                        SynEntry s7 = h_syn[j7][pa7];
                        for (int pa6 = 1; pa6 <= 3; ++pa6) {
                            SynEntry s67 = syn_xor(s7, h_syn[j6][pa6]);
                            for (int pa5 = 1; pa5 <= 3; ++pa5) {
                                SynEntry s = syn_xor(s67, h_syn[j5][pa5]);
                                uint32_t pos = cur_l3[extract_pref(s, p)]++;
                                h_l3_suff[pos]  = extract_suff64(s, p);
                                h_l3_last[pos]  = static_cast<uint8_t>(j7);
                                h_l3_first[pos] = static_cast<uint8_t>(j5);
                            }
                        }
                    }
                }
            }
        }
        for (int j8 = n - 3; j8 >= 8; --j8) {
            for (int j9 = j8 + 1; j9 <= n - 2; ++j9) {
                for (int j10 = j9 + 1; j10 <= n - 1; ++j10) {
                    for (int pa8 = 1; pa8 <= 3; ++pa8) {
                        SynEntry s8 = h_syn[j8][pa8];
                        for (int pa9 = 1; pa9 <= 3; ++pa9) {
                            SynEntry s89 = syn_xor(s8, h_syn[j9][pa9]);
                            for (int pa10 = 1; pa10 <= 3; ++pa10) {
                                SynEntry s = syn_xor(s89, h_syn[j10][pa10]);
                                uint32_t pos = cur_r3[extract_pref(s, p)]++;
                                h_r3_suff[pos]  = extract_suff64(s, p);
                                h_r3_first[pos] = static_cast<uint8_t>(j8);
                            }
                        }
                    }
                }
            }
        }
        cur_l3.clear(); cur_l3.shrink_to_fit();
        cur_r3.clear(); cur_r3.shrink_to_fit();

        // Upload static Stage B arrays to GPU
        TripleU8* d_r3_s5      = nullptr;
        uint32_t* d_l2_cbk_off = nullptr;
        uint32_t* d_l2_pref    = nullptr;
        uint64_t* d_l2_suff    = nullptr;
        uint8_t*  d_l2_last    = nullptr;

        uint32_t* d_nonempty_L = nullptr;
        uint32_t* d_l3_off     = nullptr;
        uint64_t* d_l3_suff    = nullptr;
        uint8_t*  d_l3_last    = nullptr;
        uint8_t*  d_l3_first   = nullptr;
        uint32_t* d_r3_off     = nullptr;
        uint64_t* d_r3_suff    = nullptr;
        uint8_t*  d_r3_first   = nullptr;

        CUDA_OK(cudaMalloc(&d_r3_s5, std::max<size_t>(1, n_r3_s5) * sizeof(TripleU8)));
        CUDA_OK(cudaMalloc(&d_l2_cbk_off, (num_cbk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l2_pref, std::max<size_t>(1, n_l2_s5) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l2_suff, std::max<size_t>(1, n_l2_s5) * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_l2_last, std::max<size_t>(1, n_l2_s5) * sizeof(uint8_t)));

        CUDA_OK(cudaMalloc(&d_nonempty_L, std::max<size_t>(1, h_nonempty_prefL.size()) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l3_off, (num_bk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l3_suff, std::max<size_t>(1, n_lr3) * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_l3_last, std::max<size_t>(1, n_lr3) * sizeof(uint8_t)));
        CUDA_OK(cudaMalloc(&d_l3_first, std::max<size_t>(1, n_lr3) * sizeof(uint8_t)));
        CUDA_OK(cudaMalloc(&d_r3_off, (num_bk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_r3_suff, std::max<size_t>(1, n_lr3) * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_r3_first, std::max<size_t>(1, n_lr3) * sizeof(uint8_t)));

        if (n_r3_s5 > 0) CUDA_OK(cudaMemcpy(d_r3_s5, h_r3_s5.data(), n_r3_s5 * sizeof(TripleU8), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l2_cbk_off, h_l2_cbk_off.data(), (num_cbk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (n_l2_s5 > 0) {
            CUDA_OK(cudaMemcpy(d_l2_pref, h_l2_pref.data(), n_l2_s5 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_l2_suff, h_l2_suff.data(), n_l2_s5 * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_l2_last, h_l2_last.data(), n_l2_s5 * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
        if (!h_nonempty_prefL.empty()) {
            CUDA_OK(cudaMemcpy(d_nonempty_L, h_nonempty_prefL.data(),
                               h_nonempty_prefL.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        CUDA_OK(cudaMemcpy(d_l3_off, h_l3_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_r3_off, h_r3_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (n_lr3 > 0) {
            CUDA_OK(cudaMemcpy(d_l3_suff, h_l3_suff.data(), n_lr3 * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_l3_last, h_l3_last.data(), n_lr3 * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_l3_first, h_l3_first.data(), n_lr3 * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_r3_suff, h_r3_suff.data(), n_lr3 * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_r3_first, h_r3_first.data(), n_lr3 * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }

        uint32_t num_neL = static_cast<uint32_t>(h_nonempty_prefL.size());
        h_r3_s5.clear(); h_r3_s5.shrink_to_fit();
        h_l2_cbk_off.clear(); h_l2_cbk_off.shrink_to_fit();
        h_l2_pref.clear(); h_l2_pref.shrink_to_fit();
        h_l2_suff.clear(); h_l2_suff.shrink_to_fit();
        h_l2_last.clear(); h_l2_last.shrink_to_fit();
        h_nonempty_prefL.clear(); h_nonempty_prefL.shrink_to_fit();
        h_l3_off.clear(); h_l3_off.shrink_to_fit();
        h_r3_off.clear(); h_r3_off.shrink_to_fit();
        h_l3_suff.clear(); h_l3_suff.shrink_to_fit();
        h_l3_last.clear(); h_l3_last.shrink_to_fit();
        h_l3_first.clear(); h_l3_first.shrink_to_fit();
        h_r3_suff.clear(); h_r3_suff.shrink_to_fit();
        h_r3_first.clear(); h_r3_first.shrink_to_fit();

        // Allocate coarse super-bucket working buffers + 3.0 MiB 8-way FP32 Sector HT
        uint64_t mean_cbk = (total_s5 + num_cbk - 1ULL) / num_cbk;
        uint64_t raw_cap  = (num_cbk == 1u) ? (total_s5 + 1024ULL)
                                            : std::max<uint64_t>(mean_cbk + (mean_cbk / 4ULL) + 65536ULL,
                                                                 std::min<uint64_t>(total_s5 + 1024ULL, 1048576ULL));
        if (raw_cap > 1600000000ULL) raw_cap = 1600000000ULL;

        uint64_t* d_raw_packed = nullptr;
        uint16_t* d_raw_fine   = nullptr;
        uint64_t* d_seg_in     = nullptr;
        uint64_t* d_seg_sorted = nullptr;
        uint32_t* d_fine_hist  = nullptr;
        int*      d_seg_off    = nullptr;
        int*      d_write_cur  = nullptr;
        uint32_t* d_dedup_cnt  = nullptr;

        uint32_t* d_ht              = nullptr;
        uint64_t* d_cands           = nullptr;
        uint32_t  cand_cap          = 1048576u;
        uint32_t* d_cand_cnt        = nullptr;
        uint32_t* d_cand_overflow   = nullptr;
        uint64_t* d_raw_cnt         = nullptr;
        uint64_t* d_insert_failures = nullptr;
        uint64_t* d_verified_hits   = nullptr;
        uint64_t* d_s6_vis0         = nullptr;
        uint64_t* d_s6_visnz        = nullptr;

        CUDA_OK(cudaMalloc(&d_raw_packed, raw_cap * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_raw_fine,   raw_cap * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc(&d_seg_in,     raw_cap * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_seg_sorted, raw_cap * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_fine_hist,  num_fine * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_seg_off,    (num_fine + 1u) * sizeof(int)));
        CUDA_OK(cudaMalloc(&d_write_cur,  num_fine * sizeof(int)));
        CUDA_OK(cudaMalloc(&d_dedup_cnt,  num_fine * sizeof(uint32_t)));

        CUDA_OK(cudaMalloc(&d_ht, HT_SLOTS * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_cands, cand_cap * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_cand_cnt, sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_cand_overflow, sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_raw_cnt, sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_insert_failures, sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_verified_hits, sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_s6_vis0, sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_s6_visnz, sizeof(uint64_t)));

        CUDA_OK(cudaMemset(d_insert_failures, 0, sizeof(uint64_t)));
        CUDA_OK(cudaMemset(d_verified_hits, 0, sizeof(uint64_t)));
        CUDA_OK(cudaMemset(d_cand_overflow, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_s6_vis0, 0, sizeof(uint64_t)));
        CUDA_OK(cudaMemset(d_s6_visnz, 0, sizeof(uint64_t)));

        void*  d_cub_temp   = nullptr;
        size_t cub_temp_cap = 0;

        HARD_ASSERT(coarse_halves >= 1 && coarse_half >= 0 && coarse_half < coarse_halves, "Invalid coarse half/halves");
        uint32_t cbk_lo = static_cast<uint32_t>((static_cast<uint64_t>(num_cbk) * static_cast<uint64_t>(coarse_half)) / static_cast<uint64_t>(coarse_halves));
        uint32_t cbk_hi = static_cast<uint32_t>((static_cast<uint64_t>(num_cbk) * static_cast<uint64_t>(coarse_half + 1)) / static_cast<uint64_t>(coarse_halves));
        bool is_partial = (cbk_lo != 0u || cbk_hi != num_cbk);

        StageBStats st;
        st.p_used  = p;
        st.p1_used = p1;
        st.p2_used = p2;
        st.num_cbk = num_cbk;
        st.cbk_lo  = cbk_lo;
        st.cbk_hi  = cbk_hi;
        st.partial_range = is_partial;

        bool need_bump_p   = false;
        bool stopped_early = false;
        int  sort_end_bit  = std::min(64, std::max(1, r - p) + 8);

        uint64_t total_r3_s5_threads = n_r3_s5 * 27ULL;
        uint32_t emit_s5_grid = static_cast<uint32_t>((total_r3_s5_threads + 255ULL) / 256ULL);

        std::vector<uint32_t> h_fine_hist(num_fine);
        std::vector<int>      h_seg_off(num_fine + 1u);
        std::vector<uint32_t> h_dedup_cnt(num_fine);

        for (uint32_t cbk = cbk_lo; cbk < cbk_hi; ++cbk) {
            if (((cbk - cbk_lo) & 7u) == 0u) {
                std::fprintf(stderr, "[stageB cbk %u/%u range=[%u,%u) p=%d p1=%d]\n", cbk, num_cbk, cbk_lo, cbk_hi, p, p1);
                std::fflush(stderr);
            }
            // In F_4 mode with even p1 & p2, if cbk != 0 and cbk is non-canonical,
            // NONE of the 2^{p2} fine buckets (cbk << p2) | f can be canonical!
            if (f4_used && (p2 % 2) == 0 && cbk != 0u && !is_f4_canonical_pref(cbk, p1)) {
                continue;
            }

            CUDA_OK(cudaMemset(d_raw_cnt, 0, sizeof(uint64_t)));
            CUDA_OK(cudaMemset(d_fine_hist, 0, num_fine * sizeof(uint32_t)));
            if (emit_s5_grid > 0u) {
                emit_s5_coarse_u64_kernel<<<emit_s5_grid, 256>>>(
                    d_r3_s5, static_cast<uint32_t>(n_r3_s5), d_l2_cbk_off, d_l2_pref, d_l2_suff, d_l2_last,
                    p, p2, cbk, d_raw_packed, d_raw_fine, raw_cap, d_raw_cnt, d_fine_hist);
                CUDA_KERNEL_OK();
            }

            uint64_t cnt_cbk = 0ULL;
            CUDA_OK(cudaMemcpy(&cnt_cbk, d_raw_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            if (cnt_cbk > raw_cap) {
                size_t fv = query_free_vram();
                if (cnt_cbk + 65536ULL <= 1600000000ULL &&
                    static_cast<double>(cnt_cbk + 65536ULL) * 26.0 <= 0.78 * static_cast<double>(fv)) {
                    CUDA_OK(cudaFree(d_raw_packed));
                    CUDA_OK(cudaFree(d_raw_fine));
                    CUDA_OK(cudaFree(d_seg_in));
                    CUDA_OK(cudaFree(d_seg_sorted));
                    raw_cap = cnt_cbk + 65536ULL;
                    CUDA_OK(cudaMalloc(&d_raw_packed, raw_cap * sizeof(uint64_t)));
                    CUDA_OK(cudaMalloc(&d_raw_fine,   raw_cap * sizeof(uint16_t)));
                    CUDA_OK(cudaMalloc(&d_seg_in,     raw_cap * sizeof(uint64_t)));
                    CUDA_OK(cudaMalloc(&d_seg_sorted, raw_cap * sizeof(uint64_t)));
                    --cbk;
                    continue;
                } else {
                    HARD_ASSERT(forced_p < 0, "Forced Stage B p caused unrecoverable coarse S_5 overflow");
                    need_bump_p = true;
                    break;
                }
            }

            CUDA_OK(cudaMemcpy(h_fine_hist.data(), d_fine_hist, num_fine * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            h_seg_off[0] = 0;
            for (uint32_t f = 0u; f < num_fine; ++f) {
                h_seg_off[f + 1u] = h_seg_off[f] + static_cast<int>(h_fine_hist[f]);
                uint32_t bk = (cbk << p2) | f;
                if (!f4_used || is_f4_canonical_pref(bk, p)) {
                    if (bk == 0u) st.s5_0 += h_fine_hist[f];
                    else st.s5_nz += h_fine_hist[f];
                }
            }
            HARD_ASSERT(static_cast<uint64_t>(h_seg_off[num_fine]) == cnt_cbk, "Stage B scatter histogram mismatch");

            if (cnt_cbk > 0ULL) {
                CUDA_OK(cudaMemcpy(d_seg_off, h_seg_off.data(), (num_fine + 1u) * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_write_cur, h_seg_off.data(), num_fine * sizeof(int), cudaMemcpyHostToDevice));

                uint32_t sc_grid = static_cast<uint32_t>((cnt_cbk + 255ULL) / 256ULL);
                scatter_s5_fine_u64_kernel<<<sc_grid, 256>>>(d_raw_packed, d_raw_fine, cnt_cbk, d_write_cur, d_seg_in);
                CUDA_KERNEL_OK();

                if (num_fine >= 32u) {
                    size_t needed = 0;
                    CUDA_OK(cub::DeviceSegmentedRadixSort::SortKeys(
                        nullptr, needed, d_seg_in, d_seg_sorted,
                        static_cast<int>(cnt_cbk), static_cast<int>(num_fine),
                        d_seg_off, d_seg_off + 1, 0, sort_end_bit));
                    if (needed > cub_temp_cap) {
                        if (d_cub_temp) CUDA_OK(cudaFree(d_cub_temp));
                        cub_temp_cap = needed + (1ULL << 20);
                        CUDA_OK(cudaMalloc(&d_cub_temp, cub_temp_cap));
                    }
                    CUDA_OK(cub::DeviceSegmentedRadixSort::SortKeys(
                        d_cub_temp, needed, d_seg_in, d_seg_sorted,
                        static_cast<int>(cnt_cbk), static_cast<int>(num_fine),
                        d_seg_off, d_seg_off + 1, 0, sort_end_bit));
                } else {
                    for (uint32_t f = 0u; f < num_fine; ++f) {
                        int beg = h_seg_off[f];
                        int len = h_seg_off[f + 1u] - beg;
                        if (len == 1) {
                            CUDA_OK(cudaMemcpy(d_seg_sorted + beg, d_seg_in + beg, sizeof(uint64_t), cudaMemcpyDeviceToDevice));
                        } else if (len > 1) {
                            uint64_t* dummy_ptr = nullptr;
                            sort_device_keys<uint64_t>(d_seg_in + beg, d_seg_sorted + beg,
                                                       static_cast<uint64_t>(len), sort_end_bit,
                                                       d_cub_temp, cub_temp_cap, dummy_ptr);
                        }
                    }
                }

                // Reuse d_seg_in as d_seg_dedup (read-only d_seg_sorted -> order-preserving d_seg_in)
                dedup_s5_segments_u64_kernel<<<num_fine, 256>>>(d_seg_sorted, d_seg_off, d_seg_in, d_dedup_cnt);
                CUDA_KERNEL_OK();
                CUDA_OK(cudaMemcpy(h_dedup_cnt.data(), d_dedup_cnt, num_fine * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            } else {
                std::fill(h_dedup_cnt.begin(), h_dedup_cnt.end(), 0u);
            }

            // Hard check load <= 0.80 BEFORE building HT for any fine bucket in cbk
            for (uint32_t f = 0u; f < num_fine; ++f) {
                uint32_t bk = (cbk << p2) | f;
                if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
                double load = static_cast<double>(h_dedup_cnt[f]) / static_cast<double>(HT_SLOTS);
                if (load > HT_MAX_LOAD_FACTOR) {
                    HARD_ASSERT(forced_p < 0, "Forced Stage B p exceeded HT max load factor 0.80");
                    need_bump_p = true;
                    break;
                }
            }
            if (need_bump_p) break;

            // Process all canonical fine buckets in cbk (syncing every 64 fine buckets or end of cbk)
            for (uint32_t f = 0u; f < num_fine; ++f) {
                uint32_t bk = (cbk << p2) | f;
                if (f4_used && !is_f4_canonical_pref(bk, p)) continue;

                uint32_t ucnt = h_dedup_cnt[f];
                uint64_t* d_vis_target = (bk == 0u) ? d_s6_vis0 : d_s6_visnz;

                if (ucnt == 0u) {
                    if (num_neL > 0u) {
                        count_s6_empty_s5_kernel<<<num_neL, 256>>>(
                            d_nonempty_L, num_neL, d_l3_off, d_l3_last, d_r3_off, d_r3_first, bk, d_vis_target);
                        CUDA_KERNEL_OK();
                    }
                } else {
                    const uint64_t* d_s5_slice = d_seg_in + h_seg_off[f];
                    CUDA_OK(cudaMemsetAsync(d_ht, 0, HT_SLOTS * sizeof(uint32_t)));
                    CUDA_OK(cudaMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t)));

                    build_ht_s5_u64_kernel<<<(ucnt + 255u) / 256u, 256>>>(
                        d_s5_slice, ucnt, d_ht, d_insert_failures);
                    CUDA_KERNEL_OK();

                    if (num_neL > 0u) {
                        uint32_t probe_grid = (num_neL + STAGEB_PREFS_PER_CTA - 1u) / STAGEB_PREFS_PER_CTA;
                        probe_ht_stageB_u64_kernel<<<probe_grid, STAGEB_CTA_THREADS>>>(
                            d_nonempty_L, num_neL,
                            d_l3_off, d_l3_suff, d_l3_last, d_l3_first,
                            d_r3_off, d_r3_suff, d_r3_first,
                            d_ht, bk, d_cands, cand_cap, d_cand_cnt, d_vis_target);
                        CUDA_KERNEL_OK();

                        verify_stageB_cands_u64_kernel<<<64, 256>>>(
                            d_cands, d_cand_cnt, cand_cap, d_s5_slice, ucnt,
                            d_verified_hits, d_cand_overflow);
                        CUDA_KERNEL_OK();
                    }
                }

                if (((f & 63u) == 63u) || (f + 1u == num_fine)) {
                    uint64_t ins_fail = 0ULL, ver_hits = 0ULL;
                    uint32_t cand_ovf = 0u;
                    CUDA_OK(cudaMemcpy(&ins_fail, d_insert_failures, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                    CUDA_OK(cudaMemcpy(&ver_hits, d_verified_hits, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                    CUDA_OK(cudaMemcpy(&cand_ovf, d_cand_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost));

                    if (ins_fail > 0ULL) {
                        HARD_ASSERT(forced_p < 0, "Forced Stage B p had HT insert_failures > 0");
                        need_bump_p = true;
                        break;
                    }
                    HARD_ASSERT(cand_ovf == 0u, "Stage B FP32 candidate buffer overflow (>1M candidates in 1 fine bucket)");
                    st.hits = ver_hits;
                    if (early_exit_on_hit && st.hits > 0ULL) {
                        stopped_early = true;
                        break;
                    }
                }
            }
            if (need_bump_p || stopped_early) break;
        }

        CUDA_OK(cudaMemcpy(&st.s6_0,  d_s6_vis0,  sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&st.s6_nz, d_s6_visnz, sizeof(uint64_t), cudaMemcpyDeviceToHost));

        if (d_cub_temp) CUDA_OK(cudaFree(d_cub_temp));
        CUDA_OK(cudaFree(d_s6_visnz));
        CUDA_OK(cudaFree(d_s6_vis0));
        CUDA_OK(cudaFree(d_verified_hits));
        CUDA_OK(cudaFree(d_insert_failures));
        CUDA_OK(cudaFree(d_raw_cnt));
        CUDA_OK(cudaFree(d_cand_overflow));
        CUDA_OK(cudaFree(d_cand_cnt));
        CUDA_OK(cudaFree(d_cands));
        CUDA_OK(cudaFree(d_ht));
        CUDA_OK(cudaFree(d_dedup_cnt));
        CUDA_OK(cudaFree(d_write_cur));
        CUDA_OK(cudaFree(d_seg_off));
        CUDA_OK(cudaFree(d_fine_hist));
        CUDA_OK(cudaFree(d_seg_sorted));
        CUDA_OK(cudaFree(d_seg_in));
        CUDA_OK(cudaFree(d_raw_fine));
        CUDA_OK(cudaFree(d_raw_packed));

        CUDA_OK(cudaFree(d_r3_first));
        CUDA_OK(cudaFree(d_r3_suff));
        CUDA_OK(cudaFree(d_r3_off));
        CUDA_OK(cudaFree(d_l3_first));
        CUDA_OK(cudaFree(d_l3_last));
        CUDA_OK(cudaFree(d_l3_suff));
        CUDA_OK(cudaFree(d_l3_off));
        CUDA_OK(cudaFree(d_nonempty_L));
        CUDA_OK(cudaFree(d_l2_last));
        CUDA_OK(cudaFree(d_l2_suff));
        CUDA_OK(cudaFree(d_l2_pref));
        CUDA_OK(cudaFree(d_l2_cbk_off));
        CUDA_OK(cudaFree(d_r3_s5));

        if (need_bump_p) {
            min_p_req = p + (f4_used ? 2 : 1);
            continue;
        }

        if (!stopped_early && !is_partial) {
            if (f4_used) {
                HARD_ASSERT(st.s5_0 + 3ULL * st.s5_nz == total_s5,
                            "Stage B F_4 S_5 conservation mismatch: s5_0 + 3*s5_nz != C(n-6,5)*243");
                HARD_ASSERT(st.s6_0 + 3ULL * st.s6_nz == total_s6,
                            "Stage B F_4 S_6 conservation mismatch: s6_0 + 3*s6_nz != C(n-5,6)*729");
            } else {
                HARD_ASSERT(st.s5_0 + st.s5_nz == total_s5,
                            "Stage B S_5 conservation mismatch: sum_S5 != C(n-6,5)*243");
                HARD_ASSERT(st.s6_0 + st.s6_nz == total_s6,
                            "Stage B S_6 conservation mismatch: sum_S6 != C(n-5,6)*729");
            }
        }
        return st;
    }
}

// ============================================================================
// D in {8, 9, 10} Exact Certifiers (Ball B_3 / B_4 + 3+4 / 4+5 FP32 HT MITM)
// ============================================================================

struct QuadU8 {
    uint8_t i0, i1, i2, i3;
};

__global__ void emit_ball_le4_bucket_kernel(int n,
                                            int max_w,
                                            const QuadU8* __restrict__ d_quads,
                                            uint32_t num_quads,
                                            const TripleU8* __restrict__ d_trips,
                                            uint32_t num_trips,
                                            int p,
                                            uint32_t bk,
                                            Key128* __restrict__ d_keys,
                                            uint64_t keys_cap,
                                            uint64_t* d_emit_cnt,
                                            uint64_t* d_zero_hits) {
    uint64_t n1 = static_cast<uint64_t>(n) * 3ULL;
    uint64_t n2 = (static_cast<uint64_t>(n) * static_cast<uint64_t>(n - 1) / 2ULL) * 9ULL;
    uint64_t n3 = (max_w >= 3) ? (static_cast<uint64_t>(num_trips) * 27ULL) : 0ULL;
    uint64_t n4 = (max_w >= 4) ? (static_cast<uint64_t>(num_quads) * 81ULL) : 0ULL;
    uint64_t total = n1 + n2 + n3 + n4;

    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    SynEntry s = syn_zero();
    if (tid < n1) {
        int q = static_cast<int>(tid / 3ULL);
        int pa = static_cast<int>(tid % 3ULL) + 1;
        s = d_syn[q][pa];
    } else if (tid < n1 + n2) {
        uint64_t u = tid - n1;
        uint64_t pair_idx = u / 9ULL;
        uint32_t rem = static_cast<uint32_t>(u % 9ULL);
        // Decode pair_idx -> 0 <= q0 < q1 < n via triangular root
        int q1 = static_cast<int>((1.0 + std::sqrt(1.0 + 8.0 * static_cast<double>(pair_idx))) * 0.5);
        while (static_cast<uint64_t>(q1) * (q1 - 1) / 2ULL > pair_idx) --q1;
        while (static_cast<uint64_t>(q1 + 1) * q1 / 2ULL <= pair_idx) ++q1;
        int q0 = static_cast<int>(pair_idx - static_cast<uint64_t>(q1) * (q1 - 1) / 2ULL);
        s = syn_xor(d_syn[q0][(rem % 3u) + 1u], d_syn[q1][(rem / 3u) + 1u]);
    } else if (tid < n1 + n2 + n3) {
        uint64_t u = tid - (n1 + n2);
        TripleU8 tr = d_trips[u / 27ULL];
        uint32_t rem = static_cast<uint32_t>(u % 27ULL);
        s = syn_xor(syn_xor(d_syn[tr.i2][(rem % 3u) + 1u],
                            d_syn[tr.i3][((rem / 3u) % 3u) + 1u]),
                    d_syn[tr.i4][(rem / 9u) + 1u]);
    } else {
        uint64_t u = tid - (n1 + n2 + n3);
        QuadU8 qd = d_quads[u / 81ULL];
        uint32_t rem = static_cast<uint32_t>(u % 81ULL);
        s = syn_xor(syn_xor(d_syn[qd.i0][(rem % 3u) + 1u],
                            d_syn[qd.i1][((rem / 3u) % 3u) + 1u]),
                    syn_xor(d_syn[qd.i2][((rem / 9u) % 3u) + 1u],
                            d_syn[qd.i3][(rem / 27u) + 1u]));
    }

    if (extract_pref(s, p) != bk) return;
    Key128 suff = extract_suff128(s, p);
    if (bk == 0u && key_is_zero(suff)) {
        atomicAddU64(d_zero_hits, 1ULL);
    }
    uint64_t pos = atomicAddU64(d_emit_cnt, 1ULL);
    if (pos < keys_cap) {
        d_keys[pos] = suff;
    }
}

static uint64_t certify_ball_le4(int n, int max_w, bool f4_used) {
    HARD_ASSERT(max_w == 3 || max_w == 4, "certify_ball_le4 max_w must be 3 or 4");
    uint64_t expected_total = 0ULL;
    uint64_t pw3 = 1ULL;
    for (int w = 1; w <= max_w; ++w) {
        pw3 *= 3ULL;
        expected_total += comb_u64(n, w) * pw3;
    }

    int p = 0;
    size_t free_vram = query_free_vram();
    while (p < 14) {
        double mean_bk = static_cast<double>(expected_total) / static_cast<double>(1ULL << p);
        if (mean_bk * 1.30 * sizeof(Key128) <= 0.45 * static_cast<double>(free_vram) &&
            mean_bk <= 40000000.0) {
            break;
        }
        p += (f4_used ? 2 : 1);
    }

    std::vector<TripleU8> h_trips;
    h_trips.reserve(comb_u64(n, 3));
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            for (int k = j + 1; k < n; ++k)
                h_trips.push_back(TripleU8{static_cast<uint8_t>(i), static_cast<uint8_t>(j), static_cast<uint8_t>(k), 0u});

    std::vector<QuadU8> h_quads;
    if (max_w == 4) {
        h_quads.reserve(comb_u64(n, 4));
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                for (int k = j + 1; k < n; ++k)
                    for (int l = k + 1; l < n; ++l)
                        h_quads.push_back(QuadU8{static_cast<uint8_t>(i), static_cast<uint8_t>(j),
                                                 static_cast<uint8_t>(k), static_cast<uint8_t>(l)});
    }

    TripleU8* d_trips = nullptr;
    QuadU8*   d_quads = nullptr;
    CUDA_OK(cudaMalloc(&d_trips, std::max<size_t>(1, h_trips.size()) * sizeof(TripleU8)));
    CUDA_OK(cudaMemcpy(d_trips, h_trips.data(), h_trips.size() * sizeof(TripleU8), cudaMemcpyHostToDevice));
    if (max_w == 4) {
        CUDA_OK(cudaMalloc(&d_quads, std::max<size_t>(1, h_quads.size()) * sizeof(QuadU8)));
        CUDA_OK(cudaMemcpy(d_quads, h_quads.data(), h_quads.size() * sizeof(QuadU8), cudaMemcpyHostToDevice));
    }

    uint32_t num_bk = 1u << p;
    uint64_t keys_cap = (p == 0) ? (expected_total + 1024ULL)
                                 : std::max<uint64_t>((expected_total / num_bk) * 2ULL + 65536ULL,
                                                      std::min<uint64_t>(expected_total + 1024ULL, 2097152ULL));
    Key128* d_keys = nullptr;
    uint64_t* d_cnts = nullptr;
    CUDA_OK(cudaMalloc(&d_keys, keys_cap * sizeof(Key128)));
    CUDA_OK(cudaMalloc(&d_cnts, 3 * sizeof(uint64_t)));

    uint64_t hits = 0ULL, em0 = 0ULL, emnz = 0ULL;
    bool stopped = false;
    uint32_t grid = static_cast<uint32_t>((expected_total + 255ULL) / 256ULL);

    for (uint32_t bk = 0u; bk < num_bk; ++bk) {
        if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
        CUDA_OK(cudaMemset(d_cnts, 0, 3 * sizeof(uint64_t)));
        emit_ball_le4_bucket_kernel<<<grid, 256>>>(
            n, max_w, d_quads, static_cast<uint32_t>(h_quads.size()),
            d_trips, static_cast<uint32_t>(h_trips.size()),
            p, bk, d_keys, keys_cap, &d_cnts[0], &d_cnts[1]);
        CUDA_KERNEL_OK();

        uint64_t h_c[2] = {0ULL, 0ULL};
        CUDA_OK(cudaMemcpy(h_c, d_cnts, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        if (h_c[0] > keys_cap) {
            CUDA_OK(cudaFree(d_keys));
            keys_cap = h_c[0] + 65536ULL;
            CUDA_OK(cudaMalloc(&d_keys, keys_cap * sizeof(Key128)));
            --bk;
            continue;
        }
        if (bk == 0u) em0 += h_c[0]; else emnz += h_c[0];

        uint64_t dups = 0ULL;
        if (h_c[0] > 1ULL) {
            thrust::device_ptr<Key128> beg = thrust::device_pointer_cast(d_keys);
            thrust::sort(thrust::device, beg, beg + h_c[0]);
            uint32_t dgrid = static_cast<uint32_t>(std::min<uint64_t>((h_c[0] + 255ULL) / 256ULL, 65535ULL));
            count_adjacent_dups_kernel<Key128><<<dgrid, 256>>>(d_keys, h_c[0], &d_cnts[2]);
            CUDA_KERNEL_OK();
            CUDA_OK(cudaMemcpy(&dups, &d_cnts[2], sizeof(uint64_t), cudaMemcpyDeviceToHost));
        }
        hits += h_c[1] + dups;
        if (hits > 0ULL) { stopped = true; break; }
    }

    if (!stopped) {
        if (f4_used) HARD_ASSERT(em0 + 3ULL * emnz == expected_total, "B_le4 F_4 conservation mismatch");
        else HARD_ASSERT(em0 + emnz == expected_total, "B_le4 conservation mismatch");
    }

    CUDA_OK(cudaFree(d_cnts));
    CUDA_OK(cudaFree(d_keys));
    if (d_quads) CUDA_OK(cudaFree(d_quads));
    CUDA_OK(cudaFree(d_trips));
    return hits;
}

// Probe wt == 7 (3 + 4, D = 8) or wt == 9 (4 + 5, D = 10) using 3.0 MiB 8-way FP32 Sector HT
__global__ void probe_small_even_stageB_kernel(int b_wt,
                                               const QuadU8* __restrict__ d_b4_quads,
                                               uint32_t num_b4_quads,
                                               const TripleU8* __restrict__ d_b5_r3,
                                               uint32_t num_b5_r3,
                                               const uint32_t* __restrict__ d_b5_l2_off,
                                               const Key128* __restrict__ d_b5_l2_suff,
                                               const uint8_t* __restrict__ d_b5_l2_first,
                                               const uint8_t* __restrict__ d_b5_l2_last,
                                               int p,
                                               uint32_t bk,
                                               const uint32_t* __restrict__ d_ht,
                                               Cand128* __restrict__ d_cands,
                                               uint32_t cand_cap,
                                               uint32_t* __restrict__ d_cand_cnt,
                                               uint64_t* __restrict__ d_vis) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b_wt == 4) {
        uint64_t total = static_cast<uint64_t>(num_b4_quads) * 81ULL;
        if (tid >= total) return;
        QuadU8 qd = d_b4_quads[tid / 81ULL];
        uint32_t rem = static_cast<uint32_t>(tid % 81ULL);
        SynEntry s = syn_xor(syn_xor(d_syn[qd.i0][(rem % 3u) + 1u],
                                     d_syn[qd.i1][((rem / 3u) % 3u) + 1u]),
                             syn_xor(d_syn[qd.i2][((rem / 9u) % 3u) + 1u],
                                     d_syn[qd.i3][(rem / 27u) + 1u]));
        if (extract_pref(s, p) != bk) return;
        atomicAddU64(d_vis, 1ULL);
        Key128 suff = extract_suff128(s, p);
        uint32_t s0, fp;
        ht_hash_key128(suff, s0, fp);
        if (ht_probe_slot(d_ht, s0, fp)) {
            uint32_t slot = atomicAdd(d_cand_cnt, 1u);
            if (slot < cand_cap) d_cands[slot] = Cand128{suff, qd.i0, {0,0,0,0,0,0,0}};
        }
    } else {
        // b_wt == 5: L2 (4 <= j4 < j5 <= n-4) + R3 (6 <= j6 < j7 < j8 <= n-1), join j5 < j6
        uint64_t total = static_cast<uint64_t>(num_b5_r3) * 27ULL;
        if (tid >= total) return;
        TripleU8 tr = d_b5_r3[tid / 27ULL];
        uint32_t rem = static_cast<uint32_t>(tid % 27ULL);
        SynEntry sr = syn_xor(syn_xor(d_syn[tr.i2][(rem % 3u) + 1u],
                                      d_syn[tr.i3][((rem / 3u) % 3u) + 1u]),
                              d_syn[tr.i4][(rem / 9u) + 1u]);
        uint32_t pref_R = extract_pref(sr, p);
        Key128   suff_R = extract_suff128(sr, p);
        uint32_t need_L = bk ^ pref_R;
        uint32_t beg = d_b5_l2_off[need_L], end = d_b5_l2_off[need_L + 1u];
        uint64_t lvis = 0ULL;
        for (uint32_t k = beg; k < end; ++k) {
            if (d_b5_l2_last[k] >= tr.i2) break;
            lvis += 1ULL;
            Key128 suff = suff_R ^ d_b5_l2_suff[k];
            uint32_t s0, fp;
            ht_hash_key128(suff, s0, fp);
            if (ht_probe_slot(d_ht, s0, fp)) {
                uint32_t slot = atomicAdd(d_cand_cnt, 1u);
                if (slot < cand_cap) d_cands[slot] = Cand128{suff, d_b5_l2_first[k], {0,0,0,0,0,0,0}};
            }
        }
        if (lvis > 0ULL) atomicAddU64(d_vis, lvis);
    }
}

static uint64_t certify_d8_or_d10(int n, const SynEntry h_syn[256][4], int D, bool f4_used) {
    HARD_ASSERT(D == 8 || D == 10, "certify_d8_or_d10 expects D in {8, 10}");
    int a_wt = (D == 8) ? 3 : 4;
    int b_wt = (D == 8) ? 4 : 5;
    HARD_ASSERT(n >= D - 1, "n too small for D=8/10");

    uint64_t stageA_hits = certify_ball_le4(n, a_wt, f4_used);
    if (stageA_hits > 0ULL) return stageA_hits;

    uint64_t total_sa = comb_u64(n - b_wt, a_wt) * ((a_wt == 3) ? 27ULL : 81ULL);
    uint64_t total_sb = comb_u64(n - a_wt, b_wt) * ((b_wt == 4) ? 81ULL : 243ULL);

    int p = 0;
    while (static_cast<double>(total_sa) / static_cast<double>(1ULL << p) > 0.50 * HT_SLOTS) {
        p += (f4_used ? 2 : 1);
    }
    if (f4_used && (p % 2) != 0) ++p;
    uint32_t num_bk = 1u << p;

    // Build S_a (0 <= j0 < ... < j_{a-1} <= n - 1 - b_wt) bucketed by pref
    std::vector<std::vector<S5Entry128>> sa_bk(num_bk);
    if (a_wt == 3) {
        for (int j0 = 0; j0 <= n - 7; ++j0)
            for (int j1 = j0 + 1; j1 <= n - 6; ++j1)
                for (int j2 = j1 + 1; j2 <= n - 5; ++j2)
                    for (int p0 = 1; p0 <= 3; ++p0)
                        for (int p1 = 1; p1 <= 3; ++p1)
                            for (int p2 = 1; p2 <= 3; ++p2) {
                                SynEntry s = syn_xor(syn_xor(h_syn[j0][p0], h_syn[j1][p1]), h_syn[j2][p2]);
                                uint32_t bk = extract_pref(s, p);
                                if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
                                sa_bk[bk].push_back(S5Entry128{extract_suff128(s, p), static_cast<uint8_t>(j2), {0,0,0,0,0,0,0}});
                            }
    } else {
        for (int j0 = 0; j0 <= n - 9; ++j0)
            for (int j1 = j0 + 1; j1 <= n - 8; ++j1)
                for (int j2 = j1 + 1; j2 <= n - 7; ++j2)
                    for (int j3 = j2 + 1; j3 <= n - 6; ++j3)
                        for (int p0 = 1; p0 <= 3; ++p0)
                            for (int p1 = 1; p1 <= 3; ++p1)
                                for (int p2 = 1; p2 <= 3; ++p2)
                                    for (int p3 = 1; p3 <= 3; ++p3) {
                                        SynEntry s = syn_xor(syn_xor(h_syn[j0][p0], h_syn[j1][p1]),
                                                             syn_xor(h_syn[j2][p2], h_syn[j3][p3]));
                                        uint32_t bk = extract_pref(s, p);
                                        if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
                                        sa_bk[bk].push_back(S5Entry128{extract_suff128(s, p), static_cast<uint8_t>(j3), {0,0,0,0,0,0,0}});
                                    }
    }

    // Prepare S_b device structures
    QuadU8*   d_b4_quads = nullptr;
    uint32_t  num_b4_quads = 0u;
    TripleU8* d_b5_r3 = nullptr;
    uint32_t  num_b5_r3 = 0u;
    uint32_t* d_b5_l2_off = nullptr;
    Key128*   d_b5_l2_suff = nullptr;
    uint8_t*  d_b5_l2_first = nullptr;
    uint8_t*  d_b5_l2_last = nullptr;

    if (b_wt == 4) {
        std::vector<QuadU8> hq;
        hq.reserve(comb_u64(n - 3, 4));
        for (int i0 = 3; i0 <= n - 4; ++i0)
            for (int i1 = i0 + 1; i1 <= n - 3; ++i1)
                for (int i2 = i1 + 1; i2 <= n - 2; ++i2)
                    for (int i3 = i2 + 1; i3 <= n - 1; ++i3)
                        hq.push_back(QuadU8{static_cast<uint8_t>(i0), static_cast<uint8_t>(i1),
                                            static_cast<uint8_t>(i2), static_cast<uint8_t>(i3)});
        num_b4_quads = static_cast<uint32_t>(hq.size());
        CUDA_OK(cudaMalloc(&d_b4_quads, std::max<size_t>(1, hq.size()) * sizeof(QuadU8)));
        CUDA_OK(cudaMemcpy(d_b4_quads, hq.data(), hq.size() * sizeof(QuadU8), cudaMemcpyHostToDevice));
    } else {
        // S_5 on [4..n-1]: L2 (4 <= j4 < j5 <= n-4, sorted by j5 ASC) + R3 (6 <= j6 < j7 < j8 <= n-1)
        std::vector<TripleU8> hr3;
        for (int j6 = 6; j6 <= n - 3; ++j6)
            for (int j7 = j6 + 1; j7 <= n - 2; ++j7)
                for (int j8 = j7 + 1; j8 <= n - 1; ++j8)
                    hr3.push_back(TripleU8{static_cast<uint8_t>(j6), static_cast<uint8_t>(j7), static_cast<uint8_t>(j8), 0u});
        num_b5_r3 = static_cast<uint32_t>(hr3.size());
        CUDA_OK(cudaMalloc(&d_b5_r3, std::max<size_t>(1, hr3.size()) * sizeof(TripleU8)));
        CUDA_OK(cudaMemcpy(d_b5_r3, hr3.data(), hr3.size() * sizeof(TripleU8), cudaMemcpyHostToDevice));

        std::vector<uint32_t> hoff(num_bk + 1u, 0u);
        for (int j5 = 5; j5 <= n - 4; ++j5)
            for (int j4 = 4; j4 < j5; ++j4)
                for (int p4 = 1; p4 <= 3; ++p4)
                    for (int p5 = 1; p5 <= 3; ++p5)
                        hoff[extract_pref(syn_xor(h_syn[j4][p4], h_syn[j5][p5]), p) + 1u]++;
        for (uint32_t b = 0u; b < num_bk; ++b) hoff[b + 1u] += hoff[b];
        uint32_t nl2 = hoff[num_bk];
        std::vector<uint32_t> cur = hoff;
        std::vector<Key128> hsuff(nl2);
        std::vector<uint8_t> hfirst(nl2), hlast(nl2);
        for (int j5 = 5; j5 <= n - 4; ++j5)
            for (int j4 = 4; j4 < j5; ++j4)
                for (int p4 = 1; p4 <= 3; ++p4)
                    for (int p5 = 1; p5 <= 3; ++p5) {
                        SynEntry s = syn_xor(h_syn[j4][p4], h_syn[j5][p5]);
                        uint32_t pos = cur[extract_pref(s, p)]++;
                        hsuff[pos]  = extract_suff128(s, p);
                        hfirst[pos] = static_cast<uint8_t>(j4);
                        hlast[pos]  = static_cast<uint8_t>(j5);
                    }
        CUDA_OK(cudaMalloc(&d_b5_l2_off, (num_bk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_b5_l2_suff, std::max<size_t>(1, nl2) * sizeof(Key128)));
        CUDA_OK(cudaMalloc(&d_b5_l2_first, std::max<size_t>(1, nl2)));
        CUDA_OK(cudaMalloc(&d_b5_l2_last, std::max<size_t>(1, nl2)));
        CUDA_OK(cudaMemcpy(d_b5_l2_off, hoff.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_b5_l2_suff, hsuff.data(), nl2 * sizeof(Key128), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_b5_l2_first, hfirst.data(), nl2, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_b5_l2_last, hlast.data(), nl2, cudaMemcpyHostToDevice));
    }

    uint32_t* d_ht = nullptr;
    uint32_t* d_cand_cnt = nullptr;
    uint64_t* d_ins_fail = nullptr;
    uint64_t* d_vis = nullptr;
    uint32_t  cand_cap = 262144u;
    Cand128*  d_cands = nullptr;
    CUDA_OK(cudaMalloc(&d_ht, HT_SLOTS * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_cand_cnt, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_ins_fail, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_vis, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_cands, cand_cap * sizeof(Cand128)));

    uint64_t hits = 0ULL, sa0 = 0ULL, sanz = 0ULL, sb0 = 0ULL, sbnz = 0ULL;
    uint64_t probe_threads = (b_wt == 4) ? (static_cast<uint64_t>(num_b4_quads) * 81ULL)
                                         : (static_cast<uint64_t>(num_b5_r3) * 27ULL);
    uint32_t probe_grid = static_cast<uint32_t>((probe_threads + 255ULL) / 256ULL);

    for (uint32_t bk = 0u; bk < num_bk; ++bk) {
        if (f4_used && !is_f4_canonical_pref(bk, p)) continue;
        auto& vec = sa_bk[bk];
        if (bk == 0u) sa0 += vec.size(); else sanz += vec.size();
        std::sort(vec.begin(), vec.end());
        size_t w = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i == 0 || vec[i].suff != vec[i - 1].suff) vec[w++] = vec[i];
        }
        vec.resize(w);
        HARD_ASSERT(static_cast<double>(w) <= HT_MAX_LOAD_FACTOR * HT_SLOTS, "D=8/10 HT load > 0.80");

        CUDA_OK(cudaMemset(d_ht, 0, HT_SLOTS * sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_cand_cnt, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_ins_fail, 0, sizeof(uint64_t)));
        CUDA_OK(cudaMemset(d_vis, 0, sizeof(uint64_t)));

        if (w > 0) {
            S5Entry128* d_sa = nullptr;
            CUDA_OK(cudaMalloc(&d_sa, w * sizeof(S5Entry128)));
            CUDA_OK(cudaMemcpy(d_sa, vec.data(), w * sizeof(S5Entry128), cudaMemcpyHostToDevice));
            build_ht_s5_128_kernel<<<static_cast<uint32_t>((w + 255) / 256), 256>>>(
                d_sa, static_cast<uint32_t>(w), d_ht, d_ins_fail);
            CUDA_KERNEL_OK();
            CUDA_OK(cudaFree(d_sa));
            uint64_t fails = 0ULL;
            CUDA_OK(cudaMemcpy(&fails, d_ins_fail, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            HARD_ASSERT(fails == 0ULL, "D=8/10 HT insert failure");
        }

        if (probe_grid > 0u) {
            probe_small_even_stageB_kernel<<<probe_grid, 256>>>(
                b_wt, d_b4_quads, num_b4_quads, d_b5_r3, num_b5_r3,
                d_b5_l2_off, d_b5_l2_suff, d_b5_l2_first, d_b5_l2_last,
                p, bk, d_ht, d_cands, cand_cap, d_cand_cnt, d_vis);
            CUDA_KERNEL_OK();
        }

        uint64_t vis = 0ULL;
        uint32_t ccnt = 0u;
        CUDA_OK(cudaMemcpy(&vis, d_vis, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&ccnt, d_cand_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        HARD_ASSERT(ccnt <= cand_cap, "D=8/10 candidate overflow");
        if (bk == 0u) sb0 += vis; else sbnz += vis;

        if (w > 0 && ccnt > 0u) {
            std::vector<Cand128> hc(ccnt);
            CUDA_OK(cudaMemcpy(hc.data(), d_cands, ccnt * sizeof(Cand128), cudaMemcpyDeviceToHost));
            for (const auto& c : hc) {
                auto it = std::lower_bound(vec.begin(), vec.end(), S5Entry128{c.suff, 0u, {0,0,0,0,0,0,0}},
                                           [](const S5Entry128& a, const S5Entry128& b) { return a.suff < b.suff; });
                if (it != vec.end() && it->suff == c.suff && it->j4 < c.j5) {
                    hits += 1ULL;
                }
            }
        }
        if (hits > 0ULL) break;
    }

    if (hits == 0ULL) {
        if (f4_used) {
            HARD_ASSERT(sa0 + 3ULL * sanz == total_sa, "D=8/10 F_4 S_a conservation mismatch");
            HARD_ASSERT(sb0 + 3ULL * sbnz == total_sb, "D=8/10 F_4 S_b conservation mismatch");
        } else {
            HARD_ASSERT(sa0 + sanz == total_sa, "D=8/10 S_a conservation mismatch");
            HARD_ASSERT(sb0 + sbnz == total_sb, "D=8/10 S_b conservation mismatch");
        }
    }

    CUDA_OK(cudaFree(d_cands));
    CUDA_OK(cudaFree(d_vis));
    CUDA_OK(cudaFree(d_ins_fail));
    CUDA_OK(cudaFree(d_cand_cnt));
    CUDA_OK(cudaFree(d_ht));
    if (d_b4_quads) CUDA_OK(cudaFree(d_b4_quads));
    if (d_b5_r3) CUDA_OK(cudaFree(d_b5_r3));
    if (d_b5_l2_off) CUDA_OK(cudaFree(d_b5_l2_off));
    if (d_b5_l2_suff) CUDA_OK(cudaFree(d_b5_l2_suff));
    if (d_b5_l2_first) CUDA_OK(cudaFree(d_b5_l2_first));
    if (d_b5_l2_last) CUDA_OK(cudaFree(d_b5_l2_last));
    return hits;
}

// ============================================================================
// Top-Level Code Distance Certifier Dispatch (D in {8, 9, 10, 11, 12})
// ============================================================================

struct CertRunResult {
    uint64_t hits = 0ULL;
    uint64_t stageA_hits = 0ULL;
    bool     stageA_skipped = false;
    bool     f4_used = false;
    std::string scrambler_tag;
    SynEntry h_syn[256][4];
    StageBStats stB;
};

static CertRunResult prepare_and_certify_code(const Code& c,
                                              int D,
                                              bool allow_f4,
                                              bool require_f4,
                                              uint64_t seed,
                                              bool skip_cert_only_witness = false,
                                              int coarse_halves = 1,
                                              int coarse_half = 0,
                                              int forced_p = -1,
                                              int forced_p1 = -1,
                                              bool skip_stageA = false) {
    HARD_ASSERT(D >= 8 && D <= 12, "Supported target distance D must be in {8, 9, 10, 11, 12}");
    CertRunResult res;
    Rng64 rng(seed);

    bool use_f4 = false;
    std::vector<SympRow> H_paired;
    if (allow_f4 || require_f4) {
        bool f4_ok = validate_f4_code_host(c.H_rev, c.n, c.r, &H_paired);
        if (require_f4) {
            HARD_ASSERT(f4_ok, "--f4-skip hard gate rejected code (odd r or non-F_4-equivariant H)");
        }
        use_f4 = f4_ok;
    }
    res.f4_used = use_f4;

    MatF2 M2, M2_inv;
    if (use_f4) {
        sample_uniform_glr_f4(c.r / 2, rng, M2, M2_inv);
        compute_scrambled_dsyn_host(H_paired, c.n, c.r, M2, res.h_syn);
        HARD_ASSERT(validate_f4_dsyn_host(res.h_syn, c.n),
                    "F_4 hard gate failed: scrambled d_syn failed omega equivariance check!");
    } else {
        sample_uniform_glr_f2(c.r, rng, M2, M2_inv);
        compute_scrambled_dsyn_host(c.H_rev, c.n, c.r, M2, res.h_syn);
    }
    upload_dsyn_to_device(res.h_syn);

    std::ostringstream tag;
    tag << (use_f4 ? "GL_F4_UNIFORM_REV_0x" : "GL_F2_UNIFORM_REV_0x")
        << std::hex << std::setw(16) << std::setfill('0') << seed;
    if (skip_cert_only_witness) tag << "_ONLY_WITNESS";
    res.scrambler_tag = tag.str();

    if (skip_cert_only_witness) {
        res.hits = 0ULL;
        return res;
    }

    if (D == 8 || D == 10) {
        res.hits = certify_d8_or_d10(c.n, res.h_syn, D, use_f4);
    } else if (D == 9) {
        res.hits = certify_ball_le4(c.n, 4, use_f4);
    } else if (D == 11) {
        Ball5Stats st = certify_ball5_l2_r3(c.n, c.r, res.h_syn, use_f4, /*early_exit=*/true);
        res.hits = st.hits;
    } else if (D == 12) {
        res.stageA_skipped = skip_stageA;
        if (!skip_stageA) {
            Ball5Stats stA = certify_ball5_l2_r3(c.n, c.r, res.h_syn, use_f4, /*early_exit=*/true);
            res.stageA_hits = stA.hits;
            if (stA.hits > 0ULL) {
                res.hits = stA.hits;
                return res;
            }
        }
        res.stB = certify_d12_stageB(c.n, c.r, res.h_syn, use_f4, /*early_exit=*/true,
                                     forced_p, forced_p1, coarse_halves, coarse_half);
        res.hits = res.stB.hits;
    }
    return res;
}

// ============================================================================
// Chunked GPU Witness Extractor (find_witness_gpu, D in {8..12})
// ============================================================================
// Packs up to 6 (q_rev, pauli) pairs in 60 bits of uint64_t:
//   pair m in [0..w-1]: bits [10*m + 7 : 10*m] = q_rev (0..254), bits [10*m + 9 : 10*m + 8] = pauli (1..3).

__host__ __device__ __forceinline__ uint64_t pack_pauli_pair(int slot, uint8_t q_rev, uint8_t pauli) {
    uint64_t v = static_cast<uint64_t>(q_rev) | (static_cast<uint64_t>(pauli & 3u) << 8);
    return v << (10 * slot);
}

struct WitSideItem {
    Key128   suff;
    uint64_t desc;
    uint8_t  first_q;
    uint8_t  last_q;
    uint8_t  pad[6];

    __host__ __device__ __forceinline__ bool operator<(const WitSideItem& o) const {
        if (suff != o.suff) return suff < o.suff;
        return last_q < o.last_q;
    }
};

struct WitCandPair {
    Key128   suff_B;
    uint64_t desc_B;
    uint8_t  first_B;
    uint8_t  pad[7];
};

__global__ void build_wit_ht_kernel(const WitSideItem* __restrict__ d_items,
                                    uint32_t n_items,
                                    uint32_t* __restrict__ d_ht,
                                    uint64_t* __restrict__ d_ins_fail) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;
    if (idx > 0u && d_items[idx].suff == d_items[idx - 1u].suff) return;
    uint32_t s0, fp;
    ht_hash_key128(d_items[idx].suff, s0, fp);
    ht_insert_slot(d_ht, s0, fp, d_ins_fail);
}

// Tiled SMEM witness probe over L_{b1}(V)[pref_L] x R_{b2}(V)[pref_R = bk ^ pref_L]
__global__ void probe_wit_lr_kernel(const uint32_t* __restrict__ d_neL,
                                    uint32_t num_neL,
                                    const uint32_t* __restrict__ d_l_off,
                                    const WitSideItem* __restrict__ d_l,
                                    const uint32_t* __restrict__ d_r_off,
                                    const WitSideItem* __restrict__ d_r,
                                    int b1_wt,
                                    const uint32_t* __restrict__ d_ht,
                                    uint32_t bk,
                                    WitCandPair* __restrict__ d_cands,
                                    uint32_t cand_cap,
                                    uint32_t* __restrict__ d_cand_cnt) {
    if (blockIdx.x >= num_neL) return;
    uint32_t pref_L = d_neL[blockIdx.x];
    uint32_t pref_R = bk ^ pref_L;
    uint32_t lb = d_l_off[pref_L], le = d_l_off[pref_L + 1u];
    uint32_t rb = d_r_off[pref_R], re = d_r_off[pref_R + 1u];
    uint32_t nL = le - lb, nR = re - rb;
    if (nL == 0u || nR == 0u) return;

    __shared__ Key128   sm_r_suff[64];
    __shared__ uint64_t sm_r_desc[64];
    __shared__ uint8_t  sm_r_first[64];

    uint32_t tid = threadIdx.x;
    int shift_bits = 10 * b1_wt;

    for (uint32_t tl = 0u; tl < nL; tl += blockDim.x) {
        bool validL = (tl + tid < nL);
        WitSideItem li{};
        if (validL) li = d_l[lb + tl + tid];

        for (uint32_t tr = 0u; tr < nR; tr += 64u) {
            uint32_t cntR = (nR - tr < 64u) ? (nR - tr) : 64u;
            if (tid < cntR) {
                WitSideItem ri = d_r[rb + tr + tid];
                sm_r_suff[tid]  = ri.suff;
                sm_r_desc[tid]  = ri.desc;
                sm_r_first[tid] = ri.first_q;
            }
            __syncthreads();

            if (validL) {
                for (uint32_t b = 0u; b < cntR; ++b) {
                    if (sm_r_first[b] <= li.last_q) break; // R sorted DESC by first_q (positions in V)!
                    Key128 suff = li.suff ^ sm_r_suff[b];
                    uint32_t s0, fp;
                    ht_hash_key128(suff, s0, fp);
                    if (ht_probe_slot(d_ht, s0, fp)) {
                        uint32_t slot = atomicAdd(d_cand_cnt, 1u);
                        if (slot < cand_cap) {
                            uint64_t full_desc = li.desc | (sm_r_desc[b] << shift_bits);
                            d_cands[slot] = WitCandPair{suff, full_desc, li.first_q, {0,0,0,0,0,0,0}};
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Enumerate all w-tuples (w in {2, 3}) from subset Q[0..m-1], bucketed by p bits of h_syn.
// If sort_desc_first == false: ordered by last position ASC; if true: ordered by first position DESC.
static void build_wit_half_buckets(const std::vector<uint8_t>& Q,
                                   int w,
                                   int p,
                                   bool sort_desc_first,
                                   const SynEntry h_syn[256][4],
                                   std::vector<uint32_t>& out_off,
                                   std::vector<WitSideItem>& out_items) {
    HARD_ASSERT(w == 2 || w == 3, "build_wit_half_buckets expects w in {2, 3}");
    uint32_t num_bk = 1u << p;
    int m = static_cast<int>(Q.size());
    out_off.assign(num_bk + 1u, 0u);
    if (m < w) {
        out_items.clear();
        return;
    }

    auto visit_all = [&](auto&& fn) {
        if (w == 2) {
            if (!sort_desc_first) {
                for (int i1 = 1; i1 < m; ++i1)
                    for (int i0 = 0; i0 < i1; ++i0)
                        for (int p0 = 1; p0 <= 3; ++p0)
                            for (int p1 = 1; p1 <= 3; ++p1)
                                fn(i0, i1, -1, p0, p1, 0);
            } else {
                for (int i0 = m - 2; i0 >= 0; --i0)
                    for (int i1 = i0 + 1; i1 < m; ++i1)
                        for (int p0 = 1; p0 <= 3; ++p0)
                            for (int p1 = 1; p1 <= 3; ++p1)
                                fn(i0, i1, -1, p0, p1, 0);
            }
        } else {
            if (!sort_desc_first) {
                for (int i2 = 2; i2 < m; ++i2)
                    for (int i1 = 1; i1 < i2; ++i1)
                        for (int i0 = 0; i0 < i1; ++i0)
                            for (int p0 = 1; p0 <= 3; ++p0)
                                for (int p1 = 1; p1 <= 3; ++p1)
                                    for (int p2 = 1; p2 <= 3; ++p2)
                                        fn(i0, i1, i2, p0, p1, p2);
            } else {
                for (int i0 = m - 3; i0 >= 0; --i0)
                    for (int i1 = i0 + 1; i1 < m - 1; ++i1)
                        for (int i2 = i1 + 1; i2 < m; ++i2)
                            for (int p0 = 1; p0 <= 3; ++p0)
                                for (int p1 = 1; p1 <= 3; ++p1)
                                    for (int p2 = 1; p2 <= 3; ++p2)
                                        fn(i0, i1, i2, p0, p1, p2);
            }
        }
    };

    visit_all([&](int i0, int i1, int i2, int p0, int p1, int p2) {
        SynEntry s = syn_xor(h_syn[Q[i0]][p0], h_syn[Q[i1]][p1]);
        if (w == 3) s = syn_xor(s, h_syn[Q[i2]][p2]);
        out_off[extract_pref(s, p) + 1u] += 1u;
    });

    for (uint32_t b = 0u; b < num_bk; ++b) out_off[b + 1u] += out_off[b];
    out_items.resize(out_off[num_bk]);
    std::vector<uint32_t> cur = out_off;

    visit_all([&](int i0, int i1, int i2, int p0, int p1, int p2) {
        uint8_t q0 = Q[i0], q1 = Q[i1];
        SynEntry s = syn_xor(h_syn[q0][p0], h_syn[q1][p1]);
        uint64_t desc = pack_pauli_pair(0, q0, static_cast<uint8_t>(p0)) |
                        pack_pauli_pair(1, q1, static_cast<uint8_t>(p1));
        uint8_t last_idx = static_cast<uint8_t>(i1);
        if (w == 3) {
            uint8_t q2 = Q[i2];
            s = syn_xor(s, h_syn[q2][p2]);
            desc |= pack_pauli_pair(2, q2, static_cast<uint8_t>(p2));
            last_idx = static_cast<uint8_t>(i2);
        }
        uint32_t pos = cur[extract_pref(s, p)]++;
        // Store position-in-Q in first_q/last_q for intra-Q join, actual q_rev in desc!
        out_items[pos] = WitSideItem{extract_suff128(s, p), desc,
                                     static_cast<uint8_t>(i0), last_idx, {0,0,0,0,0,0}};
    });
}

static std::string decode_and_verify_witness_pair(const Code& c,
                                                  int D,
                                                  int a_wt,
                                                  int b_wt,
                                                  uint64_t desc_A,
                                                  uint64_t desc_B,
                                                  bool require_order) {
    std::string wit(c.n, 'I');
    int max_a_qrev = -1;
    for (int m = 0; m < a_wt; ++m) {
        uint64_t v = (desc_A >> (10 * m)) & 0x3FFULL;
        int q_rev = static_cast<int>(v & 0xFFULL);
        int pauli = static_cast<int>((v >> 8) & 3ULL);
        if (q_rev < 0 || q_rev >= c.n || pauli < 1 || pauli > 3) return "";
        if (q_rev > max_a_qrev) max_a_qrev = q_rev;
        int q_orig = c.n - 1 - q_rev;
        if (wit[q_orig] != 'I') return ""; // overlapping support -> weight < D
        wit[q_orig] = PAULI_CHARS[pauli];
    }
    int min_b_qrev = c.n + 1;
    for (int m = 0; m < b_wt; ++m) {
        uint64_t v = (desc_B >> (10 * m)) & 0x3FFULL;
        int q_rev = static_cast<int>(v & 0xFFULL);
        int pauli = static_cast<int>((v >> 8) & 3ULL);
        if (q_rev < 0 || q_rev >= c.n || pauli < 1 || pauli > 3) return "";
        if (q_rev < min_b_qrev) min_b_qrev = q_rev;
        int q_orig = c.n - 1 - q_rev;
        if (wit[q_orig] != 'I') return ""; // overlapping support -> weight < D
        wit[q_orig] = PAULI_CHARS[pauli];
    }
    if (require_order && !(max_a_qrev < min_b_qrev)) return "";
    if (verify_witness_host(c, D, wit)) {
        return wit;
    }
    return "";
}

// Pure-host C++17 Quantum Stern ISD on Qubit-Grouped RREF (used for large-n witness extraction):
//   - Operates directly on unreversed c.H_ind (rank r <= 128, n <= 255).
//   - Binary column 2*idx is X_{perm[idx]} (syndrome H_ind[i].z[q]), 2*idx+1 is Z_{perm[idx]} (H_ind[i].x[q]).
//   - Groups pivots into n_full (<= 64) full-pivot qubits (px, pz) and n_single (<= 128) single-pivot qubits (ps_lo, ps_hi)
//     so pivot Pauli weight is computed in 4 instructions: popcount(px | pz) + popcount(ps_lo) + popcount(ps_hi).
//   - Splits free qubits F into disjoint F_1, F_2 (capped so C(m,w)*3^w <= 600k), matches exact L-bit zero-forced
//     pivot window via flat CSR hash table, and host-verifies every weight-D candidate via verify_witness_host.
struct SternPivSyn {
    uint64_t px;
    uint64_t pz;
    uint64_t ps_lo;
    uint64_t ps_hi;

    inline SternPivSyn operator^(const SternPivSyn& o) const {
        return SternPivSyn{px ^ o.px, pz ^ o.pz, ps_lo ^ o.ps_lo, ps_hi ^ o.ps_hi};
    }
    inline int weight_P() const {
        return __builtin_popcountll(px | pz) +
               __builtin_popcountll(ps_lo) +
               __builtin_popcountll(ps_hi);
    }
};

struct SternHalfEntry {
    SternPivSyn syn;
    uint32_t    desc; // up to 3 (q_orig, pauli) pairs: 10 bits each = 30 bits
};

static std::string find_witness_stern_host(const Code& c,
                                           int D,
                                           double budget_s,
                                           Rng64& rng) {
    if (c.k <= 0 || budget_s <= 0.0 || c.n < D) return "";
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_now = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const int n  = c.n;
    const int r  = c.r;
    const int nw = (2 * n + 63) / 64; // <= 8 uint64_t words per row

    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);

    std::vector<SternHalfEntry> s1_raw;
    std::vector<SternHalfEntry> s1_sorted;
    std::vector<uint32_t>       bk_off;
    std::vector<uint32_t>       bk_cur;

    uint64_t mat[128][8];
    int      row_of_col[512];

    for (uint64_t iter = 0ULL; elapsed_now() < budget_s; ++iter) {
        // 1. Uniformly shuffle qubit order perm[0..n-1]
        for (int i = n - 1; i > 0; --i) {
            uint32_t j = rng.next_u32(static_cast<uint32_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }

        // 2. Build r x (2n) check matrix in permuted qubit order and run Gauss-Jordan RREF
        std::memset(mat, 0, sizeof(uint64_t) * static_cast<size_t>(r) * 8);
        for (int i = 0; i < r; ++i) {
            const SympRow& hr = c.H_ind[i];
            for (int idx = 0; idx < n; ++idx) {
                int q = perm[idx];
                // symp(hr, X_q) = hr.z[q] -> col 2*idx; symp(hr, Z_q) = hr.x[q] -> col 2*idx + 1
                if (hr.z.get(q)) mat[i][(2 * idx) >> 6]     |= (1ULL << ((2 * idx) & 63));
                if (hr.x.get(q)) mat[i][(2 * idx + 1) >> 6] |= (1ULL << ((2 * idx + 1) & 63));
            }
        }

        std::fill(row_of_col, row_of_col + 2 * n, -1);
        int rk = 0;
        for (int col = 0; col < 2 * n && rk < r; ++col) {
            int w_idx = col >> 6;
            uint64_t b_mask = 1ULL << (col & 63);
            int piv = -1;
            for (int i = rk; i < r; ++i) {
                if (mat[i][w_idx] & b_mask) { piv = i; break; }
            }
            if (piv < 0) continue;
            if (piv != rk) {
                for (int w = 0; w < nw; ++w) std::swap(mat[piv][w], mat[rk][w]);
            }
            for (int i = 0; i < r; ++i) {
                if (i != rk && (mat[i][w_idx] & b_mask)) {
                    for (int w = w_idx; w < nw; ++w) mat[i][w] ^= mat[rk][w];
                }
            }
            row_of_col[col]    = rk;
            ++rk;
        }
        if (rk != r) continue;

        // 3. Classify qubits into full-pivot, single-pivot, and free qubits
        int     n_full = 0;
        int     n_single = 0;
        uint8_t full_q[64];
        uint8_t sing_q[128];
        uint8_t sing_is_z[128];

        // Map each RREF row i in [0..r-1] to its target bit in SternPivSyn:
        //   row_kind[i] == 0 -> px bit row_slot[i]
        //   row_kind[i] == 1 -> pz bit row_slot[i]
        //   row_kind[i] == 2 -> ps bit row_slot[i]
        uint8_t row_kind[128];
        uint8_t row_slot[128];

        std::vector<int> F_idx; // indices in perm[] of completely free qubits
        F_idx.reserve(n);

        for (int idx = 0; idx < n; ++idx) {
            int rx = row_of_col[2 * idx];
            int rz = row_of_col[2 * idx + 1];
            int q_orig = perm[idx];
            if (rx >= 0 && rz >= 0) {
                int slot = n_full++;
                full_q[slot] = static_cast<uint8_t>(q_orig);
                row_kind[rx] = 0u; row_slot[rx] = static_cast<uint8_t>(slot);
                row_kind[rz] = 1u; row_slot[rz] = static_cast<uint8_t>(slot);
            } else if (rx >= 0 || rz >= 0) {
                int slot = n_single++;
                sing_q[slot] = static_cast<uint8_t>(q_orig);
                int rs = (rx >= 0) ? rx : rz;
                sing_is_z[slot] = (rz >= 0) ? 1u : 0u;
                row_kind[rs] = 2u; row_slot[rs] = static_cast<uint8_t>(slot);
            } else {
                F_idx.push_back(idx);
            }
        }

        int nP = n_full + n_single;
        int nF = static_cast<int>(F_idx.size());
        if (nF < 2) continue;

        // 4. Choose (w1, w2) in {1..3} x {1..3} such that 0 <= D - (w1 + w2) <= nP
        int w1 = (D >= 11) ? 3 : 2;
        int w2 = (D >= 10) ? 3 : 2;
        // Occasionally alternate (2, 3) on every 4th iteration for extra split diversity
        if ((iter & 3ULL) == 3ULL && w1 == 3) w1 = 2;

        if (w1 + w2 > std::min(D, nF)) {
            int wtot = std::min(6, std::min(D, nF));
            w1 = wtot / 2;
            w2 = wtot - w1;
        }
        while (D - (w1 + w2) > nP && (w1 < 3 || w2 < 3) && (w1 + w2 < nF)) {
            if (w1 <= w2 && w1 < 3) ++w1;
            else if (w2 < 3) ++w2;
            else break;
        }
        int wF = w1 + w2;
        int need_wP = D - wF;
        if (w1 < 1 || w2 < 1 || need_wP < 0 || need_wP > nP) continue;

        // 5. Shuffle F_idx and split into disjoint F1 (size m1), F2 (size m2) with C(m, w)*3^w <= 600,000
        for (int i = nF - 1; i > 0; --i) {
            uint32_t j = rng.next_u32(static_cast<uint32_t>(i + 1));
            std::swap(F_idx[i], F_idx[j]);
        }

        auto calc_pw3 = [](int w) -> uint64_t {
            uint64_t p = 1ULL;
            for (int k = 0; k < w; ++k) p *= 3ULL;
            return p;
        };
        uint64_t pw3_1 = calc_pw3(w1);
        uint64_t pw3_2 = calc_pw3(w2);

        int m1 = std::min(nF / 2, w1);
        while (m1 + 1 <= nF / 2 && comb_u64(m1 + 1, w1) * pw3_1 <= 600000ULL) ++m1;
        int m2 = std::min(nF - m1, w2);
        while (m2 + 1 <= nF - m1 && comb_u64(m2 + 1, w2) * pw3_2 <= 600000ULL) ++m2;
        if (m1 < w1 || m2 < w2) continue;

        // 6. Precompute SternPivSyn table f_syn[0..m1+m2-1][1..3] for the selected free qubits
        int m_tot = m1 + m2;
        std::vector<std::array<SternPivSyn, 4>> f_syn(m_tot);
        std::vector<uint8_t> f_qorig(m_tot);

        auto extract_col_pivsyn = [&](int col) -> SternPivSyn {
            SternPivSyn s{0ULL, 0ULL, 0ULL, 0ULL};
            int w_idx = col >> 6;
            uint64_t b_mask = 1ULL << (col & 63);
            for (int i = 0; i < r; ++i) {
                if (mat[i][w_idx] & b_mask) {
                    uint8_t sl = row_slot[i];
                    if (row_kind[i] == 0u)      s.px |= (1ULL << sl);
                    else if (row_kind[i] == 1u) s.pz |= (1ULL << sl);
                    else if (sl < 64u)          s.ps_lo |= (1ULL << sl);
                    else                        s.ps_hi |= (1ULL << (sl - 64u));
                }
            }
            return s;
        };

        for (int u = 0; u < m_tot; ++u) {
            int idx = F_idx[u];
            f_qorig[u] = static_cast<uint8_t>(perm[idx]);
            SternPivSyn sx = extract_col_pivsyn(2 * idx);     // X (pauli = 1)
            SternPivSyn sz = extract_col_pivsyn(2 * idx + 1); // Z (pauli = 3)
            f_syn[u][0] = SternPivSyn{0ULL, 0ULL, 0ULL, 0ULL};
            f_syn[u][1] = sx;
            f_syn[u][3] = sz;
            f_syn[u][2] = sx ^ sz; // Y (pauli = 2)
        }

        // 7. Pick L-bit zero-forced pivot window (L = 2*t_full + t_sing <= 20)
        //    keeping >= need_wP unforced pivot qubits and 2^L <= max(1024, 4 * |S1|)
        uint64_t s1_cnt = comb_u64(m1, w1) * pw3_1;
        int avail_full = (n_full >= need_wP) ? (n_full - need_wP) : n_full;
        int t_full = std::min(10, std::max(0, avail_full));
        while (t_full > 0 && (1ULL << (2 * t_full)) > std::max<uint64_t>(1024ULL, 4ULL * s1_cnt)) {
            --t_full;
        }
        int rem_piv_qubits = nP - t_full - need_wP;
        int max_sing_bits  = std::min({20 - 2 * t_full, std::min(n_single, 30), std::max(0, rem_piv_qubits)});
        int t_sing = 0;
        while (t_sing < max_sing_bits &&
               (1ULL << (2 * t_full + t_sing + 1)) <= std::max<uint64_t>(1024ULL, 2ULL * s1_cnt)) {
            ++t_sing;
        }

        int L = 2 * t_full + t_sing;
        uint32_t num_bk = 1u << L;
        uint32_t mask_full = (t_full == 0) ? 0u : ((1u << t_full) - 1u);
        uint32_t mask_sing = (t_sing == 0) ? 0u : ((1u << t_sing) - 1u);

        auto get_win = [&](const SternPivSyn& s) -> uint32_t {
            uint32_t kx = static_cast<uint32_t>(s.px) & mask_full;
            uint32_t kz = static_cast<uint32_t>(s.pz) & mask_full;
            uint32_t ks = static_cast<uint32_t>(s.ps_lo) & mask_sing;
            return kx | (kz << t_full) | (ks << (2 * t_full));
        };

        auto pack_desc3 = [](uint8_t q, uint8_t pa, int slot) -> uint32_t {
            return (static_cast<uint32_t>(q) | (static_cast<uint32_t>(pa) << 8)) << (10 * slot);
        };

        // 8. Enumerate S1 on F1 (indices [0..m1-1]) and scatter into flat CSR hash table of size 2^L
        s1_raw.clear();
        s1_raw.reserve(s1_cnt);
        bk_off.assign(num_bk + 1u, 0u);

        auto emit_s1 = [&](const SternPivSyn& s, uint32_t desc) {
            uint32_t bk = get_win(s);
            bk_off[bk + 1u] += 1u;
            s1_raw.push_back(SternHalfEntry{s, desc});
        };

        if (w1 == 1) {
            for (int i0 = 0; i0 < m1; ++i0)
                for (uint8_t p0 = 1u; p0 <= 3u; ++p0)
                    emit_s1(f_syn[i0][p0], pack_desc3(f_qorig[i0], p0, 0));
        } else if (w1 == 2) {
            for (int i0 = 0; i0 < m1 - 1; ++i0)
                for (int i1 = i0 + 1; i1 < m1; ++i1)
                    for (uint8_t p0 = 1u; p0 <= 3u; ++p0)
                        for (uint8_t p1 = 1u; p1 <= 3u; ++p1)
                            emit_s1(f_syn[i0][p0] ^ f_syn[i1][p1],
                                    pack_desc3(f_qorig[i0], p0, 0) | pack_desc3(f_qorig[i1], p1, 1));
        } else {
            for (int i0 = 0; i0 < m1 - 2; ++i0)
                for (int i1 = i0 + 1; i1 < m1 - 1; ++i1)
                    for (int i2 = i1 + 1; i2 < m1; ++i2)
                        for (uint8_t p0 = 1u; p0 <= 3u; ++p0) {
                            SternPivSyn s0 = f_syn[i0][p0];
                            uint32_t d0 = pack_desc3(f_qorig[i0], p0, 0);
                            for (uint8_t p1 = 1u; p1 <= 3u; ++p1) {
                                SternPivSyn s01 = s0 ^ f_syn[i1][p1];
                                uint32_t d01 = d0 | pack_desc3(f_qorig[i1], p1, 1);
                                for (uint8_t p2 = 1u; p2 <= 3u; ++p2) {
                                    emit_s1(s01 ^ f_syn[i2][p2], d01 | pack_desc3(f_qorig[i2], p2, 2));
                                }
                            }
                        }
        }

        for (uint32_t b = 0u; b < num_bk; ++b) bk_off[b + 1u] += bk_off[b];
        s1_sorted.resize(s1_raw.size());
        bk_cur = bk_off;
        for (const auto& e : s1_raw) {
            s1_sorted[bk_cur[get_win(e.syn)]++] = e;
        }

        // 9. Stream S2 on F2 (indices [m1..m1+m2-1]), probe matching L-bit bucket, check weight_P == need_wP
        std::string found;
        auto probe_s2 = [&](const SternPivSyn& s2, uint32_t desc2) -> bool {
            uint32_t bk = get_win(s2);
            uint32_t beg = bk_off[bk], end = bk_off[bk + 1u];
            for (uint32_t k = beg; k < end; ++k) {
                SternPivSyn sp = s2 ^ s1_sorted[k].syn;
                if (sp.weight_P() == need_wP) {
                    std::string wit(n, 'I');
                    uint32_t d1 = s1_sorted[k].desc;
                    for (int slot = 0; slot < w1; ++slot) {
                        uint32_t v = (d1 >> (10 * slot)) & 0x3FFu;
                        wit[v & 0xFFu] = PAULI_CHARS[(v >> 8) & 3u];
                    }
                    for (int slot = 0; slot < w2; ++slot) {
                        uint32_t v = (desc2 >> (10 * slot)) & 0x3FFu;
                        wit[v & 0xFFu] = PAULI_CHARS[(v >> 8) & 3u];
                    }
                    uint64_t active_full = sp.px | sp.pz;
                    while (active_full != 0ULL) {
                        int j = __builtin_ctzll(active_full);
                        active_full &= (active_full - 1ULL);
                        int bx = static_cast<int>((sp.px >> j) & 1ULL);
                        int bz = static_cast<int>((sp.pz >> j) & 1ULL);
                        wit[full_q[j]] = (bx && bz) ? 'Y' : (bx ? 'X' : 'Z');
                    }
                    uint64_t slo = sp.ps_lo;
                    while (slo != 0ULL) {
                        int j = __builtin_ctzll(slo);
                        slo &= (slo - 1ULL);
                        wit[sing_q[j]] = sing_is_z[j] ? 'Z' : 'X';
                    }
                    uint64_t shi = sp.ps_hi;
                    while (shi != 0ULL) {
                        int j = 64 + __builtin_ctzll(shi);
                        shi &= (shi - 1ULL);
                        wit[sing_q[j]] = sing_is_z[j] ? 'Z' : 'X';
                    }
                    if (verify_witness_host(c, D, wit)) {
                        found = std::move(wit);
                        return true;
                    }
                }
            }
            return false;
        };

        if (w2 == 1) {
            for (int i0 = m1; i0 < m_tot && found.empty(); ++i0)
                for (uint8_t p0 = 1u; p0 <= 3u; ++p0)
                    if (probe_s2(f_syn[i0][p0], pack_desc3(f_qorig[i0], p0, 0))) break;
        } else if (w2 == 2) {
            for (int i0 = m1; i0 < m_tot - 1 && found.empty(); ++i0)
                for (int i1 = i0 + 1; i1 < m_tot && found.empty(); ++i1)
                    for (uint8_t p0 = 1u; p0 <= 3u && found.empty(); ++p0)
                        for (uint8_t p1 = 1u; p1 <= 3u; ++p1)
                            if (probe_s2(f_syn[i0][p0] ^ f_syn[i1][p1],
                                         pack_desc3(f_qorig[i0], p0, 0) | pack_desc3(f_qorig[i1], p1, 1))) break;
        } else {
            int check_timer = 0;
            for (int i0 = m1; i0 < m_tot - 2 && found.empty(); ++i0) {
                if (((++check_timer) & 7) == 0 && elapsed_now() >= budget_s) break;
                for (int i1 = i0 + 1; i1 < m_tot - 1 && found.empty(); ++i1)
                    for (int i2 = i1 + 1; i2 < m_tot && found.empty(); ++i2)
                        for (uint8_t p0 = 1u; p0 <= 3u && found.empty(); ++p0) {
                            SternPivSyn s0 = f_syn[i0][p0];
                            uint32_t d0 = pack_desc3(f_qorig[i0], p0, 0);
                            for (uint8_t p1 = 1u; p1 <= 3u && found.empty(); ++p1) {
                                SternPivSyn s01 = s0 ^ f_syn[i1][p1];
                                uint32_t d01 = d0 | pack_desc3(f_qorig[i1], p1, 1);
                                for (uint8_t p2 = 1u; p2 <= 3u; ++p2) {
                                    if (probe_s2(s01 ^ f_syn[i2][p2], d01 | pack_desc3(f_qorig[i2], p2, 2))) break;
                                }
                            }
                        }
            }
        }

        if (!found.empty()) return found;
    }

    return "";
}

static std::string find_witness_gpu(const Code& c,
                                    int D,
                                    const SynEntry h_syn[256][4],
                                    double budget_s,
                                    Rng64& rng) {
    if (c.k <= 0 || budget_s <= 0.0 || c.n < D) return "";
    auto t_start = std::chrono::steady_clock::now();
    auto elapsed_now = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    int a_wt = D / 2;       // 4, 4, 5, 5, 6 for D = 8, 9, 10, 11, 12
    int b_wt = D - a_wt;    // 4, 5, 5, 6, 6
    int a1 = a_wt / 2, a2 = a_wt - a1;
    int b1 = b_wt / 2, b2 = b_wt - b1;

    uint64_t pw3_a = 1ULL, pw3_b = 1ULL;
    for (int i = 0; i < a_wt; ++i) pw3_a *= 3ULL;
    for (int i = 0; i < b_wt; ++i) pw3_b *= 3ULL;

    // Small-n fast path: 100% exhaustive canonical GPU search over ALL n qubits
    // (covers small selftest codes such as T8 n=30, r=28, k=2, D=12 deterministically!)
    uint64_t full_sa = comb_u64(c.n - b_wt, a_wt) * pw3_a;
    uint64_t full_sb = comb_u64(c.n - a_wt, b_wt) * pw3_b;
    bool can_exhaustive_round0 = (full_sa <= 15000000ULL) && (full_sb <= 300000000ULL);

    if (!can_exhaustive_round0) {
        std::string found_stern = find_witness_stern_host(c, D, budget_s, rng);
        if (!found_stern.empty()) {
            HARD_ASSERT(verify_witness_host(c, D, found_stern),
                        "Internal error: Stern ISD witness failed final host verification!");
        }
        return found_stern;
    }

    uint32_t*    d_ht       = nullptr;
    uint32_t*    d_cand_cnt = nullptr;
    uint64_t*    d_ins_fail = nullptr;
    uint32_t     cand_cap   = 131072u;
    WitCandPair* d_cands    = nullptr;
    CUDA_OK(cudaMalloc(&d_ht, HT_SLOTS * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_cand_cnt, sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_ins_fail, sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_cands, cand_cap * sizeof(WitCandPair)));

    std::string found_witness;
    {
        std::vector<uint8_t> U, V;
        const bool require_order = true;
        for (int q = 0; q <= c.n - 1 - b_wt; ++q) U.push_back(static_cast<uint8_t>(q));
        for (int q = a_wt; q <= c.n - 1; ++q)     V.push_back(static_cast<uint8_t>(q));

        uint64_t est_sa = comb_u64(static_cast<int>(U.size()), a_wt) * pw3_a;
        int p = 0;
        while (p < 18 && static_cast<double>(est_sa) / static_cast<double>(1ULL << p) > 0.42 * HT_SLOTS) {
            ++p;
        }
        uint32_t num_bk = 1u << p;

        std::vector<uint32_t> la_off, ra_off;
        std::vector<WitSideItem> la_items, ra_items;
        build_wit_half_buckets(U, a1, 0, /*sort_desc_first=*/false, h_syn, la_off, la_items);
        build_wit_half_buckets(U, a2, 0, /*sort_desc_first=*/true,  h_syn, ra_off, ra_items);

        std::vector<std::vector<WitSideItem>> sa_bk(num_bk);
        int shift_a = 10 * a1;
        for (const auto& li : la_items) {
            for (const auto& ri : ra_items) {
                if (ri.first_q <= li.last_q) break;
                SynEntry full_s{li.suff.lo ^ ri.suff.lo, li.suff.hi ^ ri.suff.hi};
                uint32_t bk = extract_pref(full_s, p);
                uint64_t desc = li.desc | (ri.desc << shift_a);
                uint8_t last_qrev = static_cast<uint8_t>((ri.desc >> (10 * (a2 - 1))) & 0xFFULL);
                uint8_t first_qrev = static_cast<uint8_t>(li.desc & 0xFFULL);
                sa_bk[bk].push_back(WitSideItem{extract_suff128(full_s, p), desc, first_qrev, last_qrev, {0,0,0,0,0,0}});
            }
        }
        la_items.clear(); la_items.shrink_to_fit();
        ra_items.clear(); ra_items.shrink_to_fit();

        std::vector<uint32_t> lb_off, rb_off;
        std::vector<WitSideItem> lb_items, rb_items;
        build_wit_half_buckets(V, b1, p, /*sort_desc_first=*/false, h_syn, lb_off, lb_items);
        build_wit_half_buckets(V, b2, p, /*sort_desc_first=*/true,  h_syn, rb_off, rb_items);

        std::vector<uint32_t> h_neL;
        for (uint32_t b = 0u; b < num_bk; ++b) {
            if (lb_off[b + 1u] > lb_off[b]) h_neL.push_back(b);
        }

        uint32_t *d_neL = nullptr, *d_lb_off = nullptr, *d_rb_off = nullptr;
        WitSideItem *d_lb = nullptr, *d_rb = nullptr;
        CUDA_OK(cudaMalloc(&d_neL, std::max<size_t>(1, h_neL.size()) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_lb_off, (num_bk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_rb_off, (num_bk + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_lb, std::max<size_t>(1, lb_items.size()) * sizeof(WitSideItem)));
        CUDA_OK(cudaMalloc(&d_rb, std::max<size_t>(1, rb_items.size()) * sizeof(WitSideItem)));

        if (!h_neL.empty())
            CUDA_OK(cudaMemcpy(d_neL, h_neL.data(), h_neL.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_lb_off, lb_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_rb_off, rb_off.data(), (num_bk + 1u) * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (!lb_items.empty())
            CUDA_OK(cudaMemcpy(d_lb, lb_items.data(), lb_items.size() * sizeof(WitSideItem), cudaMemcpyHostToDevice));
        if (!rb_items.empty())
            CUDA_OK(cudaMemcpy(d_rb, rb_items.data(), rb_items.size() * sizeof(WitSideItem), cudaMemcpyHostToDevice));

        uint32_t num_neL = static_cast<uint32_t>(h_neL.size());

        for (uint32_t bk = 0u; bk < num_bk && found_witness.empty(); ++bk) {
            if ((bk & 15u) == 0u && elapsed_now() >= budget_s) break;
            auto& vec = sa_bk[bk];
            if (vec.empty() || num_neL == 0u) continue;

            std::sort(vec.begin(), vec.end());

            WitSideItem* d_sa = nullptr;
            CUDA_OK(cudaMalloc(&d_sa, vec.size() * sizeof(WitSideItem)));
            CUDA_OK(cudaMemcpy(d_sa, vec.data(), vec.size() * sizeof(WitSideItem), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemset(d_ht, 0, HT_SLOTS * sizeof(uint32_t)));
            CUDA_OK(cudaMemset(d_cand_cnt, 0, sizeof(uint32_t)));
            CUDA_OK(cudaMemset(d_ins_fail, 0, sizeof(uint64_t)));

            build_wit_ht_kernel<<<static_cast<uint32_t>((vec.size() + 255) / 256), 256>>>(
                d_sa, static_cast<uint32_t>(vec.size()), d_ht, d_ins_fail);
            CUDA_KERNEL_OK();
            CUDA_OK(cudaFree(d_sa));

            probe_wit_lr_kernel<<<num_neL, 128>>>(
                d_neL, num_neL, d_lb_off, d_lb, d_rb_off, d_rb, b1,
                d_ht, bk, d_cands, cand_cap, d_cand_cnt);
            CUDA_KERNEL_OK();

            uint32_t ccnt = 0u;
            CUDA_OK(cudaMemcpy(&ccnt, d_cand_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (ccnt > cand_cap) ccnt = cand_cap;
            if (ccnt > 0u) {
                std::vector<WitCandPair> hc(ccnt);
                CUDA_OK(cudaMemcpy(hc.data(), d_cands, ccnt * sizeof(WitCandPair), cudaMemcpyDeviceToHost));
                for (const auto& cand : hc) {
                    auto it = std::lower_bound(
                        vec.begin(), vec.end(), cand.suff_B,
                        [](const WitSideItem& a, const Key128& k) { return a.suff < k; });
                    for (; it != vec.end() && it->suff == cand.suff_B; ++it) {
                        std::string w = decode_and_verify_witness_pair(
                            c, D, a_wt, b_wt, it->desc, cand.desc_B, require_order);
                        if (!w.empty()) {
                            found_witness = w;
                            break;
                        }
                    }
                    if (!found_witness.empty()) break;
                }
            }
        }

        CUDA_OK(cudaFree(d_rb));
        CUDA_OK(cudaFree(d_lb));
        CUDA_OK(cudaFree(d_rb_off));
        CUDA_OK(cudaFree(d_lb_off));
        CUDA_OK(cudaFree(d_neL));
    }

    CUDA_OK(cudaFree(d_cands));
    CUDA_OK(cudaFree(d_ins_fail));
    CUDA_OK(cudaFree(d_cand_cnt));
    CUDA_OK(cudaFree(d_ht));

    if (!found_witness.empty()) {
        HARD_ASSERT(verify_witness_host(c, D, found_witness),
                    "Internal error: returned witness failed final host verification!");
    }
    return found_witness;
}

// ============================================================================
// Synthetic GPU Unit Test Suite (--selftest: T2..T8 + T1 Drop-1 & Witness)
// ============================================================================

// Helper: build an n-qubit, r-bit linear syndrome table h_syn[256][4] where all 2*n basis columns
// (X_0..X_{n-1}, Z_0..Z_{n-1}) are linearly independent EXCEPT a single planted dependency on
// a given Pauli operator W = {(q_m, p_m)}_{m=0..w-1} whose total syndrome equals residual_syn!
// (When residual_syn == 0, W is the UNIQUE nonzero kernel element in the entire 4^n Pauli group!)
static void make_planted_linear_dsyn(int n,
                                     int r,
                                     const std::vector<std::pair<int, int>>& planted_pauli,
                                     SynEntry residual_syn,
                                     Rng64& rng,
                                     SynEntry h_syn[256][4]) {
    HARD_ASSERT(2 * n - 1 <= r && r <= 128, "make_planted_linear_dsyn requires 2*n - 1 <= r <= 128");
    std::memset(h_syn, 0, sizeof(SynEntry) * 256 * 4);

    // Pick which basis column (target_q, target_is_z) will absorb the planted equation
    HARD_ASSERT(!planted_pauli.empty(), "planted_pauli empty");
    int tq = planted_pauli.back().first;
    int tp = planted_pauli.back().second;
    bool target_is_z = (tp == 3); // if X(1) or Y(2), solve for X_{tq}; if Z(3), solve for Z_{tq}

    uint64_t lo_mask = (r >= 64) ? ~0ULL : ((1ULL << r) - 1ULL);
    uint64_t hi_mask = (r <= 64) ? 0ULL : ((r == 128) ? ~0ULL : ((1ULL << (r - 64)) - 1ULL));

    std::vector<Bits128> basis;
    std::vector<int> pivs;

    auto draw_indep_vec = [&]() {
        while (true) {
            Bits128 raw{rng.next_u64() & lo_mask, (r > 64) ? (rng.next_u64() & hi_mask) : 0ULL};
            Bits128 red = raw;
            for (size_t k = 0; k < basis.size(); ++k) {
                if (red.get(pivs[k])) red ^= basis[k];
            }
            if (red.is_zero()) continue;
            int pv = -1;
            for (int c = 0; c < r; ++c) {
                if (red.get(c)) { pv = c; break; }
            }
            for (size_t k = 0; k < basis.size(); ++k) {
                if (basis[k].get(pv)) basis[k] ^= red;
            }
            basis.push_back(red);
            pivs.push_back(pv);
            return raw;
        }
    };

    // Also keep residual_syn independent of the 2n-1 basis vectors when residual_syn != 0!
    if (!syn_is_zero(residual_syn)) {
        HARD_ASSERT(2 * n <= r, "nonzero residual_syn requires 2*n <= r for unique separation");
        Bits128 rv{residual_syn.lo, residual_syn.hi};
        int pv = -1;
        for (int c = 0; c < r; ++c) if (rv.get(c)) { pv = c; break; }
        HARD_ASSERT(pv >= 0, "residual pivot");
        basis.push_back(rv);
        pivs.push_back(pv);
    }

    for (int q = 0; q < n; ++q) {
        if (!(q == tq && !target_is_z)) {
            Bits128 vx = draw_indep_vec();
            h_syn[q][1] = SynEntry{vx.lo, vx.hi};
        }
        if (!(q == tq && target_is_z)) {
            Bits128 vz = draw_indep_vec();
            h_syn[q][3] = SynEntry{vz.lo, vz.hi};
        }
        h_syn[q][2] = syn_xor(h_syn[q][1], h_syn[q][3]);
    }

    // Solve for the held-out column so sum_{(q,p) in planted} h_syn[q][p] == residual_syn
    SynEntry acc = residual_syn;
    for (size_t i = 0; i + 1 < planted_pauli.size(); ++i) {
        acc = syn_xor(acc, h_syn[planted_pauli[i].first][planted_pauli[i].second]);
    }
    if (tp == 1) {
        h_syn[tq][1] = acc;
    } else if (tp == 3) {
        h_syn[tq][3] = acc;
    } else {
        // tp == 2 (Y = X ^ Z): X_{tq} = acc ^ Z_{tq}
        h_syn[tq][1] = syn_xor(acc, h_syn[tq][3]);
    }
    h_syn[tq][2] = syn_xor(h_syn[tq][1], h_syn[tq][3]);
}

// Helper: sample a genuine symplectically self-orthogonal binary stabilizer Code of length n, rank r,
// orthogonal to an optional planted weight-D logical operator L_star (kept outside rs(H))!
static Code sample_isotropic_binary_code(int n, int r, const SympRow* L_star, Rng64& rng) {
    HARD_ASSERT(r >= 1 && r < n, "sample_isotropic_binary_code requires 1 <= r < n");
    std::vector<SympRow> rows;
    rows.reserve(r);
    RrefBasisSymp span_H(n);

    if (L_star != nullptr && !L_star->is_zero()) {
        HARD_ASSERT(r <= n - 1, "Planted logical requires k = n - r >= 1");
    }

    for (int step = 0; step < r; ++step) {
        // Build linear constraints: symp(v, rows[j]) == 0 for j < step, plus symp(v, *L_star) == 0
        // In column indexing [0..n-1]=x, [n..2n-1]=z, symp(v, u) = dot(v, J(u)) where J(u_x, u_z) = (u_z, u_x).
        RrefBasisSymp constraints(n);
        if (L_star != nullptr && !L_star->is_zero()) {
            constraints.insert(SympRow{L_star->z, L_star->x});
        }
        for (const auto& h : rows) {
            constraints.insert(SympRow{h.z, h.x});
        }

        std::vector<bool> is_piv(2 * n, false);
        for (int pc : constraints.piv_col) is_piv[pc] = true;
        std::vector<int> free_cols;
        for (int c = 0; c < 2 * n; ++c) if (!is_piv[c]) free_cols.push_back(c);

        while (true) {
            SympRow cand;
            for (int fc : free_cols) {
                if (rng.next_u64() & 1ULL) {
                    if (fc < n) cand.x.set(fc, 1);
                    else cand.z.set(fc - n, 1);
                }
            }
            // Solve pivot columns so constraints * cand == 0
            for (size_t i = 0; i < constraints.basis.size(); ++i) {
                int pc = constraints.piv_col[i];
                const SympRow& eq = constraints.basis[i];
                uint64_t acc = 0ULL;
                for (int w = 0; w < 4; ++w) {
                    acc ^= (eq.x.w[w] & cand.x.w[w]) ^ (eq.z.w[w] & cand.z.w[w]);
                }
                int parity = __builtin_popcountll(acc) & 1;
                if (parity) {
                    if (pc < n) cand.x.set(pc, 1);
                    else cand.z.set(pc - n, 1);
                }
            }
            if (cand.is_zero() || span_H.contains(cand)) continue;
            if (L_star != nullptr && !L_star->is_zero()) {
                RrefBasisSymp tmp = span_H;
                tmp.insert(cand);
                if (tmp.contains(*L_star)) continue;
            }
            span_H.insert(cand);
            rows.push_back(cand);
            break;
        }
    }
    return finalize_code_from_rows(n, rows);
}

// Helper: sample a genuine Hermitian self-orthogonal F_4-linear stabilizer Code (n, r = 2*r4),
// optionally orthogonal to an even-weight F_4 logical vector L4_star (kept outside rs(H))!
static Code sample_isotropic_f4_code(int n,
                                     int r4,
                                     const std::vector<uint8_t>* L4_star,
                                     Rng64& rng) {
    HARD_ASSERT(r4 >= 1 && 2 * r4 < n, "sample_isotropic_f4_code requires 2*r4 < n");
    std::vector<std::vector<uint8_t>> rows4;
    rows4.reserve(r4);

    if (L4_star != nullptr) {
        int wt = 0;
        for (uint8_t x : *L4_star) if (x != 0) ++wt;
        HARD_ASSERT((wt % 2) == 0, "F_4 logical vector must have even weight for <L,L>_H == 0");
    }

    auto rref_f4 = [&](std::vector<std::vector<uint8_t>> M, std::vector<int>& pivs) {
        pivs.clear();
        int nr = static_cast<int>(M.size());
        int row = 0;
        for (int col = 0; col < n && row < nr; ++col) {
            int p = -1;
            for (int i = row; i < nr; ++i) if (M[i][col] != 0) { p = i; break; }
            if (p < 0) continue;
            std::swap(M[p], M[row]);
            uint8_t inv = F4_INV[M[row][col]];
            for (int c = col; c < n; ++c) M[row][c] = F4_MUL[inv][M[row][c]];
            for (int i = 0; i < nr; ++i) {
                if (i != row && M[i][col] != 0) {
                    uint8_t f = M[i][col];
                    for (int c = col; c < n; ++c) M[i][c] ^= F4_MUL[f][M[row][c]];
                }
            }
            pivs.push_back(col);
            ++row;
        }
        M.resize(row);
        return M;
    };

    auto in_span_f4 = [&](const std::vector<std::vector<uint8_t>>& B_rref,
                          const std::vector<int>& pivs,
                          std::vector<uint8_t> v) {
        for (size_t i = 0; i < pivs.size(); ++i) {
            uint8_t f = v[pivs[i]];
            if (f != 0) {
                for (int c = 0; c < n; ++c) v[c] ^= F4_MUL[f][B_rref[i][c]];
            }
        }
        for (int c = 0; c < n; ++c) if (v[c] != 0) return false;
        return true;
    };

    auto conj_f4 = [](uint8_t x) -> uint8_t {
        // x^2 in F_4: 0->0, 1->1, 2(omega)->3(omega^2), 3->2
        return (x == 2) ? 3 : ((x == 3) ? 2 : x);
    };

    for (int step = 0; step < r4; ++step) {
        std::vector<std::vector<uint8_t>> W;
        if (L4_star != nullptr) {
            std::vector<uint8_t> cl(n);
            for (int q = 0; q < n; ++q) cl[q] = conj_f4((*L4_star)[q]);
            W.push_back(cl);
        }
        for (const auto& r : rows4) {
            std::vector<uint8_t> cr(n);
            for (int q = 0; q < n; ++q) cr[q] = conj_f4(r[q]);
            W.push_back(cr);
        }
        std::vector<int> w_pivs, span_pivs;
        auto W_red = rref_f4(W, w_pivs);
        auto S_red = rref_f4(rows4, span_pivs);

        std::vector<bool> is_piv(n, false);
        for (int pc : w_pivs) is_piv[pc] = true;
        std::vector<int> free_cols;
        for (int c = 0; c < n; ++c) if (!is_piv[c]) free_cols.push_back(c);

        while (true) {
            std::vector<uint8_t> u(n, 0);
            for (int fc : free_cols) u[fc] = static_cast<uint8_t>(rng.next_u64() & 3ULL);
            for (size_t i = 0; i < w_pivs.size(); ++i) {
                int pc = w_pivs[i];
                uint8_t acc = 0;
                for (int c = pc + 1; c < n; ++c) acc ^= F4_MUL[W_red[i][c]][u[c]];
                u[pc] = acc;
            }
            int wt = 0;
            for (int q = 0; q < n; ++q) if (u[q] != 0) ++wt;
            if (wt == 0 || (wt % 2) != 0) continue; // <u, u>_H == 0 <=> even F_4 weight!
            if (in_span_f4(S_red, span_pivs, u)) continue;
            if (L4_star != nullptr) {
                auto next_rows = rows4;
                next_rows.push_back(u);
                std::vector<int> np;
                auto NR = rref_f4(next_rows, np);
                if (in_span_f4(NR, np, *L4_star)) continue;
            }
            rows4.push_back(u);
            break;
        }
    }

    // Convert each F_4 row u (u_q = x_q + z_q * omega) into binary pair (h, omega * h)
    std::vector<SympRow> bin_rows;
    bin_rows.reserve(2 * r4);
    for (const auto& u : rows4) {
        SympRow h;
        for (int q = 0; q < n; ++q) {
            if (u[q] & 1u) h.x.set(q, 1);
            if (u[q] & 2u) h.z.set(q, 1);
        }
        bin_rows.push_back(h);
        bin_rows.push_back(omega_mul_row(h));
    }
    return finalize_code_from_rows(n, bin_rows);
}

static int run_selftest() {
    std::cout << "[SELFTEST] Starting cert_indep_r10 GPU unit tests (T2..T8 + T1)..." << std::endl;
    Rng64 rng(0x102b3c4d5e6f7788ULL);

    // ------------------------------------------------------------------------
    // T2: r=65 D=11 & r=71 D=12 MSB planted witness + r=72, p=15 guard/auto-bump
    // ------------------------------------------------------------------------
    {
        // 1) Guard & auto-bump checks
        HARD_ASSERT(!validate_stageA_u64_params(65, 0), "T2 failed: r=65, p=0 must be rejected");
        HARD_ASSERT(validate_stageA_u64_params(65, 1),  "T2 failed: r=65, p=1 must be accepted");
        HARD_ASSERT(validate_packed_s5_params(71, 15),  "T2 failed: r=71, p=15 (suff=56b) must be accepted");
        HARD_ASSERT(!validate_packed_s5_params(72, 15), "T2 failed: r=72, p=15 (suff=57b) must be rejected");

        int auto_p = 0, auto_p1 = 0, auto_p2 = 0;
        choose_stageB_params(124, 72, /*f4=*/false, 0, auto_p, auto_p1, auto_p2);
        HARD_ASSERT(auto_p >= 16 && validate_packed_s5_params(72, auto_p),
                    "T2 failed: r=72 auto-bump must pick p >= 16");

        // 2) r=65, D=11 MSB difference (bit 64) vs full 65-bit match (n=22, p=1 -> suff=64b)
        SynEntry h_syn[256][4];
        std::vector<std::pair<int, int>> w10;
        for (int q = 0; q < 10; ++q) w10.push_back({q, 1});

        // 2a) Differs ONLY in MSB bit 64 (hi = 1ULL << 0) -> must have 0 hits!
        make_planted_linear_dsyn(22, 65, w10, SynEntry{0ULL, 1ULL}, rng, h_syn);
        upload_dsyn_to_device(h_syn);
        Ball5Stats s65_pure = certify_ball5_l2_r3(22, 65, h_syn, /*f4=*/false, /*early=*/false, /*forced_p=*/1);
        HARD_ASSERT(s65_pure.hits == 0ULL, "T2 failed: r=65 MSB-only difference falsely collided!");

        // 2b) Full 65-bit match -> must detect hits > 0!
        make_planted_linear_dsyn(22, 65, w10, SynEntry{0ULL, 0ULL}, rng, h_syn);
        // Ensure bit 64 is actually 1 on both weight-5 halves!
        SynEntry halfA = syn_zero();
        for (int q = 0; q < 5; ++q) halfA = syn_xor(halfA, h_syn[q][1]);
        if ((halfA.hi & 1ULL) == 0ULL) {
            h_syn[0][1].hi ^= 1ULL; h_syn[0][2].hi ^= 1ULL;
            h_syn[5][1].hi ^= 1ULL; h_syn[5][2].hi ^= 1ULL;
        }
        upload_dsyn_to_device(h_syn);
        Ball5Stats s65_hit = certify_ball5_l2_r3(22, 65, h_syn, /*f4=*/false, /*early=*/true, /*forced_p=*/1);
        HARD_ASSERT(s65_hit.hits > 0ULL, "T2 failed: r=65 full 65-bit match missed!");

        // 3) r=71, D=12 MSB bit 70 check (p=9 Stage A suff=62b, p=15 Stage B suff=56b!)
        std::vector<std::pair<int, int>> w11;
        for (int q = 0; q < 11; ++q) w11.push_back({q, 1});
        // 3a) Differs ONLY in MSB bit 70 (hi = 1ULL << 6) -> Stage A & Stage B must BOTH report 0 hits!
        make_planted_linear_dsyn(22, 71, w11, SynEntry{0ULL, 1ULL << 6}, rng, h_syn);
        upload_dsyn_to_device(h_syn);
        Ball5Stats s71A_pure = certify_ball5_l2_r3(22, 71, h_syn, false, false, /*forced_p=*/9);
        StageBStats s71B_pure = certify_d12_stageB(22, 71, h_syn, false, false, /*forced_p=*/15, /*forced_p1=*/7);
        HARD_ASSERT(s71A_pure.hits == 0ULL && s71B_pure.hits == 0ULL,
                    "T2 failed: r=71 MSB-only difference at bit 70 falsely collided in Stage A or Stage B!");

        // 3b) Full 71-bit match on weight-11 witness (with bit 70 active on both halves!)
        make_planted_linear_dsyn(22, 71, w11, SynEntry{0ULL, 0ULL}, rng, h_syn);
        SynEntry h5 = syn_zero();
        for (int q = 0; q < 5; ++q) h5 = syn_xor(h5, h_syn[q][1]);
        if (((h5.hi >> 6) & 1ULL) == 0ULL) {
            h_syn[0][1].hi ^= (1ULL << 6); h_syn[0][2].hi ^= (1ULL << 6);
            h_syn[5][1].hi ^= (1ULL << 6); h_syn[5][2].hi ^= (1ULL << 6);
        }
        upload_dsyn_to_device(h_syn);
        Ball5Stats s71A_imp = certify_ball5_l2_r3(22, 71, h_syn, false, false, /*forced_p=*/9);
        StageBStats s71B_imp = certify_d12_stageB(22, 71, h_syn, false, true, /*forced_p=*/15, /*forced_p1=*/7);
        HARD_ASSERT(s71A_imp.hits == 0ULL && s71B_imp.hits > 0ULL,
                    "T2 failed: r=71 planted wt-11 witness failed Stage A=0 / Stage B>0 check!");
        std::cout << "  [PASS] T2 (r=65 D=11, r=71 D=12 p=9/p=15 MSB & r=72,p=15 guard/auto-bump)" << std::endl;
    }

    // ------------------------------------------------------------------------
    // T3: suff==0 in bk!=0, wt=3 suff==0 in bk==0, and 3-way dup at suff==(1ULL<<62)-1
    // ------------------------------------------------------------------------
    {
        SynEntry h_syn[256][4];
        // 1) Pure table where ONE weight-5 operator has bk=5 != 0 and suff==0 (must NOT trigger bk==0&&suff==0!)
        std::vector<std::pair<int, int>> w5 = {{0,1},{1,1},{2,1},{3,1},{4,1}};
        make_planted_linear_dsyn(20, 44, w5, SynEntry{5ULL, 0ULL}, rng, h_syn);
        upload_dsyn_to_device(h_syn);
        Ball5Stats t3_no_false = certify_ball5_l2_r3(20, 44, h_syn, false, false, /*forced_p=*/4);
        HARD_ASSERT(t3_no_false.hits == 0ULL, "T3 failed: suff==0 in bk!=0 falsely triggered zero-syndrome hit!");

        // 2) Weight-10 collision where BOTH weight-5 halves have bk=5 != 0 and suff==0 -> MUST hit!
        std::vector<std::pair<int, int>> w10;
        for (int q = 0; q < 10; ++q) w10.push_back({q, 1});
        make_planted_linear_dsyn(20, 44, w10, SynEntry{0ULL, 0ULL}, rng, h_syn);
        // Force s(0..4) == s(5..9) == (pref=5, suff=0) by adjusting h_syn[4][1] and h_syn[9][1] equally!
        SynEntry curA = syn_zero();
        for (int q = 0; q < 5; ++q) curA = syn_xor(curA, h_syn[q][1]);
        SynEntry delta = syn_xor(curA, SynEntry{5ULL, 0ULL});
        h_syn[4][1] = syn_xor(h_syn[4][1], delta); h_syn[4][2] = syn_xor(h_syn[4][1], h_syn[4][3]);
        h_syn[9][1] = syn_xor(h_syn[9][1], delta); h_syn[9][2] = syn_xor(h_syn[9][1], h_syn[9][3]);
        upload_dsyn_to_device(h_syn);
        Ball5Stats t3_bk_nz = certify_ball5_l2_r3(20, 44, h_syn, false, true, /*forced_p=*/4);
        HARD_ASSERT(t3_bk_nz.hits > 0ULL, "T3 failed: suff==0 collision in bk!=0 missed!");

        // 3) wt=3 with s(E)==0 (bk==0 && suff==0) through full Code + M_2 + reversed q' pipeline!
        SympRow w3_op;
        w3_op.x.set(2, 1);
        w3_op.x.set(9, 1); w3_op.z.set(9, 1);
        w3_op.z.set(17, 1);
        Code c_wt3 = sample_isotropic_binary_code(22, 20, &w3_op, rng);
        CertRunResult r_wt3 = prepare_and_certify_code(c_wt3, 11, false, false, rng.next_u64());
        HARD_ASSERT(r_wt3.hits > 0ULL, "T3 failed: wt=3 s(E)==0 witness missed by D=11 certifier!");

        // 4) 3-way duplicate at exact suff == (1ULL << 62) - 1 (p=2, r=64 -> target = (suff << 2) | 1)
        uint64_t target_suff = (1ULL << 62) - 1ULL;
        SynEntry target_syn{(target_suff << 2) | 1ULL, 0ULL};
        make_planted_linear_dsyn(20, 64, w5, target_syn, rng, h_syn);
        // Make (5..9) and (10..14) ALSO equal target_syn
        SynEntry sB = syn_zero(), sC = syn_zero();
        for (int q = 5; q < 9; ++q)   sB = syn_xor(sB, h_syn[q][1]);
        for (int q = 10; q < 14; ++q) sC = syn_xor(sC, h_syn[q][1]);
        h_syn[9][1]  = syn_xor(target_syn, sB); h_syn[9][2]  = syn_xor(h_syn[9][1], h_syn[9][3]);
        h_syn[14][1] = syn_xor(target_syn, sC); h_syn[14][2] = syn_xor(h_syn[14][1], h_syn[14][3]);
        upload_dsyn_to_device(h_syn);
        Ball5Stats t3_dup3 = certify_ball5_l2_r3(20, 64, h_syn, false, false, /*forced_p=*/2);
        HARD_ASSERT(t3_dup3.hits >= 2ULL, "T3 failed: 3-way duplicate at suff==(1ULL<<62)-1 missed!");
        std::cout << "  [PASS] T3 (suff==0 in bk!=0, wt=3 s==0 in bk==0, 3-way dup at (1<<62)-1)" << std::endl;
    }

    // ------------------------------------------------------------------------
    // T4: Exact split boundary witnesses (D=11 L2+R3 i2=2 & i1=n-4; D=12 Stage B boundaries)
    // ------------------------------------------------------------------------
    {
        const int n = 22;
        SynEntry h_syn[256][4];

        // D=11 L2+R3 split boundary witnesses:
        //   (0, 1, 2, n-2, n-1)  [tests i2 == 2 lower bound!]
        //   (0, 1, n-3, n-2, n-1)
        //   (n-5, n-4, n-3, n-2, n-1) [tests i1 == n-4 upper bound!]
        std::vector<std::vector<int>> d11_bounds = {
            {0, 1, 2, n - 2, n - 1},
            {0, 1, n - 3, n - 2, n - 1},
            {n - 5, n - 4, n - 3, n - 2, n - 1}
        };
        for (const auto& supp : d11_bounds) {
            std::vector<std::pair<int, int>> op;
            for (int q : supp) op.push_back({q, 2});
            make_planted_linear_dsyn(n, 48, op, SynEntry{0ULL, 0ULL}, rng, h_syn);
            upload_dsyn_to_device(h_syn);
            Ball5Stats st = certify_ball5_l2_r3(n, 48, h_syn, false, true, /*forced_p=*/4);
            HARD_ASSERT(st.hits > 0ULL, "T4 failed: D=11 L2+R3 boundary witness missed!");
        }

        // Also test D=11 wt=1, 4, 6, 9 end-to-end on genuine stabilizer codes (with q'=n-1-q!)
        for (int wt : {1, 4, 6, 9}) {
            SympRow op;
            for (int j = 0; j < wt; ++j) op.x.set((j * 3) % n, 1);
            Code cb = sample_isotropic_binary_code(n, n - 2, &op, rng);
            CertRunResult rb = prepare_and_certify_code(cb, 11, false, false, rng.next_u64());
            HARD_ASSERT(rb.hits > 0ULL, "T4 failed: D=11 end-to-end wt={1,4,6,9} witness missed!");
        }

        // D=12 Stage B exact split boundary witnesses:
        //   1) (0..4) + (5..10)
        //   2) (n-11..n-7) + (n-6..n-1)
        //   3) j0..j4=(0..4), j5..j6=(5,6), j7=n-4, j8..j10=(n-3, n-2, n-1)
        std::vector<std::vector<int>> d12_bounds = {
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
            {n - 11, n - 10, n - 9, n - 8, n - 7, n - 6, n - 5, n - 4, n - 3, n - 2, n - 1},
            {0, 1, 2, 3, 4, 5, 6, n - 4, n - 3, n - 2, n - 1}
        };
        for (const auto& supp : d12_bounds) {
            std::vector<std::pair<int, int>> op;
            for (int q : supp) op.push_back({q, 3});
            make_planted_linear_dsyn(n, 52, op, SynEntry{0ULL, 0ULL}, rng, h_syn);
            upload_dsyn_to_device(h_syn);
            Ball5Stats stA = certify_ball5_l2_r3(n, 52, h_syn, false, false, /*forced_p=*/4);
            StageBStats stB = certify_d12_stageB(n, 52, h_syn, false, true, /*forced_p=*/8, /*forced_p1=*/4);
            HARD_ASSERT(stA.hits == 0ULL && stB.hits > 0ULL,
                        "T4 failed: D=12 Stage B boundary witness missed!");
        }
        std::cout << "  [PASS] T4 (D=11 L2+R3 i2=2/i1=n-4/wt=1,4,6,9 & D=12 Stage B split boundaries)" << std::endl;
    }

    // ------------------------------------------------------------------------
    // T5: Multiple S_5 entries sharing suff (A_1 j4=10, A_2 j4=40, B j5=20 -> min(j4)=10 < 20!)
    // ------------------------------------------------------------------------
    {
        const int n = 48; // n-7 = 41 >= 41!
        const int r = 68; // p=12 -> suff=56b, E[random wt-11 collision] = 1.35e-5
        SynEntry h_syn[256][4];
        std::memset(h_syn, 0, sizeof(SynEntry) * 256 * 4);

        for (int q = 0; q < n; ++q) {
            h_syn[q][1] = SynEntry{rng.next_u64(), rng.next_u64() & 0xFULL};
            h_syn[q][3] = SynEntry{rng.next_u64(), rng.next_u64() & 0xFULL};
            h_syn[q][2] = syn_xor(h_syn[q][1], h_syn[q][3]);
        }

        // A_1 = X on {0,1,2,3,10} (j4=10, disjoint from B -> A_1^B has wt 11)
        // A_2 = X on {4,5,6,20,40} (j4=40, overlaps B at 20 -> A_2^B has wt 9 != 11)
        // B   = X on {20,21,22,23,24,25} (j5=20)
        SynEntry s_a1 = syn_zero();
        for (int q : {0, 1, 2, 3, 10}) s_a1 = syn_xor(s_a1, h_syn[q][1]);

        SynEntry s_b_pre = syn_zero();
        for (int q : {20, 21, 22, 23, 24}) s_b_pre = syn_xor(s_b_pre, h_syn[q][1]);
        h_syn[25][1] = syn_xor(s_a1, s_b_pre);
        h_syn[25][2] = syn_xor(h_syn[25][1], h_syn[25][3]);

        SynEntry s_a2_pre = syn_zero();
        for (int q : {4, 5, 6, 20}) s_a2_pre = syn_xor(s_a2_pre, h_syn[q][1]);
        h_syn[40][1] = syn_xor(s_a1, s_a2_pre);
        h_syn[40][2] = syn_xor(h_syn[40][1], h_syn[40][3]);

        upload_dsyn_to_device(h_syn);
        StageBStats pos = certify_d12_stageB(n, r, h_syn, false, true, /*forced_p=*/12, /*forced_p1=*/6);
        HARD_ASSERT(pos.hits > 0ULL, "T5 failed: min(j4)=10 < j5=20 witness missed when A_2 had j4=40!");

        // Negative control: break A_1 (j4=10), add A_3 on {0,1,2,21,41} (j4=41, overlaps B at 21 -> wt 9)
        // Kernel <A_2^B, A_3^B> has nonzero weights {9, 9, 10} -> ZERO wt-11 codewords anywhere!
        h_syn[10][1].lo ^= 0x123456789abcdefULL;
        h_syn[10][2] = syn_xor(h_syn[10][1], h_syn[10][3]);
        SynEntry s_a3_pre = syn_zero();
        for (int q : {0, 1, 2, 21}) s_a3_pre = syn_xor(s_a3_pre, h_syn[q][1]);
        h_syn[41][1] = syn_xor(s_a1, s_a3_pre);
        h_syn[41][2] = syn_xor(h_syn[41][1], h_syn[41][3]);

        upload_dsyn_to_device(h_syn);
        StageBStats neg = certify_d12_stageB(n, r, h_syn, false, false, /*forced_p=*/12, /*forced_p1=*/6);
        HARD_ASSERT(neg.hits == 0ULL, "T5 failed: min(j4)=40 >= j5=20 falsely reported a Stage B hit!");
        std::cout << "  [PASS] T5 (A_1 j4=10, A_2 j4=40, B j5=20 min(j4) < j5 positive & negative controls)" << std::endl;
    }

    // ------------------------------------------------------------------------
    // T6: Forced 8-way FP32 sector HT overflow at load ~ 0.78 + 9th-slot & fp32==0 witnesses
    // ------------------------------------------------------------------------
    {
        const uint32_t target_cnt = 613416u; // 613,416 / 786,432 = 0.78000 load!
        const uint32_t target_sec = 42424u;

        // 1) Analytically find a 56-bit suff whose raw (uint32_t)splitmix64(suff) == 0u!
        uint64_t suff_fp0 = 0ULL;
        bool found_fp0 = false;
        for (uint64_t hi32 = 1ULL; hi32 < 100000ULL; ++hi32) {
            uint64_t cand = inv_splitmix64_host(hi32 << 32); // low 32 bits == 0u!
            if ((cand >> 56) == 0ULL && cand != 0ULL) {
                HARD_ASSERT(static_cast<uint32_t>(splitmix64_stateless(cand)) == 0u,
                            "inv_splitmix64_host verification failed");
                suff_fp0 = cand;
                found_fp0 = true;
                break;
            }
        }
        HARD_ASSERT(found_fp0, "T6 failed to construct 56-bit raw_fp==0 key");

        // 2) Deterministically find 9 distinct 56-bit suff values that ALL hash to target_sec!
        std::vector<uint64_t> nine_coll;
        for (uint64_t x = 1ULL; nine_coll.size() < 9; ++x) {
            uint32_t s0, fp;
            ht_hash_u64(x, s0, fp);
            if (s0 == target_sec && x != suff_fp0) {
                nine_coll.push_back(x);
            }
        }

        // 3) Assemble 613,416 unique sorted (suff << 8) | j4 entries (j4 = 4)
        std::vector<uint64_t> h_s5;
        h_s5.reserve(target_cnt);
        h_s5.push_back((suff_fp0 << 8) | 4ULL);
        for (uint64_t c : nine_coll) h_s5.push_back((c << 8) | 4ULL);
        uint64_t cur = 10000000ULL;
        while (h_s5.size() < target_cnt) {
            if (cur != suff_fp0) h_s5.push_back((cur << 8) | 4ULL);
            cur += 3ULL;
        }
        std::sort(h_s5.begin(), h_s5.end());
        // Verify uniqueness of suff
        for (size_t i = 1; i < h_s5.size(); ++i) {
            HARD_ASSERT((h_s5[i] >> 8) != (h_s5[i - 1] >> 8), "T6 duplicate suff in synthetic S_5");
        }

        // 4) Build the 3.0 MiB 8-way FP32 Sector HT on GPU at load = 0.7800!
        uint64_t* d_s5 = nullptr;
        uint32_t* d_ht = nullptr;
        uint64_t* d_ins_fail = nullptr;
        CUDA_OK(cudaMalloc(&d_s5, target_cnt * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_ht, HT_SLOTS * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_ins_fail, sizeof(uint64_t)));
        CUDA_OK(cudaMemcpy(d_s5, h_s5.data(), target_cnt * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_ht, 0, HT_SLOTS * sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_ins_fail, 0, sizeof(uint64_t)));

        build_ht_s5_u64_kernel<<<(target_cnt + 255u) / 256u, 256>>>(d_s5, target_cnt, d_ht, d_ins_fail);
        CUDA_KERNEL_OK();

        uint64_t ins_fail = 0ULL;
        CUDA_OK(cudaMemcpy(&ins_fail, d_ins_fail, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        HARD_ASSERT(ins_fail == 0ULL, "T6 failed: insert_failures > 0 at load = 0.78!");

        // Inspect target_sec on host to confirm all 8 slots of target_sec are full (overflowed!)
        // and identify the exact key among nine_coll that spilled out of target_sec!
        uint32_t h_sec[8] = {0};
        CUDA_OK(cudaMemcpy(h_sec, d_ht + target_sec * 8u, 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int lane = 0; lane < 8; ++lane) {
            HARD_ASSERT(h_sec[lane] != 0u, "T6 failed: target_sec lane == 0 despite 9-way collision");
        }
        uint64_t spilled_suff = 0ULL;
        for (uint64_t c : nine_coll) {
            uint32_t s0, fp;
            ht_hash_u64(c, s0, fp);
            bool in_first_sec = false;
            for (int lane = 0; lane < 8; ++lane) if (h_sec[lane] == fp) in_first_sec = true;
            if (!in_first_sec) {
                spilled_suff = c;
                break;
            }
        }
        HARD_ASSERT(spilled_suff != 0ULL, "T6 failed: none of the 9 distinct colliding keys spilled!");

        // 5) Probe via actual probe_ht_stageB_u64_kernel + verify_stageB_cands_u64_kernel
        //    with 3 L3xR3 test pairs: (a) spilled 9th-slot witness, (b) fp32==0 witness, (c) non-member miss!
        uint32_t h_neL[1] = {0u};
        uint32_t h_off1[2] = {0u, 3u};
        uint32_t h_offR[2] = {0u, 1u};
        uint64_t non_member = 999999999999ULL;
        uint64_t h_l3_s[3] = {spilled_suff, suff_fp0, non_member};
        uint8_t  h_l3_last[3]  = {7u, 7u, 7u};
        uint8_t  h_l3_first[3] = {5u, 5u, 5u}; // j5 = 5 > j4 = 4!
        uint64_t h_r3_s[1] = {0ULL};
        uint8_t  h_r3_first[1] = {8u}; // j8 = 8 > j7 = 7!

        uint32_t *d_neL = nullptr, *d_l3_off = nullptr, *d_r3_off = nullptr, *d_ccnt = nullptr, *d_covf = nullptr;
        uint64_t *d_l3_s = nullptr, *d_r3_s = nullptr, *d_cands = nullptr, *d_vis = nullptr, *d_vhits = nullptr;
        uint8_t  *d_l3_l = nullptr, *d_l3_f = nullptr, *d_r3_f = nullptr;

        CUDA_OK(cudaMalloc(&d_neL, sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l3_off, 2 * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_r3_off, 2 * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_l3_s, 3 * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_l3_l, 3));
        CUDA_OK(cudaMalloc(&d_l3_f, 3));
        CUDA_OK(cudaMalloc(&d_r3_s, sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_r3_f, 1));
        CUDA_OK(cudaMalloc(&d_cands, 64 * sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_ccnt, sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_covf, sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_vis, sizeof(uint64_t)));
        CUDA_OK(cudaMalloc(&d_vhits, sizeof(uint64_t)));

        CUDA_OK(cudaMemcpy(d_neL, h_neL, sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l3_off, h_off1, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_r3_off, h_offR, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l3_s, h_l3_s, 3 * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l3_l, h_l3_last, 3, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_l3_f, h_l3_first, 3, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_r3_s, h_r3_s, sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_r3_f, h_r3_first, 1, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_ccnt, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_covf, 0, sizeof(uint32_t)));
        CUDA_OK(cudaMemset(d_vis, 0, sizeof(uint64_t)));
        CUDA_OK(cudaMemset(d_vhits, 0, sizeof(uint64_t)));

        probe_ht_stageB_u64_kernel<<<1, STAGEB_CTA_THREADS>>>(
            d_neL, 1u, d_l3_off, d_l3_s, d_l3_l, d_l3_f,
            d_r3_off, d_r3_s, d_r3_f, d_ht, 0u, d_cands, 64u, d_ccnt, d_vis);
        CUDA_KERNEL_OK();

        verify_stageB_cands_u64_kernel<<<1, 64>>>(
            d_cands, d_ccnt, 64u, d_s5, target_cnt, d_vhits, d_covf);
        CUDA_KERNEL_OK();

        uint64_t vhits = 0ULL;
        CUDA_OK(cudaMemcpy(&vhits, d_vhits, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        HARD_ASSERT(vhits == 2ULL, "T6 failed: expected exact 2 verified hits (spilled 9th-slot + fp32==0)!");

        CUDA_OK(cudaFree(d_vhits)); CUDA_OK(cudaFree(d_vis)); CUDA_OK(cudaFree(d_covf));
        CUDA_OK(cudaFree(d_ccnt));  CUDA_OK(cudaFree(d_cands));
        CUDA_OK(cudaFree(d_r3_f));  CUDA_OK(cudaFree(d_r3_s));
        CUDA_OK(cudaFree(d_l3_f));  CUDA_OK(cudaFree(d_l3_l)); CUDA_OK(cudaFree(d_l3_s));
        CUDA_OK(cudaFree(d_r3_off)); CUDA_OK(cudaFree(d_l3_off)); CUDA_OK(cudaFree(d_neL));
        CUDA_OK(cudaFree(d_ins_fail)); CUDA_OK(cudaFree(d_ht)); CUDA_OK(cudaFree(d_s5));
        std::cout << "  [PASS] T6 (3.0 MiB 8-way FP32 Sector HT load=0.78, 9th-slot spill & fp32==0->1)" << std::endl;
    }

    // ------------------------------------------------------------------------
    // T7: All 4 F_4 equivariance hard-rejection checks:
    //     (1) non-F_4 even r, (2) odd r=61, (3) binary M on F_4 code, (4) odd p=15
    // ------------------------------------------------------------------------
    {
        // (1) Non-F_4 code with even r = 20
        Code c_nonf4_even = sample_isotropic_binary_code(24, 20, nullptr, rng);
        HARD_ASSERT(!validate_f4_code_host(c_nonf4_even.H_rev, c_nonf4_even.n, c_nonf4_even.r),
                    "T7(1) failed: non-F_4 even-r code was not rejected!");

        // (2) Odd r = 61
        Code c_odd_r61 = sample_isotropic_binary_code(64, 61, nullptr, rng);
        HARD_ASSERT(c_odd_r61.r == 61 && !validate_f4_code_host(c_odd_r61.H_rev, c_odd_r61.n, c_odd_r61.r),
                    "T7(2) failed: odd r=61 code was not rejected!");

        // (3) Binary M in GL_r(F_2) applied to a valid F_4-linear code
        Code c_f4 = sample_isotropic_f4_code(24, 10, nullptr, rng); // r = 20 even, F_4-linear
        std::vector<SympRow> H_paired;
        HARD_ASSERT(validate_f4_code_host(c_f4.H_rev, c_f4.n, c_f4.r, &H_paired),
                    "T7(3) setup failed: valid F_4 code rejected");
        MatF2 M_bin_bad, M_bin_bad_inv;
        sample_uniform_glr_f2(c_f4.r, rng, M_bin_bad, M_bin_bad_inv);
        SynEntry bad_dsyn[256][4];
        compute_scrambled_dsyn_host(H_paired, c_f4.n, c_f4.r, M_bin_bad, bad_dsyn);
        HARD_ASSERT(!validate_f4_dsyn_host(bad_dsyn, c_f4.n),
                    "T7(3) failed: binary GL_r(F_2) scrambler on F_4 code was not rejected by d_syn gate!");

        // Confirm valid GL_{r4}(F_4) scrambler DOES pass d_syn gate, and then:
        // (4) Odd p = 15 hard rejection!
        MatF2 M_f4_ok, M_f4_ok_inv;
        sample_uniform_glr_f4(c_f4.r / 2, rng, M_f4_ok, M_f4_ok_inv);
        SynEntry ok_dsyn[256][4];
        compute_scrambled_dsyn_host(H_paired, c_f4.n, c_f4.r, M_f4_ok, ok_dsyn);
        HARD_ASSERT(validate_f4_dsyn_host(ok_dsyn, c_f4.n),
                    "T7(4) setup failed: GL_{r4}(F_4) scrambler failed d_syn check");
        HARD_ASSERT(!validate_f4_p_host(15),
                    "T7(4) failed: odd p=15 was not rejected in F_4 mode!");
        HARD_ASSERT(validate_f4_p_host(16),
                    "T7(4) failed: even p=16 should pass F_4 p check");
        std::cout << "  [PASS] T7 (all 4 F_4 hard-rejection gates: non-F_4 even r, odd r=61, binary M, odd p=15)" << std::endl;
    }

    // ------------------------------------------------------------------------
    // T8: F_4 omega_skip=true vs false equivalence & conservation check (D=10, 11, 12)
    //     + Synthetic T1 drop ladder & witness verification across D in {8..12}
    // ------------------------------------------------------------------------
    {
        // F_4 pure & impure equivalence + conservation on D = 11 (n=56, r=54) & D = 12 (n=62, r=60)
        // Draw genuine pure F_4-linear [[62, 2, >=12]] code with planted weight-12 F_4 logical witness!
        std::vector<uint8_t> L4_d12(62, 0);
        for (int j = 0; j < 12; ++j) L4_d12[j * 5] = static_cast<uint8_t>((j % 3) + 1);

        Code c_f4_d12;
        bool got_pure_f4 = false;
        for (int attempt = 0; attempt < 6; ++attempt) {
            c_f4_d12 = sample_isotropic_f4_code(62, 30, &L4_d12, rng); // [[62, 2]], r = 60
            CertRunResult r_f4 = prepare_and_certify_code(c_f4_d12, 12, /*allow_f4=*/true, /*req_f4=*/true, rng.next_u64());
            if (r_f4.hits == 0ULL) {
                got_pure_f4 = true;
                // Must ALSO pass with omega_skip = false (full binary mode) and satisfy conservation!
                CertRunResult r_bin = prepare_and_certify_code(c_f4_d12, 12, /*allow_f4=*/false, /*req_f4=*/false, rng.next_u64());
                HARD_ASSERT(r_f4.f4_used && !r_bin.f4_used && r_bin.hits == 0ULL,
                            "T8 failed: F_4 omega_skip=true vs false disagreed on pure D=12 code!");
                break;
            }
        }
        HARD_ASSERT(got_pure_f4, "T8 failed to draw pure [[62,2,12]] F_4 code in 6 attempts");

        // Drop 8 F_4 pairs (16 binary rows -> r = 44 at n = 62, still 100% F_4-linear, guaranteed impure at D=11 & D=12!)
        std::vector<SympRow> dropped_f4(c_f4_d12.H_orig.begin(), c_f4_d12.H_orig.begin() + 44);
        Code c_f4_imp = finalize_code_from_rows(62, dropped_f4);
        for (int D_test : {11, 12}) {
            CertRunResult r_on  = prepare_and_certify_code(c_f4_imp, D_test, true,  true,  rng.next_u64());
            CertRunResult r_off = prepare_and_certify_code(c_f4_imp, D_test, false, false, rng.next_u64());
            HARD_ASSERT(r_on.f4_used && !r_off.f4_used, "T8 F_4 flag mismatch");
            HARD_ASSERT(r_on.hits > 0ULL && r_off.hits > 0ULL,
                        "T8 failed: F_4 omega_skip=true vs false disagreed on impure F_4 code!");
        }

        // End-to-end D = 8, 9, 10, 11, 12 intact (PASS + verified weight-D witness!) + drop (FAIL) check!
        struct LadderSpec { int D; int n; int r; int drop_r; };
        std::vector<LadderSpec> ladder = {
            {8,  38, 36, 18},
            {9,  44, 42, 22},
            {10, 50, 48, 26},
            {11, 56, 54, 32}
        };
        for (const auto& sp : ladder) {
            SympRow L_op;
            for (int j = 0; j < sp.D; ++j) {
                int q = (j * 3) % sp.n;
                while (L_op.x.get(q) || L_op.z.get(q)) q = (q + 1) % sp.n;
                if ((j % 3) == 0) L_op.x.set(q, 1);
                else if ((j % 3) == 1) L_op.z.set(q, 1);
                else { L_op.x.set(q, 1); L_op.z.set(q, 1); }
            }
            HARD_ASSERT(symp_weight(L_op, sp.n) == sp.D, "Ladder L_op weight mismatch");

            Code c_pure;
            CertRunResult cr;
            bool ok = false;
            for (int att = 0; att < 16; ++att) {
                c_pure = sample_isotropic_binary_code(sp.n, sp.r, &L_op, rng);
                cr = prepare_and_certify_code(c_pure, sp.D, false, false, rng.next_u64());
                if (cr.hits == 0ULL) { ok = true; break; }
            }
            HARD_ASSERT(ok, "Failed to sample pure synthetic code for D=8..11 ladder");

            std::string wit = find_witness_gpu(c_pure, sp.D, cr.h_syn, 30.0, rng);
            HARD_ASSERT(!wit.empty() && verify_witness_host(c_pure, sp.D, wit),
                        "Witness extraction or host verification failed in selftest!");

            // Drop rows so planted weight-(sp.D - 1) or GV bound forces d < sp.D -> MUST FAIL (hits > 0)!
            std::vector<SympRow> sub_rows(c_pure.H_ind.begin(), c_pure.H_ind.begin() + sp.drop_r);
            Code c_drop = finalize_code_from_rows(sp.n, sub_rows);
            CertRunResult cr_drop = prepare_and_certify_code(c_drop, sp.D, false, false, rng.next_u64());
            HARD_ASSERT(cr_drop.hits > 0ULL, "Drop-rows impure control failed to trigger hits > 0!");
        }

        // Also test D=12 find_witness_gpu on a compact D=12 code (n=30, r=28 with planted wt-12 logical!)
        {
            SympRow L12;
            for (int j = 0; j < 12; ++j) L12.x.set(j * 2, 1);
            Code c12_wit = sample_isotropic_binary_code(30, 28, &L12, rng);
            CertRunResult cr12 = prepare_and_certify_code(c12_wit, 12, false, false, rng.next_u64(), /*only_wit=*/true);
            std::string w12 = find_witness_gpu(c12_wit, 12, cr12.h_syn, 30.0, rng);
            HARD_ASSERT(!w12.empty() && verify_witness_host(c12_wit, 12, w12),
                        "D=12 witness extractor failed in selftest!");
        }

        std::cout << "  [PASS] T8 (F_4 omega_skip=true vs false equivalence & conservation + D=8..12 witness/drop)" << std::endl;
    }

    std::cout << "SELFTEST_CERT_INDEP_R10_PASS" << std::endl;
    return 0;
}

// ============================================================================
// CLI & Manifest Runner
// ============================================================================

static bool parse_bool_token(const std::string& tok) {
    if (tok == "1" || tok == "true" || tok == "True" || tok == "TRUE") return true;
    if (tok == "0" || tok == "false" || tok == "False" || tok == "FALSE") return false;
    HARD_ASSERT(false, ("Invalid boolean token in manifest: " + tok).c_str());
    return false;
}

static std::string resolve_code_path(const std::string& manifest_path, const std::string& item_path) {
    std::ifstream f1(item_path);
    if (f1.good()) return item_path;
    if (!item_path.empty() && item_path[0] != '/') {
        size_t sl = manifest_path.find_last_of('/');
        if (sl != std::string::npos) {
            std::string candidate = manifest_path.substr(0, sl + 1) + item_path;
            std::ifstream f2(candidate);
            if (f2.good()) return candidate;
        }
    }
    return item_path;
}

static std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') oss << '\\';
        oss << ch;
    }
    return oss.str();
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }

    if (argc < 3) {
        std::fprintf(stderr,
            "Usage:\n"
            "  %s --selftest\n"
            "  %s <manifest.txt> <out.jsonl> [--allow-f4] [--f4-skip] [--wit-budget-s 60] [--only-witness] [--seed <u64>]\n",
            argv[0], argv[0]);
        return 1;
    }

    std::string manifest_path = argv[1];
    std::string out_path      = argv[2];
    bool   allow_f4           = false;
    bool   require_f4         = false;
    bool   only_witness       = false;
    bool   wit_budget_set     = false;
    double wit_budget_s       = 60.0;
    bool   seed_set           = false;
    uint64_t base_seed        = 0ULL;
    int    coarse_halves      = 1;
    int    coarse_half        = 0;
    int    forced_p           = -1;
    int    forced_p1          = -1;
    bool   skip_stageA        = false;
    bool   skip_witness       = false;

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--allow-f4") {
            allow_f4 = true;
        } else if (arg == "--f4-skip") {
            allow_f4 = true;
            require_f4 = true;
        } else if (arg == "--only-witness") {
            only_witness = true;
        } else if (arg == "--wit-budget-s") {
            HARD_ASSERT(i + 1 < argc, "--wit-budget-s requires a numeric argument");
            wit_budget_s = std::stod(argv[++i]);
            wit_budget_set = true;
        } else if (arg == "--seed") {
            HARD_ASSERT(i + 1 < argc, "--seed requires an integer argument");
            base_seed = std::stoull(argv[++i], nullptr, 0);
            seed_set = true;
        } else if (arg == "--coarse-halves") {
            HARD_ASSERT(i + 1 < argc, "--coarse-halves requires an integer argument");
            coarse_halves = std::stoi(argv[++i]);
        } else if (arg == "--coarse-half") {
            HARD_ASSERT(i + 1 < argc, "--coarse-half requires an integer argument");
            coarse_half = std::stoi(argv[++i]);
        } else if (arg == "--forced-p") {
            HARD_ASSERT(i + 1 < argc, "--forced-p requires an integer argument");
            forced_p = std::stoi(argv[++i]);
        } else if (arg == "--forced-p1") {
            HARD_ASSERT(i + 1 < argc, "--forced-p1 requires an integer argument");
            forced_p1 = std::stoi(argv[++i]);
        } else if (arg == "--skip-stageA") {
            skip_stageA = true;
        } else if (arg == "--skip-witness") {
            skip_witness = true;
        } else {
            HARD_ASSERT(false, ("Unknown CLI option: " + arg).c_str());
        }
    }
    if (only_witness && !wit_budget_set) {
        wit_budget_s = 300.0;
    }
    if (!seed_set) {
        uint64_t ns = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::random_device rd;
        uint64_t hw = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        base_seed = splitmix64_stateless(ns ^ hw ^ 0x2b10a9e3779b97f4ULL);
    }

    std::ifstream mf(manifest_path);
    HARD_ASSERT(mf.is_open(), ("Failed to open manifest file: " + manifest_path).c_str());
    std::ofstream outf(out_path);
    HARD_ASSERT(outf.is_open(), ("Failed to open output JSONL file: " + out_path).c_str());

    std::string raw_line;
    uint64_t item_idx = 0ULL;
    while (std::getline(mf, raw_line)) {
        std::string line = trim_line_comments(raw_line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string id, code_path_tok, exp_tok, wit_tok;
        int D = 0;
        HARD_ASSERT(static_cast<bool>(iss >> id >> code_path_tok >> D >> exp_tok >> wit_tok),
                    ("Malformed manifest line: " + raw_line).c_str());
        bool expect_pass  = parse_bool_token(exp_tok);
        bool find_witness = parse_bool_token(wit_tok);

        auto t0 = std::chrono::steady_clock::now();
        std::string resolved_path = resolve_code_path(manifest_path, code_path_tok);
        Code c = load_code_file(resolved_path);

        uint64_t row_seed = splitmix64_stateless(base_seed + item_idx * 0x9e3779b97f4a7c15ULL);
        ++item_idx;

        CertRunResult cr = prepare_and_certify_code(c, D, allow_f4, require_f4, row_seed, only_witness,
                                                    coarse_halves, coarse_half, forced_p, forced_p1, skip_stageA);

        std::string witness;
        if (only_witness) {
            Rng64 wrng(row_seed ^ 0xa5a55a5af0f00f0fULL);
            witness = find_witness_gpu(c, D, cr.h_syn, wit_budget_s, wrng);
        } else if (find_witness && !skip_witness && cr.hits == 0ULL) {
            Rng64 wrng(row_seed ^ 0xa5a55a5af0f00f0fULL);
            witness = find_witness_gpu(c, D, cr.h_syn, wit_budget_s, wrng);
        }

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool passed = (!only_witness) && (cr.hits == 0ULL);
        bool expect_match = (!only_witness) ? (passed == expect_pass) : (!witness.empty());

        std::ostringstream rec;
        rec << "{\"id\":\"" << json_escape(id) << "\""
            << ",\"n\":" << c.n
            << ",\"k\":" << c.k
            << ",\"D\":" << D
            << ",\"hits\":" << cr.hits
            << ",\"passed_pure\":" << (passed ? "true" : "false")
            << ",\"expect_match\":" << (expect_match ? "true" : "false")
            << ",\"elapsed_s\":" << std::fixed << std::setprecision(3) << elapsed
            << ",\"witness\":\"" << witness << "\""
            << ",\"f4_used\":" << (cr.f4_used ? "true" : "false")
            << ",\"scrambler_tag\":\"" << json_escape(cr.scrambler_tag) << "\""
            << ",\"p_used\":" << cr.stB.p_used
            << ",\"p1_used\":" << cr.stB.p1_used
            << ",\"p2_used\":" << cr.stB.p2_used
            << ",\"num_cbk\":" << cr.stB.num_cbk
            << ",\"cbk_lo\":" << cr.stB.cbk_lo
            << ",\"cbk_hi\":" << cr.stB.cbk_hi
            << ",\"partial_range\":" << (cr.stB.partial_range ? "true" : "false")
            << ",\"s5_0\":" << cr.stB.s5_0
            << ",\"s5_nz\":" << cr.stB.s5_nz
            << ",\"s6_0\":" << cr.stB.s6_0
            << ",\"s6_nz\":" << cr.stB.s6_nz
            << ",\"stageA_hits\":" << cr.stageA_hits
            << ",\"stageA_skipped\":" << (cr.stageA_skipped ? "true" : "false")
            << "}\n";

        std::string s = rec.str();
        outf << s << std::flush;
        std::cout << s << std::flush;
    }

    return 0;
}
