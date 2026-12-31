// r10/qldpc/cert_css_gpu_r10.cu
// X06 qLDPC Round 10 (Track B): Exact CUDA Degenerate CSS Minimum Distance Certifier (sm_75 / T4)
// Compile on Colab T4:
//   nvcc -O3 -std=c++17 -arch=sm_75 r10/qldpc/cert_css_gpu_r10.cu -o r10/qldpc/cert_css_gpu_r10
// CLI:
//   ./r10/qldpc/cert_css_gpu_r10 <candidate.json> <D> [--side X|Z|both] [--max-sec <sec>] [--no-aut] [--out <json>]
//   ./r10/qldpc/cert_css_gpu_r10 --selftest
//
// Enforces all Section 3.3 invariants of r10/BOARD_SYNTHESIS.md (B9, H1, H7, T9..T11):
//   - Full-rank RREF reduction Hx_ind (rX), Hz_ind (rZ); asserts Hx * Hz^T == 0, 1 <= k <= 64, r_chk <= 128.
//   - Logical bases Lz, Lx asserting H_orth * L^T == 0 and rank([H_same; L]) == rank(H_same) + k == n - rank(H_orth).
//   - Full permutation group closure G on host with axiom verification + RREF check on BOTH Hx_ind and Hz_ind.
//   - Runs ALL orbit cases c = 0..t-1 pinning q_c = min(O_c) = 1 and zeroing union_{j < c} O_j.
//   - Uniform M_1 in GL_{r_chk}(F_2) scrambler (asserting M_1 * M_1^{-1} == I).
//   - Exact disjoint split last(A) < first(B) stepping all weights 1 .. D - 1 (top rung b = (D-2)/2, a = D-2-b),
//     factored on GPU into L_{u_L} + R_{u_R} (u_L <= 4, u_R <= 3) with 2.0 MiB L2-resident 256-bit Blocked Bloom
//     Filter (2-IMUL64 mixer) + exact full-128-bit syndrome & 1-XOR logical verification + host RREF cross-check!
//   - Asserts exact combinatorics conservation emitted_A == C(C - b_w, a) and emitted_B == C(C - a, b_w).

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static constexpr int MAX_N = 255;
static constexpr int MAX_R = 128;
static constexpr size_t MAX_GROUP_ORDER = 8192;

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::ostringstream oss__;                                                        \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "                 \
                  << cudaGetErrorString(err__);                                              \
            throw std::runtime_error(oss__.str());                                           \
        }                                                                                    \
    } while (0)

struct BitVec256 {
    uint64_t w[4]{};

    void clear() { w[0] = w[1] = w[2] = w[3] = 0ULL; }
    bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0ULL; }
    void set(int b) { w[b >> 6] |= (1ULL << (b & 63)); }
    void flip(int b) { w[b >> 6] ^= (1ULL << (b & 63)); }
    bool get(int b) const { return ((w[b >> 6] >> (b & 63)) & 1ULL) != 0ULL; }

    void xor_with(const BitVec256& o) {
        w[0] ^= o.w[0]; w[1] ^= o.w[1]; w[2] ^= o.w[2]; w[3] ^= o.w[3];
    }
    BitVec256 operator^(const BitVec256& o) const {
        return {{w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3]}};
    }
    bool operator==(const BitVec256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    int popcnt() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
               __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
    int ctz() const {
        for (int i = 0; i < 4; i++) {
            if (w[i]) return (i << 6) + __builtin_ctzll(w[i]);
        }
        return -1;
    }
    bool dot_mod2(const BitVec256& o) const {
        uint64_t acc = (w[0] & o.w[0]) ^ (w[1] & o.w[1]) ^ (w[2] & o.w[2]) ^ (w[3] & o.w[3]);
        return __builtin_parityll(acc) != 0;
    }
};

struct Syn128 {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    __host__ __device__ void clear() { lo = hi = 0ULL; }
    __host__ __device__ bool is_zero() const { return (lo | hi) == 0ULL; }
    __host__ __device__ void set(int b) {
        if (b < 64) lo |= (1ULL << b);
        else hi |= (1ULL << (b - 64));
    }
    __host__ __device__ bool get(int b) const {
        return (b < 64) ? (((lo >> b) & 1ULL) != 0ULL) : (((hi >> (b - 64)) & 1ULL) != 0ULL);
    }
    __host__ __device__ Syn128 operator^(const Syn128& o) const {
        return {lo ^ o.lo, hi ^ o.hi};
    }
    __host__ __device__ Syn128& operator^=(const Syn128& o) {
        lo ^= o.lo; hi ^= o.hi;
        return *this;
    }
    __host__ __device__ bool operator==(const Syn128& o) const {
        return lo == o.lo && hi == o.hi;
    }
};

struct RrefBasis256 {
    int ncols = 0;
    std::vector<BitVec256> rows;
    std::vector<int> pivs;

    explicit RrefBasis256(int n = 0) : ncols(n) {}

    bool insert(BitVec256 v) {
        for (size_t i = 0; i < rows.size(); i++) {
            if (v.get(pivs[i])) v.xor_with(rows[i]);
        }
        if (v.is_zero()) return false;
        int p = v.ctz();
        for (auto& r : rows) {
            if (r.get(p)) r.xor_with(v);
        }
        size_t pos = 0;
        while (pos < pivs.size() && pivs[pos] < p) pos++;
        rows.insert(rows.begin() + (ptrdiff_t)pos, v);
        pivs.insert(pivs.begin() + (ptrdiff_t)pos, p);
        return true;
    }

    bool contains(BitVec256 v) const {
        for (size_t i = 0; i < rows.size(); i++) {
            if (v.get(pivs[i])) v.xor_with(rows[i]);
        }
        return v.is_zero();
    }

    int rank() const { return (int)rows.size(); }
};

static std::vector<BitVec256> compute_nullspace(const RrefBasis256& rref, int ncols) {
    std::vector<bool> is_piv(ncols, false);
    for (int p : rref.pivs) is_piv[p] = true;
    std::vector<BitVec256> basis;
    basis.reserve(ncols - rref.rank());
    for (int f = 0; f < ncols; f++) {
        if (is_piv[f]) continue;
        BitVec256 v{};
        v.set(f);
        for (size_t i = 0; i < rref.rows.size(); i++) {
            if (rref.rows[i].get(f)) v.set(rref.pivs[i]);
        }
        basis.push_back(v);
    }
    return basis;
}

static std::vector<BitVec256> complete_quotient_basis(
    const std::vector<BitVec256>& ker_basis,
    const RrefBasis256& stab_rref) {
    RrefBasis256 work = stab_rref;
    std::vector<BitVec256> reps;
    for (const auto& v : ker_basis) {
        if (work.insert(v)) reps.push_back(v);
    }
    return reps;
}

static bool validate_logical_basis(
    int n,
    const RrefBasis256& h_orth_ind,
    const RrefBasis256& h_same_ind,
    const std::vector<BitVec256>& L_mat,
    int k_expected,
    std::string& err) {
    if ((int)L_mat.size() != k_expected) {
        err = "L row count != k";
        return false;
    }
    for (size_t i = 0; i < L_mat.size(); i++) {
        for (int b = n; b < 256; b++) {
            if (L_mat[i].get(b)) { err = "L out-of-range bit >= n"; return false; }
        }
        for (const auto& h : h_orth_ind.rows) {
            if (h.dot_mod2(L_mat[i])) { err = "H_orth * L^T != 0"; return false; }
        }
    }
    RrefBasis256 comb = h_same_ind;
    for (const auto& l : L_mat) comb.insert(l);
    if (comb.rank() != h_same_ind.rank() + k_expected) {
        err = "rank([H_same; L]) != rank(H_same) + k";
        return false;
    }
    if (comb.rank() != n - h_orth_ind.rank()) {
        err = "rank([H_same; L]) != n - rank(H_orth)";
        return false;
    }
    return true;
}

// Uniform M in GL_r(F_2) by rejection-sampling independent rows (bans L*U, H1).
static void sample_uniform_glr_f2_128(
    int r,
    std::mt19937_64& rng,
    std::vector<Syn128>& M,
    std::vector<Syn128>& M_inv) {
    if (r < 0 || r > MAX_R) throw std::runtime_error("r_chk exceeds MAX_R=128");
    M.assign(r, Syn128{});
    M_inv.assign(r, Syn128{});
    if (r == 0) return;

    std::vector<Syn128> ech_rows;
    std::vector<int> ech_pivs;
    uint64_t lo_mask = (r >= 64) ? ~0ULL : ((1ULL << r) - 1ULL);
    uint64_t hi_mask = (r <= 64) ? 0ULL : ((r == 128) ? ~0ULL : ((1ULL << (r - 64)) - 1ULL));

    for (int i = 0; i < r; ) {
        Syn128 cand{rng() & lo_mask, (r > 64) ? (rng() & hi_mask) : 0ULL};
        Syn128 red = cand;
        for (size_t j = 0; j < ech_rows.size(); j++) {
            if (red.get(ech_pivs[j])) red ^= ech_rows[j];
        }
        if (red.is_zero()) continue;
        int piv = red.lo ? __builtin_ctzll(red.lo) : (64 + __builtin_ctzll(red.hi));
        for (auto& er : ech_rows) if (er.get(piv)) er ^= red;
        ech_rows.push_back(red);
        ech_pivs.push_back(piv);
        M[i] = cand;
        i++;
    }

    std::vector<Syn128> A = M;
    for (int i = 0; i < r; i++) M_inv[i].set(i);
    for (int col = 0; col < r; col++) {
        int piv = -1;
        for (int row = col; row < r; row++) if (A[row].get(col)) { piv = row; break; }
        if (piv < 0) throw std::runtime_error("GL_r(F_2) inversion failed");
        if (piv != col) { std::swap(A[col], A[piv]); std::swap(M_inv[col], M_inv[piv]); }
        for (int row = 0; row < r; row++) {
            if (row != col && A[row].get(col)) {
                A[row] ^= A[col];
                M_inv[row] ^= M_inv[col];
            }
        }
    }

    auto assert_prod_id = [&](const std::vector<Syn128>& X, const std::vector<Syn128>& Y) {
        std::vector<Syn128> YT(r, Syn128{});
        for (int i = 0; i < r; i++)
            for (int j = 0; j < r; j++)
                if (Y[i].get(j)) YT[j].set(i);
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < r; j++) {
                uint64_t acc = (X[i].lo & YT[j].lo) ^ (X[i].hi & YT[j].hi);
                if ((__builtin_parityll(acc) != 0) != (i == j)) {
                    throw std::runtime_error("M_1 * M_1^{-1} != I assertion failed");
                }
            }
        }
    };
    assert_prod_id(M, M_inv);
    assert_prod_id(M_inv, M);
}

struct PermGroup {
    int n = 0;
    std::vector<std::vector<uint16_t>> elems;

    static std::vector<uint16_t> compose(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
        std::vector<uint16_t> c(a.size());
        for (size_t i = 0; i < a.size(); i++) c[i] = a[b[i]];
        return c;
    }
};

static bool build_and_verify_perm_group(
    int n,
    const std::vector<std::vector<int>>& gens,
    PermGroup& G,
    std::string& err) {
    G.n = n;
    G.elems.clear();
    std::vector<uint16_t> id(n);
    std::iota(id.begin(), id.end(), (uint16_t)0);

    std::vector<std::vector<uint16_t>> clean_gens;
    for (const auto& raw_g : gens) {
        if ((int)raw_g.size() != n) { err = "aut_perms generator length != n"; return false; }
        std::vector<bool> seen(n, false);
        std::vector<uint16_t> g(n);
        for (int i = 0; i < n; i++) {
            int v = raw_g[i];
            if (v < 0 || v >= n || seen[v]) { err = "aut_perms generator not a bijection"; return false; }
            seen[v] = true;
            g[i] = (uint16_t)v;
        }
        clean_gens.push_back(std::move(g));
    }

    auto key_of = [](const std::vector<uint16_t>& p) {
        std::string s(p.size() * 2, '\0');
        std::memcpy(&s[0], p.data(), p.size() * 2);
        return s;
    };

    std::unordered_map<std::string, int> idx_map;
    G.elems.push_back(id);
    idx_map[key_of(id)] = 0;

    for (size_t q = 0; q < G.elems.size(); q++) {
        for (const auto& gen : clean_gens) {
            auto nxt = PermGroup::compose(G.elems[q], gen);
            std::string k = key_of(nxt);
            if (idx_map.find(k) == idx_map.end()) {
                if (G.elems.size() >= MAX_GROUP_ORDER) {
                    err = "group closure exceeded MAX_GROUP_ORDER";
                    return false;
                }
                int nid = (int)G.elems.size();
                idx_map[k] = nid;
                G.elems.push_back(std::move(nxt));
            }
        }
    }

    int ord = (int)G.elems.size();
    for (int i = 0; i < ord; i++) {
        if (PermGroup::compose(id, G.elems[i]) != G.elems[i] ||
            PermGroup::compose(G.elems[i], id) != G.elems[i]) {
            err = "group identity axiom failed";
            return false;
        }
        std::vector<uint16_t> inv_p(n);
        for (int x = 0; x < n; x++) inv_p[G.elems[i][x]] = (uint16_t)x;
        auto it = idx_map.find(key_of(inv_p));
        if (it == idx_map.end() ||
            PermGroup::compose(G.elems[i], G.elems[it->second]) != id ||
            PermGroup::compose(G.elems[it->second], G.elems[i]) != id) {
            err = "group inverse axiom failed";
            return false;
        }
    }
    if (ord <= 256) {
        std::vector<int> mul(ord * ord, -1);
        for (int i = 0; i < ord; i++) {
            for (int j = 0; j < ord; j++) {
                auto it = idx_map.find(key_of(PermGroup::compose(G.elems[i], G.elems[j])));
                if (it == idx_map.end()) { err = "group closure failed"; return false; }
                mul[i * ord + j] = it->second;
            }
        }
        for (int i = 0; i < ord; i++)
            for (int j = 0; j < ord; j++)
                for (int l = 0; l < ord; l++)
                    if (mul[mul[i * ord + j] * ord + l] != mul[i * ord + mul[j * ord + l]]) {
                        err = "group associativity failed";
                        return false;
                    }
    }
    return true;
}

static BitVec256 permute_vec256(const BitVec256& v, const std::vector<uint16_t>& pi, int n) {
    BitVec256 out{};
    for (int j = 0; j < n; j++) if (v.get(j)) out.set(pi[j]);
    return out;
}

static bool verify_group_preserves_css(
    const PermGroup& G,
    const RrefBasis256& hx_ind,
    const RrefBasis256& hz_ind,
    std::string& err) {
    for (size_t gi = 0; gi < G.elems.size(); gi++) {
        const auto& pi = G.elems[gi];
        for (const auto& r : hx_ind.rows) {
            if (!hx_ind.contains(permute_vec256(r, pi, G.n))) {
                err = "pi[" + std::to_string(gi) + "] fails to preserve rs(Hx_ind)";
                return false;
            }
        }
        for (const auto& r : hz_ind.rows) {
            if (!hz_ind.contains(permute_vec256(r, pi, G.n))) {
                err = "pi[" + std::to_string(gi) + "] fails to preserve rs(Hz_ind)";
                return false;
            }
        }
    }
    return true;
}

static std::vector<std::vector<int>> decompose_orbits(int n, const PermGroup& G) {
    std::vector<bool> vis(n, false);
    std::vector<std::vector<int>> orbits;
    for (int i = 0; i < n; i++) {
        if (vis[i]) continue;
        std::vector<int> orb;
        for (const auto& pi : G.elems) {
            int img = pi[i];
            if (!vis[img]) { vis[img] = true; orb.push_back(img); }
        }
        std::sort(orb.begin(), orb.end());
        orbits.push_back(std::move(orb));
    }
    std::sort(orbits.begin(), orbits.end(),
              [](const std::vector<int>& a, const std::vector<int>& b) { return a[0] < b[0]; });
    return orbits;
}

static uint64_t binom_u64(int n, int k) {
    if (k < 0 || k > n) return 0ULL;
    if (k == 0 || k == n) return 1ULL;
    if (k > n - k) k = n - k;
    unsigned __int128 r = 1;
    for (int i = 1; i <= k; i++) {
        r = (r * (unsigned __int128)(n - i + 1)) / (unsigned __int128)i;
        if (r > (unsigned __int128)UINT64_MAX) return UINT64_MAX;
    }
    return (uint64_t)r;
}

// ============================================================================
// Chunk 2: CUDA Constant Memory, L2 Blocked Bloom + Exact Linear-Probe HT Kernels
// ============================================================================

__constant__ Syn128 d_local_syn[256];
__constant__ uint64_t d_local_log[256];
__constant__ Syn128 d_target_syn;
__constant__ uint64_t d_target_log;

static constexpr uint32_t N_BLOOM_BLOCKS = 65536u; // 65,536 x 32B = 2.0 MiB (L2-resident on T4 4 MiB L2)
static constexpr uint32_t BLOOM_BLOCK_MASK = N_BLOOM_BLOCKS - 1u;
static constexpr uint32_t BLOOM_WORDS = N_BLOOM_BLOCKS * 4u;

static constexpr uint32_t HT_SLOTS = 65536u;       // 65,536 slots = 768 KiB in L2
static constexpr uint32_t HT_MASK = HT_SLOTS - 1u;
static constexpr uint32_t HT_MAX_CHUNK = 24576u;   // <= 37.5% load factor
static constexpr uint64_t HT_EMPTY_KEY = ~0ULL;

static constexpr uint32_t CAND_INIT_CAP = 2097152u; // 2M candidates buffer (48 MiB)
static constexpr int R_SMEM_TILE = 128;

struct CandAEntry {
    uint64_t suff48;
    uint32_t desc_L;
    uint32_t desc_R;
    uint32_t last_A;
    uint32_t pad;
};

struct DeviceWitness {
    uint32_t found;
    uint32_t desc_AL;
    uint32_t desc_AR;
    uint32_t desc_BL;
    uint32_t desc_BR;
};

__device__ __forceinline__ uint64_t ld_stream_u64(const uint64_t* p) {
#ifdef __CUDACC__
    return __ldcs(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint64_t ld_ro_u64(const uint64_t* p) {
#ifdef __CUDACC__
    return __ldg(p);
#else
    return *p;
#endif
}

__host__ __device__ __forceinline__ uint32_t extract_pref_128(uint64_t lo, int p) {
    return (p == 0) ? 0u : (uint32_t)(lo & ((1ULL << p) - 1ULL));
}

// F_2-linear 48-bit suffix fold: f(s1 ^ s2) == f(s1) ^ f(s2) for all 128-bit syndromes and all p in [0..18].
// Bijective when r_chk - p <= 48; Step 3 always verifies exact full 128-bit Syn128 equality!
__host__ __device__ __forceinline__ uint64_t extract_linear_suff48(uint64_t lo, uint64_t hi, int p) {
    uint64_t s_lo = (p == 0) ? lo : ((lo >> p) | (hi << (64 - p)));
    uint64_t s_hi = (p == 0) ? hi : (hi >> p);
    uint64_t fold = s_lo ^ (s_lo >> 48) ^ (s_hi << 16) ^ (s_hi >> 32);
    return fold & 0xFFFFFFFFFFFFULL;
}

__host__ __device__ __forceinline__ uint32_t pack_desc4(int u, int c0, int c1, int c2, int c3) {
    uint32_t b0 = (u > 0) ? (uint32_t)c0 : 0xFFu;
    uint32_t b1 = (u > 1) ? (uint32_t)c1 : 0xFFu;
    uint32_t b2 = (u > 2) ? (uint32_t)c2 : 0xFFu;
    uint32_t b3 = (u > 3) ? (uint32_t)c3 : 0xFFu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Seat 3 approved 2-IMUL64 bijective mixer for 256-bit Blocked Bloom Filter (H2)
__device__ __forceinline__ void bloom_hash_256(
    uint64_t suff,
    uint32_t& word_base,
    uint64_t& m0,
    uint64_t& m1,
    uint64_t& m2,
    uint64_t& m3) {
    uint64_t x = suff + 0x9e3779b97f4a7c15ULL;
    uint64_t h1 = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h1 ^= (h1 >> 27);
    uint64_t h2 = h1 * 0x94d049bb133111ebULL;
    h2 ^= (h2 >> 31);
    word_base = ((uint32_t)h1 & BLOOM_BLOCK_MASK) << 2;
    m0 = 1ULL << ((h1 >> 24) & 63ULL);
    m1 = 1ULL << ((h1 >> 32) & 63ULL);
    m2 = 1ULL << ((h2 >> 16) & 63ULL);
    m3 = 1ULL << ((h2 >> 24) & 63ULL);
}

__device__ __forceinline__ uint32_t ht_hash_slot(uint64_t suff) {
    uint64_t x = (suff + 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 29);
    return (uint32_t)x & HT_MASK;
}

// Decode (i0, i1) pair index pair_id in [0, M*(M-1)/2) for col_lo .. col_lo + M - 1
__device__ __forceinline__ void decode_pair_id(int pair_id, int M, int& o0, int& o1) {
    // Find largest o0 such that o0 * (2*M - 1 - o0) / 2 <= pair_id
    double disc = (2.0 * M - 1.0) * (2.0 * M - 1.0) - 8.0 * (double)pair_id;
    int est = (int)((2.0 * M - 1.0 - sqrt(disc > 0.0 ? disc : 0.0)) * 0.5);
    if (est < 0) est = 0;
    if (est >= M - 1) est = M - 2;
    while ((est + 1) < M - 1 && ((est + 1) * (2 * M - 2 - est)) / 2 <= pair_id) est++;
    while (est > 0 && (est * (2 * M - 1 - est)) / 2 > pair_id) est--;
    int base = (est * (2 * M - 1 - est)) / 2;
    o0 = est;
    o1 = est + 1 + (pair_id - base);
}

// Kernel 1a & 1b: Count and Scatter half-tuples of exact weight u in {0, 1, 2, 3, 4} over [col_lo .. col_hi]
__global__ void gen_half_tuples_kernel(
    int u,
    int col_lo,
    int col_hi,
    int p,
    bool scatter_mode,
    uint32_t* d_counts_or_cur,
    uint64_t* d_hot,
    uint32_t* d_desc) {
    int M = col_hi - col_lo + 1;
    if (M < u) return;

    auto emit_tuple = [&](int c0, int c1, int c2, int c3, const Syn128& syn) {
        uint32_t pref = extract_pref_128(syn.lo, p);
        uint32_t pos = atomicAdd(&d_counts_or_cur[pref], 1u);
        if (scatter_mode) {
            uint64_t suff = extract_linear_suff48(syn.lo, syn.hi, p);
            uint64_t f_idx = (u == 0) ? 255ULL : (uint64_t)c0;
            uint64_t l_idx = (u == 0) ? 0ULL : (uint64_t)(u == 1 ? c0 : (u == 2 ? c1 : (u == 3 ? c2 : c3)));
            d_hot[pos] = (suff << 16) | (f_idx << 8) | l_idx;
            d_desc[pos] = pack_desc4(u, c0, c1, c2, c3);
        }
    };

    if (u == 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            emit_tuple(255, 255, 255, 255, Syn128{0ULL, 0ULL});
        }
        return;
    }
    if (u == 1) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid < M) {
            int c0 = col_lo + tid;
            emit_tuple(c0, 255, 255, 255, d_local_syn[c0]);
        }
        return;
    }

    int num_pairs = (M * (M - 1)) / 2;
    if (u == 2) {
        int pid = blockIdx.x * blockDim.x + threadIdx.x;
        if (pid < num_pairs) {
            int o0, o1;
            decode_pair_id(pid, M, o0, o1);
            int c0 = col_lo + o0, c1 = col_lo + o1;
            emit_tuple(c0, c1, 255, 255, d_local_syn[c0] ^ d_local_syn[c1]);
        }
        return;
    }

    // u == 3 or u == 4: 1 warp per (o0, o1) pair
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_pairs) return;
    int o0, o1;
    decode_pair_id(warp_id, M, o0, o1);
    int c0 = col_lo + o0, c1 = col_lo + o1;
    Syn128 s01 = d_local_syn[c0] ^ d_local_syn[c1];

    if (u == 3) {
        for (int c2 = c1 + 1 + lane; c2 <= col_hi; c2 += 32) {
            emit_tuple(c0, c1, c2, 255, s01 ^ d_local_syn[c2]);
        }
    } else {
        // u == 4
        for (int c2 = c1 + 1 + lane; c2 <= col_hi - 1; c2 += 32) {
            Syn128 s012 = s01 ^ d_local_syn[c2];
            for (int c3 = c2 + 1; c3 <= col_hi; c3++) {
                emit_tuple(c0, c1, c2, c3, s012 ^ d_local_syn[c3]);
            }
        }
    }
}

// Sort each bucket of R (u_R <= 3) in-place by first_idx DESCENDING so inner loops break early!
__global__ void sort_R_buckets_desc_kernel(
    uint32_t num_buckets,
    const uint32_t* d_off,
    uint64_t* d_hot,
    uint32_t* d_desc) {
    uint32_t bk = blockIdx.x * blockDim.x + threadIdx.x;
    if (bk >= num_buckets) return;
    uint32_t beg = d_off[bk], end = d_off[bk + 1];
    int n = (int)(end - beg);
    if (n <= 1) return;

    // Shell sort by first_idx = (hot >> 8) & 0xFF DESCENDING
    for (int gap = n >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < n; i++) {
            uint64_t th = d_hot[beg + i];
            uint32_t td = d_desc[beg + i];
            uint32_t tf = (uint32_t)((th >> 8) & 0xFFULL);
            int j = i;
            while (j >= gap) {
                uint64_t ph = d_hot[beg + j - gap];
                uint32_t pf = (uint32_t)((ph >> 8) & 0xFFULL);
                if (pf >= tf) break;
                d_hot[beg + j] = ph;
                d_desc[beg + j] = d_desc[beg + j - gap];
                j -= gap;
            }
            d_hot[beg + j] = th;
            d_desc[beg + j] = td;
        }
    }
}

// Reset per-bucket Bloom filter (2.0 MiB) + candidate counter + HT keys (if needed)
__global__ void reset_bucket_state_kernel(uint64_t* d_bloom, uint32_t* d_num_cand) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) *d_num_cand = 0u;
    for (uint32_t i = tid; i < BLOOM_WORDS; i += gridDim.x * blockDim.x) {
        d_bloom[i] = 0ULL;
    }
}

// Step 1: Join B_L[pref_L] x B_R[pref_L ^ pref_t ^ bk] and insert shifted suff48 into 2.0 MiB L2 Bloom!
__global__ void build_B_bloom_kernel(
    uint32_t num_buckets,
    uint32_t bk_xor_preft,
    uint64_t suff48_t,
    const uint32_t* __restrict__ d_BL_off,
    const uint64_t* __restrict__ d_BL_hot,
    const uint32_t* __restrict__ d_BR_off,
    const uint64_t* __restrict__ d_BR_hot,
    uint64_t* __restrict__ d_bloom,
    bool count_emissions,
    unsigned long long* d_emitted_B) {
    __shared__ uint64_t smem_R[4][R_SMEM_TILE]; // 4 warps/CTA * 128 * 8B = 4 KiB SMEM

    uint32_t warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t warp_local = (threadIdx.x >> 5) & 3u;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_global >= num_buckets) return;

    uint32_t pref_L = warp_global;
    uint32_t pref_R = pref_L ^ bk_xor_preft;

    uint32_t l_beg = d_BL_off[pref_L], l_end = d_BL_off[pref_L + 1];
    uint32_t r_beg = d_BR_off[pref_R], r_end = d_BR_off[pref_R + 1];
    if (l_beg == l_end || r_beg == r_end) return;

    unsigned long long local_cnt = 0ULL;

    for (uint32_t r_tile = r_beg; r_tile < r_end; r_tile += R_SMEM_TILE) {
        uint32_t tile_len = r_end - r_tile;
        if (tile_len > (uint32_t)R_SMEM_TILE) tile_len = (uint32_t)R_SMEM_TILE;
        for (uint32_t j = lane; j < tile_len; j += 32u) {
            smem_R[warp_local][j] = d_BR_hot[r_tile + j];
        }
        __syncwarp();

        uint32_t max_first_R = (uint32_t)((smem_R[warp_local][0] >> 8) & 0xFFULL);

        for (uint32_t li = l_beg + lane; li < l_end; li += 32u) {
            uint64_t hL = ld_stream_u64(&d_BL_hot[li]);
            uint32_t last_L = (uint32_t)(hL & 0xFFULL);
            if (max_first_R <= last_L) continue;

            for (uint32_t j = 0; j < tile_len; j++) {
                uint64_t hR = smem_R[warp_local][j];
                uint32_t first_R = (uint32_t)((hR >> 8) & 0xFFULL);
                if (first_R <= last_L) break;

                local_cnt++;
                uint64_t suff_B_shift = ((hL ^ hR) >> 16) ^ suff48_t;
                uint32_t wb;
                uint64_t m0, m1, m2, m3;
                bloom_hash_256(suff_B_shift, wb, m0, m1, m2, m3);
                atomicOr((unsigned long long*)&d_bloom[wb + 0u], (unsigned long long)m0);
                atomicOr((unsigned long long*)&d_bloom[wb + 1u], (unsigned long long)m1);
                atomicOr((unsigned long long*)&d_bloom[wb + 2u], (unsigned long long)m2);
                atomicOr((unsigned long long*)&d_bloom[wb + 3u], (unsigned long long)m3);
            }
        }
        __syncwarp();
    }

    if (count_emissions) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, offset);
        }
        if (lane == 0 && local_cnt > 0ULL) {
            atomicAdd(d_emitted_B, local_cnt);
        }
    }
}

// Step 2: Join A_L[pref_L] x A_R[pref_L ^ bk], probe 2.0 MiB L2 Bloom, and emit matching A candidates!
__global__ void probe_A_bloom_kernel(
    uint32_t num_buckets,
    uint32_t bk,
    bool a_R_is_zero,
    const uint32_t* __restrict__ d_AL_off,
    const uint64_t* __restrict__ d_AL_hot,
    const uint32_t* __restrict__ d_AL_desc,
    const uint32_t* __restrict__ d_AR_off,
    const uint64_t* __restrict__ d_AR_hot,
    const uint32_t* __restrict__ d_AR_desc,
    const uint64_t* __restrict__ d_bloom,
    CandAEntry* __restrict__ d_cand_A,
    uint32_t cand_cap,
    uint32_t* d_num_cand,
    bool count_emissions,
    unsigned long long* d_emitted_A) {
    __shared__ uint64_t smem_R_hot[4][R_SMEM_TILE];
    __shared__ uint32_t smem_R_idx[4][R_SMEM_TILE];

    uint32_t warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t warp_local = (threadIdx.x >> 5) & 3u;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_global >= num_buckets) return;

    uint32_t pref_L = warp_global;
    uint32_t pref_R = pref_L ^ bk;

    uint32_t l_beg = d_AL_off[pref_L], l_end = d_AL_off[pref_L + 1];
    uint32_t r_beg = d_AR_off[pref_R], r_end = d_AR_off[pref_R + 1];
    if (l_beg == l_end || r_beg == r_end) return;

    unsigned long long local_cnt = 0ULL;

    for (uint32_t r_tile = r_beg; r_tile < r_end; r_tile += R_SMEM_TILE) {
        uint32_t tile_len = r_end - r_tile;
        if (tile_len > (uint32_t)R_SMEM_TILE) tile_len = (uint32_t)R_SMEM_TILE;
        for (uint32_t j = lane; j < tile_len; j += 32u) {
            smem_R_hot[warp_local][j] = d_AR_hot[r_tile + j];
            smem_R_idx[warp_local][j] = r_tile + j;
        }
        __syncwarp();

        uint32_t max_first_R = (uint32_t)((smem_R_hot[warp_local][0] >> 8) & 0xFFULL);

        for (uint32_t li = l_beg + lane; li < l_end; li += 32u) {
            uint64_t hL = ld_stream_u64(&d_AL_hot[li]);
            uint32_t last_L = (uint32_t)(hL & 0xFFULL);
            if (max_first_R <= last_L) continue;

            for (uint32_t j = 0; j < tile_len; j++) {
                uint64_t hR = smem_R_hot[warp_local][j];
                uint32_t first_R = (uint32_t)((hR >> 8) & 0xFFULL);
                if (first_R <= last_L) break;

                local_cnt++;
                uint64_t suff_A = (hL ^ hR) >> 16;
                uint32_t wb;
                uint64_t m0, m1, m2, m3;
                bloom_hash_256(suff_A, wb, m0, m1, m2, m3);

                if ((ld_ro_u64(&d_bloom[wb + 0u]) & m0) &&
                    (ld_ro_u64(&d_bloom[wb + 1u]) & m1) &&
                    (ld_ro_u64(&d_bloom[wb + 2u]) & m2) &&
                    (ld_ro_u64(&d_bloom[wb + 3u]) & m3)) {
                    uint32_t slot = atomicAdd(d_num_cand, 1u);
                    if (slot < cand_cap) {
                        uint32_t last_A = a_R_is_zero ? last_L : (uint32_t)(hR & 0xFFULL);
                        d_cand_A[slot] = CandAEntry{
                            suff_A,
                            d_AL_desc[li],
                            d_AR_desc[smem_R_idx[warp_local][j]],
                            last_A,
                            0u
                        };
                    }
                }
            }
        }
        __syncwarp();
    }

    if (count_emissions) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_cnt += __shfl_down_sync(0xFFFFFFFFu, local_cnt, offset);
        }
        if (lane == 0 && local_cnt > 0ULL) {
            atomicAdd(d_emitted_A, local_cnt);
        }
    }
}

// Build 768 KiB L2 exact open-addressed hash table over candidate chunk [chunk_off .. chunk_off + chunk_len).
// In fast batched mode (chunk_mode == false), if *d_num_cand > HT_MAX_CHUNK, records bk in d_ovf_bks[] for
// exact host-driven chunked replay!
__global__ void build_cand_ht_kernel(
    uint32_t bk,
    bool chunk_mode,
    const uint32_t* __restrict__ d_num_cand,
    uint64_t* __restrict__ d_ht_keys,
    uint32_t* d_ovf_bks,
    uint32_t* d_ovf_cnt) {
    uint32_t total_n = *d_num_cand;
    if (total_n == 0u) return;

    if (!chunk_mode && total_n > HT_MAX_CHUNK) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            uint32_t pos = atomicAdd(d_ovf_cnt, 1u);
            if (pos < 65536u) d_ovf_bks[pos] = bk;
        }
        return;
    }

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t s = tid; s < HT_SLOTS; s += stride) {
        d_ht_keys[s] = HT_EMPTY_KEY;
    }
}

__global__ void insert_cand_ht_kernel(
    bool chunk_mode,
    uint32_t chunk_off,
    uint32_t chunk_len,
    const CandAEntry* __restrict__ d_cand_A,
    const uint32_t* __restrict__ d_num_cand,
    uint64_t* __restrict__ d_ht_keys,
    uint32_t* __restrict__ d_ht_vals) {
    uint32_t total_n = *d_num_cand;
    if (total_n == 0u) return;
    if (!chunk_mode && total_n > HT_MAX_CHUNK) return;

    uint32_t eff_len = chunk_mode ? chunk_len : total_n;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= eff_len) return;

    uint32_t cid = chunk_off + tid;
    uint64_t key = d_cand_A[cid].suff48;
    uint32_t slot = ht_hash_slot(key);
    while (true) {
        unsigned long long prev = atomicCAS(
            (unsigned long long*)&d_ht_keys[slot],
            (unsigned long long)HT_EMPTY_KEY,
            (unsigned long long)key);
        if (prev == (unsigned long long)HT_EMPTY_KEY) {
            d_ht_vals[slot] = cid;
            break;
        }
        slot = (slot + 1u) & HT_MASK;
    }
}

__device__ __forceinline__ void accum_desc4(uint32_t desc, Syn128& syn, uint64_t& lg) {
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        uint32_t c = (desc >> (8 * t)) & 0xFFu;
        if (c != 0xFFu) {
            syn ^= d_local_syn[c];
            lg ^= d_local_log[c];
        }
    }
}

// Step 3: Exact full-128-bit syndrome + strictly disjoint last_A < first_B + 1-XOR logical verification!
__global__ void verify_B_against_cand_A_kernel(
    uint32_t num_buckets,
    uint32_t bk_xor_preft,
    uint64_t suff48_t,
    bool chunk_mode,
    const uint32_t* __restrict__ d_BL_off,
    const uint64_t* __restrict__ d_BL_hot,
    const uint32_t* __restrict__ d_BL_desc,
    const uint32_t* __restrict__ d_BR_off,
    const uint64_t* __restrict__ d_BR_hot,
    const uint32_t* __restrict__ d_BR_desc,
    const CandAEntry* __restrict__ d_cand_A,
    const uint32_t* __restrict__ d_num_cand,
    const uint64_t* __restrict__ d_ht_keys,
    const uint32_t* __restrict__ d_ht_vals,
    unsigned long long* d_ker_hits,
    DeviceWitness* d_wit_out) {
    uint32_t total_n = *d_num_cand;
    if (total_n == 0u) return;
    if (!chunk_mode && total_n > HT_MAX_CHUNK) return;

    __shared__ uint64_t smem_R_hot[4][R_SMEM_TILE];
    __shared__ uint32_t smem_R_idx[4][R_SMEM_TILE];

    uint32_t warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t warp_local = (threadIdx.x >> 5) & 3u;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_global >= num_buckets) return;

    uint32_t pref_L = warp_global;
    uint32_t pref_R = pref_L ^ bk_xor_preft;

    uint32_t l_beg = d_BL_off[pref_L], l_end = d_BL_off[pref_L + 1];
    uint32_t r_beg = d_BR_off[pref_R], r_end = d_BR_off[pref_R + 1];
    if (l_beg == l_end || r_beg == r_end) return;

    for (uint32_t r_tile = r_beg; r_tile < r_end; r_tile += R_SMEM_TILE) {
        uint32_t tile_len = r_end - r_tile;
        if (tile_len > (uint32_t)R_SMEM_TILE) tile_len = (uint32_t)R_SMEM_TILE;
        for (uint32_t j = lane; j < tile_len; j += 32u) {
            smem_R_hot[warp_local][j] = d_BR_hot[r_tile + j];
            smem_R_idx[warp_local][j] = r_tile + j;
        }
        __syncwarp();

        uint32_t max_first_R = (uint32_t)((smem_R_hot[warp_local][0] >> 8) & 0xFFULL);

        for (uint32_t li = l_beg + lane; li < l_end; li += 32u) {
            uint64_t hL = ld_stream_u64(&d_BL_hot[li]);
            uint32_t last_L = (uint32_t)(hL & 0xFFULL);
            if (max_first_R <= last_L) continue;
            uint32_t first_B = (uint32_t)((hL >> 8) & 0xFFULL);

            for (uint32_t j = 0; j < tile_len; j++) {
                uint64_t hR = smem_R_hot[warp_local][j];
                uint32_t first_R = (uint32_t)((hR >> 8) & 0xFFULL);
                if (first_R <= last_L) break;

                uint64_t suff_B_shift = ((hL ^ hR) >> 16) ^ suff48_t;
                uint32_t slot = ht_hash_slot(suff_B_shift);

                while (true) {
                    uint64_t k_slot = ld_ro_u64(&d_ht_keys[slot]);
                    if (k_slot == HT_EMPTY_KEY) break;
                    if (k_slot == suff_B_shift) {
                        uint32_t cid = d_ht_vals[slot];
                        CandAEntry ca = d_cand_A[cid];
                        if (ca.last_A < first_B) {
                            uint32_t dBL = d_BL_desc[li];
                            uint32_t dBR = d_BR_desc[smem_R_idx[warp_local][j]];

                            // Exact full-128-bit syndrome & 1-XOR logical evaluation!
                            Syn128 full_syn = d_target_syn;
                            uint64_t full_log = d_target_log;
                            accum_desc4(ca.desc_L, full_syn, full_log);
                            accum_desc4(ca.desc_R, full_syn, full_log);
                            accum_desc4(dBL, full_syn, full_log);
                            accum_desc4(dBR, full_syn, full_log);

                            if (full_syn.lo == 0ULL && full_syn.hi == 0ULL) {
                                atomicAdd(d_ker_hits, 1ULL);
                                if (full_log != 0ULL) {
                                    if (atomicCAS(&d_wit_out->found, 0u, 1u) == 0u) {
                                        d_wit_out->desc_AL = ca.desc_L;
                                        d_wit_out->desc_AR = ca.desc_R;
                                        d_wit_out->desc_BL = dBL;
                                        d_wit_out->desc_BR = dBR;
                                    }
                                }
                            }
                        }
                    }
                    slot = (slot + 1u) & HT_MASK;
                }
            }
        }
        __syncwarp();
    }
}

// Reusable GPU workspace for factored L + R MITM
struct GpuHalfTable {
    uint32_t* d_off = nullptr;
    uint32_t* d_tmp = nullptr;
    uint64_t* d_hot = nullptr;
    uint32_t* d_desc = nullptr;
    size_t cap_entries = 0;
    size_t cap_buckets = 0;

    void ensure(size_t n_entries, size_t n_buckets) {
        if (n_buckets + 1 > cap_buckets) {
            if (d_off) CUDA_CHECK(cudaFree(d_off));
            if (d_tmp) CUDA_CHECK(cudaFree(d_tmp));
            cap_buckets = n_buckets + 1024;
            CUDA_CHECK(cudaMalloc(&d_off, cap_buckets * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_tmp, cap_buckets * sizeof(uint32_t)));
        }
        size_t need = std::max<size_t>(n_entries, 16);
        if (need > cap_entries) {
            if (d_hot) CUDA_CHECK(cudaFree(d_hot));
            if (d_desc) CUDA_CHECK(cudaFree(d_desc));
            cap_entries = need + (need >> 3) + 1024;
            CUDA_CHECK(cudaMalloc(&d_hot, cap_entries * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_desc, cap_entries * sizeof(uint32_t)));
        }
    }

    void destroy() {
        if (d_off) CUDA_CHECK(cudaFree(d_off));
        if (d_tmp) CUDA_CHECK(cudaFree(d_tmp));
        if (d_hot) CUDA_CHECK(cudaFree(d_hot));
        if (d_desc) CUDA_CHECK(cudaFree(d_desc));
        d_off = d_tmp = d_desc = nullptr;
        d_hot = nullptr;
        cap_entries = cap_buckets = 0;
    }
};

struct GpuMitmWorkspace {
    GpuHalfTable AL, AR, BL, BR;
    uint64_t* d_bloom = nullptr;
    CandAEntry* d_cand_A = nullptr;
    uint32_t cand_cap = 0;
    uint32_t* d_num_cand = nullptr;
    uint64_t* d_ht_keys = nullptr;
    uint32_t* d_ht_vals = nullptr;
    uint32_t* d_ovf_bks = nullptr;
    uint32_t* d_ovf_cnt = nullptr;
    unsigned long long* d_emitted_A = nullptr;
    unsigned long long* d_emitted_B = nullptr;
    unsigned long long* d_ker_hits = nullptr;
    DeviceWitness* d_wit = nullptr;

    void init() {
        if (d_bloom) return;
        CUDA_CHECK(cudaMalloc(&d_bloom, BLOOM_WORDS * sizeof(uint64_t)));
        cand_cap = CAND_INIT_CAP;
        CUDA_CHECK(cudaMalloc(&d_cand_A, cand_cap * sizeof(CandAEntry)));
        CUDA_CHECK(cudaMalloc(&d_num_cand, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ht_keys, HT_SLOTS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ht_vals, HT_SLOTS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ovf_bks, 65536u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ovf_cnt, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_emitted_A, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_emitted_B, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_ker_hits, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_wit, sizeof(DeviceWitness)));
    }

    void ensure_cand_cap(uint32_t need) {
        if (need <= cand_cap) return;
        CUDA_CHECK(cudaFree(d_cand_A));
        cand_cap = need + (need >> 2) + 65536u;
        CUDA_CHECK(cudaMalloc(&d_cand_A, cand_cap * sizeof(CandAEntry)));
    }

    ~GpuMitmWorkspace() {
        AL.destroy(); AR.destroy(); BL.destroy(); BR.destroy();
        if (d_bloom) cudaFree(d_bloom);
        if (d_cand_A) cudaFree(d_cand_A);
        if (d_num_cand) cudaFree(d_num_cand);
        if (d_ht_keys) cudaFree(d_ht_keys);
        if (d_ht_vals) cudaFree(d_ht_vals);
        if (d_ovf_bks) cudaFree(d_ovf_bks);
        if (d_ovf_cnt) cudaFree(d_ovf_cnt);
        if (d_emitted_A) cudaFree(d_emitted_A);
        if (d_emitted_B) cudaFree(d_emitted_B);
        if (d_ker_hits) cudaFree(d_ker_hits);
        if (d_wit) cudaFree(d_wit);
    }
};

static void build_gpu_half_table(
    GpuHalfTable& tbl,
    int u,
    int col_lo,
    int col_hi,
    int p,
    bool sort_desc_first) {
    uint32_t nbk = 1u << p;
    int M = col_hi - col_lo + 1;
    uint64_t exp_cnt = (M >= u) ? binom_u64(M, u) : 0ULL;
    tbl.ensure((size_t)exp_cnt, (size_t)nbk);

    CUDA_CHECK(cudaMemset(tbl.d_tmp, 0, nbk * sizeof(uint32_t)));

    auto launch_gen = [&](bool scatter) {
        if (M < u) return;
        if (u == 0) {
            gen_half_tuples_kernel<<<1, 32>>>(u, col_lo, col_hi, p, scatter, tbl.d_tmp, tbl.d_hot, tbl.d_desc);
        } else if (u == 1) {
            int blocks = (M + 127) / 128;
            gen_half_tuples_kernel<<<blocks, 128>>>(u, col_lo, col_hi, p, scatter, tbl.d_tmp, tbl.d_hot, tbl.d_desc);
        } else if (u == 2) {
            int np = (M * (M - 1)) / 2;
            int blocks = (np + 127) / 128;
            gen_half_tuples_kernel<<<blocks, 128>>>(u, col_lo, col_hi, p, scatter, tbl.d_tmp, tbl.d_hot, tbl.d_desc);
        } else {
            int np = (M * (M - 1)) / 2;
            int blocks = (np + 3) / 4; // 4 warps (128 threads) per block
            if (blocks > 0) {
                gen_half_tuples_kernel<<<blocks, 128>>>(u, col_lo, col_hi, p, scatter, tbl.d_tmp, tbl.d_hot, tbl.d_desc);
            }
        }
    };

    launch_gen(false);

    // Prefix sum counts on host (nbk <= 262,144 -> <= 1 MB transfer, < 0.2 ms, 100% simple & exact!)
    std::vector<uint32_t> h_cnt(nbk);
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), tbl.d_tmp, nbk * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> h_off(nbk + 1, 0u);
    uint64_t total = 0ULL;
    for (uint32_t i = 0; i < nbk; i++) {
        h_off[i] = (uint32_t)total;
        total += h_cnt[i];
    }
    h_off[nbk] = (uint32_t)total;
    if (total != exp_cnt) {
        std::ostringstream oss;
        oss << "Half-table count conservation mismatch (u=" << u << "): got " << total << " vs " << exp_cnt;
        throw std::runtime_error(oss.str());
    }

    CUDA_CHECK(cudaMemcpy(tbl.d_off, h_off.data(), (nbk + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(tbl.d_tmp, h_off.data(), nbk * sizeof(uint32_t), cudaMemcpyHostToDevice));
    launch_gen(true);

    if (sort_desc_first && exp_cnt > 0ULL) {
        uint32_t blocks = (nbk + 127u) / 128u;
        sort_R_buckets_desc_kernel<<<blocks, 128>>>(nbk, tbl.d_off, tbl.d_hot, tbl.d_desc);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Chunk 3: GPU MITM Driver, Post-PASS Witness Finder, JSON I/O, Selftest & CLI
// ============================================================================

static bool verify_witness_on_host(
    int n,
    const BitVec256& v,
    const std::vector<BitVec256>& raw_chk,
    const RrefBasis256& stab_ind) {
    int w = v.popcnt();
    if (w <= 0 || w > n) return false;
    for (int b = n; b < 256; b++) if (v.get(b)) return false;
    for (const auto& h : raw_chk) {
        if (h.dot_mod2(v)) return false;
    }
    return !stab_ind.contains(v);
}

static void apply_desc4_to_vec(uint32_t desc, const std::vector<int>& cols, BitVec256& v) {
    for (int t = 0; t < 4; t++) {
        uint32_t c = (desc >> (8 * t)) & 0xFFu;
        if (c != 0xFFu) v.set(cols[c]);
    }
}

// Choose prefix width p in [0 .. min(r_chk, 18)] targeting <= 1.0M B-entries per bucket (~16 bits/key in 2.0 MiB L2 Bloom)
static int choose_gpu_pbits(int r_chk, uint64_t exp_B, int force_p) {
    if (r_chk <= 0) return 0;
    if (force_p >= 0) return std::min({r_chk, 18, force_p});
    int p = 0;
    while ((exp_B >> p) > 1000000ULL && p < std::min(r_chk, 18)) {
        p++;
    }
    return p;
}

// Run exact GPU MITM for fixed weights |A| == a, |B| == b_w (1 <= b_w <= a <= 7), last(A) < first(B)
static void run_gpu_exact_pair_mitm(
    GpuMitmWorkspace& ws,
    int n,
    int r_chk,
    int qc,
    const std::vector<int>& cols,
    int a,
    int b_w,
    int force_p,
    const std::vector<Syn128>& col_syn,
    const std::vector<uint64_t>& col_log,
    const std::vector<BitVec256>& raw_chk,
    const RrefBasis256& stab_ind,
    const std::chrono::steady_clock::time_point& deadline,
    bool& timed_out,
    uint64_t& total_ker_hits,
    BitVec256& out_wit,
    int& best_wt) {
    int C = (int)cols.size();
    if (a <= 0 || b_w <= 0 || C < a + b_w) return;
    if (a > 7 || b_w > 7) throw std::runtime_error("GPU MITM requires a, b_w <= 7 (D <= 16)");
    if (C > 254) throw std::runtime_error("GPU MITM requires C <= 254 (n <= 255)");

    uint64_t exp_A = binom_u64(C - b_w, a);
    uint64_t exp_B = binom_u64(C - a, b_w);
    if (exp_A == 0ULL || exp_B == 0ULL) return;

    int p = choose_gpu_pbits(r_chk, exp_B, force_p);
    uint32_t nbk = 1u << p;

    // Upload local column syndromes & logical masks to __constant__ memory
    std::vector<Syn128> h_lsyn(256, Syn128{});
    std::vector<uint64_t> h_llog(256, 0ULL);
    for (int i = 0; i < C; i++) {
        h_lsyn[i] = col_syn[cols[i]];
        h_llog[i] = col_log[cols[i]];
    }
    Syn128 t_syn = col_syn[qc];
    uint64_t t_log = col_log[qc];

    CUDA_CHECK(cudaMemcpyToSymbol(d_local_syn, h_lsyn.data(), 256 * sizeof(Syn128)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_local_log, h_llog.data(), 256 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_target_syn, &t_syn, sizeof(Syn128)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_target_log, &t_log, sizeof(uint64_t)));

    // Split a = a_L + a_R over [0 .. C - 1 - b_w] and b_w = b_L + b_R over [a .. C - 1]
    int a_L = (a + 1) / 2, a_R = a / 2;
    int b_L = (b_w + 1) / 2, b_R = b_w / 2;

    int A_hi = C - 1 - b_w;
    int B_lo = a, B_hi = C - 1;

    build_gpu_half_table(ws.AL, a_L, 0, A_hi - a_R, p, /*sort_desc_first=*/false);
    build_gpu_half_table(ws.AR, a_R, a_L, A_hi, p, /*sort_desc_first=*/true);
    build_gpu_half_table(ws.BL, b_L, B_lo, B_hi - b_R, p, /*sort_desc_first=*/false);
    build_gpu_half_table(ws.BR, b_R, B_lo + b_L, B_hi, p, /*sort_desc_first=*/true);

    uint32_t pref_t = extract_pref_128(t_syn.lo, p);
    uint64_t suff48_t = extract_linear_suff48(t_syn.lo, t_syn.hi, p);
    bool a_R_zero = (a_R == 0);

    CUDA_CHECK(cudaMemset(ws.d_emitted_A, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(ws.d_emitted_B, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(ws.d_ker_hits, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(ws.d_wit, 0, sizeof(DeviceWitness)));

    uint32_t join_blocks = (nbk + 3u) / 4u;
    uint32_t ins_blocks = (HT_MAX_CHUNK + 255u) / 256u;
    static constexpr uint32_t BATCH_BKS = 128u;

    bool stopped_early = false;

    auto replay_overflow_bucket = [&](uint32_t bk) {
        uint32_t bk_x_pt = bk ^ pref_t;
        while (true) {
            reset_bucket_state_kernel<<<256, 256>>>(ws.d_bloom, ws.d_num_cand);
            build_B_bloom_kernel<<<join_blocks, 128>>>(
                nbk, bk_x_pt, suff48_t,
                ws.BL.d_off, ws.BL.d_hot, ws.BR.d_off, ws.BR.d_hot,
                ws.d_bloom, /*count_emissions=*/false, ws.d_emitted_B);
            probe_A_bloom_kernel<<<join_blocks, 128>>>(
                nbk, bk, a_R_zero,
                ws.AL.d_off, ws.AL.d_hot, ws.AL.d_desc,
                ws.AR.d_off, ws.AR.d_hot, ws.AR.d_desc,
                ws.d_bloom, ws.d_cand_A, ws.cand_cap, ws.d_num_cand,
                /*count_emissions=*/false, ws.d_emitted_A);
            uint32_t h_nc = 0u;
            CUDA_CHECK(cudaMemcpy(&h_nc, ws.d_num_cand, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (h_nc > ws.cand_cap) {
                ws.ensure_cand_cap(h_nc);
                continue;
            }
            for (uint32_t off = 0u; off < h_nc; off += HT_MAX_CHUNK) {
                uint32_t len = std::min<uint32_t>(HT_MAX_CHUNK, h_nc - off);
                build_cand_ht_kernel<<<64, 256>>>(
                    bk, /*chunk_mode=*/true,
                    ws.d_num_cand, ws.d_ht_keys, ws.d_ovf_bks, ws.d_ovf_cnt);
                insert_cand_ht_kernel<<<(len + 255u) / 256u, 256>>>(
                    /*chunk_mode=*/true, off, len,
                    ws.d_cand_A, ws.d_num_cand, ws.d_ht_keys, ws.d_ht_vals);
                verify_B_against_cand_A_kernel<<<join_blocks, 128>>>(
                    nbk, bk_x_pt, suff48_t, /*chunk_mode=*/true,
                    ws.BL.d_off, ws.BL.d_hot, ws.BL.d_desc,
                    ws.BR.d_off, ws.BR.d_hot, ws.BR.d_desc,
                    ws.d_cand_A, ws.d_num_cand, ws.d_ht_keys, ws.d_ht_vals,
                    ws.d_ker_hits, ws.d_wit);
            }
            break;
        }
    };

    for (uint32_t batch_start = 0u; batch_start < nbk; batch_start += BATCH_BKS) {
        if (std::chrono::steady_clock::now() > deadline) {
            timed_out = true;
            stopped_early = true;
            break;
        }
        uint32_t batch_end = std::min<uint32_t>(nbk, batch_start + BATCH_BKS);
        CUDA_CHECK(cudaMemset(ws.d_ovf_cnt, 0, sizeof(uint32_t)));

        for (uint32_t bk = batch_start; bk < batch_end; bk++) {
            uint32_t bk_x_pt = bk ^ pref_t;
            reset_bucket_state_kernel<<<256, 256>>>(ws.d_bloom, ws.d_num_cand);
            build_B_bloom_kernel<<<join_blocks, 128>>>(
                nbk, bk_x_pt, suff48_t,
                ws.BL.d_off, ws.BL.d_hot, ws.BR.d_off, ws.BR.d_hot,
                ws.d_bloom, /*count_emissions=*/true, ws.d_emitted_B);
            probe_A_bloom_kernel<<<join_blocks, 128>>>(
                nbk, bk, a_R_zero,
                ws.AL.d_off, ws.AL.d_hot, ws.AL.d_desc,
                ws.AR.d_off, ws.AR.d_hot, ws.AR.d_desc,
                ws.d_bloom, ws.d_cand_A, ws.cand_cap, ws.d_num_cand,
                /*count_emissions=*/true, ws.d_emitted_A);
            build_cand_ht_kernel<<<64, 256>>>(
                bk, /*chunk_mode=*/false,
                ws.d_num_cand, ws.d_ht_keys, ws.d_ovf_bks, ws.d_ovf_cnt);
            insert_cand_ht_kernel<<<ins_blocks, 256>>>(
                /*chunk_mode=*/false, 0u, HT_MAX_CHUNK,
                ws.d_cand_A, ws.d_num_cand, ws.d_ht_keys, ws.d_ht_vals);
            verify_B_against_cand_A_kernel<<<join_blocks, 128>>>(
                nbk, bk_x_pt, suff48_t, /*chunk_mode=*/false,
                ws.BL.d_off, ws.BL.d_hot, ws.BL.d_desc,
                ws.BR.d_off, ws.BR.d_hot, ws.BR.d_desc,
                ws.d_cand_A, ws.d_num_cand, ws.d_ht_keys, ws.d_ht_vals,
                ws.d_ker_hits, ws.d_wit);
        }

        uint32_t h_ovf_cnt = 0u;
        CUDA_CHECK(cudaMemcpy(&h_ovf_cnt, ws.d_ovf_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_ovf_cnt > 0u) {
            std::vector<uint32_t> h_bks(h_ovf_cnt);
            CUDA_CHECK(cudaMemcpy(h_bks.data(), ws.d_ovf_bks, h_ovf_cnt * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t obk : h_bks) replay_overflow_bucket(obk);
        }

        DeviceWitness h_wit{};
        CUDA_CHECK(cudaMemcpy(&h_wit, ws.d_wit, sizeof(DeviceWitness), cudaMemcpyDeviceToHost));
        if (h_wit.found) {
            BitVec256 v{};
            v.set(qc);
            apply_desc4_to_vec(h_wit.desc_AL, cols, v);
            apply_desc4_to_vec(h_wit.desc_AR, cols, v);
            apply_desc4_to_vec(h_wit.desc_BL, cols, v);
            apply_desc4_to_vec(h_wit.desc_BR, cols, v);
            int vw = v.popcnt();
            if (vw != 1 + a + b_w || !verify_witness_on_host(n, v, raw_chk, stab_ind)) {
                throw std::runtime_error("Host RREF cross-check failed on GPU witness!");
            }
            best_wt = vw;
            out_wit = v;
            stopped_early = true;
            break;
        }
    }

    unsigned long long h_ker = 0ULL;
    CUDA_CHECK(cudaMemcpy(&h_ker, ws.d_ker_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    total_ker_hits += (uint64_t)h_ker;

    if (!stopped_early && !timed_out) {
        unsigned long long h_emA = 0ULL, h_emB = 0ULL;
        CUDA_CHECK(cudaMemcpy(&h_emA, ws.d_emitted_A, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_emB, ws.d_emitted_B, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        if ((uint64_t)h_emA != exp_A || (uint64_t)h_emB != exp_B) {
            std::ostringstream oss;
            oss << "GPU MITM conservation mismatch at (a=" << a << ", b=" << b_w << "): emitted_A="
                << h_emA << "/" << exp_A << " emitted_B=" << h_emB << "/" << exp_B;
            throw std::runtime_error(oss.str());
        }
    }
}

// Fast post-PASS ISD + greedy sparse-stabilizer reduction for locating an explicit weight-D witness
static void search_isd_witness_256(
    int n,
    int target_max_wt,
    const RrefBasis256& chk_ind,
    const std::vector<BitVec256>& raw_chk,
    const std::vector<BitVec256>& raw_stab,
    const RrefBasis256& stab_ind,
    const std::vector<uint64_t>& col_log,
    int rounds,
    uint64_t seed,
    const std::chrono::steady_clock::time_point& deadline,
    BitVec256& best_wit,
    int& best_wt) {
    int r_chk = chk_ind.rank();
    std::mt19937_64 rng(seed);
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);

    std::vector<BitVec256> sparse_stabs;
    for (const auto& s : raw_stab) {
        if (!s.is_zero() && s.popcnt() <= 16) sparse_stabs.push_back(s);
    }

    auto try_cand = [&](BitVec256 v) {
        int cw = v.popcnt();
        bool imp = true;
        int guard = 0;
        while (imp && guard++ < 8) {
            imp = false;
            for (const auto& s : sparse_stabs) {
                BitVec256 nv = v ^ s;
                int nw = nv.popcnt();
                if (nw > 0 && nw < cw) { v = nv; cw = nw; imp = true; }
            }
        }
        if (cw > 0 && cw < best_wt && cw <= target_max_wt) {
            if (verify_witness_on_host(n, v, raw_chk, stab_ind)) {
                best_wt = cw;
                best_wit = v;
            }
        }
    };

    for (int rd = 0; rd < rounds; rd++) {
        if ((rd & 15) == 0 && std::chrono::steady_clock::now() > deadline) break;
        std::shuffle(perm.begin(), perm.end(), rng);

        std::vector<BitVec256> work = chk_ind.rows;
        std::vector<int> piv_cols;
        std::vector<bool> is_piv(n, false);
        int r_idx = 0;
        for (int pi = 0; pi < n && r_idx < r_chk; pi++) {
            int col = perm[pi];
            int found = -1;
            for (int r = r_idx; r < r_chk; r++) if (work[r].get(col)) { found = r; break; }
            if (found < 0) continue;
            if (found != r_idx) std::swap(work[r_idx], work[found]);
            for (int r = 0; r < r_chk; r++) if (r != r_idx && work[r].get(col)) work[r].xor_with(work[r_idx]);
            piv_cols.push_back(col);
            is_piv[col] = true;
            r_idx++;
        }

        std::vector<BitVec256> ker_v;
        std::vector<uint64_t> ker_l;
        for (int pi = 0; pi < n; pi++) {
            int f = perm[pi];
            if (is_piv[f]) continue;
            BitVec256 v{};
            v.set(f);
            uint64_t lg = col_log[f];
            for (int i = 0; i < r_idx; i++) {
                if (work[i].get(f)) { v.set(piv_cols[i]); lg ^= col_log[piv_cols[i]]; }
            }
            if (lg != 0ULL && v.popcnt() <= target_max_wt + 8) {
                try_cand(v);
                if (best_wt <= target_max_wt) return;
            }
            ker_v.push_back(v);
            ker_l.push_back(lg);
        }

        int mf = (int)ker_v.size();
        for (int i = 0; i < mf; i++) {
            for (int j = i + 1; j < mf; j++) {
                if ((ker_l[i] ^ ker_l[j]) == 0ULL) continue;
                BitVec256 v = ker_v[i] ^ ker_v[j];
                if (v.popcnt() <= target_max_wt + 6) {
                    try_cand(v);
                    if (best_wt <= target_max_wt) return;
                }
            }
        }
    }
}

struct SideCertResult {
    std::string side;
    std::string status; // "PASS", "FAIL", "TIMEOUT"
    int target_d = 0;
    int d_lb = 0;
    int d_ub = 0;
    int d_exact = 0;
    BitVec256 witness{};
    int witness_wt = 0;
    uint64_t ker_hits = 0;
    double elapsed_s = 0.0;
};

static SideCertResult certify_one_side_gpu(
    GpuMitmWorkspace& ws,
    const std::string& side_name,
    int n,
    int k,
    int target_d,
    int force_p,
    const std::vector<BitVec256>& raw_chk,
    const std::vector<BitVec256>& raw_stab,
    const RrefBasis256& chk_ind,
    const RrefBasis256& stab_ind,
    const std::vector<BitVec256>& L_dual,
    const std::vector<std::vector<int>>& orbits,
    uint64_t rng_seed,
    const std::chrono::steady_clock::time_point& deadline) {
    auto t0 = std::chrono::steady_clock::now();
    SideCertResult res;
    res.side = side_name;
    res.target_d = target_d;

    int r_chk = chk_ind.rank();
    if (r_chk > MAX_R) throw std::runtime_error("r_chk exceeds MAX_R=128");
    if (target_d > 16) throw std::runtime_error("Exact MITM capped at D <= 16 per BOARD_SYNTHESIS.md");

    std::vector<uint64_t> col_log(n, 0ULL);
    for (int b = 0; b < k; b++)
        for (int q = 0; q < n; q++)
            if (L_dual[b].get(q)) col_log[q] |= (1ULL << b);

    // Uniform M_1 in GL_{r_chk}(F_2), asserting M_1 * M_1^{-1} == I
    std::mt19937_64 rng(rng_seed);
    std::vector<Syn128> M1, M1_inv;
    sample_uniform_glr_f2_128(r_chk, rng, M1, M1_inv);

    std::vector<Syn128> col_syn(n, Syn128{});
    for (int q = 0; q < n; q++) {
        Syn128 raw_s{};
        for (int r = 0; r < r_chk; r++) if (chk_ind.rows[r].get(q)) raw_s.set(r);
        Syn128 scr_s{};
        for (int i = 0; i < r_chk; i++) {
            uint64_t acc = (M1[i].lo & raw_s.lo) ^ (M1[i].hi & raw_s.hi);
            if (__builtin_parityll(acc)) scr_s.set(i);
        }
        col_syn[q] = scr_s;
    }

    int num_orbits = (int)orbits.size();
    std::vector<int> q_reps(num_orbits);
    std::vector<std::vector<int>> rem_cols(num_orbits);
    std::vector<bool> zeroed(n, false);
    for (int c = 0; c < num_orbits; c++) {
        int qc = orbits[c][0];
        q_reps[c] = qc;
        for (int col = 0; col < n; col++) {
            if (!zeroed[col] && col != qc) rem_cols[c].push_back(col);
        }
        for (int x : orbits[c]) zeroed[x] = true;
    }

    bool timed_out = false;
    uint64_t ker_hits = 0ULL;
    int best_wt = n + 1;
    BitVec256 best_wit{};

    // Step 1: Exact host check of w_rem in {0, 1} (total logical weights 1 and 2) across ALL orbits c = 0..t-1
    for (int w_rem = 0; w_rem <= std::min(1, target_d - 2) && best_wt > n; w_rem++) {
        for (int c = 0; c < num_orbits; c++) {
            int qc = q_reps[c];
            if (w_rem == 0) {
                if (col_syn[qc].is_zero()) {
                    ker_hits++;
                    BitVec256 v{}; v.set(qc);
                    bool in_stab = stab_ind.contains(v);
                    if ((col_log[qc] != 0ULL) != (!in_stab)) {
                        throw std::runtime_error("Logical filter disagreed with RREF on wt-1!");
                    }
                    if (col_log[qc] != 0ULL && verify_witness_on_host(n, v, raw_chk, stab_ind)) {
                        best_wt = 1; best_wit = v; break;
                    }
                }
            } else {
                for (int col : rem_cols[c]) {
                    if (col_syn[col] == col_syn[qc]) {
                        ker_hits++;
                        uint64_t lg = col_log[qc] ^ col_log[col];
                        BitVec256 v{}; v.set(qc); v.set(col);
                        bool in_stab = stab_ind.contains(v);
                        if ((lg != 0ULL) != (!in_stab)) {
                            throw std::runtime_error("Logical filter disagreed with RREF on wt-2!");
                        }
                        if (lg != 0ULL && verify_witness_on_host(n, v, raw_chk, stab_ind)) {
                            best_wt = 2; best_wit = v; break;
                        }
                    }
                }
                if (best_wt <= 2) break;
            }
        }
    }

    // Step 2: Exact GPU MITM stepping w_rem = 2, 3, ..., target_d - 2 (logical weights 3 .. target_d - 1)
    // across ALL orbit cases c = 0..t-1! Top rung at w_rem = D - 2 has b_w = (D-2)/2, a = D-2-b_w.
    for (int w_rem = 2; w_rem <= target_d - 2 && !timed_out && best_wt > n; w_rem++) {
        int b_w = w_rem / 2;
        int a = w_rem - b_w;
        for (int c = 0; c < num_orbits && !timed_out && best_wt > n; c++) {
            run_gpu_exact_pair_mitm(
                ws, n, r_chk, q_reps[c], rem_cols[c], a, b_w, force_p,
                col_syn, col_log, raw_chk, stab_ind,
                deadline, timed_out, ker_hits, best_wit, best_wt);
        }
    }

    res.ker_hits = ker_hits;
    if (timed_out) {
        res.status = "TIMEOUT";
        res.d_lb = 0;
        res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    if (best_wt <= target_d - 1) {
        res.status = "FAIL";
        res.d_lb = best_wt;
        res.d_ub = best_wt;
        res.d_exact = best_wt;
        res.witness = best_wit;
        res.witness_wt = best_wt;
        res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    // Proved d_side >= target_d! Locate explicit upper-bound witness via ISD (or exact wt-D GPU pass if small)
    res.status = "PASS";
    res.d_lb = target_d;

    int ub_wt = n + 1;
    BitVec256 ub_wit{};
    search_isd_witness_256(
        n, target_d + 4, chk_ind, raw_chk, raw_stab, stab_ind, col_log,
        2000, rng_seed ^ 0x9E3779B97F4A7C15ULL, deadline, ub_wit, ub_wt);

    if (ub_wt > target_d && target_d >= 3 && target_d <= 15) {
        int w_eq = target_d - 1;
        int b_eq = w_eq / 2, a_eq = w_eq - b_eq;
        if (!rem_cols.empty() && binom_u64((int)rem_cols[0].size() - a_eq, b_eq) <= 25000000ULL) {
            bool w_to = false;
            for (int c = 0; c < num_orbits && !w_to && ub_wt > target_d; c++) {
                run_gpu_exact_pair_mitm(
                    ws, n, r_chk, q_reps[c], rem_cols[c], a_eq, b_eq, force_p,
                    col_syn, col_log, raw_chk, stab_ind,
                    deadline, w_to, ker_hits, ub_wit, ub_wt);
            }
        }
    }

    if (ub_wt <= n) {
        res.d_ub = ub_wt;
        res.witness = ub_wit;
        res.witness_wt = ub_wt;
        if (ub_wt == target_d) res.d_exact = target_d;
    }
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// Minimal self-contained JSON parser
struct CssCodeInput {
    int n = 0;
    std::vector<BitVec256> hx;
    std::vector<BitVec256> hz;
    std::vector<std::vector<int>> aut_perms;
};

struct MiniJsonCursor {
    const std::string& s;
    size_t p = 0;

    void skip_ws() { while (p < s.size() && std::isspace((unsigned char)s[p])) p++; }
    char peek() { skip_ws(); return (p < s.size()) ? s[p] : '\0'; }
    void expect(char c) {
        skip_ws();
        if (p >= s.size() || s[p] != c) {
            throw std::runtime_error(std::string("JSON parse error: expected '") + c + "'");
        }
        p++;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\') { p++; if (p < s.size()) out.push_back(s[p++]); }
            else out.push_back(s[p++]);
        }
        expect('"');
        return out;
    }
    long long parse_int() {
        skip_ws();
        size_t st = p;
        if (p < s.size() && (s[p] == '-' || s[p] == '+')) p++;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) p++;
        if (p == st) throw std::runtime_error("JSON expected integer");
        return std::stoll(s.substr(st, p - st));
    }
    std::vector<std::vector<int>> parse_2d_int_array() {
        expect('[');
        std::vector<std::vector<int>> mat;
        if (peek() == ']') { p++; return mat; }
        while (true) {
            expect('[');
            std::vector<int> row;
            if (peek() != ']') {
                while (true) {
                    row.push_back((int)parse_int());
                    if (peek() == ',') { p++; continue; }
                    break;
                }
            }
            expect(']');
            mat.push_back(std::move(row));
            if (peek() == ',') { p++; continue; }
            break;
        }
        expect(']');
        return mat;
    }
    void skip_value() {
        char c = peek();
        if (c == '"') { parse_string(); }
        else if (c == '[' || c == '{') {
            char op = c, cl = (c == '[') ? ']' : '}';
            p++;
            int depth = 1;
            bool in_str = false;
            while (p < s.size() && depth > 0) {
                char ch = s[p++];
                if (in_str) { if (ch == '\\') p++; else if (ch == '"') in_str = false; }
                else { if (ch == '"') in_str = true; else if (ch == op) depth++; else if (ch == cl) depth--; }
            }
        } else {
            while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && !std::isspace((unsigned char)s[p])) p++;
        }
    }
};

static CssCodeInput load_css_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss; ss << in.rdbuf();
    std::string content = ss.str();

    MiniJsonCursor cur{content, 0};
    cur.expect('{');
    CssCodeInput code;
    bool has_n = false, has_hx = false, has_hz = false;
    std::vector<std::vector<int>> raw_hx, raw_hz;

    if (cur.peek() != '}') {
        while (true) {
            std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "n") { code.n = (int)cur.parse_int(); has_n = true; }
            else if (key == "Hx") { raw_hx = cur.parse_2d_int_array(); has_hx = true; }
            else if (key == "Hz") { raw_hz = cur.parse_2d_int_array(); has_hz = true; }
            else if (key == "aut_perms") { code.aut_perms = cur.parse_2d_int_array(); }
            else { cur.skip_value(); }
            if (cur.peek() == ',') { cur.p++; continue; }
            break;
        }
    }
    cur.expect('}');
    if (!has_n || !has_hx || !has_hz) throw std::runtime_error("JSON missing n, Hx, or Hz");
    if (code.n <= 0 || code.n > MAX_N) throw std::runtime_error("n out of range [1, 255]");

    auto conv = [&](const std::vector<std::vector<int>>& m, const char* nm) {
        std::vector<BitVec256> out;
        for (const auto& r : m) {
            if ((int)r.size() != code.n) throw std::runtime_error(std::string(nm) + " row width != n");
            BitVec256 v{};
            for (int j = 0; j < code.n; j++) {
                if (r[j] == 1) v.set(j);
                else if (r[j] != 0) throw std::runtime_error("non-binary matrix entry");
            }
            out.push_back(v);
        }
        return out;
    };
    code.hx = conv(raw_hx, "Hx");
    code.hz = conv(raw_hz, "Hz");
    return code;
}

struct FullCertReport {
    bool valid_setup = false;
    std::string setup_err;
    int n = 0, k = 0, rX = 0, rZ = 0;
    int group_order = 1, num_orbits = 0;
    SideCertResult rx, rz;
    std::string overall_status;
    int d_lb = 0, d_ub = 0, d_exact = 0;
};

static FullCertReport run_full_css_cert_gpu(
    GpuMitmWorkspace& ws,
    const CssCodeInput& input,
    int target_d,
    const std::string& side_mode,
    double max_sec,
    bool use_aut,
    int force_p = -1,
    uint64_t seed = 0x20261226C0DAULL) {
    FullCertReport rep;
    rep.n = input.n;
    auto start_tp = std::chrono::steady_clock::now();
    auto deadline = start_tp + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double>(max_sec));

    if (input.n <= 0 || input.n > MAX_N) {
        rep.setup_err = "n out of range [1, 255]";
        return rep;
    }

    for (size_t i = 0; i < input.hx.size(); i++) {
        for (size_t j = 0; j < input.hz.size(); j++) {
            if (input.hx[i].dot_mod2(input.hz[j])) {
                rep.setup_err = "CSS orthogonality failed: Hx * Hz^T != 0";
                return rep;
            }
        }
    }

    RrefBasis256 hx_ind(input.n), hz_ind(input.n);
    for (const auto& r : input.hx) hx_ind.insert(r);
    for (const auto& r : input.hz) hz_ind.insert(r);
    rep.rX = hx_ind.rank();
    rep.rZ = hz_ind.rank();
    rep.k = input.n - rep.rX - rep.rZ;

    if (rep.k <= 0 || rep.k > 64) {
        rep.setup_err = "Invalid k=" + std::to_string(rep.k) + " (requires 1 <= k <= 64)";
        return rep;
    }
    if (rep.rX > MAX_R || rep.rZ > MAX_R) {
        rep.setup_err = "rX or rZ exceeds MAX_R=128";
        return rep;
    }

    auto Lz = complete_quotient_basis(compute_nullspace(hx_ind, input.n), hz_ind);
    auto Lx = complete_quotient_basis(compute_nullspace(hz_ind, input.n), hx_ind);
    std::string l_err;
    if (!validate_logical_basis(input.n, hx_ind, hz_ind, Lz, rep.k, l_err)) {
        rep.setup_err = "Lz invariant failed: " + l_err;
        return rep;
    }
    if (!validate_logical_basis(input.n, hz_ind, hx_ind, Lx, rep.k, l_err)) {
        rep.setup_err = "Lx invariant failed: " + l_err;
        return rep;
    }

    PermGroup G;
    std::vector<std::vector<int>> empty_gens;
    std::string g_err;
    if (!build_and_verify_perm_group(input.n, use_aut ? input.aut_perms : empty_gens, G, g_err)) {
        rep.setup_err = "Permutation group verification failed: " + g_err;
        return rep;
    }
    if (!verify_group_preserves_css(G, hx_ind, hz_ind, g_err)) {
        rep.setup_err = "Automorphism RREF preservation failed: " + g_err;
        return rep;
    }
    rep.group_order = (int)G.elems.size();
    auto orbits = decompose_orbits(input.n, G);
    rep.num_orbits = (int)orbits.size();
    rep.valid_setup = true;

    ws.init();
    bool do_x = (side_mode == "both" || side_mode == "X");
    bool do_z = (side_mode == "both" || side_mode == "Z");

    if (do_x) {
        rep.rx = certify_one_side_gpu(
            ws, "X", input.n, rep.k, target_d, force_p,
            input.hz, input.hx, hz_ind, hx_ind, Lz, orbits, seed ^ 0x1111ULL, deadline);
    }
    if (do_z) {
        if (std::chrono::steady_clock::now() > deadline) {
            rep.rz.side = "Z"; rep.rz.status = "TIMEOUT"; rep.rz.target_d = target_d;
        } else {
            rep.rz = certify_one_side_gpu(
                ws, "Z", input.n, rep.k, target_d, force_p,
                input.hx, input.hz, hx_ind, hz_ind, Lx, orbits, seed ^ 0x2222ULL, deadline);
        }
    }

    if ((do_x && rep.rx.status == "TIMEOUT") || (do_z && rep.rz.status == "TIMEOUT")) rep.overall_status = "TIMEOUT";
    else if ((do_x && rep.rx.status == "FAIL") || (do_z && rep.rz.status == "FAIL")) rep.overall_status = "FAIL";
    else rep.overall_status = "PASS";

    if (do_x && do_z) {
        rep.d_lb = std::min(rep.rx.d_lb, rep.rz.d_lb);
        if (rep.rx.d_ub > 0 && rep.rz.d_ub > 0) rep.d_ub = std::min(rep.rx.d_ub, rep.rz.d_ub);
        else rep.d_ub = std::max(rep.rx.d_ub, rep.rz.d_ub);
        if (rep.d_ub > 0 && rep.d_lb == rep.d_ub) rep.d_exact = rep.d_lb;
    } else if (do_x) {
        rep.d_lb = rep.rx.d_lb; rep.d_ub = rep.rx.d_ub; rep.d_exact = rep.rx.d_exact;
    } else {
        rep.d_lb = rep.rz.d_lb; rep.d_ub = rep.rz.d_ub; rep.d_exact = rep.rz.d_exact;
    }
    return rep;
}

static std::string supp_to_json(const BitVec256& v, int n) {
    std::ostringstream oss;
    oss << "[";
    bool first = true;
    for (int i = 0; i < n; i++) {
        if (v.get(i)) { if (!first) oss << ","; oss << i; first = false; }
    }
    oss << "]";
    return oss.str();
}

static std::string format_report_json(const FullCertReport& rep) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n  \"status\": \"" << (rep.valid_setup ? rep.overall_status : "REJECTED") << "\",\n";
    if (!rep.valid_setup) {
        oss << "  \"error\": \"" << rep.setup_err << "\"\n}\n";
        return oss.str();
    }
    oss << "  \"engine\": \"cert_css_gpu_r10\",\n"
        << "  \"n\": " << rep.n << ",\n"
        << "  \"k\": " << rep.k << ",\n"
        << "  \"rX\": " << rep.rX << ",\n"
        << "  \"rZ\": " << rep.rZ << ",\n"
        << "  \"group_order\": " << rep.group_order << ",\n"
        << "  \"num_orbits\": " << rep.num_orbits << ",\n"
        << "  \"d_lb\": " << rep.d_lb << ",\n"
        << "  \"d_ub\": " << rep.d_ub << ",\n"
        << "  \"d_exact\": " << rep.d_exact << ",\n";
    auto emit_side = [&](const char* key, const SideCertResult& s, bool comma) {
        oss << "  \"" << key << "\": {"
            << "\"status\": \"" << s.status << "\", "
            << "\"d_lb\": " << s.d_lb << ", "
            << "\"d_ub\": " << s.d_ub << ", "
            << "\"d_exact\": " << s.d_exact << ", "
            << "\"witness_wt\": " << s.witness_wt << ", "
            << "\"witness_supp\": " << (s.witness_wt > 0 ? supp_to_json(s.witness, rep.n) : "[]") << ", "
            << "\"ker_hits\": " << s.ker_hits << ", "
            << "\"elapsed_s\": " << s.elapsed_s
            << "}" << (comma ? "," : "") << "\n";
    };
    if (!rep.rx.side.empty()) emit_side("X", rep.rx, !rep.rz.side.empty());
    if (!rep.rz.side.empty()) emit_side("Z", rep.rz, false);
    oss << "}\n";
    return oss.str();
}

static BitVec256 vec256_from_indices(const std::vector<int>& idx) {
    BitVec256 v{};
    for (int i : idx) v.set(i);
    return v;
}

static CssCodeInput build_gross_144_12_12() {
    CssCodeInput c;
    const int L = 12, M = 6, m = L * M;
    c.n = 2 * m;
    auto id_of = [&](int x, int y) { return ((x % L + L) % L) * M + ((y % M + M) % M); };
    std::vector<std::pair<int, int>> A_terms = {{3, 0}, {0, 1}, {0, 2}};
    std::vector<std::pair<int, int>> B_terms = {{0, 3}, {1, 0}, {2, 0}};
    for (int ix = 0; ix < L; ix++) {
        for (int iy = 0; iy < M; iy++) {
            BitVec256 rx{}, rz{};
            for (auto [dx, dy] : A_terms) rx.set(id_of(ix + dx, iy + dy));
            for (auto [dx, dy] : B_terms) rx.set(m + id_of(ix + dx, iy + dy));
            for (auto [dx, dy] : B_terms) rz.set(id_of(ix - dx, iy - dy));
            for (auto [dx, dy] : A_terms) rz.set(m + id_of(ix - dx, iy - dy));
            c.hx.push_back(rx);
            c.hz.push_back(rz);
        }
    }
    std::vector<int> gx(2 * m), gy(2 * m);
    for (int ix = 0; ix < L; ix++) {
        for (int iy = 0; iy < M; iy++) {
            int u = id_of(ix, iy), ux = id_of(ix + 1, iy), uy = id_of(ix, iy + 1);
            gx[u] = ux; gx[m + u] = m + ux;
            gy[u] = uy; gy[m + u] = m + uy;
        }
    }
    c.aut_perms = {gx, gy};
    return c;
}

static int run_selftest() {
    auto require = [](bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "SELFTEST_GPU_FAIL: " << msg << "\n";
            std::exit(1);
        }
    };

    GpuMitmWorkspace ws;
    ws.init();

    // 1. Steane [[7, 1, 3]]
    CssCodeInput steane;
    steane.n = 7;
    steane.hx = {
        vec256_from_indices({0, 2, 4, 6}),
        vec256_from_indices({1, 2, 5, 6}),
        vec256_from_indices({3, 4, 5, 6})
    };
    steane.hz = steane.hx;
    {
        auto r3 = run_full_css_cert_gpu(ws, steane, 3, "both", 60.0, true);
        require(r3.valid_setup && r3.k == 1 && r3.overall_status == "PASS" && r3.d_exact == 3, "Steane D=3 PASS");
        auto r4 = run_full_css_cert_gpu(ws, steane, 4, "both", 60.0, true);
        require(r4.valid_setup && r4.overall_status == "FAIL" && r4.d_exact == 3, "Steane D=4 FAIL (GPU 1+1 MITM)");
    }

    // 2. Shor [[9, 1, 3]] (degenerate weight-2 Z-stabilizers! B9)
    CssCodeInput shor;
    shor.n = 9;
    shor.hx = {vec256_from_indices({0, 1, 2, 3, 4, 5}), vec256_from_indices({3, 4, 5, 6, 7, 8})};
    shor.hz = {
        vec256_from_indices({0, 1}), vec256_from_indices({1, 2}), vec256_from_indices({0, 2}),
        vec256_from_indices({3, 4}), vec256_from_indices({4, 5}),
        vec256_from_indices({6, 7}), vec256_from_indices({7, 8})
    };
    shor.aut_perms = {{1, 2, 0, 4, 5, 3, 7, 8, 6}, {3, 4, 5, 6, 7, 8, 0, 1, 2}};
    {
        auto r3 = run_full_css_cert_gpu(ws, shor, 3, "both", 60.0, true);
        require(r3.valid_setup && r3.k == 1 && r3.group_order == 9 && r3.overall_status == "PASS", "Shor D=3 PASS");
        auto r4 = run_full_css_cert_gpu(ws, shor, 4, "both", 60.0, true);
        require(r4.valid_setup && r4.overall_status == "FAIL" && r4.d_exact == 3, "Shor D=4 FAIL");
    }

    // 3. Quantum Reed-Muller QRM [[15, 1, 3]] (asymmetric degenerate CSS: d_X = 7, d_Z = 3!)
    CssCodeInput qrm;
    qrm.n = 15;
    for (int i = 0; i < 4; i++) {
        BitVec256 r{};
        for (int z = 1; z <= 15; z++) if ((z >> i) & 1) r.set(z - 1);
        qrm.hx.push_back(r);
        qrm.hz.push_back(r);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            BitVec256 r{};
            for (int z = 1; z <= 15; z++) if (((z >> i) & 1) && ((z >> j) & 1)) r.set(z - 1);
            qrm.hz.push_back(r);
        }
    }
    {
        auto r3 = run_full_css_cert_gpu(ws, qrm, 3, "both", 60.0, false);
        require(r3.valid_setup && r3.k == 1 && r3.overall_status == "PASS", "QRM [[15,1,3]] D=3 PASS");
        auto r4z = run_full_css_cert_gpu(ws, qrm, 4, "Z", 60.0, false);
        require(r4z.overall_status == "FAIL" && r4z.rz.d_exact == 3, "QRM d_Z=3 FAIL at D=4");
        auto r7x = run_full_css_cert_gpu(ws, qrm, 7, "X", 60.0, false);
        require(r7x.overall_status == "PASS" && r7x.rx.d_lb == 7, "QRM d_X>=7 PASS at D=7");
        auto r8x = run_full_css_cert_gpu(ws, qrm, 8, "X", 60.0, false);
        require(r8x.overall_status == "FAIL" && r8x.rx.d_exact == 7, "QRM d_X=7 FAIL at D=8");
    }

    // 4. Gross [[144, 12, 12]] intact D=12 PASS (r_chk = 66 > 64!) + drop-1 D=12 FAIL (T9)
    {
        CssCodeInput gross = build_gross_144_12_12();
        CssCodeInput gross_drop1 = gross;
        gross_drop1.aut_perms.clear();
        RrefBasis256 tb(gross.n);
        std::vector<BitVec256> ind_hz;
        for (const auto& r : gross.hz) if (tb.insert(r)) ind_hz.push_back(r);
        require((int)ind_hz.size() == 66, "Gross 66 independent wt-6 Hz rows");
        ind_hz.pop_back();
        gross_drop1.hz = ind_hz;

        auto rd = run_full_css_cert_gpu(ws, gross_drop1, 12, "Z", 60.0, false);
        require(rd.valid_setup && rd.k == 13 && rd.overall_status == "FAIL" && rd.rz.d_ub <= 6,
                "Gross [[144,12,12]] drop-1 rejected at D=12");

        auto rg = run_full_css_cert_gpu(ws, gross, 12, "both", 120.0, true);
        require(rg.valid_setup && rg.k == 12 && rg.rX == 66 && rg.rZ == 66 && rg.overall_status == "PASS" && rg.d_lb == 12,
                "Gross [[144,12,12]] intact D=12 PASS on GPU");
    }

    // 5. T10 & T11 gates: O_1-only logical witness, fake pi rejection, corrupted L_Z rejection, and r_chk=70 > 64
    {
        CssCodeInput mb;
        mb.n = 11;
        for (const auto& r : steane.hx) { mb.hx.push_back(r); mb.hz.push_back(r); }
        mb.hx.push_back(vec256_from_indices({7, 8, 9, 10}));
        mb.hz.push_back(vec256_from_indices({7, 8, 9, 10}));
        mb.aut_perms = {{0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 7}};
        auto r_mb = run_full_css_cert_gpu(ws, mb, 3, "both", 30.0, true);
        require(r_mb.overall_status == "FAIL" && r_mb.d_exact == 2, "T10 O_1-only wt-2 witness caught");

        CssCodeInput fake_aut = steane;
        fake_aut.aut_perms = {{6, 1, 2, 3, 4, 5, 0}};
        auto r_fake = run_full_css_cert_gpu(ws, fake_aut, 3, "both", 30.0, true);
        require(!r_fake.valid_setup, "T10 fake pi hard-rejected");

        RrefBasis256 hx_i(7), hz_i(7);
        for (const auto& r : steane.hx) { hx_i.insert(r); hz_i.insert(r); }
        std::string err;
        require(!validate_logical_basis(7, hx_i, hz_i, {steane.hz[0]}, 1, err), "T11 rank-deficient L_Z rejected");

        CssCodeInput big_r;
        big_r.n = 72;
        for (int i = 0; i < 70; i++) {
            BitVec256 row{}; row.set(2 + i);
            if (i == 10 || i == 20) { row.set(0); row.set(1); }
            if (i == 68) row.set(0);
            if (i == 69) row.set(1);
            big_r.hz.push_back(row);
        }
        auto rk_pass = run_full_css_cert_gpu(ws, big_r, 4, "X", 30.0, false, /*force_p=*/2);
        auto rk_fail = run_full_css_cert_gpu(ws, big_r, 5, "X", 30.0, false, /*force_p=*/2);
        require(rk_pass.rx.status == "PASS" && rk_fail.rx.status == "FAIL" && rk_fail.rx.d_exact == 4,
                "Syn128 r_chk=70 > 64 exact verification");
    }

    std::cout << "SELFTEST_CERT_CSS_GPU_R10_PASS (Steane, Shor, QRM-[[15,1,3]] dX=7/dZ=3, Gross-[[144,12,12]] intact+drop1, T10/T11, r=70>64)\n";
    return 0;
}

int main(int argc, char** argv) {
    std::string input_path;
    std::string out_path;
    std::string side_mode = "both";
    int target_d = 0;
    double max_sec = 600.0;
    bool use_aut = true;
    bool selftest = false;
    uint64_t seed = 0x20261226C0DAULL;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--target-d" && i + 1 < argc) {
            target_d = std::stoi(argv[++i]);
        } else if (arg == "--side" && i + 1 < argc) {
            side_mode = argv[++i];
        } else if (arg == "--max-sec" && i + 1 < argc) {
            max_sec = std::stod(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg == "--no-aut") {
            use_aut = false;
        } else if (!arg.empty() && arg[0] != '-') {
            if (input_path.empty()) input_path = arg;
            else if (target_d == 0) target_d = std::stoi(arg);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (selftest) {
        return run_selftest();
    }

    if (input_path.empty() || target_d <= 0) {
        std::cerr << "Usage: " << argv[0]
                  << " <candidate.json> <D> [--side X|Z|both] [--max-sec <sec>] [--no-aut] [--out <json>]\n"
                  << "       " << argv[0] << " --selftest\n";
        return 2;
    }
    if (side_mode != "X" && side_mode != "Z" && side_mode != "both") {
        std::cerr << "Invalid --side (expected X, Z, or both)\n";
        return 2;
    }

    try {
        CssCodeInput code = load_css_json(input_path);
        GpuMitmWorkspace ws;
        FullCertReport rep = run_full_css_cert_gpu(
            ws, code, target_d, side_mode, max_sec, use_aut, -1, seed);
        std::string js = format_report_json(rep);
        std::cout << js;
        if (!out_path.empty()) {
            std::ofstream out(out_path);
            out << js;
        }
        if (!rep.valid_setup) return 3;
        if (rep.overall_status == "TIMEOUT") return 124;
        if (rep.overall_status == "FAIL") return 1;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 4;
    }
}
