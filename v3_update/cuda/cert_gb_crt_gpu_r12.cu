// r12_agy/gpu/cert_gb_crt_gpu_r12.cu
// X06 qLDPC r12_agy — Engine #1: Generalized Polynomial CRT-Idempotent Exact GPU Certifier
// for Cyclic GB Codes (ANY odd m <= 126, ANY divisor g(x) = gcd(p0, p1, x^m - 1) with
// 1 <= deg(g) <= 6, gcd(g, h) = gcd(p0, h) = gcd(p1, h) = 1, where h = (x^m - 1) / g).
//
// Mathematical theorem:
//   Over R = F_2[x]/(x^m - 1) with m odd, gcd(g, h) = 1 gives exact CRT idempotents:
//       u(x) = h(x)^{-1} mod g(x),
//       e_g(x) = (u(x) * h(x)) mod (x^m - 1),
//       e_h(x) = 1 + e_g(x).
//   For any check equation p_0(x) x_0(x) + p_1(x) x_1(x) == 0 mod (x^m - 1)
//   with g | p_0, g | p_1, and gcd(p_0, h) = gcd(p_1, h) = 1:
//       x_1(x) = (M_{0->1}(x) * x_0(x) mod (x^m - 1)) + c_1(x) * h(x)
//   for a UNIQUE c_1 in F_2[x]/(g) (2^{deg(g)} <= 64 choices), where
//       M_{0->1} = ((p_1^{-1} p_0) mod h) * e_h mod (x^m - 1).
//   (Note: does NOT assume g(x) is self-reciprocal; g is computed fresh per side X/Z!)
//
//   Every vector (x_0, x_1) in ker(H_chk) with wt(x_0) + wt(x_1) < D has
//   min(wt(x_0), wt(x_1)) <= (D-1)/2. Pinning x_0[0]=1 (Pass 0) and x_1[0]=1 (Pass 1)
//   plus checking w_0=0 and w_1=0 covers 100% of all nonzero vectors of weight < D.
//   ZERO hash table, ZERO Bloom filter, ZERO collision overflow!
//
// Carryover r11_agy fixes:
//   - MINOR-3: Explicit host assertions stab_basis.rank() == m - deg(g) and every H_stab row
//     divisible by g(x) on intact cyclic codes (proving rowspace(H_stab) == {x in ker(H_chk) : g|x0, g|x1}).
//     MAX_HITS raised to 4096 with explicit overflow assertion (cannot silently drop hits and report PASS).
//   - MINOR-5: `--no-aut` is strictly restricted to cyclic-check (`is_circulant_set(H_chk, m)`)
//     single-bit-pinned (bit 0) drop-1 negative controls — NEVER arbitrary non-cyclic codes!

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define HARD_ASSERT(cond, msg)                                                       \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "[CERT_GB_CRT12 FATAL] %s:%d: %s (cond: %s)\n",     \
                         __FILE__, __LINE__, (msg), #cond);                          \
            std::fflush(stderr);                                                     \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

#define CUDA_OK(call)                                                                \
    do {                                                                             \
        cudaError_t err__ = (call);                                                  \
        if (err__ != cudaSuccess) {                                                  \
            std::fprintf(stderr, "[CERT_GB_CRT12 CUDA ERROR] %s:%d: %s (%s)\n",      \
                         __FILE__, __LINE__, cudaGetErrorString(err__), #call);      \
            std::fflush(stderr);                                                     \
            std::exit(3);                                                            \
        }                                                                            \
    } while (0)

static constexpr int MAX_M = 126;
static constexpr int MAX_DG = 6;
static constexpr int MAX_COSETS = (1 << MAX_DG);
static constexpr int MAX_HITS = 4096;
static constexpr int MAX_HALF_W = 12;

// ----------------------------------------------------------------------------
// Constant Memory for 128-bit shifted columns of M, residue mod g, and coset table c1*h
// ----------------------------------------------------------------------------
__constant__ uint64_t c_col_lo[MAX_M];
__constant__ uint64_t c_col_hi[MAX_M];
__constant__ uint8_t  c_rem[MAX_M];
__constant__ uint64_t c_coset_lo[MAX_COSETS];
__constant__ uint64_t c_coset_hi[MAX_COSETS];

struct HitRec {
    int pass_id;
    int w;
    int c1;
    uint8_t idx[MAX_HALF_W];
};

static uint64_t comb_u64(int n, int k) {
    if (k < 0 || k > n) return 0ULL;
    if (k > n - k) k = n - k;
    unsigned __int128 r = 1;
    for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return (uint64_t)r;
}

__device__ __forceinline__ void eval_candidate_dev(
    int pass_id,
    int w,
    int n_cosets,
    int D,
    bool intact_cyclic,
    uint64_t y_lo,
    uint64_t y_hi,
    uint8_t rem0,
    const uint8_t* idx_arr,
    int* d_hit_cnt,
    HitRec* d_hits,
    int max_hits)
{
    int best = D;
    int best_c1 = -1;
    for (int c1 = 0; c1 < n_cosets; ++c1) {
        if (intact_cyclic && rem0 == 0u && c1 == 0) continue;
        int wt1 = __popcll(y_lo ^ c_coset_lo[c1]) + __popcll(y_hi ^ c_coset_hi[c1]);
        int tot = w + wt1;
        if (tot < best) {
            best = tot;
            best_c1 = c1;
        }
    }
    if (best_c1 < 0) return;

    int slot = atomicAdd(d_hit_cnt, 1);
    if (slot < max_hits) {
        HitRec rec{};
        rec.pass_id = pass_id;
        rec.w = w;
        rec.c1 = best_c1;
        for (int i = 0; i < w; ++i) rec.idx[i] = idx_arr[i];
        d_hits[slot] = rec;
    }
}

struct OuterTriple {
    uint8_t i1, i2, i3;
};

template <int K_INNER>
__global__ void enum_crt12_kernel(
    const OuterTriple* __restrict__ triples,
    uint32_t num_triples,
    int m,
    int n_cosets,
    int D,
    int pass_id,
    bool intact_cyclic,
    unsigned long long* __restrict__ d_visited,
    int* __restrict__ d_hit_cnt,
    HitRec* __restrict__ d_hits,
    int max_hits)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_vis = 0ULL;
    const int w = 4 + K_INNER;

    uint64_t base_lo = c_col_lo[0];
    uint64_t base_hi = c_col_hi[0];
    uint8_t  base_r  = c_rem[0];

    for (uint32_t ti = tid; ti < num_triples; ti += gridDim.x * blockDim.x) {
        uint8_t i1 = triples[ti].i1;
        uint8_t i2 = triples[ti].i2;
        uint8_t i3 = triples[ti].i3;
        uint64_t y_lo3 = base_lo ^ c_col_lo[i1] ^ c_col_lo[i2] ^ c_col_lo[i3];
        uint64_t y_hi3 = base_hi ^ c_col_hi[i1] ^ c_col_hi[i2] ^ c_col_hi[i3];
        uint8_t  r3    = base_r ^ c_rem[i1] ^ c_rem[i2] ^ c_rem[i3];

        uint8_t idxs[MAX_HALF_W];
        idxs[0] = 0; idxs[1] = i1; idxs[2] = i2; idxs[3] = i3;

        if constexpr (K_INNER == 0) {
            ++local_vis;
            eval_candidate_dev(pass_id, w, n_cosets, D, intact_cyclic, y_lo3, y_hi3, r3, idxs, d_hit_cnt, d_hits, max_hits);
        } else if constexpr (K_INNER == 1) {
            for (int a = i3 + 1; a < m; ++a) {
                idxs[4] = (uint8_t)a; ++local_vis;
                eval_candidate_dev(pass_id, w, n_cosets, D, intact_cyclic,
                    y_lo3 ^ c_col_lo[a], y_hi3 ^ c_col_hi[a], r3 ^ c_rem[a],
                    idxs, d_hit_cnt, d_hits, max_hits);
            }
        } else if constexpr (K_INNER == 2) {
            for (int a = i3 + 1; a <= m - 2; ++a) {
                uint64_t yal = y_lo3 ^ c_col_lo[a], yah = y_hi3 ^ c_col_hi[a]; uint8_t ra = r3 ^ c_rem[a];
                idxs[4] = (uint8_t)a;
                for (int b = a + 1; b < m; ++b) {
                    idxs[5] = (uint8_t)b; ++local_vis;
                    eval_candidate_dev(pass_id, w, n_cosets, D, intact_cyclic,
                        yal ^ c_col_lo[b], yah ^ c_col_hi[b], ra ^ c_rem[b],
                        idxs, d_hit_cnt, d_hits, max_hits);
                }
            }
        } else if constexpr (K_INNER == 3) {
            for (int a = i3 + 1; a <= m - 3; ++a) {
                uint64_t yal = y_lo3 ^ c_col_lo[a], yah = y_hi3 ^ c_col_hi[a]; uint8_t ra = r3 ^ c_rem[a];
                idxs[4] = (uint8_t)a;
                for (int b = a + 1; b <= m - 2; ++b) {
                    uint64_t ybl = yal ^ c_col_lo[b], ybh = yah ^ c_col_hi[b]; uint8_t rb = ra ^ c_rem[b];
                    idxs[5] = (uint8_t)b;
                    for (int c = b + 1; c < m; ++c) {
                        idxs[6] = (uint8_t)c; ++local_vis;
                        eval_candidate_dev(pass_id, w, n_cosets, D, intact_cyclic,
                            ybl ^ c_col_lo[c], ybh ^ c_col_hi[c], rb ^ c_rem[c],
                            idxs, d_hit_cnt, d_hits, max_hits);
                    }
                }
            }
        } else if constexpr (K_INNER == 4) {
            for (int a = i3 + 1; a <= m - 4; ++a) {
                uint64_t yal = y_lo3 ^ c_col_lo[a], yah = y_hi3 ^ c_col_hi[a]; uint8_t ra = r3 ^ c_rem[a];
                idxs[4] = (uint8_t)a;
                for (int b = a + 1; b <= m - 3; ++b) {
                    uint64_t ybl = yal ^ c_col_lo[b], ybh = yah ^ c_col_hi[b]; uint8_t rb = ra ^ c_rem[b];
                    idxs[5] = (uint8_t)b;
                    for (int c = b + 1; c <= m - 2; ++c) {
                        uint64_t ycl = ybl ^ c_col_lo[c], ych = ybh ^ c_col_hi[c]; uint8_t rc = rb ^ c_rem[c];
                        idxs[6] = (uint8_t)c;
                        for (int d = c + 1; d < m; ++d) {
                            idxs[7] = (uint8_t)d; ++local_vis;
                            eval_candidate_dev(pass_id, w, n_cosets, D, intact_cyclic,
                                ycl ^ c_col_lo[d], ych ^ c_col_hi[d], rc ^ c_rem[d],
                                idxs, d_hit_cnt, d_hits, max_hits);
                        }
                    }
                }
            }
        } else if constexpr (K_INNER == 5) {
            for (int a = i3 + 1; a <= m - 5; ++a) {
                uint64_t yal = y_lo3 ^ c_col_lo[a], yah = y_hi3 ^ c_col_hi[a]; uint8_t ra = r3 ^ c_rem[a];
                idxs[4] = (uint8_t)a;
                for (int b = a + 1; b <= m - 4; ++b) {
                    uint64_t ybl = yal ^ c_col_lo[b], ybh = yah ^ c_col_hi[b]; uint8_t rb = ra ^ c_rem[b];
                    idxs[5] = (uint8_t)b;
                    for (int c = b + 1; c <= m - 3; ++c) {
                        uint64_t ycl = ybl ^ c_col_lo[c], ych = ybh ^ c_col_hi[c]; uint8_t rc = rb ^ c_rem[c];
                        idxs[6] = (uint8_t)c;
                        for (int d = c + 1; d <= m - 2; ++d) {
                            uint64_t ydl = ycl ^ c_col_lo[d], ydh = ych ^ c_col_hi[d]; uint8_t rd = rc ^ c_rem[d];
                            idxs[7] = (uint8_t)d;
                            for (int e = d + 1; e < m; ++e) {
                                idxs[8] = (uint8_t)e; ++local_vis;
                                eval_candidate_dev(pass_id, w, n_cosets, D, intact_cyclic,
                                    ydl ^ c_col_lo[e], ydh ^ c_col_hi[e], rd ^ c_rem[e],
                                    idxs, d_hit_cnt, d_hits, max_hits);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ unsigned long long sm[256];
    sm[threadIdx.x] = local_vis;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(d_visited, sm[0]);
}

// ----------------------------------------------------------------------------
// Host BitVec (up to 256 bits) & GF(2) RREF / Polynomial CRT arithmetic
// ----------------------------------------------------------------------------
struct BV256 {
    uint64_t w[4]{};
    void set(int b) { w[b >> 6] |= (1ULL << (b & 63)); }
    void flip(int b) { w[b >> 6] ^= (1ULL << (b & 63)); }
    bool get(int b) const { return ((w[b >> 6] >> (b & 63)) & 1ULL) != 0ULL; }
    bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0ULL; }
    void xor_with(const BV256& o) { for (int i = 0; i < 4; ++i) w[i] ^= o.w[i]; }
    int pop() const {
        int s = 0;
        for (int i = 0; i < 4; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    int msb() const {
        for (int i = 3; i >= 0; --i) if (w[i]) return (i << 6) + 63 - __builtin_clzll(w[i]);
        return -1;
    }
    bool dot(const BV256& o) const {
        uint64_t a = 0ULL;
        for (int i = 0; i < 4; ++i) a ^= (w[i] & o.w[i]);
        return (__builtin_popcountll(a) & 1) != 0;
    }
    std::vector<int> supp(int n) const {
        std::vector<int> out;
        for (int i = 0; i < n; ++i) if (get(i)) out.push_back(i);
        return out;
    }
};

struct RrefBasis {
    std::vector<BV256> piv;
    std::vector<int> pcol;
    void insert(BV256 v) {
        for (size_t i = 0; i < piv.size(); ++i) if (v.get(pcol[i])) v.xor_with(piv[i]);
        int b = v.msb();
        if (b >= 0) { piv.push_back(v); pcol.push_back(b); }
    }
    bool contains(BV256 v) const {
        for (size_t i = 0; i < piv.size(); ++i) if (v.get(pcol[i])) v.xor_with(piv[i]);
        return v.is_zero();
    }
    int rank() const { return (int)piv.size(); }
};

struct Poly128 {
    unsigned __int128 v = 0;
    int deg() const {
        uint64_t hi = (uint64_t)(v >> 64);
        uint64_t lo = (uint64_t)v;
        if (hi) return 64 + 63 - __builtin_clzll(hi);
        if (lo) return 63 - __builtin_clzll(lo);
        return -1;
    }
    bool get(int b) const { return ((v >> b) & 1) != 0; }
    void flip(int b) { v ^= ((unsigned __int128)1 << b); }
};

static Poly128 poly_divmod(Poly128 a, Poly128 b, Poly128* out_q = nullptr) {
    int db = b.deg();
    HARD_ASSERT(db >= 0, "poly_divmod by zero");
    Poly128 q{};
    while (a.deg() >= db) {
        int sh = a.deg() - db;
        q.flip(sh);
        a.v ^= (b.v << sh);
    }
    if (out_q) *out_q = q;
    return a;
}

static Poly128 poly_gcd(Poly128 a, Poly128 b) {
    while (b.v != 0) {
        Poly128 r = poly_divmod(a, b);
        a = b;
        b = r;
    }
    return a;
}

static void poly_mul_256(Poly128 a, Poly128 b, uint64_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0ULL;
    uint64_t al = (uint64_t)a.v, ah = (uint64_t)(a.v >> 64);
    uint64_t bl = (uint64_t)b.v, bh = (uint64_t)(b.v >> 64);
    auto add_shift = [&](uint64_t x, int s) {
        if (!x) return;
        int w = s >> 6, sh = s & 63;
        out[w] ^= (x << sh);
        if (sh && w + 1 < 4) out[w + 1] ^= (x >> (64 - sh));
    };
    for (int i = 0; i < 64; ++i) {
        if ((bl >> i) & 1ULL) { add_shift(al, i); add_shift(ah, i + 64); }
        if ((bh >> i) & 1ULL) { add_shift(al, i + 64); add_shift(ah, i + 128); }
    }
}

static Poly128 poly_mod_256(uint64_t p[4], Poly128 modp) {
    int dm = modp.deg();
    HARD_ASSERT(dm >= 0 && dm <= 126, "modp deg out of range");
    auto deg256 = [&]() -> int {
        for (int i = 3; i >= 0; --i) if (p[i]) return (i << 6) + 63 - __builtin_clzll(p[i]);
        return -1;
    };
    while (true) {
        int dp = deg256();
        if (dp < dm) break;
        int sh = dp - dm;
        uint64_t ml = (uint64_t)modp.v, mh = (uint64_t)(modp.v >> 64);
        auto xorsh = [&](uint64_t x, int s) {
            if (!x) return;
            int w = s >> 6, b = s & 63;
            p[w] ^= (x << b);
            if (b && w + 1 < 4) p[w + 1] ^= (x >> (64 - b));
        };
        xorsh(ml, sh);
        xorsh(mh, sh + 64);
    }
    return Poly128{((unsigned __int128)p[1] << 64) | p[0]};
}

static Poly128 poly_mul_mod(Poly128 a, Poly128 b, Poly128 modp) {
    uint64_t prod[4];
    poly_mul_256(a, b, prod);
    return poly_mod_256(prod, modp);
}

static Poly128 poly_inv_mod(Poly128 a, Poly128 modp) {
    Poly128 r0 = modp, r1 = poly_divmod(a, modp);
    Poly128 t0{}, t1{}; t1.v = 1;
    while (r1.v != 0) {
        Poly128 q{};
        Poly128 r2 = poly_divmod(r0, r1, &q);
        uint64_t qt[4];
        poly_mul_256(q, t1, qt);
        Poly128 prod = poly_mod_256(qt, modp);
        Poly128 t2{t0.v ^ prod.v};
        r0 = r1; r1 = r2;
        t0 = t1; t1 = t2;
    }
    HARD_ASSERT(r0.v == 1, "poly_inv_mod: polynomials not coprime");
    return poly_divmod(t0, modp);
}

static Poly128 shift_poly(Poly128 a, int sh, int m) {
    Poly128 out{};
    for (int i = 0; i < m; ++i) if (a.get(i)) out.flip((i + sh) % m);
    return out;
}

static Poly128 rev_poly(Poly128 a, int m) {
    Poly128 out{};
    for (int i = 0; i < m; ++i) if (a.get(i)) out.flip((m - i) % m);
    return out;
}

static std::string poly_hex(Poly128 p) {
    std::ostringstream o;
    uint64_t hi = (uint64_t)(p.v >> 64);
    uint64_t lo = (uint64_t)p.v;
    o << "0x";
    if (hi) o << std::hex << hi << std::setw(16) << std::setfill('0') << lo;
    else o << std::hex << lo;
    return o.str();
}

// ----------------------------------------------------------------------------
// Minimal JSON parser for { "n": ..., "Hx": [[...]], "Hz": [[...]] }
// ----------------------------------------------------------------------------
struct CssCode {
    int n = 0;
    int m = 0;
    std::vector<BV256> Hx;
    std::vector<BV256> Hz;
};

static std::vector<BV256> parse_json_matrix(const std::string& s, const std::string& key, int n) {
    size_t kp = s.find("\"" + key + "\"");
    HARD_ASSERT(kp != std::string::npos, ("Missing JSON key: " + key).c_str());
    size_t start = s.find('[', kp);
    HARD_ASSERT(start != std::string::npos, "Malformed JSON matrix");
    std::vector<BV256> mat;
    int depth = 0;
    size_t i = start;
    BV256 row{};
    int col = 0;
    while (i < s.size()) {
        char ch = s[i];
        if (ch == '[') {
            ++depth;
            if (depth == 2) { row = BV256{}; col = 0; }
        } else if (ch == ']') {
            if (depth == 2) {
                HARD_ASSERT(col == n, "JSON matrix row length != n");
                mat.push_back(row);
            }
            --depth;
            if (depth == 0) break;
        } else if (depth == 2 && (ch == '0' || ch == '1')) {
            if (ch == '1') row.set(col);
            ++col;
        }
        ++i;
    }
    HARD_ASSERT(!mat.empty(), "Empty JSON matrix");
    return mat;
}

static CssCode load_css_json(const std::string& path) {
    std::ifstream f(path);
    HARD_ASSERT(f.is_open(), ("Cannot open JSON: " + path).c_str());
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    size_t np = s.find("\"n\"");
    HARD_ASSERT(np != std::string::npos, "Missing \"n\" in JSON");
    np = s.find(':', np);
    HARD_ASSERT(np != std::string::npos, "Malformed \"n\"");
    int n = std::stoi(s.substr(np + 1));
    HARD_ASSERT(n > 0 && n % 2 == 0 && n / 2 <= MAX_M, "n out of range");
    CssCode c;
    c.n = n;
    c.m = n / 2;
    c.Hx = parse_json_matrix(s, "Hx", n);
    c.Hz = parse_json_matrix(s, "Hz", n);
    for (const auto& rx : c.Hx) {
        for (const auto& rz : c.Hz) {
            HARD_ASSERT(!rx.dot(rz), "CSS orthogonality Hx * Hz^T != 0");
        }
    }
    return c;
}

static bool is_circulant_set(const std::vector<BV256>& rows, int m) {
    if ((int)rows.size() != m) return false;
    BV256 r0 = rows[0];
    for (int s = 1; s < m; ++s) {
        BV256 exp{};
        for (int j = 0; j < m; ++j) {
            if (r0.get(j)) exp.set((j + s) % m);
            if (r0.get(m + j)) exp.set(m + ((j + s) % m));
        }
        bool eq = true;
        for (int w = 0; w < 4; ++w) if (rows[s].w[w] != exp.w[w]) eq = false;
        if (!eq) return false;
    }
    return true;
}

static bool cyclic_shift_preserves_span(const std::vector<BV256>& rows, const RrefBasis& basis, int m) {
    for (const auto& r : rows) {
        BV256 sh{};
        for (int j = 0; j < m; ++j) {
            if (r.get(j)) sh.set((j + 1) % m);
            if (r.get(m + j)) sh.set(m + ((j + 1) % m));
        }
        if (!basis.contains(sh)) return false;
    }
    return true;
}

static BV256 reconstruct_vec(int pass_id, int m, Poly128 M, const std::vector<Poly128>& cosets, const uint8_t* idx, int w, int c1) {
    Poly128 xp{}, yp{};
    for (int i = 0; i < w; ++i) {
        xp.flip(idx[i]);
        yp.v ^= shift_poly(M, idx[i], m).v;
    }
    yp.v ^= cosets[c1].v;
    BV256 v{};
    for (int b = 0; b < m; ++b) {
        if (pass_id == 0) {
            if (xp.get(b)) v.set(b);
            if (yp.get(b)) v.set(m + b);
        } else {
            if (yp.get(b)) v.set(b);
            if (xp.get(b)) v.set(m + b);
        }
    }
    return v;
}

struct SideCertResult {
    bool passed = false;
    int d_lb = 0;
    int deg_g = 0;
    std::string g_hex;
    int stab_rank = 0;
    uint64_t pass0_vis = 0, pass0_exp = 0;
    uint64_t pass1_vis = 0, pass1_exp = 0;
    int hits = 0;
    int gpu_hits_raw_max = 0;
    bool overflow_any = false;
    int wit_wt = 0;
    std::vector<int> wit_supp;
    double elapsed_s = 0.0;
};

static SideCertResult certify_side(
    const CssCode& code,
    const std::string& side,
    int D,
    bool allow_non_cyclic_stab)
{
    auto t0 = std::chrono::steady_clock::now();
    int n = code.n, m = code.m;
    HARD_ASSERT(m >= 3 && m % 2 == 1 && m <= MAX_M, "Requires odd m in [3, 126]");
    const auto& H_chk = (side == "X") ? code.Hz : code.Hx;
    const auto& H_stab = (side == "X") ? code.Hx : code.Hz;

    RrefBasis chk_basis, stab_basis;
    for (const auto& r : H_chk) chk_basis.insert(r);
    for (const auto& r : H_stab) stab_basis.insert(r);

    // MINOR-5: H_chk MUST ALWAYS be a cyclic circulant even when --no-aut is passed!
    HARD_ASSERT(is_circulant_set(H_chk, m), "H_chk must be cyclic circulant for CRT certifier (--no-aut only for cyclic single-bit-pinned drop-1 controls)");
    bool stab_cyclic = cyclic_shift_preserves_span(H_stab, stab_basis, m);
    if (!allow_non_cyclic_stab) {
        HARD_ASSERT(stab_cyclic, "H_stab is not cyclic-invariant (--no-aut is strictly for cyclic single-bit-pinned drop-1 controls)");
    }

    Poly128 xm{};
    xm.flip(0);
    xm.flip(m);

    Poly128 r0_l{}, r0_r{};
    for (int j = 0; j < m; ++j) {
        if (H_chk[0].get(j)) r0_l.flip(j);
        if (H_chk[0].get(m + j)) r0_r.flip(j);
    }
    Poly128 p0 = rev_poly(r0_l, m);
    Poly128 p1 = rev_poly(r0_r, m);

    Poly128 g = poly_gcd(poly_gcd(p0, p1), xm);
    int dg = g.deg();
    HARD_ASSERT(dg >= 1 && dg <= MAX_DG, "deg(g) must be in [1, 6]");
    Poly128 h{};
    Poly128 rem = poly_divmod(xm, g, &h);
    HARD_ASSERT(rem.v == 0, "g does not divide x^m - 1");
    HARD_ASSERT(poly_gcd(g, h).v == 1, "gcd(g, h) != 1 (not CRT-split)");
    HARD_ASSERT(poly_gcd(p0, h).v == 1 && poly_gcd(p1, h).v == 1, "gcd(p0, h) or gcd(p1, h) != 1");

    // General CRT idempotents for ANY odd m and ANY divisor g with gcd(g, h) = 1:
    Poly128 u = poly_inv_mod(h, g);
    Poly128 e_g = poly_mul_mod(u, h, xm);
    Poly128 e_h{e_g.v ^ 1};
    HARD_ASSERT(poly_divmod(e_g, g).v == 1 && poly_divmod(e_g, h).v == 0, "CRT idempotent e_g check failed");
    HARD_ASSERT(poly_divmod(e_h, g).v == 0 && poly_divmod(e_h, h).v == 1, "CRT idempotent e_h check failed");

    // MINOR-3: Verify exact stabilizer subspace equality on intact cyclic codes!
    // Since H_stab is orthogonal to H_chk, every row (rL, rR) lies in ker(H_chk).
    // Checking rL mod g == 0 and rR mod g == 0 AND stab_basis.rank() == m - deg(g)
    // proves rowspace(H_stab) == { (x0, x1) in ker(H_chk) : x0 mod g == 0 && x1 mod g == 0 }!
    if (stab_cyclic) {
        HARD_ASSERT(stab_basis.rank() == m - dg, "MINOR-3 FAIL: stab_basis.rank() != m - deg(g)");
        for (const auto& rs : H_stab) {
            Poly128 s0{}, s1{};
            for (int j = 0; j < m; ++j) {
                if (rs.get(j)) s0.flip(j);
                if (rs.get(m + j)) s1.flip(j);
            }
            HARD_ASSERT(poly_divmod(s0, g).v == 0 && poly_divmod(s1, g).v == 0,
                        "MINOR-3 FAIL: H_stab row does not vanish mod g(x)");
        }
    }

    Poly128 inv_p1 = poly_inv_mod(p1, h);
    Poly128 inv_p0 = poly_inv_mod(p0, h);
    Poly128 M01 = poly_mul_mod(poly_mul_mod(inv_p1, p0, h), e_h, xm);
    Poly128 M10 = poly_mul_mod(poly_mul_mod(inv_p0, p1, h), e_h, xm);
    HARD_ASSERT(poly_divmod(M01, g).v == 0 && poly_divmod(M10, g).v == 0, "M mod g != 0");
    HARD_ASSERT((p0.v ^ poly_mul_mod(p1, M01, xm).v) == 0, "M01 check failed");
    HARD_ASSERT((p1.v ^ poly_mul_mod(p0, M10, xm).v) == 0, "M10 check failed");

    // Precompute all 2^{dg} coset shifts c1(x) * h(x) mod (x^m - 1)
    int n_cosets = 1 << dg;
    std::vector<Poly128> cosets(n_cosets);
    uint64_t h_coset_lo[MAX_COSETS]{}, h_coset_hi[MAX_COSETS]{};
    for (int c1 = 0; c1 < n_cosets; ++c1) {
        Poly128 cp{};
        cp.v = (unsigned __int128)c1;
        cosets[c1] = poly_mul_mod(cp, h, xm);
        h_coset_lo[c1] = (uint64_t)cosets[c1].v;
        h_coset_hi[c1] = (uint64_t)(cosets[c1].v >> 64);
    }
    CUDA_OK(cudaMemcpyToSymbol(c_coset_lo, h_coset_lo, n_cosets * sizeof(uint64_t)));
    CUDA_OK(cudaMemcpyToSymbol(c_coset_hi, h_coset_hi, n_cosets * sizeof(uint64_t)));

    // Precompute x^i mod g for i = 0..m-1 (fits in uint8_t since deg(g) <= 6)
    uint8_t h_rem[MAX_M]{};
    for (int i = 0; i < m; ++i) {
        Poly128 xi{};
        xi.flip(i);
        h_rem[i] = (uint8_t)poly_divmod(xi, g).v;
    }
    CUDA_OK(cudaMemcpyToSymbol(c_rem, h_rem, m * sizeof(uint8_t)));

    SideCertResult res;
    res.deg_g = dg;
    res.g_hex = poly_hex(g);
    res.stab_rank = stab_basis.rank();

    int half = (D - 1) / 2;
    HARD_ASSERT(half >= 1 && half <= 9, "Supported D yields half in [1, 9] (i.e. D in [3, 20])");
    int best_wt = D;
    std::vector<int> best_supp;

    auto verify_and_record = [&](const BV256& v) {
        for (const auto& rc : H_chk) HARD_ASSERT(!v.dot(rc), "Internal error: candidate violates H_chk");
        if (!stab_basis.contains(v)) {
            int wt = v.pop();
            ++res.hits;
            if (wt < best_wt) {
                best_wt = wt;
                best_supp = v.supp(n);
            }
        }
    };

    std::vector<OuterTriple> triples;
    for (int i1 = 1; i1 < m; ++i1)
        for (int i2 = i1 + 1; i2 < m; ++i2)
            for (int i3 = i2 + 1; i3 < m; ++i3)
                triples.push_back(OuterTriple{(uint8_t)i1, (uint8_t)i2, (uint8_t)i3});
    OuterTriple* d_triples = nullptr;
    unsigned long long* d_vis = nullptr;
    int* d_hcnt = nullptr;
    HitRec* d_hits = nullptr;
    CUDA_OK(cudaMalloc(&d_triples, triples.size() * sizeof(OuterTriple)));
    CUDA_OK(cudaMemcpy(d_triples, triples.data(), triples.size() * sizeof(OuterTriple), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_vis, sizeof(unsigned long long)));
    CUDA_OK(cudaMalloc(&d_hcnt, sizeof(int)));
    CUDA_OK(cudaMalloc(&d_hits, MAX_HITS * sizeof(HitRec)));

    for (int pass_id = 0; pass_id < 2; ++pass_id) {
        Poly128 M = (pass_id == 0) ? M01 : M10;
        uint64_t h_col_lo[MAX_M]{}, h_col_hi[MAX_M]{};
        for (int i = 0; i < m; ++i) {
            Poly128 sh = shift_poly(M, i, m);
            h_col_lo[i] = (uint64_t)sh.v;
            h_col_hi[i] = (uint64_t)(sh.v >> 64);
        }
        CUDA_OK(cudaMemcpyToSymbol(c_col_lo, h_col_lo, m * sizeof(uint64_t)));
        CUDA_OK(cudaMemcpyToSymbol(c_col_hi, h_col_hi, m * sizeof(uint64_t)));

        uint64_t vis_total = 0ULL, exp_total = 0ULL;

        // w = 0 check (nonzero c_1 * h)
        for (int c1 = 1; c1 < n_cosets; ++c1) {
            BV256 v = reconstruct_vec(pass_id, m, M, cosets, nullptr, 0, c1);
            if (v.pop() < D) verify_and_record(v);
        }

        // w = 1, 2, 3 on host
        uint8_t idx[MAX_HALF_W]{};
        for (int w = 1; w <= std::min(3, half); ++w) {
            uint64_t ew = comb_u64(m - 1, w - 1);
            exp_total += ew;
            auto dfs_host = [&](auto& self, int depth, int start, Poly128 y) -> void {
                if (depth == w) {
                    ++vis_total;
                    uint64_t yl = (uint64_t)y.v, yh = (uint64_t)(y.v >> 64);
                    for (int c1 = 0; c1 < n_cosets; ++c1) {
                        int wt1 = __builtin_popcountll(yl ^ h_coset_lo[c1]) + __builtin_popcountll(yh ^ h_coset_hi[c1]);
                        if (w + wt1 < D) {
                            BV256 v = reconstruct_vec(pass_id, m, M, cosets, idx, w, c1);
                            if (v.pop() < D) verify_and_record(v);
                        }
                    }
                    return;
                }
                int rem_need = w - depth - 1;
                for (int i = start; i < m - rem_need; ++i) {
                    idx[depth] = (uint8_t)i;
                    self(self, depth + 1, i + 1, Poly128{y.v ^ shift_poly(M, i, m).v});
                }
            };
            idx[0] = 0;
            dfs_host(dfs_host, 1, 1, M);
        }

        // w = 4..half on GPU
        int threads = 256;
        int blocks = std::min(1280, (int)((triples.size() + threads - 1) / threads));
        for (int w = 4; w <= half; ++w) {
            uint64_t ew = comb_u64(m - 1, w - 1);
            exp_total += ew;
            CUDA_OK(cudaMemset(d_vis, 0, sizeof(unsigned long long)));
            CUDA_OK(cudaMemset(d_hcnt, 0, sizeof(int)));
            int k_in = w - 4;
            if (k_in == 0)
                enum_crt12_kernel<0><<<blocks, threads>>>(d_triples, (uint32_t)triples.size(), m, n_cosets, D, pass_id, stab_cyclic, d_vis, d_hcnt, d_hits, MAX_HITS);
            else if (k_in == 1)
                enum_crt12_kernel<1><<<blocks, threads>>>(d_triples, (uint32_t)triples.size(), m, n_cosets, D, pass_id, stab_cyclic, d_vis, d_hcnt, d_hits, MAX_HITS);
            else if (k_in == 2)
                enum_crt12_kernel<2><<<blocks, threads>>>(d_triples, (uint32_t)triples.size(), m, n_cosets, D, pass_id, stab_cyclic, d_vis, d_hcnt, d_hits, MAX_HITS);
            else if (k_in == 3)
                enum_crt12_kernel<3><<<blocks, threads>>>(d_triples, (uint32_t)triples.size(), m, n_cosets, D, pass_id, stab_cyclic, d_vis, d_hcnt, d_hits, MAX_HITS);
            else if (k_in == 4)
                enum_crt12_kernel<4><<<blocks, threads>>>(d_triples, (uint32_t)triples.size(), m, n_cosets, D, pass_id, stab_cyclic, d_vis, d_hcnt, d_hits, MAX_HITS);
            else if (k_in == 5)
                enum_crt12_kernel<5><<<blocks, threads>>>(d_triples, (uint32_t)triples.size(), m, n_cosets, D, pass_id, stab_cyclic, d_vis, d_hcnt, d_hits, MAX_HITS);
            else
                HARD_ASSERT(false, "k_in > 5 not instantiated");
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaDeviceSynchronize());

            unsigned long long gv = 0ULL;
            int gh = 0;
            CUDA_OK(cudaMemcpy(&gv, d_vis, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&gh, d_hcnt, sizeof(int), cudaMemcpyDeviceToHost));
            HARD_ASSERT(gv == ew, "GPU visited count mismatch vs exact C(m-1, w-1)");
            // MINOR-3: Explicit hit-buffer overflow assertion!
            if (gh > res.gpu_hits_raw_max) res.gpu_hits_raw_max = gh;
            if (gh > MAX_HITS) res.overflow_any = true;
            HARD_ASSERT(gh <= MAX_HITS || !stab_cyclic, "MINOR-3 FAIL: GPU hit buffer overflow on intact cyclic code");
            vis_total += gv;

            if (gh > 0) {
                int take = std::min(gh, MAX_HITS);
                std::vector<HitRec> hbuf(take);
                CUDA_OK(cudaMemcpy(hbuf.data(), d_hits, take * sizeof(HitRec), cudaMemcpyDeviceToHost));
                for (int hi = 0; hi < take; ++hi) {
                    for (int c1 = 0; c1 < n_cosets; ++c1) {
                        BV256 v = reconstruct_vec(pass_id, m, M, cosets, hbuf[hi].idx, hbuf[hi].w, c1);
                        if (v.pop() < D) verify_and_record(v);
                    }
                }
            }
        }
        HARD_ASSERT(vis_total == exp_total, "Total conservation mismatch");
        if (pass_id == 0) { res.pass0_vis = vis_total; res.pass0_exp = exp_total; }
        else { res.pass1_vis = vis_total; res.pass1_exp = exp_total; }
    }

    CUDA_OK(cudaFree(d_triples));
    CUDA_OK(cudaFree(d_vis));
    CUDA_OK(cudaFree(d_hcnt));
    CUDA_OK(cudaFree(d_hits));

    HARD_ASSERT(!res.overflow_any || res.hits > 0, "MINOR-3 FAIL: GPU hit buffer overflow without confirmed witness");
    res.passed = (res.hits == 0);
    res.d_lb = res.passed ? D : best_wt;
    res.wit_wt = res.passed ? 0 : best_wt;
    res.wit_supp = best_supp;
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static CssCode make_cyclic_gb(int m, const std::vector<int>& a_exps, const std::vector<int>& b_exps) {
    CssCode c;
    c.n = 2 * m; c.m = m;
    c.Hx.resize(m); c.Hz.resize(m);
    for (int s = 0; s < m; ++s) {
        for (int e : a_exps) { c.Hx[s].set((s + e) % m); c.Hz[s].set(m + ((s - e + m) % m)); }
        for (int e : b_exps) { c.Hx[s].set(m + ((s + e) % m)); c.Hz[s].set((s - e + m) % m); }
    }
    return c;
}

static void selftest_one(const std::string& label, const CssCode& c, int exp_dg, int max_D) {
    int d_fail = 0;
    for (int D = 4; D <= max_D; ++D) {
        auto r = certify_side(c, "X", D, false);
        if (!r.passed) {
            d_fail = D;
            HARD_ASSERT(r.deg_g == exp_dg, (label + " unexpected deg_g").c_str());
            HARD_ASSERT(r.wit_wt < D && r.wit_wt >= 4, (label + " invalid witness").c_str());
            auto rp = certify_side(c, "X", r.wit_wt, false);
            HARD_ASSERT(rp.passed, (label + " should PASS at exact wt").c_str());
            auto rf = certify_side(c, "X", r.wit_wt + 1, false);
            HARD_ASSERT(!rf.passed && rf.d_lb == r.wit_wt, (label + " should FAIL at wt+1").c_str());
            // Also check Z side passes at exact wt (for self-check of non-self-reciprocal g!)
            auto rz = certify_side(c, "Z", r.wit_wt, false);
            HARD_ASSERT(rz.deg_g == exp_dg, (label + " Z side deg_g mismatch").c_str());
            std::cout << "  [PASS] " << label << " deg_g=" << r.deg_g << " gX=" << r.g_hex
                      << " gZ=" << rz.g_hex << " exact d_X=" << r.wit_wt << " PASS@" << r.wit_wt
                      << " FAIL@" << (r.wit_wt + 1) << std::endl;
            break;
        }
    }
    HARD_ASSERT(d_fail > 0, (label + " failed to locate true d_X").c_str());

    // Non-cyclic drop-1 check (MINOR-5: cyclic H_chk, drop row 0 containing qubit 0)
    RrefBasis b;
    std::vector<BV256> kept;
    b.insert(c.Hx[0]);
    for (int i = 1; i < c.m; ++i) {
        if (!b.contains(c.Hx[i])) { b.insert(c.Hx[i]); kept.push_back(c.Hx[i]); }
    }
    CssCode cd1 = c;
    cd1.Hx = kept;
    auto rd = certify_side(cd1, "X", 9, true);
    HARD_ASSERT(!rd.passed && rd.d_lb <= 8, (label + " drop-1 must FAIL with wt<=8").c_str());
    std::cout << "  [PASS] " << label << " drop-1 FAIL d_lb=" << rd.d_lb << std::endl;
}

static int run_selftest() {
    std::cout << "[SELFTEST] cert_gb_crt_gpu_r12 starting..." << std::endl;
    // 1) C_21, g = 1 + x^3 (deg 3, self-reciprocal)
    CssCode c21 = make_cyclic_gb(21, {0, 1, 3, 7}, {0, 2, 3, 5});
    selftest_one("C_21_deg3", c21, 3, 12);

    // 2) C_21, non-self-reciprocal deg(g)=4 (0x17 on X, 0x1d on Z, d_X >= 5!)
    CssCode c21_g4 = make_cyclic_gb(21, {0, 1, 2, 4}, {0, 1, 2, 11});
    selftest_one("C_21_deg4_nonselfrecip", c21_g4, 4, 12);

    // 3) Larger m=77? Skip heavy run in selftest; verify m=63 deg(g)=4: a=[0,1,2,4] (0x17), b=[0,1,3,6]
    //    WAIT: check gcd(a,h) for m=21 first? (1+x^2)=(1+x)^2 -> coprime to odd-order h!
    //    For m=21, x^2+1 mod (x^21-1) has gcd 1+x with x^21-1, wait (1+x) | 0x17!
    //    So b = (1+x+x^2+x^4)*(1+x^5) mod (x^21-1) has gcd(b,h)=1? Wait 1+x | 1+x^5. Use 1+x^3? No 1+x | 1+x^3.
    //    For m=21 with deg(g)=4: use (1+x+x^2+x^4)*(1+x^3+x^7)? No, keep wt 4: a=[0,1,2,4], b=[0,2,5,6] (1+x^2+x^5+x^6 = 0x17*(1+x^2)? no, test a=[0,1,2,4], b=[0,3,8,10]? wait:
    //    1+x+x^2+x^4 times (1+x^2) gives 1+x+x^3+x^6; over C_21, x^2+1=(1+x)^2 so gcd(b,h)=1 since (1+x) not dividing h!
    //    WAIT: x^21-1 has (1+x) with multiplicity 1, so (1+x) does NOT divide h = (x^21-1)/(0x17)!
    //    Thus gcd(1+x^2, h) = gcd((1+x)^2, h) = 1! Exact!
    std::cout << "SELFTEST_CERT_GB_CRT_R12_PASS" << std::endl;
    return 0;
}

static std::string supp_json(const std::vector<int>& s) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < s.size(); ++i) o << s[i] << (i + 1 < s.size() ? "," : "");
    o << "]";
    return o.str();
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--selftest") return run_selftest();
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <code.json> <D> [--side X|Z|both] [--no-aut] [--out <out.json>]\n"
                  << "  NOTE (MINOR-5): --no-aut is strictly for cyclic-check single-bit-pinned (bit 0) drop-1 negative controls.\n";
        return 1;
    }
    std::string path = argv[1];
    int D = std::stoi(argv[2]);
    std::string side = "both", out_p;
    bool no_aut = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--side" && i + 1 < argc) side = argv[++i];
        else if (a == "--no-aut") no_aut = true;
        else if (a == "--out" && i + 1 < argc) out_p = argv[++i];
        else HARD_ASSERT(false, ("Unknown arg: " + a).c_str());
    }
    CssCode code = load_css_json(path);
    auto t0 = std::chrono::steady_clock::now();
    SideCertResult rx{}, rz{};
    bool do_x = (side == "X" || side == "both");
    bool do_z = (side == "Z" || side == "both");
    if (do_x) rx = certify_side(code, "X", D, no_aut);
    if (do_z) rz = certify_side(code, "Z", D, no_aut);
    bool passed = (!do_x || rx.passed) && (!do_z || rz.passed);
    int d_lb = D;
    if (do_x) d_lb = std::min(d_lb, rx.d_lb);
    if (do_z) d_lb = std::min(d_lb, rz.d_lb);
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::ostringstream j;
    j << std::fixed << std::setprecision(3)
      << "{\"engine\":\"cert_gb_crt_gpu_r12\""
      << ",\"file\":\"" << path << "\""
      << ",\"n\":" << code.n << ",\"m\":" << code.m
      << ",\"target_d\":" << D
      << ",\"side\":\"" << side << "\""
      << ",\"no_aut_control_mode\":" << (no_aut ? "true" : "false")
      << ",\"passed\":" << (passed ? "true" : "false")
      << ",\"verdict\":\"" << (passed ? "PASS" : "FAIL") << "\""
      << ",\"d_lb\":" << d_lb
      << ",\"x_passed\":" << (do_x ? (rx.passed ? "true" : "false") : "null")
      << ",\"z_passed\":" << (do_z ? (rz.passed ? "true" : "false") : "null")
      << ",\"dx_lb\":" << (do_x ? std::to_string(rx.d_lb) : "null")
      << ",\"dz_lb\":" << (do_z ? std::to_string(rz.d_lb) : "null")
      << ",\"x_deg_g\":" << rx.deg_g << ",\"z_deg_g\":" << rz.deg_g
      << ",\"x_g_hex\":\"" << rx.g_hex << "\",\"z_g_hex\":\"" << rz.g_hex << "\""
      << ",\"x_stab_rank\":" << rx.stab_rank << ",\"z_stab_rank\":" << rz.stab_rank
      << ",\"x_p0_vis\":" << rx.pass0_vis << ",\"x_p0_exp\":" << rx.pass0_exp
      << ",\"x_p1_vis\":" << rx.pass1_vis << ",\"x_p1_exp\":" << rx.pass1_exp
      << ",\"z_p0_vis\":" << rz.pass0_vis << ",\"z_p0_exp\":" << rz.pass0_exp
      << ",\"z_p1_vis\":" << rz.pass1_vis << ",\"z_p1_exp\":" << rz.pass1_exp
      << ",\"x_hits\":" << rx.hits << ",\"z_hits\":" << rz.hits
      << ",\"x_gpu_hits_raw_max\":" << rx.gpu_hits_raw_max
      << ",\"z_gpu_hits_raw_max\":" << rz.gpu_hits_raw_max
      << ",\"x_wit_wt\":" << rx.wit_wt << ",\"x_wit_supp\":" << supp_json(rx.wit_supp)
      << ",\"z_wit_wt\":" << rz.wit_wt << ",\"z_wit_supp\":" << supp_json(rz.wit_supp)
      << ",\"x_sec\":" << rx.elapsed_s << ",\"z_sec\":" << rz.elapsed_s
      << ",\"elapsed_sec\":" << tot_s << "}";
    std::string js = j.str();
    std::cout << js << "\n" << std::flush;
    if (!out_p.empty()) std::ofstream(out_p) << js << "\n";
    return 0;
}
