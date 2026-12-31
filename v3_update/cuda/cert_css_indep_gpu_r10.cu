// r10/qldpc/cert_css_indep_gpu_r10.cu
// Seat 2D: Strictly Isolated Zero-Shared-Code Turing (sm_75) CUDA Degenerate Binary CSS Certifier
//
// Architectural invariants (strictly independent of Seat 2C / cert_css_gpu_r10.cu):
// 1. Standalone RFC-8259 JSON parser reading n, Hx, Hz, optional aut_perms (and validating
//    optional Lx/Lz if supplied while NEVER using Lx/Lz for logical certification).
// 2. Host F_2 verification: Hx * Hz^T == 0 (mod 2), exact RREF ranks rX, rZ, k = n - rX - rZ.
// 3. Full automorphism BFS closure G (capped at 4096) with explicit host RREF verification that
//    EVERY generator (and inverse) and EVERY pi in G preserves BOTH rs(Hx) AND rs(Hz).
// 4. Reversed orbit order c = t-1 down to 0, pinning q'_c = max(O_c), zeroing union_{j>c} O_j.
// 5. Full 128-bit exact RREF syndromes (Syn128 = {lo, hi}, r_chk <= 128, ZERO truncation).
// 6. Factored half-tables (A = A_L + A_R, B = B_L + B_R) with SplitMix64-sampled full-rank F_2
//    bucket router P_2 : F_2^{r_chk} -> F_2^p (preserving exact raw 128-bit syndromes),
//    3.0 MiB L2-resident 8-way FP32 Sector Hash Table (98,304 x 32B sectors = 786,432 slots,
//    SplitMix64 hash, fp==0 -> 1, linear sector probing on overflow + sub-pass retry so
//    insert_failures == 0), 2D (32 L x 4 R) 128-thread CTA with SMEM tiling & __ldcs() streaming
//    loads, and exact combinatorial conservation assertions on emitted_A and emitted_B.
// 7. Every FP32 hit bucket is exact-resolved across ALL matching (A, B) pairs on full 128-bit
//    Syn128 with strict canonical disjointness last(A) < first(B) (zero A-dedup coset collapse),
//    and verified on HOST via raw H_chk_orig * v == 0 AND !H_stab_rref.reduces_to_zero(v).

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +        \
                                     std::to_string(__LINE__) + ": " +                       \
                                     cudaGetErrorString(err__));                             \
        }                                                                                    \
    } while (0)

namespace indep_css_gpu {

static constexpr int MAX_N = 1024;
static constexpr int MAX_WORDS = MAX_N / 64;
static constexpr int MAX_SYNDROME_BITS = 128;
static constexpr size_t MAX_AUT_GROUP = 4096;

// 3.00 MiB L2-resident 8-way FP32 Sector Hash Table (fits inside T4's 4.0 MiB L2 cache)
static constexpr uint32_t HT_SECTORS = 98304u;              // 98,304 * 32B = 3,145,728 B = 3.0 MiB
static constexpr uint32_t HT_WAYS = 8u;
static constexpr uint32_t HT_SLOTS = HT_SECTORS * HT_WAYS;  // 786,432 uint32_t slots
static constexpr uint32_t MAX_SECTOR_PROBES = 32u;          // up to 256 slots probed on overflow

static constexpr uint32_t PENDING_B_CAP = 1048576u;         // 1M pending B hits per batch
static constexpr uint32_t EXACT_HITS_CAP = 262144u;         // 256K exact 128b pairs per resolve
static constexpr uint32_t CAND_HEAD_BUCKETS = 4096u;        // 16 KB L1/L2 chained table for resolve

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

// ============================================================================
// Fixed-capacity F_2 bit-vector (host, supports n <= 1024)
// ============================================================================
struct BitVec {
    uint64_t w[MAX_WORDS];

    BitVec() noexcept { std::memset(w, 0, sizeof(w)); }

    void clear(int nw = MAX_WORDS) noexcept {
        for (int i = 0; i < nw; ++i) w[i] = 0ULL;
    }

    inline int get(int bit) const noexcept {
        return static_cast<int>((w[bit >> 6] >> (bit & 63)) & 1ULL);
    }

    inline void set1(int bit) noexcept {
        w[bit >> 6] |= (1ULL << (bit & 63));
    }

    inline void xor_with(const BitVec& o, int nw) noexcept {
        for (int i = 0; i < nw; ++i) w[i] ^= o.w[i];
    }

    inline int weight(int nw) const noexcept {
        int s = 0;
        for (int i = 0; i < nw; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }

    inline int dot_mod2(const BitVec& o, int nw) const noexcept {
        uint64_t acc = 0ULL;
        for (int i = 0; i < nw; ++i) acc ^= (w[i] & o.w[i]);
        return __builtin_parityll(acc);
    }

    std::vector<int> support(int n) const {
        std::vector<int> out;
        int nw = (n + 63) >> 6;
        for (int i = 0; i < nw; ++i) {
            uint64_t x = w[i];
            while (x != 0ULL) {
                int b = __builtin_ctzll(x);
                int col = (i << 6) + b;
                if (col < n) out.push_back(col);
                x &= (x - 1ULL);
            }
        }
        return out;
    }
};

// ============================================================================
// Exact 128-bit syndrome (ZERO truncation for r_chk <= 128)
// ============================================================================
struct alignas(16) Syn128 {
    uint64_t lo;
    uint64_t hi;

    __host__ __device__ inline void clear() noexcept {
        lo = 0ULL;
        hi = 0ULL;
    }

    __host__ __device__ inline bool is_zero() const noexcept {
        return (lo | hi) == 0ULL;
    }

    __host__ __device__ inline bool operator==(const Syn128& o) const noexcept {
        return ((lo ^ o.lo) | (hi ^ o.hi)) == 0ULL;
    }
};

// ============================================================================
// SplitMix64 Host/Device Hashing & Half-Tuple Packing
// ============================================================================
static constexpr uint64_t SM_K0 = 0x243f6a8885a308d3ULL;
static constexpr uint64_t SM_K1 = 0x13198a2e03707344ULL;
static constexpr uint64_t SM_K2 = 0xa4093822299f31d0ULL;

__host__ __device__ static constexpr inline uint64_t splitmix64_hd(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static constexpr uint64_t SM_B_ZERO = splitmix64_hd(SM_K1);
static_assert(SM_B_ZERO == splitmix64_hd(0ULL + SM_K1), "SM_B_ZERO exact constexpr check");

__host__ __device__ static inline uint64_t rotl64_hd(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

template <bool NW1>
__host__ __device__ static inline void hash_syn128_splitmix(
    uint64_t lo,
    uint64_t hi,
    uint64_t b_zero_val,
    uint64_t& h1,
    uint64_t& h2
) noexcept {
    uint64_t a = splitmix64_hd(lo ^ SM_K0);
    uint64_t b = NW1 ? b_zero_val : splitmix64_hd(hi + SM_K1);
    h1 = a ^ rotl64_hd(b, 23);
    h2 = splitmix64_hd(b ^ rotl64_hd(a, 19) ^ SM_K2);
}

__host__ __device__ static inline uint32_t map_sector_98304(uint64_t h1) noexcept {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__umul64hi(h1, static_cast<unsigned long long>(HT_SECTORS)));
#else
    return static_cast<uint32_t>((static_cast<__uint128_t>(h1) * HT_SECTORS) >> 64);
#endif
}

__host__ __device__ static inline uint32_t make_nonzero_fp32(uint64_t h2) noexcept {
    uint32_t fp = static_cast<uint32_t>(h2);
    return (fp == 0u) ? 1u : fp;
}

// Pack 0..4 column indices (each 0..1023 in 12 bits) + count in bits 48..51
__host__ __device__ static inline uint64_t pack_half_cols(int k, const int* cols) noexcept {
    uint64_t pk = (static_cast<uint64_t>(k) & 0xFULL) << 48;
    for (int i = 0; i < k; ++i) {
        pk |= (static_cast<uint64_t>(cols[i]) & 0xFFFULL) << (12 * i);
    }
    return pk;
}

__host__ __device__ static inline int unpack_half_cols(uint64_t pk, int* out_cols) noexcept {
    int k = static_cast<int>((pk >> 48) & 0xFULL);
    for (int i = 0; i < k; ++i) {
        out_cols[i] = static_cast<int>((pk >> (12 * i)) & 0xFFFULL);
    }
    return k;
}

// ============================================================================
// Exact Host Gauss-Jordan RREF Basis over F_2
// ============================================================================
struct RrefBasis {
    int n = 0;
    int nw_bits = 0;
    int rank = 0;
    std::vector<BitVec> basis_rows;
    std::vector<int> pivot_cols;
    std::vector<int> pivot_row_of_col;

    void build(int n_cols, const std::vector<BitVec>& input_rows) {
        n = n_cols;
        nw_bits = (n + 63) >> 6;
        pivot_cols.clear();
        pivot_row_of_col.assign(n, -1);

        std::vector<BitVec> work = input_rows;
        int m = static_cast<int>(work.size());
        int r = 0;
        for (int col = 0; col < n && r < m; ++col) {
            int sel = -1;
            for (int i = r; i < m; ++i) {
                if (work[i].get(col)) {
                    sel = i;
                    break;
                }
            }
            if (sel < 0) continue;
            if (sel != r) std::swap(work[r], work[sel]);
            for (int i = 0; i < m; ++i) {
                if (i != r && work[i].get(col)) {
                    work[i].xor_with(work[r], nw_bits);
                }
            }
            pivot_cols.push_back(col);
            pivot_row_of_col[col] = r;
            ++r;
        }
        rank = r;
        work.resize(rank);
        basis_rows = std::move(work);
    }

    // Independent RREF membership test: returns true iff v in rs(H_stab).
    inline bool reduces_to_zero(BitVec v) const noexcept {
        for (int w = 0; w < nw_bits; ++w) {
            while (v.w[w] != 0ULL) {
                int bit = __builtin_ctzll(v.w[w]);
                int col = (w << 6) + bit;
                if (col >= n) return false;
                int pr = pivot_row_of_col[col];
                if (pr < 0) return false;
                const BitVec& brow = basis_rows[pr];
                for (int k = w; k < nw_bits; ++k) {
                    v.w[k] ^= brow.w[k];
                }
            }
        }
        return true;
    }
};

// ============================================================================
// Self-contained RFC-8259 JSON parser
// ============================================================================
struct JVal {
    enum Type { T_NULL, T_BOOL, T_INT, T_DOUBLE, T_STR, T_ARR, T_OBJ } type = T_NULL;
    bool b_val = false;
    int64_t i_val = 0;
    double d_val = 0.0;
    std::string s_val;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
};

class JsonParser {
    const std::string& s_;
    size_t p_ = 0;

    void skip_ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }

    [[noreturn]] void err(const std::string& msg) const {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(p_) + ": " + msg);
    }

    std::string parse_str() {
        if (p_ >= s_.size() || s_[p_] != '"') err("expected '\"'");
        ++p_;
        std::string out;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= s_.size()) err("unterminated escape");
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) err("bad \\u escape");
                        unsigned int cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[p_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else err("bad hex in \\u escape");
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: err("unknown escape char");
                }
            } else {
                out.push_back(c);
            }
        }
        err("unterminated string");
    }

    JVal parse_num() {
        size_t start = p_;
        if (s_[p_] == '-') ++p_;
        if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) err("invalid number");
        while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        bool is_float = false;
        if (p_ < s_.size() && s_[p_] == '.') {
            is_float = true;
            ++p_;
            if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) err("invalid fraction");
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) err("invalid exponent");
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
        }
        std::string tok = s_.substr(start, p_ - start);
        JVal v;
        if (is_float) {
            v.type = JVal::T_DOUBLE;
            v.d_val = std::stod(tok);
        } else {
            v.type = JVal::T_INT;
            v.i_val = std::stoll(tok);
        }
        return v;
    }

    JVal parse_val() {
        skip_ws();
        if (p_ >= s_.size()) err("unexpected EOF");
        char c = s_[p_];
        if (c == '"') {
            JVal v;
            v.type = JVal::T_STR;
            v.s_val = parse_str();
            return v;
        }
        if (c == '[') {
            ++p_;
            JVal v;
            v.type = JVal::T_ARR;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
                return v;
            }
            while (true) {
                v.arr.push_back(parse_val());
                skip_ws();
                if (p_ >= s_.size()) err("unterminated array");
                if (s_[p_] == ']') {
                    ++p_;
                    return v;
                }
                if (s_[p_] != ',') err("expected ',' or ']'");
                ++p_;
            }
        }
        if (c == '{') {
            ++p_;
            JVal v;
            v.type = JVal::T_OBJ;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
                return v;
            }
            while (true) {
                skip_ws();
                std::string key = parse_str();
                skip_ws();
                if (p_ >= s_.size() || s_[p_] != ':') err("expected ':'");
                ++p_;
                v.obj[std::move(key)] = parse_val();
                skip_ws();
                if (p_ >= s_.size()) err("unterminated object");
                if (s_[p_] == '}') {
                    ++p_;
                    return v;
                }
                if (s_[p_] != ',') err("expected ',' or '}'");
                ++p_;
            }
        }
        if (s_.compare(p_, 4, "true") == 0) {
            p_ += 4;
            JVal v;
            v.type = JVal::T_BOOL;
            v.b_val = true;
            return v;
        }
        if (s_.compare(p_, 5, "false") == 0) {
            p_ += 5;
            JVal v;
            v.type = JVal::T_BOOL;
            v.b_val = false;
            return v;
        }
        if (s_.compare(p_, 4, "null") == 0) {
            p_ += 4;
            return JVal{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num();
        err(std::string("unexpected token '") + c + "'");
    }

public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    JVal parse() {
        JVal root = parse_val();
        skip_ws();
        if (p_ != s_.size()) err("trailing characters after JSON root");
        return root;
    }
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// ============================================================================
// CSS Code Input & Full Host Algebraic + Automorphism Validation
// ============================================================================
struct CssCode {
    int n = 0;
    int nw_bits = 0;
    std::vector<BitVec> Hx_orig;
    std::vector<BitVec> Hz_orig;
    std::vector<std::vector<int>> aut_gens;

    bool has_Lx = false;
    bool has_Lz = false;
    std::vector<BitVec> Lx_orig;
    std::vector<BitVec> Lz_orig;
};

struct ValidatedCss {
    int n = 0;
    int nw_bits = 0;
    int rX = 0;
    int rZ = 0;
    int k = 0;
    RrefBasis Hx_rref;
    RrefBasis Hz_rref;

    size_t aut_group_size = 1;
    bool aut_closure_complete = true;
    std::vector<std::vector<int>> orbits;
};

static BitVec permute_bitvec(const BitVec& v, const std::vector<int>& pi, int n) {
    BitVec out;
    int nw = (n + 63) >> 6;
    for (int w = 0; w < nw; ++w) {
        uint64_t x = v.w[w];
        while (x != 0ULL) {
            int b = __builtin_ctzll(x);
            int col = (w << 6) + b;
            if (col < n) out.set1(pi[col]);
            x &= (x - 1ULL);
        }
    }
    return out;
}

static bool verify_perm_preserves_subspaces(
    const std::vector<int>& pi,
    int n,
    const RrefBasis& Hx_rref,
    const RrefBasis& Hz_rref,
    std::string& fail_reason
) {
    for (int r = 0; r < Hx_rref.rank; ++r) {
        BitVec img = permute_bitvec(Hx_rref.basis_rows[r], pi, n);
        if (!Hx_rref.reduces_to_zero(img)) {
            fail_reason = "automorphism permutation fails to preserve rs(Hx) at RREF row " + std::to_string(r);
            return false;
        }
    }
    for (int r = 0; r < Hz_rref.rank; ++r) {
        BitVec img = permute_bitvec(Hz_rref.basis_rows[r], pi, n);
        if (!Hz_rref.reduces_to_zero(img)) {
            fail_reason = "automorphism permutation fails to preserve rs(Hz) at RREF row " + std::to_string(r);
            return false;
        }
    }
    return true;
}

static bool validate_css_code(const CssCode& code, ValidatedCss& out, std::string& err_msg) {
    if (code.n <= 0 || code.n > MAX_N) {
        err_msg = "invalid n=" + std::to_string(code.n) + " (must be in 1.." + std::to_string(MAX_N) + ")";
        return false;
    }
    out.n = code.n;
    out.nw_bits = (code.n + 63) >> 6;

    for (size_t i = 0; i < code.Hx_orig.size(); ++i) {
        for (size_t j = 0; j < code.Hz_orig.size(); ++j) {
            if (code.Hx_orig[i].dot_mod2(code.Hz_orig[j], out.nw_bits) != 0) {
                err_msg = "CSS orthogonality violated: Hx[" + std::to_string(i) +
                          "] * Hz[" + std::to_string(j) + "]^T != 0 (mod 2)";
                return false;
            }
        }
    }

    out.Hx_rref.build(code.n, code.Hx_orig);
    out.Hz_rref.build(code.n, code.Hz_orig);
    out.rX = out.Hx_rref.rank;
    out.rZ = out.Hz_rref.rank;
    out.k = code.n - out.rX - out.rZ;

    if (out.rX > MAX_SYNDROME_BITS || out.rZ > MAX_SYNDROME_BITS) {
        err_msg = "rank exceeds 128-bit exact GPU syndrome capacity (rX=" + std::to_string(out.rX) +
                  ", rZ=" + std::to_string(out.rZ) + ")";
        return false;
    }
    if (out.k <= 0) {
        err_msg = "non-positive logical qubit count k=" + std::to_string(out.k);
        return false;
    }

    if (code.has_Lz) {
        for (size_t i = 0; i < code.Hx_orig.size(); ++i) {
            for (size_t j = 0; j < code.Lz_orig.size(); ++j) {
                if (code.Hx_orig[i].dot_mod2(code.Lz_orig[j], out.nw_bits) != 0) {
                    err_msg = "supplied Lz fails commutation Hx * Lz^T == 0 at Lz row " + std::to_string(j);
                    return false;
                }
            }
        }
        RrefBasis lz_rref;
        lz_rref.build(code.n, code.Lz_orig);
        if (lz_rref.rank != out.k) {
            err_msg = "supplied Lz is rank-deficient: rank(Lz)=" + std::to_string(lz_rref.rank) +
                      " != k=" + std::to_string(out.k);
            return false;
        }
        std::vector<BitVec> stacked = out.Hz_rref.basis_rows;
        stacked.insert(stacked.end(), code.Lz_orig.begin(), code.Lz_orig.end());
        RrefBasis st_rref;
        st_rref.build(code.n, stacked);
        if (st_rref.rank != out.rZ + out.k) {
            err_msg = "supplied Lz intersects rs(Hz): rank([Hz; Lz]) != rZ + k";
            return false;
        }
    }
    if (code.has_Lx) {
        for (size_t i = 0; i < code.Hz_orig.size(); ++i) {
            for (size_t j = 0; j < code.Lx_orig.size(); ++j) {
                if (code.Hz_orig[i].dot_mod2(code.Lx_orig[j], out.nw_bits) != 0) {
                    err_msg = "supplied Lx fails commutation Hz * Lx^T == 0 at Lx row " + std::to_string(j);
                    return false;
                }
            }
        }
        RrefBasis lx_rref;
        lx_rref.build(code.n, code.Lx_orig);
        if (lx_rref.rank != out.k) {
            err_msg = "supplied Lx is rank-deficient: rank(Lx)=" + std::to_string(lx_rref.rank) +
                      " != k=" + std::to_string(out.k);
            return false;
        }
        std::vector<BitVec> stacked = out.Hx_rref.basis_rows;
        stacked.insert(stacked.end(), code.Lx_orig.begin(), code.Lx_orig.end());
        RrefBasis st_rref;
        st_rref.build(code.n, stacked);
        if (st_rref.rank != out.rX + out.k) {
            err_msg = "supplied Lx intersects rs(Hx): rank([Hx; Lx]) != rX + k";
            return false;
        }
    }

    std::vector<std::vector<int>> sym_gens;
    sym_gens.reserve(code.aut_gens.size() * 2);
    for (size_t gi = 0; gi < code.aut_gens.size(); ++gi) {
        const auto& g = code.aut_gens[gi];
        if (static_cast<int>(g.size()) != code.n) {
            err_msg = "aut_perms[" + std::to_string(gi) + "] length != n";
            return false;
        }
        std::vector<int> inv(code.n, -1);
        for (int i = 0; i < code.n; ++i) {
            int img = g[i];
            if (img < 0 || img >= code.n) {
                err_msg = "aut_perms[" + std::to_string(gi) + "] entry out of range";
                return false;
            }
            if (inv[img] != -1) {
                err_msg = "aut_perms[" + std::to_string(gi) + "] is not a bijection";
                return false;
            }
            inv[img] = i;
        }
        std::string reason;
        if (!verify_perm_preserves_subspaces(g, code.n, out.Hx_rref, out.Hz_rref, reason)) {
            err_msg = "aut_perms[" + std::to_string(gi) + "] rejected: " + reason;
            return false;
        }
        if (!verify_perm_preserves_subspaces(inv, code.n, out.Hx_rref, out.Hz_rref, reason)) {
            err_msg = "aut_perms[" + std::to_string(gi) + "]^-1 rejected: " + reason;
            return false;
        }
        sym_gens.push_back(g);
        sym_gens.push_back(std::move(inv));
    }

    struct PermHash {
        size_t operator()(const std::vector<uint16_t>& p) const noexcept {
            uint64_t h = 0x9e3779b97f4a7c15ULL;
            for (uint16_t v : p) h = splitmix64_hd(h ^ static_cast<uint64_t>(v));
            return static_cast<size_t>(h);
        }
    };

    std::unordered_set<std::vector<uint16_t>, PermHash> visited;
    std::vector<std::vector<uint16_t>> group_elems;
    std::vector<uint16_t> id_perm(code.n);
    for (int i = 0; i < code.n; ++i) id_perm[i] = static_cast<uint16_t>(i);
    visited.insert(id_perm);
    group_elems.push_back(id_perm);

    std::vector<int> tmp_perm(code.n);
    std::vector<uint16_t> nxt_perm(code.n);
    for (size_t q_idx = 0; q_idx < group_elems.size() && group_elems.size() < MAX_AUT_GROUP; ++q_idx) {
        for (const auto& g : sym_gens) {
            const auto& cur = group_elems[q_idx];
            for (int i = 0; i < code.n; ++i) {
                int mapped = g[cur[i]];
                tmp_perm[i] = mapped;
                nxt_perm[i] = static_cast<uint16_t>(mapped);
            }
            if (visited.find(nxt_perm) == visited.end()) {
                std::string reason;
                if (!verify_perm_preserves_subspaces(tmp_perm, code.n, out.Hx_rref, out.Hz_rref, reason)) {
                    err_msg = "group closure element rejected: " + reason;
                    return false;
                }
                visited.insert(nxt_perm);
                group_elems.push_back(nxt_perm);
                if (group_elems.size() >= MAX_AUT_GROUP) break;
            }
        }
    }

    bool closed = true;
    for (const auto& cur : group_elems) {
        for (const auto& g : sym_gens) {
            for (int i = 0; i < code.n; ++i) nxt_perm[i] = static_cast<uint16_t>(g[cur[i]]);
            if (visited.find(nxt_perm) == visited.end()) {
                closed = false;
                break;
            }
        }
        if (!closed) break;
    }

    out.aut_group_size = group_elems.size();
    out.aut_closure_complete = closed;

    std::vector<int> seen(code.n, 0);
    out.orbits.clear();
    for (int start = 0; start < code.n; ++start) {
        if (seen[start]) continue;
        std::vector<int> orb;
        orb.push_back(start);
        seen[start] = 1;
        for (size_t qi = 0; qi < orb.size(); ++qi) {
            int u = orb[qi];
            for (const auto& g : sym_gens) {
                int v = g[u];
                if (!seen[v]) {
                    seen[v] = 1;
                    orb.push_back(v);
                }
            }
        }
        std::sort(orb.begin(), orb.end());
        out.orbits.push_back(std::move(orb));
    }

    if (closed) {
        for (const auto& orb : out.orbits) {
            int rep = orb[0];
            std::vector<int> g_orb;
            std::vector<int> mark(code.n, 0);
            for (const auto& pi : group_elems) {
                int v = static_cast<int>(pi[rep]);
                if (!mark[v]) {
                    mark[v] = 1;
                    g_orb.push_back(v);
                }
            }
            std::sort(g_orb.begin(), g_orb.end());
            if (g_orb != orb) {
                err_msg = "internal orbit consistency check failed";
                return false;
            }
        }
    }
    return true;
}

static std::vector<BitVec> parse_binary_matrix(const JVal& jmat, int n, const std::string& label) {
    if (jmat.type != JVal::T_ARR) throw std::runtime_error(label + " must be a JSON array");
    std::vector<BitVec> rows;
    rows.reserve(jmat.arr.size());
    if (jmat.arr.empty()) return rows;

    if (jmat.arr[0].type == JVal::T_STR) {
        for (size_t r = 0; r < jmat.arr.size(); ++r) {
            if (jmat.arr[r].type != JVal::T_STR) throw std::runtime_error(label + " mixed row types");
            BitVec bv;
            int col = 0;
            for (char c : jmat.arr[r].s_val) {
                if (std::isspace(static_cast<unsigned char>(c))) continue;
                if (c != '0' && c != '1') throw std::runtime_error(label + " non-binary char");
                if (col >= n) throw std::runtime_error(label + " row width > n");
                if (c == '1') bv.set1(col);
                ++col;
            }
            if (col != n) throw std::runtime_error(label + " row width != n");
            rows.push_back(bv);
        }
        return rows;
    }

    bool could_be_sparse = (n >= 3);
    bool has_ge_2 = false;
    for (size_t r = 0; r < jmat.arr.size() && could_be_sparse; ++r) {
        const auto& jr = jmat.arr[r];
        if (jr.type != JVal::T_ARR) throw std::runtime_error(label + " row is not an array");
        if (static_cast<int>(jr.arr.size()) >= n) {
            could_be_sparse = false;
            break;
        }
        int64_t prev = -1;
        for (const auto& cell : jr.arr) {
            if (cell.type != JVal::T_INT || cell.i_val <= prev || cell.i_val < 0 || cell.i_val >= n) {
                could_be_sparse = false;
                break;
            }
            if (cell.i_val >= 2) has_ge_2 = true;
            prev = cell.i_val;
        }
    }
    if (could_be_sparse && has_ge_2) {
        for (size_t r = 0; r < jmat.arr.size(); ++r) {
            BitVec bv;
            for (const auto& cell : jmat.arr[r].arr) bv.set1(static_cast<int>(cell.i_val));
            rows.push_back(bv);
        }
        return rows;
    }

    for (size_t r = 0; r < jmat.arr.size(); ++r) {
        const auto& jr = jmat.arr[r];
        if (jr.type != JVal::T_ARR || static_cast<int>(jr.arr.size()) != n) {
            throw std::runtime_error(label + " row " + std::to_string(r) + " length != n");
        }
        BitVec bv;
        for (int c = 0; c < n; ++c) {
            const auto& cell = jr.arr[c];
            if (cell.type != JVal::T_INT || (cell.i_val != 0 && cell.i_val != 1)) {
                throw std::runtime_error(label + " entry is not 0 or 1");
            }
            if (cell.i_val == 1) bv.set1(c);
        }
        rows.push_back(bv);
    }
    return rows;
}

static const JVal* find_first_key(const JVal& obj, std::initializer_list<const char*> keys) {
    if (obj.type != JVal::T_OBJ) return nullptr;
    for (const char* k : keys) {
        auto it = obj.obj.find(k);
        if (it != obj.obj.end() && it->second.type != JVal::T_NULL) return &it->second;
    }
    return nullptr;
}

static CssCode load_css_from_json_str(const std::string& content) {
    JsonParser parser(content);
    JVal root = parser.parse();
    if (root.type != JVal::T_OBJ) throw std::runtime_error("JSON root must be an object");

    const JVal* jHx = find_first_key(root, {"Hx", "H_X", "hx"});
    const JVal* jHz = find_first_key(root, {"Hz", "H_Z", "hz"});
    if (!jHx || !jHz) throw std::runtime_error("JSON must contain both Hx and Hz");

    int n = 0;
    const JVal* jn = find_first_key(root, {"n", "N", "num_qubits"});
    if (jn) {
        if (jn->type != JVal::T_INT) throw std::runtime_error("'n' must be an integer");
        n = static_cast<int>(jn->i_val);
    } else if (!jHx->arr.empty() && jHx->arr[0].type == JVal::T_ARR) {
        n = static_cast<int>(jHx->arr[0].arr.size());
    } else {
        throw std::runtime_error("Missing 'n' in JSON");
    }
    if (n <= 0 || n > MAX_N) throw std::runtime_error("Invalid n=" + std::to_string(n));

    CssCode code;
    code.n = n;
    code.nw_bits = (n + 63) >> 6;
    code.Hx_orig = parse_binary_matrix(*jHx, n, "Hx");
    code.Hz_orig = parse_binary_matrix(*jHz, n, "Hz");

    const JVal* jAut = find_first_key(root, {"aut_perms", "automorphisms", "perms"});
    if (jAut) {
        if (jAut->type != JVal::T_ARR) throw std::runtime_error("aut_perms must be an array");
        for (size_t gi = 0; gi < jAut->arr.size(); ++gi) {
            const auto& jp = jAut->arr[gi];
            if (jp.type != JVal::T_ARR) throw std::runtime_error("aut_perms entry must be an array");
            std::vector<int> perm;
            perm.reserve(jp.arr.size());
            for (const auto& cell : jp.arr) {
                if (cell.type != JVal::T_INT) throw std::runtime_error("aut_perms non-integer entry");
                perm.push_back(static_cast<int>(cell.i_val));
            }
            code.aut_gens.push_back(std::move(perm));
        }
    }

    const JVal* jLz = find_first_key(root, {"Lz", "L_Z", "lz"});
    if (jLz) {
        code.has_Lz = true;
        code.Lz_orig = parse_binary_matrix(*jLz, n, "Lz");
    }
    const JVal* jLx = find_first_key(root, {"Lx", "L_X", "lx"});
    if (jLx) {
        code.has_Lx = true;
        code.Lx_orig = parse_binary_matrix(*jLx, n, "Lx");
    }
    return code;
}

// ============================================================================
// Exact Combinatorics & Host Witness Verification
// ============================================================================
static uint64_t binom_exact(int n, int k) {
    if (k < 0 || k > n) return 0ULL;
    if (k == 0 || k == n) return 1ULL;
    if (k > n - k) k = n - k;
    __uint128_t res = 1;
    for (int i = 1; i <= k; ++i) {
        res = (res * static_cast<uint64_t>(n - k + i)) / static_cast<uint64_t>(i);
        if (res > static_cast<__uint128_t>(UINT64_MAX)) {
            throw std::runtime_error("binomial overflow exceeds uint64_t");
        }
    }
    return static_cast<uint64_t>(res);
}

static bool verify_witness_host(
    const BitVec& v,
    int expected_wt,
    int n,
    const std::vector<BitVec>& H_chk_orig,
    const RrefBasis& H_stab_rref
) {
    int nw = (n + 63) >> 6;
    if (expected_wt <= 0 || v.weight(nw) != expected_wt) return false;
    for (const auto& chk_row : H_chk_orig) {
        if (chk_row.dot_mod2(v, nw) != 0) return false;
    }
    if (H_stab_rref.reduces_to_zero(v)) return false;
    return true;
}

static std::vector<Syn128> build_col_syndromes_128(int n, const RrefBasis& H_chk_rref) {
    if (H_chk_rref.rank > MAX_SYNDROME_BITS) {
        throw std::runtime_error("H_chk_rref.rank > 128");
    }
    std::vector<Syn128> out(n);
    for (int q = 0; q < n; ++q) out[q].clear();
    for (int r = 0; r < H_chk_rref.rank; ++r) {
        const BitVec& row = H_chk_rref.basis_rows[r];
        if (r < 64) {
            uint64_t bit = 1ULL << r;
            for (int q = 0; q < n; ++q) {
                if (row.get(q)) out[q].lo |= bit;
            }
        } else {
            uint64_t bit = 1ULL << (r - 64);
            for (int q = 0; q < n; ++q) {
                if (row.get(q)) out[q].hi |= bit;
            }
        }
    }
    return out;
}

// ============================================================================
// Band 0 (|U| <= 3) & Band 1 (|A| = 3, |B| <= 3) Fast Host Exact Search
// ============================================================================
class HostShortBandSearcher {
public:
    int n;
    int q_pin;
    int m_c;
    const int* cols_c;
    const Syn128* c_syn;
    Syn128 pin_syn;
    const RrefBasis& stab_basis;
    bool nw1;
    bool has_deadline;
    TimePoint deadline;

    uint64_t tick = 0;
    bool timed_out = false;
    bool found_hit = false;
    int hit_wt = 0;
    BitVec hit_vec;

    HostShortBandSearcher(
        int n_,
        int q_pin_,
        const std::vector<int>& cols_c_,
        const std::vector<Syn128>& c_syn_,
        const Syn128& pin_syn_,
        const RrefBasis& stab_basis_,
        bool nw1_,
        bool has_deadline_,
        TimePoint deadline_
    )
        : n(n_),
          q_pin(q_pin_),
          m_c(static_cast<int>(cols_c_.size())),
          cols_c(cols_c_.data()),
          c_syn(c_syn_.data()),
          pin_syn(pin_syn_),
          stab_basis(stab_basis_),
          nw1(nw1_),
          has_deadline(has_deadline_),
          deadline(deadline_) {}

    inline bool check_timeout() noexcept {
        if (!has_deadline) return false;
        if (((++tick) & 0xFFFFULL) == 0ULL && Clock::now() > deadline) {
            timed_out = true;
            return true;
        }
        return timed_out;
    }

    // Direct check for exact subset size w_U in {0, 1, 2, 3} -> wt(v) = 1 + w_U
    bool run_direct_u(int w_U) {
        if (check_timeout()) return false;
        if (w_U == 0) {
            if (pin_syn.is_zero()) {
                BitVec v;
                v.set1(q_pin);
                if (!stab_basis.reduces_to_zero(v)) {
                    found_hit = true;
                    hit_wt = 1;
                    hit_vec = v;
                    return true;
                }
            }
            return false;
        }
        if (w_U > m_c) return false;
        int chosen[8];
        Syn128 zero_s{0ULL, 0ULL};
        return dfs_direct(0, w_U, 0, zero_s, chosen);
    }

    // MITM |A| = 3, |B| in [1 .. w_B_max] (w_B_max <= 3) -> covers |U| in {4, 5, 6}
    bool run_mitm_3_plus_le3(int w_B_max) {
        if (w_B_max < 1) return false;
        int m_A_lim = m_c - 1; // w_B_min = 1
        if (m_A_lim < 3 || m_c < 4) return false;
        w_B_max = std::min(w_B_max, m_c - 3);

        uint64_t n_A = binom_exact(m_A_lim, 3);
        int bbits = 10;
        while (bbits < 20 && (1ULL << bbits) < (n_A >> 2)) ++bbits;
        uint32_t nbuckets = 1u << bbits;
        uint32_t bmask = nbuckets - 1u;

        std::vector<uint32_t> boff(nbuckets + 1, 0u);
        for (int i0 = 0; i0 <= m_A_lim - 3; ++i0) {
            if (check_timeout()) return false;
            Syn128 s0 = c_syn[i0];
            for (int i1 = i0 + 1; i1 <= m_A_lim - 2; ++i1) {
                Syn128 s1{s0.lo ^ c_syn[i1].lo, s0.hi ^ c_syn[i1].hi};
                for (int i2 = i1 + 1; i2 <= m_A_lim - 1; ++i2) {
                    Syn128 s2{s1.lo ^ c_syn[i2].lo, s1.hi ^ c_syn[i2].hi};
                    uint64_t h1, h2;
                    if (nw1) hash_syn128_splitmix<true>(s2.lo, 0ULL, SM_B_ZERO, h1, h2);
                    else hash_syn128_splitmix<false>(s2.lo, s2.hi, SM_B_ZERO, h1, h2);
                    ++boff[static_cast<uint32_t>(h1) & bmask];
                }
            }
        }

        uint32_t tot = 0u;
        for (uint32_t b = 0; b < nbuckets; ++b) {
            uint32_t c = boff[b];
            boff[b] = tot;
            tot += c;
        }
        boff[nbuckets] = tot;

        std::vector<uint32_t> wptr(boff.begin(), boff.begin() + nbuckets);
        std::vector<uint32_t> tags(tot);
        std::vector<uint64_t> packs(tot);

        for (int i0 = 0; i0 <= m_A_lim - 3; ++i0) {
            if (check_timeout()) return false;
            Syn128 s0 = c_syn[i0];
            for (int i1 = i0 + 1; i1 <= m_A_lim - 2; ++i1) {
                Syn128 s1{s0.lo ^ c_syn[i1].lo, s0.hi ^ c_syn[i1].hi};
                for (int i2 = i1 + 1; i2 <= m_A_lim - 1; ++i2) {
                    Syn128 s2{s1.lo ^ c_syn[i2].lo, s1.hi ^ c_syn[i2].hi};
                    uint64_t h1, h2;
                    if (nw1) hash_syn128_splitmix<true>(s2.lo, 0ULL, SM_B_ZERO, h1, h2);
                    else hash_syn128_splitmix<false>(s2.lo, s2.hi, SM_B_ZERO, h1, h2);
                    uint32_t bk = static_cast<uint32_t>(h1) & bmask;
                    uint32_t pos = wptr[bk]++;
                    tags[pos] = static_cast<uint32_t>(h2);
                    int tmp[3] = {i0, i1, i2};
                    packs[pos] = pack_half_cols(3, tmp);
                }
            }
        }

        int chosen_B[4];
        for (int w_B = 1; w_B <= w_B_max; ++w_B) {
            if (dfs_probe_3(0, w_B, 3, pin_syn, chosen_B, bmask, boff, tags, packs)) {
                return true;
            }
            if (timed_out) return false;
        }
        return false;
    }

private:
    bool dfs_direct(int depth, int target_w, int start_idx, const Syn128& cur, int* chosen) {
        if (check_timeout()) return false;
        int max_i = m_c - (target_w - depth);
        if (depth == target_w - 1) {
            for (int i = start_idx; i <= max_i; ++i) {
                Syn128 s{cur.lo ^ c_syn[i].lo, cur.hi ^ c_syn[i].hi};
                if (s == pin_syn) {
                    BitVec v;
                    v.set1(q_pin);
                    for (int d = 0; d < depth; ++d) v.set1(cols_c[chosen[d]]);
                    v.set1(cols_c[i]);
                    if (!stab_basis.reduces_to_zero(v)) {
                        found_hit = true;
                        hit_wt = 1 + target_w;
                        hit_vec = v;
                        return true;
                    }
                }
            }
            return false;
        }
        for (int i = start_idx; i <= max_i; ++i) {
            chosen[depth] = i;
            Syn128 nxt{cur.lo ^ c_syn[i].lo, cur.hi ^ c_syn[i].hi};
            if (dfs_direct(depth + 1, target_w, i + 1, nxt, chosen)) return true;
            if (timed_out) return false;
        }
        return false;
    }

    bool dfs_probe_3(
        int depth,
        int w_B,
        int start_idx,
        const Syn128& cur,
        int* chosen_B,
        uint32_t bmask,
        const std::vector<uint32_t>& boff,
        const std::vector<uint32_t>& tags,
        const std::vector<uint64_t>& packs
    ) {
        if (check_timeout()) return false;
        int max_j = m_c - (w_B - depth);
        if (depth == w_B - 1) {
            for (int j = start_idx; j <= max_j; ++j) {
                chosen_B[depth] = j;
                int first_B = chosen_B[0];
                Syn128 t{cur.lo ^ c_syn[j].lo, cur.hi ^ c_syn[j].hi};
                uint64_t h1, h2;
                if (nw1) hash_syn128_splitmix<true>(t.lo, 0ULL, SM_B_ZERO, h1, h2);
                else hash_syn128_splitmix<false>(t.lo, t.hi, SM_B_ZERO, h1, h2);
                uint32_t bk = static_cast<uint32_t>(h1) & bmask;
                uint32_t ttag = static_cast<uint32_t>(h2);
                for (uint32_t pos = boff[bk]; pos < boff[bk + 1]; ++pos) {
                    if (tags[pos] != ttag) continue;
                    int cols_A[4];
                    unpack_half_cols(packs[pos], cols_A);
                    if (cols_A[2] >= first_B) continue; // strict last(A) < first(B)
                    Syn128 sA{
                        c_syn[cols_A[0]].lo ^ c_syn[cols_A[1]].lo ^ c_syn[cols_A[2]].lo,
                        c_syn[cols_A[0]].hi ^ c_syn[cols_A[1]].hi ^ c_syn[cols_A[2]].hi
                    };
                    if (!(sA == t)) continue;
                    BitVec v;
                    v.set1(q_pin);
                    for (int d = 0; d < 3; ++d) v.set1(cols_c[cols_A[d]]);
                    for (int d = 0; d < w_B; ++d) v.set1(cols_c[chosen_B[d]]);
                    if (!stab_basis.reduces_to_zero(v)) {
                        found_hit = true;
                        hit_wt = 1 + 3 + w_B;
                        hit_vec = v;
                        return true;
                    }
                }
            }
            return false;
        }
        for (int j = start_idx; j <= max_j; ++j) {
            chosen_B[depth] = j;
            Syn128 nxt{cur.lo ^ c_syn[j].lo, cur.hi ^ c_syn[j].hi};
            if (dfs_probe_3(depth + 1, w_B, j + 1, nxt, chosen_B, bmask, boff, tags, packs)) return true;
            if (timed_out) return false;
        }
        return false;
    }
};

// ============================================================================
// SplitMix64-Sampled Full-Rank F_2 Linear Router P_2 : F_2^{r_chk} -> F_2^p
// Guarantees uniform 2^{-p} bucket balance across RREF pivot columns while
// preserving 100% raw unscrambled 128-bit syndromes!
// ============================================================================
struct LinearRouterP2 {
    int p = 0;
    std::array<uint64_t, 24> mask_lo{};
    std::array<uint64_t, 24> mask_hi{};

    void build(int r_chk, int target_p, uint64_t seed) {
        p = std::max(0, std::min(target_p, std::min(r_chk, 20)));
        if (p == 0) return;

        const uint64_t valid_lo = (r_chk >= 64) ? ~0ULL : ((r_chk <= 0) ? 0ULL : ((1ULL << r_chk) - 1ULL));
        const uint64_t valid_hi = (r_chk <= 64) ? 0ULL
            : ((r_chk >= 128) ? ~0ULL : ((1ULL << (r_chk - 64)) - 1ULL));

        // Maintain F_2 echelon basis of accepted parity rows to guarantee rank(P_2) == p
        std::vector<Syn128> echelon;
        std::vector<int> piv_bit;
        echelon.reserve(p);
        piv_bit.reserve(p);

        uint64_t st = seed ^ 0x6a09e667f3bcc908ULL;
        int accepted = 0;
        for (int attempt = 0; attempt < 100000 && accepted < p; ++attempt) {
            st = splitmix64_hd(st);
            uint64_t rlo = st & valid_lo;
            st = splitmix64_hd(st);
            uint64_t rhi = st & valid_hi;
            Syn128 cand{rlo, rhi};

            // Reduce against current echelon basis
            Syn128 rem = cand;
            for (size_t i = 0; i < echelon.size(); ++i) {
                int pb = piv_bit[i];
                bool bit_set = (pb < 64) ? (((rem.lo >> pb) & 1ULL) != 0ULL)
                                         : (((rem.hi >> (pb - 64)) & 1ULL) != 0ULL);
                if (bit_set) {
                    rem.lo ^= echelon[i].lo;
                    rem.hi ^= echelon[i].hi;
                }
            }
            if (rem.is_zero()) continue; // linearly dependent -> reject!

            int new_piv = (rem.lo != 0ULL) ? __builtin_ctzll(rem.lo) : (64 + __builtin_ctzll(rem.hi));
            echelon.push_back(rem);
            piv_bit.push_back(new_piv);
            mask_lo[accepted] = cand.lo;
            mask_hi[accepted] = cand.hi;
            ++accepted;
        }
        if (accepted != p) {
            throw std::runtime_error("LinearRouterP2 failed to sample full-rank p x r_chk matrix");
        }
    }

    uint32_t eval(const Syn128& s) const noexcept {
        uint32_t out = 0u;
        for (int b = 0; b < p; ++b) {
            uint64_t acc = (s.lo & mask_lo[b]) ^ (s.hi & mask_hi[b]);
            out |= (static_cast<uint32_t>(__builtin_parityll(acc)) << b);
        }
        return out;
    }
};

// ============================================================================
// Host Half-Table Builder (SoA, CSR-bucketed by P_2, per-bucket sorted)
// ============================================================================
struct HalfTableHost {
    uint32_t num_buckets = 1u;
    uint32_t total = 0u;
    std::vector<uint32_t> off;     // size num_buckets + 1
    std::vector<Syn128> syn;       // size total
    std::vector<uint16_t> bound;   // L: last_col; R: (len_R << 12) | first_col (0x0FFF for empty)
    std::vector<uint64_t> packed;  // pack_half_cols(k, cols)
};

static void build_half_table_host(
    int col_beg,
    int col_end_incl,
    int w_min,
    int w_max,
    bool is_left,
    int p_bits,
    const std::vector<Syn128>& c_syn,
    const std::vector<uint32_t>& col_pref,
    uint64_t expected_exact_total,
    HalfTableHost& out
) {
    uint32_t nbuckets = 1u << p_bits;
    out.num_buckets = nbuckets;
    out.off.assign(nbuckets + 1, 0u);

    auto count_dfs = [&](auto& self, int depth, int target_w, int start_i, uint32_t cur_pref) -> void {
        if (target_w == 0) {
            ++out.off[0];
            return;
        }
        int max_i = col_end_incl - (target_w - 1 - depth);
        if (depth == target_w - 1) {
            for (int i = start_i; i <= max_i; ++i) {
                ++out.off[cur_pref ^ col_pref[i]];
            }
            return;
        }
        for (int i = start_i; i <= max_i; ++i) {
            self(self, depth + 1, target_w, i + 1, cur_pref ^ col_pref[i]);
        }
    };

    for (int w = w_min; w <= w_max; ++w) {
        if (w == 0) {
            count_dfs(count_dfs, 0, 0, col_beg, 0u);
        } else if (col_end_incl - col_beg + 1 >= w) {
            count_dfs(count_dfs, 0, w, col_beg, 0u);
        }
    }

    uint64_t tot64 = 0ULL;
    for (uint32_t b = 0; b < nbuckets; ++b) {
        uint32_t c = out.off[b];
        out.off[b] = static_cast<uint32_t>(tot64);
        tot64 += c;
    }
    if (tot64 != expected_exact_total || tot64 > UINT32_MAX) {
        throw std::runtime_error("HalfTableHost count conservation mismatch: got " +
                                 std::to_string(tot64) + " != expected " +
                                 std::to_string(expected_exact_total));
    }
    out.total = static_cast<uint32_t>(tot64);
    out.off[nbuckets] = out.total;

    struct TempItem {
        Syn128 s;
        uint64_t pk;
        uint16_t bnd;
    };
    std::vector<TempItem> items(out.total);
    std::vector<uint32_t> wptr(out.off.begin(), out.off.begin() + nbuckets);
    int chosen[8];

    auto fill_dfs = [&](auto& self, int depth, int target_w, int start_i,
                        Syn128 cur_s, uint32_t cur_pref) -> void {
        if (target_w == 0) {
            uint32_t pos = wptr[0]++;
            items[pos].s = Syn128{0ULL, 0ULL};
            items[pos].pk = pack_half_cols(0, chosen);
            items[pos].bnd = 0x0FFFu; // len_R = 0, first_R = +inf (4095)
            return;
        }
        int max_i = col_end_incl - (target_w - 1 - depth);
        if (depth == target_w - 1) {
            for (int i = start_i; i <= max_i; ++i) {
                chosen[depth] = i;
                uint32_t bk = cur_pref ^ col_pref[i];
                uint32_t pos = wptr[bk]++;
                items[pos].s = Syn128{cur_s.lo ^ c_syn[i].lo, cur_s.hi ^ c_syn[i].hi};
                items[pos].pk = pack_half_cols(target_w, chosen);
                if (is_left) {
                    items[pos].bnd = static_cast<uint16_t>(i); // last_L
                } else {
                    uint16_t first_r = static_cast<uint16_t>(chosen[0]);
                    items[pos].bnd = static_cast<uint16_t>((static_cast<uint16_t>(target_w) << 12) | first_r);
                }
            }
            return;
        }
        for (int i = start_i; i <= max_i; ++i) {
            chosen[depth] = i;
            Syn128 ns{cur_s.lo ^ c_syn[i].lo, cur_s.hi ^ c_syn[i].hi};
            self(self, depth + 1, target_w, i + 1, ns, cur_pref ^ col_pref[i]);
        }
    };

    for (int w = w_min; w <= w_max; ++w) {
        if (w == 0) {
            fill_dfs(fill_dfs, 0, 0, col_beg, Syn128{0ULL, 0ULL}, 0u);
        } else if (col_end_incl - col_beg + 1 >= w) {
            fill_dfs(fill_dfs, 0, w, col_beg, Syn128{0ULL, 0ULL}, 0u);
        }
    }

    // Sort each bucket: L by last_L ASCENDING; R by first_R DESCENDING
    for (uint32_t b = 0; b < nbuckets; ++b) {
        uint32_t beg = out.off[b];
        uint32_t end = out.off[b + 1];
        if (end - beg > 1u) {
            if (is_left) {
                std::sort(items.begin() + beg, items.begin() + end,
                          [](const TempItem& x, const TempItem& y) { return x.bnd < y.bnd; });
            } else {
                std::sort(items.begin() + beg, items.begin() + end,
                          [](const TempItem& x, const TempItem& y) {
                              return (x.bnd & 0x0FFFu) > (y.bnd & 0x0FFFu);
                          });
            }
        }
    }

    out.syn.resize(out.total);
    out.bound.resize(out.total);
    out.packed.resize(out.total);
    for (uint32_t idx = 0; idx < out.total; ++idx) {
        out.syn[idx] = items[idx].s;
        out.bound[idx] = items[idx].bnd;
        out.packed[idx] = items[idx].pk;
    }
}

// ============================================================================
// Turing sm_75 Device Structures & 3.0 MiB 8-Way FP32 Sector HT Kernels
// ============================================================================
struct alignas(16) PendingB {
    uint64_t target_lo;
    uint64_t target_hi;
    uint64_t pack_BL;
    uint64_t pack_BR;
    uint32_t bk;
    uint16_t first_B;
    uint16_t w_B;
};

struct alignas(16) ExactHitPair {
    uint64_t pack_AL;
    uint64_t pack_AR;
    uint64_t pack_BL;
    uint64_t pack_BR;
};

__device__ static inline Syn128 ldcs_syn128(const Syn128* ptr) noexcept {
    uint4 q = __ldcs(reinterpret_cast<const uint4*>(ptr));
    Syn128 s;
    s.lo = static_cast<uint64_t>(q.x) | (static_cast<uint64_t>(q.y) << 32);
    s.hi = static_cast<uint64_t>(q.z) | (static_cast<uint64_t>(q.w) << 32);
    return s;
}

__device__ static inline void insert_fp32_sector_ht(
    uint32_t* __restrict__ d_ht,
    uint32_t home_sec,
    uint32_t fp32,
    unsigned int* __restrict__ d_ovf_fail
) noexcept {
    uint32_t cur_sec = home_sec;
    for (uint32_t step = 0u; step < MAX_SECTOR_PROBES; ++step) {
        uint32_t base = cur_sec << 3;
        for (uint32_t k = 0u; k < HT_WAYS; ++k) {
            uint32_t slot = base + k;
            uint32_t cur = d_ht[slot];
            if (cur == fp32) return;
            if (cur == 0u) {
                uint32_t prev = atomicCAS(reinterpret_cast<unsigned int*>(&d_ht[slot]), 0u, fp32);
                if (prev == 0u || prev == fp32) return;
            }
        }
        cur_sec += 1u;
        if (cur_sec == HT_SECTORS) cur_sec = 0u;
    }
    atomicAdd(d_ovf_fail, 1u);
}

__device__ static inline bool probe_fp32_sector_ht(
    const uint32_t* __restrict__ d_ht,
    uint32_t home_sec,
    uint32_t fp32
) noexcept {
    const uint4* ht4 = reinterpret_cast<const uint4*>(d_ht);
    uint32_t cur_sec = home_sec;
    for (uint32_t step = 0u; step < MAX_SECTOR_PROBES; ++step) {
        uint4 v0 = __ldg(&ht4[(cur_sec << 1) + 0u]);
        uint4 v1 = __ldg(&ht4[(cur_sec << 1) + 1u]);
        if (v0.x == fp32 || v0.y == fp32 || v0.z == fp32 || v0.w == fp32 ||
            v1.x == fp32 || v1.y == fp32 || v1.z == fp32 || v1.w == fp32) {
            return true;
        }
        if (v0.x == 0u || v0.y == 0u || v0.z == 0u || v0.w == 0u ||
            v1.x == 0u || v1.y == 0u || v1.z == 0u || v1.w == 0u) {
            return false;
        }
        cur_sec += 1u;
        if (cur_sec == HT_SECTORS) cur_sec = 0u;
    }
    return false;
}

// ----------------------------------------------------------------------------
// Kernel 1: Build 3.0 MiB L2 8-way FP32 Sector HT for target bucket bk
// Block geometry: dim3(32, 4, 1) = 128 threads (2D 32 L x 4 R)
// ----------------------------------------------------------------------------
template <bool NW1>
__global__ void __launch_bounds__(128) build_A_fp32_l2_kernel(
    uint32_t target_bk,
    uint32_t num_pref_buckets,
    const uint32_t* __restrict__ d_AL_off,
    const Syn128* __restrict__ d_AL_syn,
    const uint16_t* __restrict__ d_AL_bound,
    const uint32_t* __restrict__ d_AR_off,
    const Syn128* __restrict__ d_AR_syn,
    const uint16_t* __restrict__ d_AR_bound,
    uint32_t* __restrict__ d_ht_fp32,
    unsigned int* __restrict__ d_ovf_fail,
    unsigned long long* __restrict__ d_emitted_A,
    uint32_t sub_mask,
    uint32_t sub_id
) {
    __shared__ Syn128 s_L_syn[32];
    __shared__ uint16_t s_L_bnd[32];
    __shared__ Syn128 s_R_syn[32];
    __shared__ uint16_t s_R_bnd[32];
    __shared__ unsigned long long s_red[128];

    const uint32_t tx = threadIdx.x; // 0..31 (L)
    const uint32_t ty = threadIdx.y; // 0..3  (R)
    const uint32_t tid = (ty << 5) | tx;
    unsigned long long local_emitted = 0ULL;

    for (uint32_t p_L = blockIdx.x; p_L < num_pref_buckets; p_L += gridDim.x) {
        const uint32_t p_R = target_bk ^ p_L;
        const uint32_t l_beg = d_AL_off[p_L];
        const uint32_t l_end = d_AL_off[p_L + 1u];
        const uint32_t r_beg = d_AR_off[p_R];
        const uint32_t r_end = d_AR_off[p_R + 1u];
        if (l_beg >= l_end || r_beg >= r_end) continue;

        // Scalar monotonic prune before SMEM load: min(last_AL) >= max(first_AR)
        if (d_AL_bound[l_beg] >= (d_AR_bound[r_beg] & 0x0FFFu)) continue;

        for (uint32_t l_tile = l_beg; l_tile < l_end; l_tile += 32u) {
            const uint32_t l_cnt = ((l_end - l_tile) < 32u) ? (l_end - l_tile) : 32u;
            if (tid < l_cnt) {
                s_L_syn[tid] = ldcs_syn128(&d_AL_syn[l_tile + tid]);
                s_L_bnd[tid] = __ldcs(&d_AL_bound[l_tile + tid]);
            }
            __syncthreads();

            const uint16_t tile_min_last_L = s_L_bnd[0];

            for (uint32_t r_tile = r_beg; r_tile < r_end; r_tile += 32u) {
                const uint32_t r_cnt = ((r_end - r_tile) < 32u) ? (r_end - r_tile) : 32u;
                if (tid < r_cnt) {
                    s_R_syn[tid] = ldcs_syn128(&d_AR_syn[r_tile + tid]);
                    s_R_bnd[tid] = __ldcs(&d_AR_bound[r_tile + tid]) & 0x0FFFu;
                }
                __syncthreads();

                // Sorted tile early exit: all remaining R tiles have first_R <= s_R_bnd[0]
                if (tile_min_last_L >= s_R_bnd[0]) {
                    __syncthreads();
                    break;
                }

                if (tx < l_cnt) {
                    const Syn128 l_syn = s_L_syn[tx];
                    const uint16_t last_L = s_L_bnd[tx];
                    for (uint32_t sub = ty; sub < r_cnt; sub += 4u) {
                        const uint16_t first_R = s_R_bnd[sub];
                        if (last_L < first_R) {
                            if (sub_id == 0u) ++local_emitted;
                            const uint64_t lo = l_syn.lo ^ s_R_syn[sub].lo;
                            const uint64_t hi = NW1 ? 0ULL : (l_syn.hi ^ s_R_syn[sub].hi);
                            uint64_t h1, h2;
                            hash_syn128_splitmix<NW1>(lo, hi, SM_B_ZERO, h1, h2);
                            if ((static_cast<uint32_t>(h2 >> 32) & sub_mask) == sub_id) {
                                uint32_t sec = map_sector_98304(h1);
                                uint32_t fp = make_nonzero_fp32(h2);
                                insert_fp32_sector_ht(d_ht_fp32, sec, fp, d_ovf_fail);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    s_red[tid] = local_emitted;
    __syncthreads();
    for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_red[0] != 0ULL) {
        atomicAdd(d_emitted_A, s_red[0]);
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Probe 3.0 MiB L2 8-way FP32 Sector HT for target bucket bk
// Shifted collision: pref(B_L) ^ pref(B_R) == bk ^ pin_pref,
//                    target_syn = syn(B_L) ^ syn(B_R) ^ pin_syn
// ----------------------------------------------------------------------------
template <bool NW1>
__global__ void __launch_bounds__(128) probe_B_fp32_l2_kernel(
    uint32_t target_bk,
    uint32_t shifted_bk, // target_bk ^ pin_pref
    uint32_t num_pref_buckets,
    Syn128 pin_syn,
    int base_w_no_BR,   // 1 + b + b_BL
    int max_allowed_wt,  // best_wt - 1
    const uint32_t* __restrict__ d_BL_off,
    const Syn128* __restrict__ d_BL_syn,
    const uint16_t* __restrict__ d_BL_bound,
    const uint64_t* __restrict__ d_BL_packed,
    const uint32_t* __restrict__ d_BR_off,
    const Syn128* __restrict__ d_BR_syn,
    const uint16_t* __restrict__ d_BR_bound,
    const uint64_t* __restrict__ d_BR_packed,
    const uint32_t* __restrict__ d_ht_fp32,
    PendingB* __restrict__ d_pending_B,
    unsigned int* __restrict__ d_pending_cnt,
    unsigned long long* __restrict__ d_emitted_B,
    uint32_t sub_mask,
    uint32_t sub_id
) {
    __shared__ Syn128 s_L_syn[32];
    __shared__ uint16_t s_L_bnd[32];
    __shared__ Syn128 s_R_syn[32];
    __shared__ uint16_t s_R_raw[32];
    __shared__ unsigned long long s_red[128];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = (ty << 5) | tx;
    unsigned long long local_emitted = 0ULL;

    for (uint32_t p_L = blockIdx.x; p_L < num_pref_buckets; p_L += gridDim.x) {
        const uint32_t p_R = shifted_bk ^ p_L;
        const uint32_t l_beg = d_BL_off[p_L];
        const uint32_t l_end = d_BL_off[p_L + 1u];
        const uint32_t r_beg = d_BR_off[p_R];
        const uint32_t r_end = d_BR_off[p_R + 1u];
        if (l_beg >= l_end || r_beg >= r_end) continue;

        if (d_BL_bound[l_beg] >= (d_BR_bound[r_beg] & 0x0FFFu)) continue;

        for (uint32_t l_tile = l_beg; l_tile < l_end; l_tile += 32u) {
            const uint32_t l_cnt = ((l_end - l_tile) < 32u) ? (l_end - l_tile) : 32u;
            if (tid < l_cnt) {
                s_L_syn[tid] = ldcs_syn128(&d_BL_syn[l_tile + tid]);
                s_L_bnd[tid] = __ldcs(&d_BL_bound[l_tile + tid]);
            }
            __syncthreads();

            const uint16_t tile_min_last_L = s_L_bnd[0];

            for (uint32_t r_tile = r_beg; r_tile < r_end; r_tile += 32u) {
                const uint32_t r_cnt = ((r_end - r_tile) < 32u) ? (r_end - r_tile) : 32u;
                if (tid < r_cnt) {
                    s_R_syn[tid] = ldcs_syn128(&d_BR_syn[r_tile + tid]);
                    s_R_raw[tid] = __ldcs(&d_BR_bound[r_tile + tid]);
                }
                __syncthreads();

                if (tile_min_last_L >= (s_R_raw[0] & 0x0FFFu)) {
                    __syncthreads();
                    break;
                }

                if (tx < l_cnt) {
                    const Syn128 l_syn_shifted{
                        s_L_syn[tx].lo ^ pin_syn.lo,
                        NW1 ? 0ULL : (s_L_syn[tx].hi ^ pin_syn.hi)
                    };
                    const uint16_t last_L = s_L_bnd[tx];

                    for (uint32_t sub = ty; sub < r_cnt; sub += 4u) {
                        const uint16_t raw_r = s_R_raw[sub];
                        const uint16_t first_R = raw_r & 0x0FFFu;
                        if (last_L < first_R) {
                            if (sub_id == 0u) ++local_emitted;
                            const int len_R = static_cast<int>(raw_r >> 12);
                            if (base_w_no_BR + len_R > max_allowed_wt) continue;

                            const uint64_t t_lo = l_syn_shifted.lo ^ s_R_syn[sub].lo;
                            const uint64_t t_hi = NW1 ? 0ULL : (l_syn_shifted.hi ^ s_R_syn[sub].hi);
                            uint64_t h1, h2;
                            hash_syn128_splitmix<NW1>(t_lo, t_hi, SM_B_ZERO, h1, h2);
                            if ((static_cast<uint32_t>(h2 >> 32) & sub_mask) != sub_id) continue;

                            uint32_t sec = map_sector_98304(h1);
                            uint32_t fp = make_nonzero_fp32(h2);
                            if (probe_fp32_sector_ht(d_ht_fp32, sec, fp)) {
                                unsigned int out_idx = atomicAdd(d_pending_cnt, 1u);
                                if (out_idx < PENDING_B_CAP) {
                                    uint64_t pk_BL = d_BL_packed[l_tile + tx];
                                    uint64_t pk_BR = d_BR_packed[r_tile + sub];
                                    PendingB pb;
                                    pb.target_lo = t_lo;
                                    pb.target_hi = t_hi;
                                    pb.pack_BL = pk_BL;
                                    pb.pack_BR = pk_BR;
                                    pb.bk = target_bk;
                                    pb.first_B = static_cast<uint16_t>(pk_BL & 0xFFFULL);
                                    pb.w_B = static_cast<uint16_t>(((pk_BL >> 48) & 0xFULL) + len_R);
                                    d_pending_B[out_idx] = pb;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    s_red[tid] = local_emitted;
    __syncthreads();
    for (uint32_t stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_red[0] != 0ULL) {
        atomicAdd(d_emitted_B, s_red[0]);
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: Exact 128-bit (A, B) Resolution for a Triggered Bucket bk
// Visits ALL A = A_L + A_R in bucket bk (ZERO A-dedup coset collapse!),
// matches against chained PendingB hash table on full 128-bit Syn128 +
// strict canonical disjointness last(A) < first(B).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) resolve_exact_AB_kernel(
    uint32_t target_bk,
    uint32_t num_pref_buckets,
    const uint32_t* __restrict__ d_AL_off,
    const Syn128* __restrict__ d_AL_syn,
    const uint16_t* __restrict__ d_AL_bound,
    const uint64_t* __restrict__ d_AL_packed,
    const uint32_t* __restrict__ d_AR_off,
    const Syn128* __restrict__ d_AR_syn,
    const uint16_t* __restrict__ d_AR_bound,
    const uint64_t* __restrict__ d_AR_packed,
    const int* __restrict__ d_cand_head,     // size CAND_HEAD_BUCKETS (4096), -1 if empty
    const int* __restrict__ d_cand_next,     // size K_bk
    const PendingB* __restrict__ d_cand_arr, // size K_bk
    ExactHitPair* __restrict__ d_exact_hits,
    unsigned int* __restrict__ d_exact_cnt
) {
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;

    for (uint32_t p_L = blockIdx.x; p_L < num_pref_buckets; p_L += gridDim.x) {
        const uint32_t p_R = target_bk ^ p_L;
        const uint32_t l_beg = d_AL_off[p_L];
        const uint32_t l_end = d_AL_off[p_L + 1u];
        const uint32_t r_beg = d_AR_off[p_R];
        const uint32_t r_end = d_AR_off[p_R + 1u];
        if (l_beg >= l_end || r_beg >= r_end) continue;
        if (d_AL_bound[l_beg] >= (d_AR_bound[r_beg] & 0x0FFFu)) continue;

        for (uint32_t li = l_beg + tx; li < l_end; li += 32u) {
            const Syn128 l_syn = d_AL_syn[li];
            const uint16_t last_L = d_AL_bound[li];
            for (uint32_t ri = r_beg + ty; ri < r_end; ri += 4u) {
                const uint16_t first_R = d_AR_bound[ri] & 0x0FFFu;
                if (last_L >= first_R) continue;

                const uint64_t a_lo = l_syn.lo ^ d_AR_syn[ri].lo;
                const uint64_t a_hi = l_syn.hi ^ d_AR_syn[ri].hi;
                uint64_t h1, h2;
                hash_syn128_splitmix<false>(a_lo, a_hi, SM_B_ZERO, h1, h2);
                const uint32_t hslot = static_cast<uint32_t>(h1) & (CAND_HEAD_BUCKETS - 1u);

                int cidx = d_cand_head[hslot];
                if (cidx < 0) continue;

                const uint64_t pk_AL = d_AL_packed[li];
                const uint64_t pk_AR = d_AR_packed[ri];
                const int k_AR = static_cast<int>((pk_AR >> 48) & 0xFULL);
                const uint16_t last_A = (k_AR > 0)
                    ? static_cast<uint16_t>((pk_AR >> (12 * (k_AR - 1))) & 0xFFFULL)
                    : last_L;

                while (cidx >= 0) {
                    const PendingB& cb = d_cand_arr[cidx];
                    if (cb.target_lo == a_lo && cb.target_hi == a_hi && last_A < cb.first_B) {
                        unsigned int pos = atomicAdd(d_exact_cnt, 1u);
                        if (pos < EXACT_HITS_CAP) {
                            ExactHitPair hp;
                            hp.pack_AL = pk_AL;
                            hp.pack_AR = pk_AR;
                            hp.pack_BL = cb.pack_BL;
                            hp.pack_BR = cb.pack_BR;
                            d_exact_hits[pos] = hp;
                        }
                    }
                    cidx = d_cand_next[cidx];
                }
            }
        }
    }
}

// ============================================================================
// RAII Device Buffer & Persistent GPU Workspace
// ============================================================================
template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    DevBuf() = default;
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void ensure(size_t n) {
        if (n <= cap) return;
        if (ptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
            cap = 0;
        }
        size_t alloc_n = std::max<size_t>(n, 16);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), alloc_n * sizeof(T)));
        cap = alloc_n;
    }

    void upload(const std::vector<T>& v) {
        ensure(v.size());
        if (!v.empty()) {
            CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void zero_async(size_t n) {
        ensure(n);
        if (n > 0) {
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, n * sizeof(T)));
        }
    }
};

struct DevHalfTable {
    DevBuf<uint32_t> off;
    DevBuf<Syn128> syn;
    DevBuf<uint16_t> bound;
    DevBuf<uint64_t> packed;

    void upload(const HalfTableHost& h) {
        off.upload(h.off);
        syn.upload(h.syn);
        bound.upload(h.bound);
        packed.upload(h.packed);
    }
};

struct GpuWorkspace {
    DevBuf<uint32_t> d_ht_fp32;
    DevBuf<unsigned int> d_ovf_fail;
    DevBuf<unsigned long long> d_emitted_A;
    DevBuf<unsigned long long> d_emitted_B;
    DevBuf<PendingB> d_pending_B;
    DevBuf<unsigned int> d_pending_cnt;

    DevBuf<int> d_cand_head;
    DevBuf<int> d_cand_next;
    DevBuf<PendingB> d_cand_arr;
    DevBuf<ExactHitPair> d_exact_hits;
    DevBuf<unsigned int> d_exact_cnt;

    DevHalfTable d_AL, d_AR, d_BL, d_BR;

    void init_fixed() {
        d_ht_fp32.ensure(HT_SLOTS);
        d_ovf_fail.ensure(1);
        d_emitted_A.ensure(1);
        d_emitted_B.ensure(1);
        d_pending_B.ensure(PENDING_B_CAP);
        d_pending_cnt.ensure(1);
        d_cand_head.ensure(CAND_HEAD_BUCKETS);
        d_exact_hits.ensure(EXACT_HITS_CAP);
        d_exact_cnt.ensure(1);
    }
};

// ============================================================================
// Factored Half-Table GPU Band Runner (Exact Conservation + Overflow Recovery)
// ============================================================================
static void run_gpu_factored_band(
    GpuWorkspace& ws,
    int n,
    int q_pin,
    const std::vector<int>& cols_c,
    const std::vector<Syn128>& c_syn,
    const Syn128& pin_syn,
    int r_chk,
    const std::vector<BitVec>& H_chk_orig,
    const RrefBasis& H_stab_rref,
    int b_AL,
    int b_AR,
    int b_BL,
    int w_R_min,
    int w_R_max,
    int& best_wt,
    bool& found_any,
    BitVec& best_vec,
    bool stop_first_any,
    bool has_deadline,
    TimePoint deadline,
    bool& timed_out,
    uint64_t& sum_emitted_A,
    uint64_t& sum_emitted_B
) {
    const int m_c = static_cast<int>(cols_c.size());
    const int b = b_AL + b_AR;
    const int w_B_min = b_BL + w_R_min;
    if (m_c < b + w_B_min) return;

    int eff_w_R_max = std::min(w_R_max, m_c - b - b_BL);
    if (!stop_first_any) {
        eff_w_R_max = std::min(eff_w_R_max, (best_wt - 1) - 1 - b - b_BL);
    }
    if (eff_w_R_max < w_R_min) return;

    const int w_B_max = b_BL + eff_w_R_max;
    const int m_A_lim = m_c - w_B_min;
    const int m_B_pool = m_c - b;

    const uint64_t exp_AL = binom_exact(m_A_lim - b_AR, b_AL);
    const uint64_t exp_AR = binom_exact(m_A_lim - b_AL, b_AR);
    const uint64_t exp_A_total = binom_exact(m_A_lim, b);

    const uint64_t exp_BL = binom_exact(m_B_pool - w_R_min, b_BL);
    uint64_t exp_BR = (w_R_min == 0) ? 1ULL : 0ULL;
    for (int wr = std::max(1, w_R_min); wr <= eff_w_R_max; ++wr) {
        exp_BR += binom_exact(m_B_pool - b_BL, wr);
    }
    uint64_t exp_B_total = 0ULL;
    for (int wb = w_B_min; wb <= w_B_max; ++wb) {
        exp_B_total += binom_exact(m_B_pool, wb);
    }
    if (exp_A_total == 0ULL || exp_B_total == 0ULL) return;

    // Target load <= 65% of 786,432 slots (~511K entries/bucket)
    const uint64_t target_per_bk = static_cast<uint64_t>(HT_SLOTS) * 65ULL / 100ULL;
    int p_bits = 0;
    while (p_bits < std::min(r_chk, 18) && (exp_A_total >> p_bits) > target_per_bk) {
        ++p_bits;
    }
    if (exp_A_total >= 4000000ULL && p_bits < std::min(r_chk, 8)) {
        p_bits = std::min(r_chk, 8);
    }

    LinearRouterP2 router;
    router.build(r_chk, p_bits, 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(q_pin) << 16) ^ static_cast<uint64_t>(b));
    p_bits = router.p;

    std::vector<uint32_t> col_pref(m_c);
    for (int i = 0; i < m_c; ++i) col_pref[i] = router.eval(c_syn[i]);
    const uint32_t pin_pref = router.eval(pin_syn);

    HalfTableHost h_AL, h_AR, h_BL, h_BR;
    build_half_table_host(0, m_A_lim - b_AR - 1, b_AL, b_AL, true, p_bits, c_syn, col_pref, exp_AL, h_AL);
    build_half_table_host(b_AL, m_A_lim - 1, b_AR, b_AR, false, p_bits, c_syn, col_pref, exp_AR, h_AR);
    build_half_table_host(b, m_c - w_R_min - 1, b_BL, b_BL, true, p_bits, c_syn, col_pref, exp_BL, h_BL);
    build_half_table_host(b + b_BL, m_c - 1, w_R_min, eff_w_R_max, false, p_bits, c_syn, col_pref, exp_BR, h_BR);

    ws.init_fixed();
    ws.d_AL.upload(h_AL);
    ws.d_AR.upload(h_AR);
    ws.d_BL.upload(h_BL);
    ws.d_BR.upload(h_BR);

    const uint32_t num_bk = 1u << p_bits;
    const uint32_t grid_ctas = std::max<uint32_t>(1u, std::min<uint32_t>(4096u, num_bk));
    const dim3 block_2d(32u, 4u, 1u);
    const bool nw1 = (r_chk <= 64);
    const int base_w_no_BR = 1 + b + b_BL;

    auto launch_one_subpass = [&](uint32_t bk, int cur_max_wt, uint32_t smask, uint32_t sid) {
        ws.d_ht_fp32.zero_async(HT_SLOTS);
        if (nw1) {
            build_A_fp32_l2_kernel<true><<<grid_ctas, block_2d>>>(
                bk, num_bk,
                ws.d_AL.off.ptr, ws.d_AL.syn.ptr, ws.d_AL.bound.ptr,
                ws.d_AR.off.ptr, ws.d_AR.syn.ptr, ws.d_AR.bound.ptr,
                ws.d_ht_fp32.ptr, ws.d_ovf_fail.ptr, ws.d_emitted_A.ptr,
                smask, sid
            );
            probe_B_fp32_l2_kernel<true><<<grid_ctas, block_2d>>>(
                bk, bk ^ pin_pref, num_bk, pin_syn,
                base_w_no_BR, cur_max_wt,
                ws.d_BL.off.ptr, ws.d_BL.syn.ptr, ws.d_BL.bound.ptr, ws.d_BL.packed.ptr,
                ws.d_BR.off.ptr, ws.d_BR.syn.ptr, ws.d_BR.bound.ptr, ws.d_BR.packed.ptr,
                ws.d_ht_fp32.ptr, ws.d_pending_B.ptr, ws.d_pending_cnt.ptr, ws.d_emitted_B.ptr,
                smask, sid
            );
        } else {
            build_A_fp32_l2_kernel<false><<<grid_ctas, block_2d>>>(
                bk, num_bk,
                ws.d_AL.off.ptr, ws.d_AL.syn.ptr, ws.d_AL.bound.ptr,
                ws.d_AR.off.ptr, ws.d_AR.syn.ptr, ws.d_AR.bound.ptr,
                ws.d_ht_fp32.ptr, ws.d_ovf_fail.ptr, ws.d_emitted_A.ptr,
                smask, sid
            );
            probe_B_fp32_l2_kernel<false><<<grid_ctas, block_2d>>>(
                bk, bk ^ pin_pref, num_bk, pin_syn,
                base_w_no_BR, cur_max_wt,
                ws.d_BL.off.ptr, ws.d_BL.syn.ptr, ws.d_BL.bound.ptr, ws.d_BL.packed.ptr,
                ws.d_BR.off.ptr, ws.d_BR.syn.ptr, ws.d_BR.bound.ptr, ws.d_BR.packed.ptr,
                ws.d_ht_fp32.ptr, ws.d_pending_B.ptr, ws.d_pending_cnt.ptr, ws.d_emitted_B.ptr,
                smask, sid
            );
        }
    };

    auto resolve_pending_host = [&](std::vector<PendingB>& pend, bool& pruned_flag) {
        if (pend.empty()) return;
        std::sort(pend.begin(), pend.end(), [](const PendingB& a, const PendingB& b_item) {
            return a.bk < b_item.bk;
        });

        std::vector<int> h_head(CAND_HEAD_BUCKETS, -1);
        std::vector<int> h_next;
        std::vector<ExactHitPair> h_hits;
        const int nw_vec = (n + 63) >> 6;

        size_t pos = 0;
        while (pos < pend.size()) {
            uint32_t cur_bk = pend[pos].bk;
            size_t end_pos = pos;
            while (end_pos < pend.size() && pend[end_pos].bk == cur_bk) ++end_pos;

            // Process bucket's candidates in chunks (adaptive chunk shrink if > EXACT_HITS_CAP)
            size_t chunk_step = 8192;
            for (size_t c_beg = pos; c_beg < end_pos;) {
                size_t c_end = std::min(end_pos, c_beg + chunk_step);
                int k_cnt = static_cast<int>(c_end - c_beg);

                std::fill(h_head.begin(), h_head.end(), -1);
                h_next.assign(k_cnt, -1);
                for (int i = 0; i < k_cnt; ++i) {
                    uint64_t h1, h2;
                    hash_syn128_splitmix<false>(pend[c_beg + i].target_lo, pend[c_beg + i].target_hi,
                                                SM_B_ZERO, h1, h2);
                    uint32_t hs = static_cast<uint32_t>(h1) & (CAND_HEAD_BUCKETS - 1u);
                    h_next[i] = h_head[hs];
                    h_head[hs] = i;
                }

                ws.d_cand_head.upload(h_head);
                ws.d_cand_next.upload(h_next);
                ws.d_cand_arr.ensure(k_cnt);
                CUDA_CHECK(cudaMemcpy(ws.d_cand_arr.ptr, &pend[c_beg],
                                      k_cnt * sizeof(PendingB), cudaMemcpyHostToDevice));
                ws.d_exact_cnt.zero_async(1);

                resolve_exact_AB_kernel<<<grid_ctas, block_2d>>>(
                    cur_bk, num_bk,
                    ws.d_AL.off.ptr, ws.d_AL.syn.ptr, ws.d_AL.bound.ptr, ws.d_AL.packed.ptr,
                    ws.d_AR.off.ptr, ws.d_AR.syn.ptr, ws.d_AR.bound.ptr, ws.d_AR.packed.ptr,
                    ws.d_cand_head.ptr, ws.d_cand_next.ptr, ws.d_cand_arr.ptr,
                    ws.d_exact_hits.ptr, ws.d_exact_cnt.ptr
                );

                unsigned int exact_cnt = 0u;
                CUDA_CHECK(cudaMemcpy(&exact_cnt, ws.d_exact_cnt.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));
                if (exact_cnt > EXACT_HITS_CAP && chunk_step > 1) {
                    chunk_step = std::max<size_t>(1, chunk_step >> 2);
                    continue; // retry with smaller candidate slice
                }

                unsigned int copy_cnt = std::min<unsigned int>(exact_cnt, EXACT_HITS_CAP);
                if (copy_cnt > 0u) {
                    h_hits.resize(copy_cnt);
                    CUDA_CHECK(cudaMemcpy(h_hits.data(), ws.d_exact_hits.ptr,
                                          copy_cnt * sizeof(ExactHitPair), cudaMemcpyDeviceToHost));

                    for (const auto& hp : h_hits) {
                        int c_al[4], c_ar[4], c_bl[4], c_br[4];
                        int kal = unpack_half_cols(hp.pack_AL, c_al);
                        int kar = unpack_half_cols(hp.pack_AR, c_ar);
                        int kbl = unpack_half_cols(hp.pack_BL, c_bl);
                        int kbr = unpack_half_cols(hp.pack_BR, c_br);
                        int total_w = 1 + kal + kar + kbl + kbr;
                        if (!stop_first_any && total_w >= best_wt) continue;

                        // Re-verify strict ordering last(A) < first(B) on host
                        int last_a = (kar > 0) ? c_ar[kar - 1] : c_al[kal - 1];
                        int first_b = c_bl[0];
                        if (last_a >= first_b) continue;

                        BitVec v;
                        v.set1(q_pin);
                        for (int i = 0; i < kal; ++i) v.set1(cols_c[c_al[i]]);
                        for (int i = 0; i < kar; ++i) v.set1(cols_c[c_ar[i]]);
                        for (int i = 0; i < kbl; ++i) v.set1(cols_c[c_bl[i]]);
                        for (int i = 0; i < kbr; ++i) v.set1(cols_c[c_br[i]]);
                        if (v.weight(nw_vec) != total_w) continue;

                        // Independent Host RREF stabilizer exclusion (NO Lx/Lz!)
                        if (!H_stab_rref.reduces_to_zero(v)) {
                            if (!verify_witness_host(v, total_w, n, H_chk_orig, H_stab_rref)) {
                                throw std::runtime_error("INTERNAL_ERROR: GPU 128-bit hit failed host raw H_chk check");
                            }
                            found_any = true;
                            best_wt = total_w;
                            best_vec = v;
                            pruned_flag = true;
                            if (stop_first_any) return;
                        }
                    }
                }
                c_beg = c_end;
            }
            pos = end_pos;
        }
    };

    ws.d_emitted_A.zero_async(1);
    ws.d_emitted_B.zero_async(1);

    const uint32_t BATCH_BK = 512u;
    bool pruned_early = false;
    std::vector<PendingB> h_pend;

    for (uint32_t batch_beg = 0u; batch_beg < num_bk; batch_beg += BATCH_BK) {
        if (has_deadline && Clock::now() > deadline) {
            timed_out = true;
            break;
        }
        const int cur_max_wt = stop_first_any ? (1 + b + w_B_max) : (best_wt - 1);
        if (cur_max_wt < 1 + b + w_B_min) {
            pruned_early = true;
            break;
        }
        if (cur_max_wt < 1 + b + w_B_max) {
            pruned_early = true;
        }

        const uint32_t batch_end = std::min<uint32_t>(num_bk, batch_beg + BATCH_BK);

        unsigned long long snap_A = 0ULL, snap_B = 0ULL;
        CUDA_CHECK(cudaMemcpy(&snap_A, ws.d_emitted_A.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&snap_B, ws.d_emitted_B.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

        ws.d_ovf_fail.zero_async(1);
        ws.d_pending_cnt.zero_async(1);

        for (uint32_t bk = batch_beg; bk < batch_end; ++bk) {
            launch_one_subpass(bk, cur_max_wt, 0u, 0u);
        }

        unsigned int h_ovf = 0u, h_pcnt = 0u;
        CUDA_CHECK(cudaMemcpy(&h_ovf, ws.d_ovf_fail.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_pcnt, ws.d_pending_cnt.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));

        if (h_ovf == 0u && h_pcnt <= PENDING_B_CAP) {
            if (h_pcnt > 0u) {
                h_pend.resize(h_pcnt);
                CUDA_CHECK(cudaMemcpy(h_pend.data(), ws.d_pending_B.ptr,
                                      h_pcnt * sizeof(PendingB), cudaMemcpyDeviceToHost));
                resolve_pending_host(h_pend, pruned_early);
                if (stop_first_any && found_any) {
                    pruned_early = true;
                    break;
                }
            }
        } else {
            // Exact overflow recovery: restore emitted counters and split overflowing buckets into sub-passes
            CUDA_CHECK(cudaMemcpy(ws.d_emitted_A.ptr, &snap_A, sizeof(unsigned long long), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ws.d_emitted_B.ptr, &snap_B, sizeof(unsigned long long), cudaMemcpyHostToDevice));

            for (uint32_t bk = batch_beg; bk < batch_end; ++bk) {
                unsigned long long bk_snap_A = 0ULL, bk_snap_B = 0ULL;
                CUDA_CHECK(cudaMemcpy(&bk_snap_A, ws.d_emitted_A.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&bk_snap_B, ws.d_emitted_B.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

                uint32_t sub_ways = 4u;
                while (true) {
                    CUDA_CHECK(cudaMemcpy(ws.d_emitted_A.ptr, &bk_snap_A, sizeof(unsigned long long), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(ws.d_emitted_B.ptr, &bk_snap_B, sizeof(unsigned long long), cudaMemcpyHostToDevice));

                    bool sub_ok = true;
                    std::vector<PendingB> bk_pend_all;
                    for (uint32_t sid = 0u; sid < sub_ways; ++sid) {
                        ws.d_ovf_fail.zero_async(1);
                        ws.d_pending_cnt.zero_async(1);
                        launch_one_subpass(bk, cur_max_wt, sub_ways - 1u, sid);

                        unsigned int s_ovf = 0u, s_pcnt = 0u;
                        CUDA_CHECK(cudaMemcpy(&s_ovf, ws.d_ovf_fail.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&s_pcnt, ws.d_pending_cnt.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));
                        if (s_ovf != 0u || s_pcnt > PENDING_B_CAP) {
                            sub_ok = false;
                            break;
                        }
                        if (s_pcnt > 0u) {
                            size_t old_sz = bk_pend_all.size();
                            bk_pend_all.resize(old_sz + s_pcnt);
                            CUDA_CHECK(cudaMemcpy(&bk_pend_all[old_sz], ws.d_pending_B.ptr,
                                                  s_pcnt * sizeof(PendingB), cudaMemcpyDeviceToHost));
                        }
                    }
                    if (sub_ok) {
                        resolve_pending_host(bk_pend_all, pruned_early);
                        break;
                    }
                    if (sub_ways >= 1024u) {
                        throw std::runtime_error("FP32 Sector HT overflow persisted even at 1024 sub-passes");
                    }
                    sub_ways <<= 2u;
                }
                if (stop_first_any && found_any) {
                    pruned_early = true;
                    break;
                }
            }
            if (stop_first_any && found_any) break;
        }
    }

    unsigned long long got_A = 0ULL, got_B = 0ULL;
    CUDA_CHECK(cudaMemcpy(&got_A, ws.d_emitted_A.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_B, ws.d_emitted_B.ptr, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    sum_emitted_A += got_A;
    sum_emitted_B += got_B;

    if (!timed_out && !pruned_early) {
        if (got_A != exp_A_total) {
            throw std::runtime_error("CONSERVATION_ERROR emitted_A: got " + std::to_string(got_A) +
                                     " != expected " + std::to_string(exp_A_total));
        }
        if (got_B != exp_B_total) {
            throw std::runtime_error("CONSERVATION_ERROR emitted_B: got " + std::to_string(got_B) +
                                     " != expected " + std::to_string(exp_B_total));
        }
    }
}

// ============================================================================
// Single-Side Exact Degenerate CSS Minimum-Distance Certification
// ============================================================================
struct SideCertResult {
    bool executed = false;
    int lb = 1;
    bool has_witness = false;
    int witness_wt = 0;
    BitVec witness_vec;
    bool timed_out = false;
    uint64_t gpu_emitted_A = 0ULL;
    uint64_t gpu_emitted_B = 0ULL;
    double elapsed_sec = 0.0;
};

static SideCertResult certify_side_gpu(
    GpuWorkspace& ws,
    int n,
    const std::vector<BitVec>& H_chk_orig,
    const RrefBasis& H_chk_rref,
    const RrefBasis& H_stab_rref,
    const std::vector<std::vector<int>>& orbits,
    int target_d,
    bool has_deadline,
    TimePoint deadline
) {
    auto t0 = Clock::now();
    SideCertResult res;
    res.executed = true;
    if (target_d <= 1) {
        res.lb = 1;
        return res;
    }

    const int r_chk = H_chk_rref.rank;
    const bool nw1 = (r_chk <= 64);
    std::vector<Syn128> full_syn = build_col_syndromes_128(n, H_chk_rref);

    int best_wt = target_d;
    bool found_any = false;
    BitVec best_vec;

    std::vector<int> zeroed(n, 0);
    const int num_orbits = static_cast<int>(orbits.size());

    // Reversed orbit ordering c = t - 1 down to 0, pinning q'_c = max(O_c), zeroing union_{j > c} O_j
    for (int c = num_orbits - 1; c >= 0; --c) {
        if (best_wt <= 1) break;
        if (has_deadline && Clock::now() > deadline) {
            res.timed_out = true;
            break;
        }

        const int q_pin = orbits[c].back(); // max(O_c)
        std::vector<int> cols_c;
        cols_c.reserve(n);
        for (int q = 0; q < n; ++q) {
            if (!zeroed[q] && q != q_pin) cols_c.push_back(q);
        }
        std::vector<Syn128> c_syn(cols_c.size());
        for (size_t i = 0; i < cols_c.size(); ++i) c_syn[i] = full_syn[cols_c[i]];
        const Syn128 pin_syn = full_syn[q_pin];

        HostShortBandSearcher host_short(
            n, q_pin, cols_c, c_syn, pin_syn, H_stab_rref, nw1, has_deadline, deadline
        );

        // Band 0: Direct check |U| in {0, 1, 2, 3} -> wt(v) in {1, 2, 3, 4}
        bool hit_short = false;
        int max_u0 = std::min({best_wt - 2, 3, static_cast<int>(cols_c.size())});
        for (int u = 0; u <= max_u0; ++u) {
            if (host_short.run_direct_u(u)) {
                hit_short = true;
                break;
            }
            if (host_short.timed_out) break;
        }
        if (host_short.timed_out) {
            res.timed_out = true;
            break;
        }
        if (hit_short) {
            if (!verify_witness_host(host_short.hit_vec, host_short.hit_wt, n, H_chk_orig, H_stab_rref)) {
                throw std::runtime_error("INTERNAL_ERROR: Band 0 witness failed host check");
            }
            best_wt = host_short.hit_wt;
            best_vec = host_short.hit_vec;
            found_any = true;
            for (int q : orbits[c]) zeroed[q] = 1;
            continue;
        }

        // Band 1: Fast Host MITM |A| = 3, |B| in [1 .. min(w_rem - 3, 3)] -> |U| in {4, 5, 6} (wt(v) in {5, 6, 7})
        if (best_wt - 2 >= 4) {
            int w_B1_max = std::min(best_wt - 2 - 3, 3);
            if (host_short.run_mitm_3_plus_le3(w_B1_max)) {
                if (!verify_witness_host(host_short.hit_vec, host_short.hit_wt, n, H_chk_orig, H_stab_rref)) {
                    throw std::runtime_error("INTERNAL_ERROR: Band 1 witness failed host check");
                }
                best_wt = host_short.hit_wt;
                best_vec = host_short.hit_vec;
                found_any = true;
                for (int q : orbits[c]) zeroed[q] = 1;
                continue;
            }
            if (host_short.timed_out) {
                res.timed_out = true;
                break;
            }
        }

        // Band 2: GPU Factored Band A = 3 + 2 (b = 5), B = 2 + [0 .. min(w_rem - 7, 3)]
        // Covers |U| in {7, 8, 9, 10} -> wt(v) in {8, 9, 10, 11}
        if (best_wt - 2 >= 7) {
            int w_R2_max = std::min(best_wt - 2 - 7, 3);
            int prev_best = best_wt;
            run_gpu_factored_band(
                ws, n, q_pin, cols_c, c_syn, pin_syn, r_chk, H_chk_orig, H_stab_rref,
                3, 2, 2, 0, w_R2_max,
                best_wt, found_any, best_vec, false, has_deadline, deadline, res.timed_out,
                res.gpu_emitted_A, res.gpu_emitted_B
            );
            if (res.timed_out) break;
            if (best_wt < prev_best) {
                for (int q : orbits[c]) zeroed[q] = 1;
                continue;
            }
        }

        // Band 3: GPU Factored Band for w_rem >= 11 (|U| in {11 .. min(w_rem, 14)} -> wt(v) in {12 .. 15})
        if (best_wt - 2 >= 11) {
            int w_rem_cur = best_wt - 2;
            int w_rem_band3 = std::min(w_rem_cur, 14);
            if (w_rem_band3 <= 12) {
                // w_rem in {11, 12} (D = 13, 14): A = 3 + 3 (b = 6), B = 3 + [2 .. w_rem - 9] (w_B in [5 .. 6])
                run_gpu_factored_band(
                    ws, n, q_pin, cols_c, c_syn, pin_syn, r_chk, H_chk_orig, H_stab_rref,
                    3, 3, 3, 2, w_rem_band3 - 9,
                    best_wt, found_any, best_vec, false, has_deadline, deadline, res.timed_out,
                    res.gpu_emitted_A, res.gpu_emitted_B
                );
            } else {
                // w_rem in {13, 14} (D = 15, 16): A = 4 + 3 (b = 7), B = 4 + [0 .. w_rem - 11] (w_B in [4 .. 7])
                run_gpu_factored_band(
                    ws, n, q_pin, cols_c, c_syn, pin_syn, r_chk, H_chk_orig, H_stab_rref,
                    4, 3, 4, 0, w_rem_band3 - 11,
                    best_wt, found_any, best_vec, false, has_deadline, deadline, res.timed_out,
                    res.gpu_emitted_A, res.gpu_emitted_B
                );
            }
            if (res.timed_out) break;
        }

        // Band 4 (stretch D = 17, 18 -> w_rem in {15, 16}): A = 4 + 4 (b = 8), B = 4 + [3 .. w_rem - 12]
        if (best_wt - 2 >= 15) {
            int w_rem_cur = best_wt - 2;
            if (w_rem_cur > 16) {
                throw std::runtime_error("Target D > 18 exceeds factored 4+4 MITM cap");
            }
            run_gpu_factored_band(
                ws, n, q_pin, cols_c, c_syn, pin_syn, r_chk, H_chk_orig, H_stab_rref,
                4, 4, 4, 3, w_rem_cur - 12,
                best_wt, found_any, best_vec, false, has_deadline, deadline, res.timed_out,
                res.gpu_emitted_A, res.gpu_emitted_B
            );
            if (res.timed_out) break;
        }

        for (int q : orbits[c]) zeroed[q] = 1;
    }

    res.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    res.lb = res.timed_out ? 1 : best_wt;
    res.has_witness = found_any;
    if (found_any) {
        res.witness_wt = best_wt;
        res.witness_vec = best_vec;
    }
    return res;
}

// Fast exact-weight witness finder (when weights < exact_w are already certified empty)
static bool find_exact_weight_witness_gpu(
    GpuWorkspace& ws,
    int n,
    const std::vector<BitVec>& H_chk_orig,
    const RrefBasis& H_chk_rref,
    const RrefBasis& H_stab_rref,
    const std::vector<std::vector<int>>& orbits,
    int exact_w,
    bool has_deadline,
    TimePoint deadline,
    BitVec& out_vec,
    bool& out_timed_out
) {
    out_timed_out = false;
    if (exact_w <= 0 || exact_w > n) return false;
    const int r_chk = H_chk_rref.rank;
    const bool nw1 = (r_chk <= 64);
    std::vector<Syn128> full_syn = build_col_syndromes_128(n, H_chk_rref);
    std::vector<int> zeroed(n, 0);
    const int num_orbits = static_cast<int>(orbits.size());

    for (int c = num_orbits - 1; c >= 0; --c) {
        if (has_deadline && Clock::now() > deadline) {
            out_timed_out = true;
            return false;
        }
        const int q_pin = orbits[c].back();
        std::vector<int> cols_c;
        cols_c.reserve(n);
        for (int q = 0; q < n; ++q) {
            if (!zeroed[q] && q != q_pin) cols_c.push_back(q);
        }
        if (static_cast<int>(cols_c.size()) >= exact_w - 1) {
            std::vector<Syn128> c_syn(cols_c.size());
            for (size_t i = 0; i < cols_c.size(); ++i) c_syn[i] = full_syn[cols_c[i]];
            const Syn128 pin_syn = full_syn[q_pin];
            const int w_rem = exact_w - 1;

            if (w_rem <= 3) {
                HostShortBandSearcher hs(n, q_pin, cols_c, c_syn, pin_syn, H_stab_rref, nw1, has_deadline, deadline);
                if (hs.run_direct_u(w_rem)) {
                    out_vec = hs.hit_vec;
                    return true;
                }
                if (hs.timed_out) {
                    out_timed_out = true;
                    return false;
                }
            } else if (w_rem <= 6) {
                HostShortBandSearcher hs(n, q_pin, cols_c, c_syn, pin_syn, H_stab_rref, nw1, has_deadline, deadline);
                if (hs.run_mitm_3_plus_le3(w_rem - 3) && hs.hit_wt == exact_w) {
                    out_vec = hs.hit_vec;
                    return true;
                }
                if (hs.timed_out) {
                    out_timed_out = true;
                    return false;
                }
            } else {
                int b_tot = w_rem / 2;
                int a_tot = w_rem - b_tot; // b_tot <= 8, a_tot <= 8
                int b_al = (b_tot + 1) / 2;
                int b_ar = b_tot - b_al;
                int b_bl = (a_tot + 1) / 2;
                int b_br = a_tot - b_bl;
                int dummy_best = exact_w + 1;
                bool found = false;
                BitVec hit_v;
                uint64_t ea = 0ULL, eb = 0ULL;
                run_gpu_factored_band(
                    ws, n, q_pin, cols_c, c_syn, pin_syn, r_chk, H_chk_orig, H_stab_rref,
                    b_al, b_ar, b_bl, b_br, b_br,
                    dummy_best, found, hit_v, true, has_deadline, deadline, out_timed_out,
                    ea, eb
                );
                if (out_timed_out) return false;
                if (found) {
                    out_vec = hit_v;
                    return true;
                }
            }
        }
        for (int q : orbits[c]) zeroed[q] = 1;
    }
    return false;
}

// ============================================================================
// Full Certification Orchestrator (--side X|Z|both, --out <json>, --json)
// ============================================================================
enum class SideMode { BOTH, ONLY_X, ONLY_Z };

struct FullGpuCertReport {
    bool hard_abort = false;
    std::string error_msg;

    std::string file_path;
    std::string gpu_name;
    std::string side_str = "both";
    int target_d = 0;
    int witness_d_req = 0;

    int n = 0;
    int rX = 0;
    int rZ = 0;
    int k = 0;
    size_t aut_generators = 0;
    size_t aut_group_size = 1;
    bool aut_closure_complete = true;
    int num_orbits = 0;
    std::vector<int> orbit_max_pins;

    bool timed_out = false;
    bool passed = false;

    bool x_executed = false;
    bool z_executed = false;
    int dx_lb = 0;
    int dz_lb = 0;
    uint64_t x_emitted_A = 0ULL;
    uint64_t x_emitted_B = 0ULL;
    uint64_t z_emitted_A = 0ULL;
    uint64_t z_emitted_B = 0ULL;

    bool has_x_witness = false;
    int x_witness_wt = 0;
    std::vector<int> x_witness_qubits;
    std::string x_witness_pauli;

    bool has_z_witness = false;
    int z_witness_wt = 0;
    std::vector<int> z_witness_qubits;
    std::string z_witness_pauli;

    bool witness_verified_host = true;
    double x_sec = 0.0;
    double z_sec = 0.0;
    double elapsed_sec = 0.0;
};

static std::string make_pauli_str(int n, const std::vector<int>& supp, char pchar) {
    std::string s(n, 'I');
    for (int q : supp) {
        if (q >= 0 && q < n) s[q] = pchar;
    }
    return s;
}

static FullGpuCertReport run_full_gpu_certification(
    GpuWorkspace& ws,
    const CssCode& code,
    int target_d,
    SideMode side_mode,
    int witness_d_req,
    double max_sec,
    const std::string& file_label = "",
    const std::string& gpu_name = ""
) {
    auto t_start = Clock::now();
    FullGpuCertReport rep;
    rep.file_path = file_label;
    rep.gpu_name = gpu_name;
    rep.side_str = (side_mode == SideMode::ONLY_X) ? "X" : ((side_mode == SideMode::ONLY_Z) ? "Z" : "both");
    rep.target_d = target_d;
    rep.witness_d_req = witness_d_req;
    rep.aut_generators = code.aut_gens.size();

    if (target_d < 1) {
        rep.hard_abort = true;
        rep.error_msg = "target D must be >= 1";
        return rep;
    }

    ValidatedCss vcss;
    std::string verr;
    if (!validate_css_code(code, vcss, verr)) {
        rep.hard_abort = true;
        rep.error_msg = verr;
        return rep;
    }

    rep.n = vcss.n;
    rep.rX = vcss.rX;
    rep.rZ = vcss.rZ;
    rep.k = vcss.k;
    rep.aut_group_size = vcss.aut_group_size;
    rep.aut_closure_complete = vcss.aut_closure_complete;
    rep.num_orbits = static_cast<int>(vcss.orbits.size());
    for (int c = rep.num_orbits - 1; c >= 0; --c) {
        rep.orbit_max_pins.push_back(vcss.orbits[c].back());
    }

    const bool has_deadline = (max_sec > 0.0);
    const TimePoint deadline = t_start + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(max_sec > 0.0 ? max_sec : 0.0)
    );

    const bool do_x = (side_mode == SideMode::BOTH || side_mode == SideMode::ONLY_X);
    const bool do_z = (side_mode == SideMode::BOTH || side_mode == SideMode::ONLY_Z);

    // 1. X-side: d_X = min wt(ker(Hz) \ rs(Hx))
    if (do_x) {
        SideCertResult rx = certify_side_gpu(
            ws, vcss.n, code.Hz_orig, vcss.Hz_rref, vcss.Hx_rref, vcss.orbits,
            target_d, has_deadline, deadline
        );
        rep.x_executed = true;
        rep.dx_lb = rx.lb;
        rep.x_sec = rx.elapsed_sec;
        rep.x_emitted_A = rx.gpu_emitted_A;
        rep.x_emitted_B = rx.gpu_emitted_B;
        rep.timed_out = rep.timed_out || rx.timed_out;
        if (rx.has_witness) {
            rep.has_x_witness = true;
            rep.x_witness_wt = rx.witness_wt;
            rep.x_witness_qubits = rx.witness_vec.support(vcss.n);
            rep.x_witness_pauli = make_pauli_str(vcss.n, rep.x_witness_qubits, 'X');
        }
    }

    // 2. Z-side: d_Z = min wt(ker(Hx) \ rs(Hz))
    if (do_z && !rep.timed_out) {
        SideCertResult rz = certify_side_gpu(
            ws, vcss.n, code.Hx_orig, vcss.Hx_rref, vcss.Hz_rref, vcss.orbits,
            target_d, has_deadline, deadline
        );
        rep.z_executed = true;
        rep.dz_lb = rz.lb;
        rep.z_sec = rz.elapsed_sec;
        rep.z_emitted_A = rz.gpu_emitted_A;
        rep.z_emitted_B = rz.gpu_emitted_B;
        rep.timed_out = rep.timed_out || rz.timed_out;
        if (rz.has_witness) {
            rep.has_z_witness = true;
            rep.z_witness_wt = rz.witness_wt;
            rep.z_witness_qubits = rz.witness_vec.support(vcss.n);
            rep.z_witness_pauli = make_pauli_str(vcss.n, rep.z_witness_qubits, 'Z');
        }
    }

    // 3. Optional witness search at witness_d_req
    if (!rep.timed_out && witness_d_req > 0) {
        if (do_x && !rep.has_x_witness && witness_d_req >= rep.dx_lb) {
            auto wx0 = Clock::now();
            if (witness_d_req == rep.dx_lb) {
                BitVec wv;
                bool to = false;
                bool ok = find_exact_weight_witness_gpu(
                    ws, vcss.n, code.Hz_orig, vcss.Hz_rref, vcss.Hx_rref, vcss.orbits,
                    witness_d_req, has_deadline, deadline, wv, to
                );
                if (to) rep.timed_out = true;
                else if (ok) {
                    rep.has_x_witness = true;
                    rep.x_witness_wt = witness_d_req;
                    rep.x_witness_qubits = wv.support(vcss.n);
                    rep.x_witness_pauli = make_pauli_str(vcss.n, rep.x_witness_qubits, 'X');
                } else {
                    rep.dx_lb = std::max(rep.dx_lb, witness_d_req + 1);
                }
            } else {
                SideCertResult rx2 = certify_side_gpu(
                    ws, vcss.n, code.Hz_orig, vcss.Hz_rref, vcss.Hx_rref, vcss.orbits,
                    witness_d_req + 1, has_deadline, deadline
                );
                if (rx2.timed_out) rep.timed_out = true;
                else {
                    rep.dx_lb = std::max(rep.dx_lb, rx2.lb);
                    if (rx2.has_witness) {
                        rep.has_x_witness = true;
                        rep.x_witness_wt = rx2.witness_wt;
                        rep.x_witness_qubits = rx2.witness_vec.support(vcss.n);
                        rep.x_witness_pauli = make_pauli_str(vcss.n, rep.x_witness_qubits, 'X');
                    }
                }
            }
            rep.x_sec += std::chrono::duration<double>(Clock::now() - wx0).count();
        }

        if (!rep.timed_out && do_z && !rep.has_z_witness && witness_d_req >= rep.dz_lb) {
            auto wz0 = Clock::now();
            if (witness_d_req == rep.dz_lb) {
                BitVec wv;
                bool to = false;
                bool ok = find_exact_weight_witness_gpu(
                    ws, vcss.n, code.Hx_orig, vcss.Hx_rref, vcss.Hz_rref, vcss.orbits,
                    witness_d_req, has_deadline, deadline, wv, to
                );
                if (to) rep.timed_out = true;
                else if (ok) {
                    rep.has_z_witness = true;
                    rep.z_witness_wt = witness_d_req;
                    rep.z_witness_qubits = wv.support(vcss.n);
                    rep.z_witness_pauli = make_pauli_str(vcss.n, rep.z_witness_qubits, 'Z');
                } else {
                    rep.dz_lb = std::max(rep.dz_lb, witness_d_req + 1);
                }
            } else {
                SideCertResult rz2 = certify_side_gpu(
                    ws, vcss.n, code.Hx_orig, vcss.Hx_rref, vcss.Hz_rref, vcss.orbits,
                    witness_d_req + 1, has_deadline, deadline
                );
                if (rz2.timed_out) rep.timed_out = true;
                else {
                    rep.dz_lb = std::max(rep.dz_lb, rz2.lb);
                    if (rz2.has_witness) {
                        rep.has_z_witness = true;
                        rep.z_witness_wt = rz2.witness_wt;
                        rep.z_witness_qubits = rz2.witness_vec.support(vcss.n);
                        rep.z_witness_pauli = make_pauli_str(vcss.n, rep.z_witness_qubits, 'Z');
                    }
                }
            }
            rep.z_sec += std::chrono::duration<double>(Clock::now() - wz0).count();
        }
    }

    // Final host verification gate on emitted witnesses against unreduced Hx_orig / Hz_orig
    if (rep.has_x_witness) {
        BitVec xv;
        for (int q : rep.x_witness_qubits) xv.set1(q);
        if (!verify_witness_host(xv, rep.x_witness_wt, vcss.n, code.Hz_orig, vcss.Hx_rref)) {
            rep.hard_abort = true;
            rep.error_msg = "INTERNAL_ERROR: final X-witness failed host verification";
            return rep;
        }
    }
    if (rep.has_z_witness) {
        BitVec zv;
        for (int q : rep.z_witness_qubits) zv.set1(q);
        if (!verify_witness_host(zv, rep.z_witness_wt, vcss.n, code.Hx_orig, vcss.Hz_rref)) {
            rep.hard_abort = true;
            rep.error_msg = "INTERNAL_ERROR: final Z-witness failed host verification";
            return rep;
        }
    }

    bool x_ok = (!do_x) || (rep.x_executed && rep.dx_lb >= target_d);
    bool z_ok = (!do_z) || (rep.z_executed && rep.dz_lb >= target_d);
    rep.passed = (!rep.timed_out) && x_ok && z_ok;
    rep.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
    return rep;
}

// ============================================================================
// JSON Serialization & Output Formatting
// ============================================================================
static std::string int_vec_to_json(const std::vector<int>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ",";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

static std::string format_report_json(const FullGpuCertReport& rep) {
    if (rep.hard_abort) {
        std::ostringstream oss;
        oss << "{"
            << "\"engine\":\"cert_css_indep_gpu_r10\","
            << "\"passed\":false,"
            << "\"verdict\":\"HARD_ABORT\","
            << "\"hard_abort\":true,"
            << "\"error\":\"" << json_escape(rep.error_msg) << "\""
            << "}";
        return oss.str();
    }

    const std::string verdict = rep.timed_out ? "TIMEOUT" : (rep.passed ? "PASS" : "FAIL");
    const bool dx_passed = rep.x_executed && (!rep.timed_out) && (rep.dx_lb >= rep.target_d);
    const bool dz_passed = rep.z_executed && (!rep.timed_out) && (rep.dz_lb >= rep.target_d);
    int d_lb = 0;
    if (rep.x_executed && rep.z_executed) d_lb = std::min(rep.dx_lb, rep.dz_lb);
    else if (rep.x_executed) d_lb = rep.dx_lb;
    else if (rep.z_executed) d_lb = rep.dz_lb;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{";
    oss << "\"engine\":\"cert_css_indep_gpu_r10\",";
    oss << "\"gpu\":\"" << json_escape(rep.gpu_name) << "\",";
    oss << "\"file\":\"" << json_escape(rep.file_path) << "\",";
    oss << "\"side\":\"" << rep.side_str << "\",";
    oss << "\"passed\":" << (rep.passed ? "true" : "false") << ",";
    oss << "\"verdict\":\"" << verdict << "\",";
    oss << "\"hard_abort\":false,";
    oss << "\"timed_out\":" << (rep.timed_out ? "true" : "false") << ",";
    oss << "\"n\":" << rep.n << ",";
    oss << "\"rX\":" << rep.rX << ",";
    oss << "\"rZ\":" << rep.rZ << ",";
    oss << "\"k\":" << rep.k << ",";
    oss << "\"target_d\":" << rep.target_d << ",";
    oss << "\"css_commute_ok\":true,";
    oss << "\"aut_generators\":" << rep.aut_generators << ",";
    oss << "\"aut_group_size\":" << rep.aut_group_size << ",";
    oss << "\"aut_closure_complete\":" << (rep.aut_closure_complete ? "true" : "false") << ",";
    oss << "\"aut_verified_all\":true,";
    oss << "\"num_orbits\":" << rep.num_orbits << ",";
    oss << "\"orbit_max_pins\":" << int_vec_to_json(rep.orbit_max_pins) << ",";
    oss << "\"dx_certified\":" << (rep.x_executed ? "true" : "false") << ",";
    oss << "\"dz_certified\":" << (rep.z_executed ? "true" : "false") << ",";
    oss << "\"dx_passed\":" << (dx_passed ? "true" : "false") << ",";
    oss << "\"dz_passed\":" << (dz_passed ? "true" : "false") << ",";
    if (rep.x_executed) oss << "\"dx_lb\":" << rep.dx_lb << ",";
    else oss << "\"dx_lb\":null,";
    if (rep.z_executed) oss << "\"dz_lb\":" << rep.dz_lb << ",";
    else oss << "\"dz_lb\":null,";
    oss << "\"d_lb\":" << d_lb << ",";
    oss << "\"x_emitted_A\":" << rep.x_emitted_A << ",";
    oss << "\"x_emitted_B\":" << rep.x_emitted_B << ",";
    oss << "\"z_emitted_A\":" << rep.z_emitted_A << ",";
    oss << "\"z_emitted_B\":" << rep.z_emitted_B << ",";

    if (rep.has_x_witness) {
        oss << "\"dx_ub\":" << rep.x_witness_wt << ",";
        if (!rep.timed_out && rep.x_executed && rep.dx_lb == rep.x_witness_wt) {
            oss << "\"dx_exact\":" << rep.x_witness_wt << ",";
        } else {
            oss << "\"dx_exact\":null,";
        }
        oss << "\"x_witness_weight\":" << rep.x_witness_wt << ",";
        oss << "\"x_witness_qubits\":" << int_vec_to_json(rep.x_witness_qubits) << ",";
        oss << "\"x_witness_pauli\":\"" << rep.x_witness_pauli << "\",";
    } else {
        oss << "\"dx_ub\":null,\"dx_exact\":null,\"x_witness_weight\":null,\"x_witness_qubits\":null,\"x_witness_pauli\":null,";
    }

    if (rep.has_z_witness) {
        oss << "\"dz_ub\":" << rep.z_witness_wt << ",";
        if (!rep.timed_out && rep.z_executed && rep.dz_lb == rep.z_witness_wt) {
            oss << "\"dz_exact\":" << rep.z_witness_wt << ",";
        } else {
            oss << "\"dz_exact\":null,";
        }
        oss << "\"z_witness_weight\":" << rep.z_witness_wt << ",";
        oss << "\"z_witness_qubits\":" << int_vec_to_json(rep.z_witness_qubits) << ",";
        oss << "\"z_witness_pauli\":\"" << rep.z_witness_pauli << "\",";
    } else {
        oss << "\"dz_ub\":null,\"dz_exact\":null,\"z_witness_weight\":null,\"z_witness_qubits\":null,\"z_witness_pauli\":null,";
    }

    oss << "\"witness_verified_host\":" << (rep.witness_verified_host ? "true" : "false") << ",";
    oss << "\"x_sec\":" << rep.x_sec << ",";
    oss << "\"z_sec\":" << rep.z_sec << ",";
    oss << "\"elapsed_sec\":" << rep.elapsed_sec;
    oss << "}";
    return oss.str();
}

static void emit_report(const FullGpuCertReport& rep, bool json_stdout, const std::string& out_json_path) {
    std::string jstr = format_report_json(rep);
    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        if (!ofs) {
            throw std::runtime_error("cannot open --out file for writing: " + out_json_path);
        }
        ofs << jstr << "\n";
    }

    if (rep.hard_abort) {
        std::cerr << "HARD_ABORT: " << rep.error_msg << "\n";
        if (json_stdout) std::cout << jstr << "\n";
        return;
    }

    if (json_stdout) {
        std::cout << jstr << "\n";
    } else {
        const std::string verdict = rep.timed_out ? "TIMEOUT" : (rep.passed ? "PASS" : "FAIL");
        std::cout << "[cert_css_indep_gpu_r10] gpu=\"" << rep.gpu_name << "\" file=" << rep.file_path
                  << " [[" << rep.n << ", " << rep.k << "]] (rX=" << rep.rX << ", rZ=" << rep.rZ << ")"
                  << " |G|=" << rep.aut_group_size << " orbits=" << rep.num_orbits
                  << " side=" << rep.side_str << " target_D=" << rep.target_d << "\n";
        std::cout << "  VERDICT: " << verdict
                  << " | passed=" << (rep.passed ? "true" : "false");
        if (rep.x_executed) std::cout << " | dx_lb=" << rep.dx_lb;
        if (rep.z_executed) std::cout << " | dz_lb=" << rep.dz_lb;
        std::cout << " | time=" << std::fixed << std::setprecision(3) << rep.elapsed_sec << "s"
                  << " (x=" << rep.x_sec << "s, z=" << rep.z_sec << "s)\n";
        if (rep.x_emitted_A > 0 || rep.z_emitted_A > 0) {
            std::cout << "  GPU conservation: X(A=" << rep.x_emitted_A << ", B=" << rep.x_emitted_B
                      << ") Z(A=" << rep.z_emitted_A << ", B=" << rep.z_emitted_B << ")\n";
        }
        if (rep.has_x_witness) {
            std::cout << "  X-witness (wt=" << rep.x_witness_wt << ", host-verified): qubits="
                      << int_vec_to_json(rep.x_witness_qubits) << "\n";
        }
        if (rep.has_z_witness) {
            std::cout << "  Z-witness (wt=" << rep.z_witness_wt << ", host-verified): qubits="
                      << int_vec_to_json(rep.z_witness_qubits) << "\n";
        }
    }
}

// ============================================================================
// Forced 8-Way FP32 Sector HT Overflow & fp==0->1 Device Self-Test Kernel (T6)
// ============================================================================
__global__ void selftest_sector_overflow_insert_kernel(
    uint32_t* d_ht,
    unsigned int* d_ovf_fail
) {
    // 14 threads simultaneously insert 14 distinct fingerprints into the LAST sector
    // (HT_SECTORS - 1 = 98303), forcing wrap-around spill into sector 0 + testing fp==0->1!
    uint32_t tid = threadIdx.x;
    if (tid < 14u) {
        uint32_t fp = (tid == 0u) ? make_nonzero_fp32(0ULL) : (0xA5A50000u + tid);
        insert_fp32_sector_ht(d_ht, HT_SECTORS - 1u, fp, d_ovf_fail);
    }
}

__global__ void selftest_sector_overflow_probe_kernel(
    const uint32_t* d_ht,
    unsigned int* d_ok_cnt
) {
    uint32_t tid = threadIdx.x;
    if (tid < 14u) {
        uint32_t fp = (tid == 0u) ? 1u : (0xA5A50000u + tid);
        if (probe_fp32_sector_ht(d_ht, HT_SECTORS - 1u, fp)) {
            atomicAdd(d_ok_cnt, 1u);
        }
    }
    // Also verify a non-inserted key returns false
    if (tid == 15u) {
        if (!probe_fp32_sector_ht(d_ht, HT_SECTORS - 1u, 0xDEADBEEFu)) {
            atomicAdd(d_ok_cnt, 1u);
        }
    }
}

// ============================================================================
// Built-in Comprehensive --selftest Suite
// ============================================================================
static BitVec make_bv_ones(std::initializer_list<int> ones) {
    BitVec v;
    for (int c : ones) v.set1(c);
    return v;
}

static void require_selftest(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "SELFTEST_FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static int run_selftest(const std::string& gpu_name) {
    std::cout << "[cert_css_indep_gpu_r10] Starting --selftest on GPU=\"" << gpu_name << "\"...\n";
    GpuWorkspace ws;
    ws.init_fixed();

    // ------------------------------------------------------------------------
    // 1. Forced 8-Way FP32 Sector HT Overflow Wrap-Around + fp==0->1 Gate (T6)
    // ------------------------------------------------------------------------
    {
        ws.d_ht_fp32.zero_async(HT_SLOTS);
        ws.d_ovf_fail.zero_async(1);
        selftest_sector_overflow_insert_kernel<<<1, 32>>>(ws.d_ht_fp32.ptr, ws.d_ovf_fail.ptr);
        unsigned int ovf = 999u;
        CUDA_CHECK(cudaMemcpy(&ovf, ws.d_ovf_fail.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        require_selftest(ovf == 0u, "8-way FP32 sector HT wrap-around insert must have 0 failures");

        ws.d_exact_cnt.zero_async(1);
        selftest_sector_overflow_probe_kernel<<<1, 32>>>(ws.d_ht_fp32.ptr, ws.d_exact_cnt.ptr);
        unsigned int ok_cnt = 0u;
        CUDA_CHECK(cudaMemcpy(&ok_cnt, ws.d_exact_cnt.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        require_selftest(ok_cnt == 15u, "8-way FP32 sector HT wrap-around probe must recall all 14 keys + 1 miss");
        std::cout << "  [PASS] 1/8 3.0 MiB 8-way FP32 Sector HT wrap-around overflow (14-way spill) + fp==0->1 gate\n";
    }

    // ------------------------------------------------------------------------
    // 2. Steane [[7, 1, 3]] (T9a): D=3 PASS + wt-3 witness, D=4 FAIL wt-3
    // ------------------------------------------------------------------------
    {
        CssCode steane;
        steane.n = 7;
        steane.nw_bits = 1;
        for (int s = 0; s < 3; ++s) {
            BitVec row;
            row.set1((0 + s) % 7);
            row.set1((1 + s) % 7);
            row.set1((2 + s) % 7);
            row.set1((4 + s) % 7);
            steane.Hx_orig.push_back(row);
            steane.Hz_orig.push_back(row);
        }
        steane.aut_gens.push_back({1, 2, 3, 4, 5, 6, 0});
        steane.aut_gens.push_back({0, 2, 4, 6, 1, 3, 5});

        auto r3 = run_full_gpu_certification(ws, steane, 3, SideMode::BOTH, 3, 30.0, "steane_D3", gpu_name);
        require_selftest(!r3.hard_abort && r3.passed && r3.dx_lb == 3 && r3.dz_lb == 3, "Steane D=3 PASS");
        require_selftest(r3.has_x_witness && r3.x_witness_wt == 3 && r3.has_z_witness && r3.z_witness_wt == 3,
                         "Steane --find-witness-d 3 witnesses");

        auto r4 = run_full_gpu_certification(ws, steane, 4, SideMode::BOTH, 0, 30.0, "steane_D4", gpu_name);
        require_selftest(!r4.hard_abort && !r4.passed && r4.dx_lb == 3 && r4.dz_lb == 3, "Steane D=4 FAIL wt-3");
        std::cout << "  [PASS] 2/8 Steane [[7,1,3]] (D=3 PASS + wt-3 witness, D=4 FAIL wt-3, |G|=21)\n";
    }

    // ------------------------------------------------------------------------
    // 3. Shor [[9, 1, 3]] Degenerate CSS (T9b): wt-2 Z-stabs excluded!
    // ------------------------------------------------------------------------
    {
        CssCode shor;
        shor.n = 9;
        shor.nw_bits = 1;
        shor.Hx_orig.push_back(make_bv_ones({0, 1, 2, 3, 4, 5}));
        shor.Hx_orig.push_back(make_bv_ones({3, 4, 5, 6, 7, 8}));
        for (int b = 0; b < 3; ++b) {
            shor.Hz_orig.push_back(make_bv_ones({3 * b + 0, 3 * b + 1}));
            shor.Hz_orig.push_back(make_bv_ones({3 * b + 1, 3 * b + 2}));
        }
        shor.aut_gens.push_back({1, 2, 0, 3, 4, 5, 6, 7, 8});
        shor.aut_gens.push_back({3, 4, 5, 6, 7, 8, 0, 1, 2});

        auto r3 = run_full_gpu_certification(ws, shor, 3, SideMode::BOTH, 0, 30.0, "shor_D3", gpu_name);
        require_selftest(!r3.hard_abort && r3.passed && r3.dx_lb == 3 && r3.dz_lb == 3,
                         "Shor D=3 PASS (wt-2 Z-stabilizers excluded)");
        auto r4 = run_full_gpu_certification(ws, shor, 4, SideMode::BOTH, 0, 30.0, "shor_D4", gpu_name);
        require_selftest(!r4.hard_abort && !r4.passed && r4.dx_lb == 3 && r4.dz_lb == 3,
                         "Shor D=4 FAIL wt-3");
        std::cout << "  [PASS] 3/8 Shor [[9,1,3]] degenerate CSS (wt-2 Z-stabs excluded; D=3 PASS, D=4 FAIL)\n";
    }

    // ------------------------------------------------------------------------
    // 4. Asymmetric QRM [[15, 1, 3/7]] (T11a): d_X = 7, d_Z = 3 & swapped
    // ------------------------------------------------------------------------
    {
        CssCode qrm;
        qrm.n = 15;
        qrm.nw_bits = 1;
        for (int b = 0; b < 4; ++b) {
            BitVec row;
            for (int v = 1; v <= 15; ++v) if ((v >> b) & 1) row.set1(v - 1);
            qrm.Hx_orig.push_back(row);
            qrm.Hz_orig.push_back(row);
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                BitVec row;
                for (int v = 1; v <= 15; ++v) if (((v >> a) & 1) && ((v >> b) & 1)) row.set1(v - 1);
                qrm.Hz_orig.push_back(row);
            }
        }
        auto ra8 = run_full_gpu_certification(ws, qrm, 8, SideMode::BOTH, 0, 30.0, "qrm_D8", gpu_name);
        require_selftest(!ra8.hard_abort && !ra8.passed && ra8.dx_lb == 7 && ra8.dz_lb == 3,
                         "QRM [[15,1,3/7]] exact dx=7, dz=3");
        std::swap(qrm.Hx_orig, qrm.Hz_orig);
        auto rb8 = run_full_gpu_certification(ws, qrm, 8, SideMode::BOTH, 0, 30.0, "qrm_swap_D8", gpu_name);
        require_selftest(!rb8.hard_abort && !rb8.passed && rb8.dx_lb == 3 && rb8.dz_lb == 7,
                         "Swapped QRM [[15,1,3/7]] exact dx=3, dz=7");
        std::cout << "  [PASS] 4/8 Asymmetric QRM [[15,1]] (d_X=7,d_Z=3 & swapped d_X=3,d_Z=7)\n";
    }

    // ------------------------------------------------------------------------
    // 5. Multi-Block O_1-Only Logical + Fake pi & Rank-Deficient Lz Reject (T10, T11b)
    // ------------------------------------------------------------------------
    {
        CssCode tb;
        tb.n = 14;
        tb.nw_bits = 1;
        const int h4[3][4] = {{3, 4, 5, 6}, {1, 2, 5, 6}, {0, 2, 4, 6}};
        for (int off : {0, 7}) {
            for (int r = 0; r < 3; ++r) {
                BitVec row;
                for (int j = 0; j < 4; ++j) row.set1(off + h4[r][j]);
                tb.Hx_orig.push_back(row);
                tb.Hz_orig.push_back(row);
            }
        }
        tb.Hx_orig.push_back(make_bv_ones({0, 1, 2, 3, 4, 5, 6})); // kill logical in O_0
        const int cyc7[7] = {1, 3, 5, 2, 0, 6, 4};
        std::vector<int> g0(14), g1(14);
        for (int i = 0; i < 7; ++i) {
            g0[i] = cyc7[i]; g0[7 + i] = 7 + i;
            g1[i] = i;       g1[7 + i] = 7 + cyc7[i];
        }
        tb.aut_gens = {g0, g1};
        auto r_tb = run_full_gpu_certification(ws, tb, 4, SideMode::BOTH, 0, 30.0, "twoblock_O1", gpu_name);
        require_selftest(!r_tb.hard_abort && !r_tb.passed && r_tb.dx_lb == 3 && r_tb.dz_lb == 3,
                         "Two-block O_1-only wt-3 logical");
        for (int q : r_tb.x_witness_qubits) require_selftest(q >= 7, "X-witness strictly in O_1");

        // Fake pi violating rs(Hx) -> MUST hard-abort
        CssCode fake_hx;
        fake_hx.n = 6;
        fake_hx.Hx_orig.push_back(make_bv_ones({0, 1}));
        fake_hx.Hz_orig.push_back(make_bv_ones({0, 1, 2, 3}));
        fake_hx.aut_gens.push_back({0, 2, 1, 3, 4, 5});
        require_selftest(run_full_gpu_certification(ws, fake_hx, 2, SideMode::BOTH, 0, 10.0).hard_abort,
                         "Fake pi violating Hx must hard-abort");

        // Fake pi violating rs(Hz) -> MUST hard-abort
        std::swap(fake_hx.Hx_orig, fake_hx.Hz_orig);
        require_selftest(run_full_gpu_certification(ws, fake_hx, 2, SideMode::BOTH, 0, 10.0).hard_abort,
                         "Fake pi violating Hz must hard-abort");

        // Corrupted rank-deficient Lz -> MUST hard-abort
        CssCode bad_lz = load_css_from_json_str(
            "{\"n\":4,\"Hx\":[[1,1,1,1]],\"Hz\":[[1,1,1,1]],\"Lz\":[[1,1,0,0],[0,0,1,1]]}"
        );
        require_selftest(run_full_gpu_certification(ws, bad_lz, 2, SideMode::BOTH, 0, 10.0).hard_abort,
                         "Rank-deficient [Hz;Lz] must hard-abort");
        std::cout << "  [PASS] 5/8 Multi-block O_1-only logical + fake-pi (Hx & Hz) & rank-deficient Lz hard-reject\n";
    }

    // ------------------------------------------------------------------------
    // 6. Full 128-Bit hi-Word MSB Syndrome Gate (n=123, rZ=120, bit 119 in hi!)
    // ------------------------------------------------------------------------
    {
        CssCode msb128;
        msb128.n = 123;
        for (int q = 0; q < 119; ++q) msb128.Hz_orig.push_back(make_bv_ones({q}));
        msb128.Hz_orig.push_back(make_bv_ones({119, 120, 121, 122}));
        msb128.Hx_orig.push_back(make_bv_ones({119, 120, 121, 122}));
        auto rm2 = run_full_gpu_certification(ws, msb128, 2, SideMode::BOTH, 0, 30.0, "msb128_D2", gpu_name);
        require_selftest(!rm2.hard_abort && rm2.passed && rm2.rZ == 120, "128-bit rZ=120 D=2 PASS");
        auto rm3 = run_full_gpu_certification(ws, msb128, 3, SideMode::BOTH, 0, 30.0, "msb128_D3", gpu_name);
        require_selftest(!rm3.hard_abort && !rm3.passed && rm3.dx_lb == 2 && rm3.dz_lb == 2,
                         "128-bit rZ=120 D=3 FAIL wt-2");
        std::cout << "  [PASS] 6/8 Full 128-bit Syn128.hi MSB gate (n=123, rZ=120, bit 119)\n";
    }

    // ------------------------------------------------------------------------
    // 7. Gross [[144, 12, 12]] (Z_12 x Z_6, rX=66, rZ=66 > 64!) Intact + Drop-1 (T9c)
    // ------------------------------------------------------------------------
    {
        auto idx12_6 = [](int blk, int x, int y) {
            x = ((x % 12) + 12) % 12;
            y = ((y % 6) + 6) % 6;
            return blk * 72 + x * 6 + y;
        };
        CssCode gross;
        gross.n = 144;
        for (int x = 0; x < 12; ++x) {
            for (int y = 0; y < 6; ++y) {
                BitVec rx;
                rx.set1(idx12_6(0, x + 3, y));
                rx.set1(idx12_6(0, x, y + 1));
                rx.set1(idx12_6(0, x, y + 2));
                rx.set1(idx12_6(1, x, y + 3));
                rx.set1(idx12_6(1, x + 1, y));
                rx.set1(idx12_6(1, x + 2, y));
                gross.Hx_orig.push_back(rx);

                BitVec rz;
                rz.set1(idx12_6(0, x, y - 3));
                rz.set1(idx12_6(0, x - 1, y));
                rz.set1(idx12_6(0, x - 2, y));
                rz.set1(idx12_6(1, x - 3, y));
                rz.set1(idx12_6(1, x, y - 1));
                rz.set1(idx12_6(1, x, y - 2));
                gross.Hz_orig.push_back(rz);
            }
        }
        std::vector<int> gx(144), gy(144);
        for (int blk = 0; blk < 2; ++blk) {
            for (int x = 0; x < 12; ++x) {
                for (int y = 0; y < 6; ++y) {
                    gx[idx12_6(blk, x, y)] = idx12_6(blk, x + 1, y);
                    gy[idx12_6(blk, x, y)] = idx12_6(blk, x, y + 1);
                }
            }
        }
        gross.aut_gens = {gx, gy};

        // 7a. Intact Gross [[144, 12, 12]] at D = 12 (GPU Band 2, r=66 > 64, |G|=72, t=2)
        auto rg_ok = run_full_gpu_certification(ws, gross, 12, SideMode::BOTH, 0, 120.0, "gross144_intact_D12", gpu_name);
        require_selftest(!rg_ok.hard_abort && rg_ok.passed && rg_ok.k == 12 &&
                         rg_ok.rX == 66 && rg_ok.rZ == 66 && rg_ok.dx_lb == 12 && rg_ok.dz_lb == 12,
                         "Gross [[144,12,12]] intact D=12 must PASS on GPU");

        // 7b. Drop 1 independent row of Hz -> rZ = 65, k = 13 -> MUST FAIL D = 12!
        RrefBasis hz_ind_Finder;
        std::vector<BitVec> ind_hz;
        for (const auto& row : gross.Hz_orig) {
            std::vector<BitVec> trial = ind_hz;
            trial.push_back(row);
            hz_ind_Finder.build(144, trial);
            if (hz_ind_Finder.rank > static_cast<int>(ind_hz.size())) {
                ind_hz.push_back(row);
            }
        }
        require_selftest(ind_hz.size() == 66, "Gross Hz must have 66 independent rows");
        ind_hz.pop_back(); // 65 rows -> drop-1!

        CssCode gross_drop1;
        gross_drop1.n = 144;
        gross_drop1.Hx_orig = gross.Hx_orig;
        gross_drop1.Hz_orig = ind_hz;
        // Note: drop-1 breaks translation invariance (no aut_gens)
        auto rg_drop = run_full_gpu_certification(ws, gross_drop1, 12, SideMode::BOTH, 0, 120.0, "gross144_drop1_D12", gpu_name);
        require_selftest(!rg_drop.hard_abort && !rg_drop.passed && rg_drop.k == 13 &&
                         rg_drop.dx_lb == 7 && rg_drop.dz_lb == 6 &&
                         rg_drop.has_x_witness && rg_drop.has_z_witness,
                         "Gross [[144,12,12]] drop-1 MUST FAIL D=12 with exact dx=7, dz=6");
        std::cout << "  [PASS] 7/8 Gross [[144,12,12]] (r=66 128b GPU Band 2: intact D=12 PASS, drop-1 D=12 FAIL dx=7,dz=6)\n";
    }

    // ------------------------------------------------------------------------
    // 8. End-to-End D = 16 GPU Band 3 (4+3 / 4+0..3) Gate + Conservation Check!
    //    [[32, 1, 2/16]] (16 pairs, 32,768 degenerate wt<=14 Z-stabs): --side Z D=16 PASS!
    //    [[30, 1, 2/15]] (15 pairs,  6,435 degenerate wt<=14 Z-stabs): --side Z D=16 FAIL dz=15!
    // ------------------------------------------------------------------------
    {
        auto build_pair_chain = [](int m_pairs) {
            CssCode c;
            c.n = 2 * m_pairs;
            for (int i = 0; i < m_pairs; ++i) {
                c.Hz_orig.push_back(make_bv_ones({2 * i, 2 * i + 1}));
            }
            for (int i = 0; i < m_pairs - 1; ++i) {
                c.Hx_orig.push_back(make_bv_ones({2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3}));
            }
            // Cyclic pair shift + pair flip -> transitive 1 orbit of size 2*m_pairs!
            std::vector<int> shift(2 * m_pairs), flip0(2 * m_pairs);
            for (int i = 0; i < m_pairs; ++i) {
                int ni = (i + 1) % m_pairs;
                shift[2 * i] = 2 * ni;
                shift[2 * i + 1] = 2 * ni + 1;
                flip0[2 * i] = 2 * i;
                flip0[2 * i + 1] = 2 * i + 1;
            }
            std::swap(flip0[0], flip0[1]);
            c.aut_gens = {shift, flip0};
            return c;
        };

        CssCode p32 = build_pair_chain(16); // d_Z == 16
        auto rz16_pass = run_full_gpu_certification(ws, p32, 16, SideMode::ONLY_Z, 16, 60.0, "pair32_Z_D16", gpu_name);
        require_selftest(!rz16_pass.hard_abort && rz16_pass.passed && rz16_pass.dz_lb == 16 &&
                         rz16_pass.z_emitted_A > 0ULL && rz16_pass.z_emitted_B > 0ULL &&
                         rz16_pass.has_z_witness && rz16_pass.z_witness_wt == 16,
                         "[[32,1,2/16]] --side Z D=16 Band 3 (4+3/4+0..3) must PASS + emit wt-16 Z witness");

        CssCode p30 = build_pair_chain(15); // d_Z == 15
        auto rz16_fail = run_full_gpu_certification(ws, p30, 16, SideMode::ONLY_Z, 0, 60.0, "pair30_Z_D16", gpu_name);
        require_selftest(!rz16_fail.hard_abort && !rz16_fail.passed && rz16_fail.dz_lb == 15 &&
                         rz16_fail.has_z_witness && rz16_fail.z_witness_wt == 15,
                         "[[30,1,2/15]] --side Z D=16 Band 3 must FAIL with exact dz_lb=15 wt-15 Z witness");
        std::cout << "  [PASS] 8/8 D=16 GPU Band 3 (4+3 / 4+0..3) exact conservation + degenerate stab exclusion (PASS & FAIL)\n";
    }

    std::cout << "SELFTEST_CERT_CSS_INDEP_GPU_R10_PASS\n";
    return 0;
}

} // namespace indep_css_gpu

// ============================================================================
// CLI Entrypoint
// ============================================================================
static void print_usage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  " << prog << " <code.json> <D> [--side X|Z|both] [--out <out.json>] [--json]"
              << " [--max-sec 0] [--find-witness-d <Dw>] [--find-witness] [--device 0]\n"
              << "  " << prog << " --selftest [--device 0]\n";
}

int main(int argc, char** argv) {
    using namespace indep_css_gpu;

    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }

    bool selftest = false;
    bool json_stdout = false;
    double max_sec = 0.0; // 0 = unlimited on GPU unless specified
    int witness_d_req = 0;
    bool auto_witness = false;
    int device_id = 0;
    SideMode side_mode = SideMode::BOTH;
    std::string out_json_path;
    std::vector<std::string> pos_args;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            selftest = true;
        } else if (arg == "--json") {
            json_stdout = true;
        } else if (arg == "--find-witness") {
            auto_witness = true;
        } else if (arg == "--find-witness-d") {
            if (i + 1 >= argc) {
                std::cerr << "HARD_ABORT: --find-witness-d requires an integer\n";
                return 2;
            }
            witness_d_req = std::stoi(argv[++i]);
        } else if (arg == "--max-sec") {
            if (i + 1 >= argc) {
                std::cerr << "HARD_ABORT: --max-sec requires a number\n";
                return 2;
            }
            max_sec = std::stod(argv[++i]);
        } else if (arg == "--side") {
            if (i + 1 >= argc) {
                std::cerr << "HARD_ABORT: --side requires X, Z, or both\n";
                return 2;
            }
            std::string s = argv[++i];
            if (s == "X" || s == "x") side_mode = SideMode::ONLY_X;
            else if (s == "Z" || s == "z") side_mode = SideMode::ONLY_Z;
            else if (s == "both" || s == "BOTH") side_mode = SideMode::BOTH;
            else {
                std::cerr << "HARD_ABORT: invalid --side '" << s << "' (expected X, Z, or both)\n";
                return 2;
            }
        } else if (arg == "--out") {
            if (i + 1 >= argc) {
                std::cerr << "HARD_ABORT: --out requires a file path\n";
                return 2;
            }
            out_json_path = argv[++i];
        } else if (arg == "--device") {
            if (i + 1 >= argc) {
                std::cerr << "HARD_ABORT: --device requires a GPU index\n";
                return 2;
            }
            device_id = std::stoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "HARD_ABORT: unknown flag '" << arg << "'\n";
            return 2;
        } else {
            pos_args.push_back(arg);
        }
    }

    std::string gpu_name = "CUDA_GPU";
    try {
        CUDA_CHECK(cudaSetDevice(device_id));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
        gpu_name = prop.name;
    } catch (const std::exception& ex) {
        std::cerr << "HARD_ABORT: " << ex.what() << "\n";
        return 2;
    }

    if (selftest) {
        try {
            return run_selftest(gpu_name);
        } catch (const std::exception& ex) {
            std::cerr << "SELFTEST_EXCEPTION: " << ex.what() << "\n";
            return 1;
        }
    }

    if (pos_args.size() != 2) {
        print_usage(argv[0]);
        return 2;
    }

    const std::string json_path = pos_args[0];
    int target_d = 0;
    try {
        size_t idx = 0;
        target_d = std::stoi(pos_args[1], &idx);
        if (idx != pos_args[1].size() || target_d < 1) throw std::runtime_error("bad D");
    } catch (...) {
        FullGpuCertReport rep;
        rep.hard_abort = true;
        rep.error_msg = "invalid target distance D='" + pos_args[1] + "'";
        emit_report(rep, json_stdout, out_json_path);
        return 2;
    }

    if (auto_witness && witness_d_req == 0) {
        witness_d_req = target_d;
    }

    try {
        std::ifstream ifs(json_path);
        if (!ifs) throw std::runtime_error("cannot open JSON file: " + json_path);
        std::ostringstream ss;
        ss << ifs.rdbuf();

        CssCode code = load_css_from_json_str(ss.str());
        GpuWorkspace ws;
        FullGpuCertReport rep = run_full_gpu_certification(
            ws, code, target_d, side_mode, witness_d_req, max_sec, json_path, gpu_name
        );
        emit_report(rep, json_stdout, out_json_path);

        if (rep.hard_abort) return 2;
        if (rep.timed_out) return 3;
        return 0;
    } catch (const std::exception& ex) {
        FullGpuCertReport rep;
        rep.hard_abort = true;
        rep.error_msg = ex.what();
        try {
            emit_report(rep, json_stdout, out_json_path);
        } catch (...) {
            std::cerr << "HARD_ABORT: " << ex.what() << "\n";
        }
        return 2;
    }
}
