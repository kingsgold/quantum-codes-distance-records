// cert_gb_rref_indep_gpu_r11.cu
//
// Standalone clean-room CUDA C++17 minimum-distance certifier for 2-block CSS codes
// of length n = 2 * m (m <= 128), using PURE GF(2) RREF block linear elimination
// and a GF(2) dual quotient linear map (zero polynomial / CRT algebra).
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_75 cert_gb_rref_indep_gpu_r11.cu -o cert_gb_rref_indep_gpu_r11
//
// CLI:
//   ./cert_gb_rref_indep_gpu_r11 --selftest
//   ./cert_gb_rref_indep_gpu_r11 <code.json> <D> [--side X|Z|both] [--no-aut] [--out <out.json>] [--max-hits 64]

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA ERROR at %s:%d in %s: %s\n", __FILE__, __LINE__,  \
                         #call, cudaGetErrorString(err__));                              \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

namespace {

constexpr int MAX_M = 128;
constexpr int MAX_N = 256;
constexpr int MAX_DFREE = 10;
constexpr int MAX_F_COMB = (1 << MAX_DFREE); // 1024
constexpr int MAX_K = 32;
constexpr int GPU_BLOCK_SIZE = 128;

// -----------------------------------------------------------------------------
// Compact 128-bit and 256-bit GF(2) bitvectors
// -----------------------------------------------------------------------------

struct Bv128 {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
};

inline void bv128_set(Bv128 &v, int bit) {
    if (bit < 64) {
        v.lo |= (1ULL << bit);
    } else {
        v.hi |= (1ULL << (bit - 64));
    }
}

inline int bv128_get(const Bv128 &v, int bit) {
    if (bit < 64) {
        return static_cast<int>((v.lo >> bit) & 1ULL);
    }
    return static_cast<int>((v.hi >> (bit - 64)) & 1ULL);
}

inline Bv128 bv128_xor(const Bv128 &a, const Bv128 &b) {
    return Bv128{a.lo ^ b.lo, a.hi ^ b.hi};
}

inline int bv128_popc(const Bv128 &v) {
    return __builtin_popcountll(v.lo) + __builtin_popcountll(v.hi);
}

struct Bv256 {
    uint64_t w[4] = {0ULL, 0ULL, 0ULL, 0ULL};
};

inline void bv256_set(Bv256 &v, int bit) {
    v.w[bit >> 6] |= (1ULL << (bit & 63));
}

inline void bv256_clear(Bv256 &v, int bit) {
    v.w[bit >> 6] &= ~(1ULL << (bit & 63));
}

inline int bv256_get(const Bv256 &v, int bit) {
    return static_cast<int>((v.w[bit >> 6] >> (bit & 63)) & 1ULL);
}

inline Bv256 bv256_xor(const Bv256 &a, const Bv256 &b) {
    Bv256 out;
    out.w[0] = a.w[0] ^ b.w[0];
    out.w[1] = a.w[1] ^ b.w[1];
    out.w[2] = a.w[2] ^ b.w[2];
    out.w[3] = a.w[3] ^ b.w[3];
    return out;
}

inline void bv256_xor_inplace(Bv256 &a, const Bv256 &b) {
    a.w[0] ^= b.w[0];
    a.w[1] ^= b.w[1];
    a.w[2] ^= b.w[2];
    a.w[3] ^= b.w[3];
}

inline bool bv256_is_zero(const Bv256 &v) {
    return (v.w[0] | v.w[1] | v.w[2] | v.w[3]) == 0ULL;
}

inline bool bv256_eq(const Bv256 &a, const Bv256 &b) {
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2] && a.w[3] == b.w[3];
}

inline int bv256_popc(const Bv256 &v) {
    return __builtin_popcountll(v.w[0]) + __builtin_popcountll(v.w[1]) +
           __builtin_popcountll(v.w[2]) + __builtin_popcountll(v.w[3]);
}

inline int bv256_dot_mod2(const Bv256 &a, const Bv256 &b) {
    uint64_t x = (a.w[0] & b.w[0]) ^ (a.w[1] & b.w[1]) ^
                 (a.w[2] & b.w[2]) ^ (a.w[3] & b.w[3]);
    return __builtin_popcountll(x) & 1;
}

inline Bv256 pack_blocks_to_bv256(const Bv128 &x0, const Bv128 &x1, int m) {
    Bv256 out;
    for (int i = 0; i < m; ++i) {
        if (bv128_get(x0, i)) bv256_set(out, i);
        if (bv128_get(x1, i)) bv256_set(out, m + i);
    }
    return out;
}

inline void unpack_bv256_to_blocks(const Bv256 &v, int m, Bv128 &x0, Bv128 &x1) {
    x0 = Bv128{};
    x1 = Bv128{};
    for (int i = 0; i < m; ++i) {
        if (bv256_get(v, i)) bv128_set(x0, i);
        if (bv256_get(v, m + i)) bv128_set(x1, i);
    }
}

uint64_t binom_u64(int n, int r) {
    if (r < 0 || n < 0 || r > n) return 0ULL;
    if (r == 0 || r == n) return 1ULL;
    if (r > n - r) r = n - r;
    unsigned __int128 acc = 1;
    for (int i = 0; i < r; ++i) {
        acc = (acc * static_cast<unsigned __int128>(n - i)) /
              static_cast<unsigned __int128>(i + 1);
        if (acc > static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max())) {
            std::fprintf(stderr, "ERROR: binomial C(%d, %d) overflows uint64_t\n", n, r);
            std::exit(1);
        }
    }
    return static_cast<uint64_t>(acc);
}

// -----------------------------------------------------------------------------
// Minimal standalone recursive-descent JSON parser
// -----------------------------------------------------------------------------

struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_INT, J_FLOAT, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b_val = false;
    int64_t i_val = 0;
    double f_val = 0.0;
    std::string s_val;
    std::vector<JsonVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonVal> obj_vals;

    void set_obj_field(const std::string &k, JsonVal &&v) {
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == k) {
                obj_vals[i] = std::move(v);
                return;
            }
        }
        obj_keys.push_back(k);
        obj_vals.push_back(std::move(v));
    }

    const JsonVal *find_obj_field(const std::string &k) const {
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == k) return &obj_vals[i];
        }
        return nullptr;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string &src) : s_(src), pos_(0) {}

    JsonVal parse_document() {
        skip_ws();
        JsonVal v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            fail("unexpected trailing characters in JSON");
        }
        return v;
    }

private:
    std::string s_;
    size_t pos_;

    [[noreturn]] void fail(const std::string &msg) const {
        std::fprintf(stderr, "JSON PARSE ERROR at byte %zu: %s\n", pos_, msg.c_str());
        std::exit(1);
    }

    void skip_ws() {
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) fail("unexpected end of JSON input");
        return s_[pos_];
    }

    char get() {
        if (pos_ >= s_.size()) fail("unexpected end of JSON input");
        return s_[pos_++];
    }

    bool match_kw(const char *kw) {
        size_t len = std::strlen(kw);
        if (pos_ + len <= s_.size() && s_.compare(pos_, len, kw) == 0) {
            pos_ += len;
            return true;
        }
        return false;
    }

    JsonVal parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::J_STR;
            v.s_val = parse_string();
            return v;
        }
        if (c == 't') {
            if (!match_kw("true")) fail("invalid token starting with 't'");
            JsonVal v;
            v.type = JsonVal::J_BOOL;
            v.b_val = true;
            return v;
        }
        if (c == 'f') {
            if (!match_kw("false")) fail("invalid token starting with 'f'");
            JsonVal v;
            v.type = JsonVal::J_BOOL;
            v.b_val = false;
            return v;
        }
        if (c == 'n') {
            if (!match_kw("null")) fail("invalid token starting with 'n'");
            JsonVal v;
            v.type = JsonVal::J_NULL;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        fail(std::string("unexpected character '") + c + "'");
    }

    std::string parse_string() {
        if (get() != '"') fail("expected '\"'");
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) fail("truncated \\uXXXX escape");
                        unsigned int code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = get();
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else fail("invalid hex digit in \\uXXXX");
                        }
                        if (code <= 0x7Fu) out.push_back(static_cast<char>(code));
                        else out.push_back('?');
                        break;
                    }
                    default:
                        fail("unknown string escape");
                }
            } else {
                out.push_back(c);
            }
        }
        fail("unterminated string literal");
    }

    JsonVal parse_number() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            fail("malformed number");
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                fail("malformed fractional number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                fail("malformed exponent in number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        std::string tok = s_.substr(start, pos_ - start);
        JsonVal v;
        if (is_float) {
            v.type = JsonVal::J_FLOAT;
            v.f_val = std::stod(tok);
        } else {
            v.type = JsonVal::J_INT;
            v.i_val = std::stoll(tok);
            v.f_val = static_cast<double>(v.i_val);
        }
        return v;
    }

    JsonVal parse_array() {
        if (get() != '[') fail("expected '['");
        JsonVal v;
        v.type = JsonVal::J_ARR;
        skip_ws();
        if (peek() == ']') {
            get();
            return v;
        }
        while (true) {
            v.arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') fail("expected ',' or ']' in array");
        }
        return v;
    }

    JsonVal parse_object() {
        if (get() != '{') fail("expected '{'");
        JsonVal v;
        v.type = JsonVal::J_OBJ;
        skip_ws();
        if (peek() == '}') {
            get();
            return v;
        }
        while (true) {
            skip_ws();
            if (peek() != '"') fail("expected string key in object");
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') fail("expected ':' after object key");
            v.set_obj_field(key, parse_value());
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') fail("expected ',' or '}' in object");
        }
        return v;
    }
};

std::string json_escape(const std::string &s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

// -----------------------------------------------------------------------------
// CSS Code representation & pure GF(2) RREF engine
// -----------------------------------------------------------------------------

struct CssCode {
    int n = 0;
    int m = 0;
    std::vector<Bv256> Hx_raw;
    std::vector<Bv256> Hz_raw;
};

struct RrefResult {
    int rank = 0;
    std::vector<Bv256> rows;     // length == rank, full Gauss-Jordan reduced rows
    std::vector<int> piv_cols;   // length == rank, ordered according to col_order priority
    std::vector<int> free_cols;  // remaining columns from col_order
};

RrefResult gf2_rref(const std::vector<Bv256> &mat, const std::vector<int> &col_order) {
    std::vector<Bv256> work = mat;
    const int nrows = static_cast<int>(work.size());
    RrefResult res;
    int r = 0;
    for (int col : col_order) {
        int piv = -1;
        for (int i = r; i < nrows; ++i) {
            if (bv256_get(work[i], col)) {
                piv = i;
                break;
            }
        }
        if (piv < 0) {
            res.free_cols.push_back(col);
            continue;
        }
        if (piv != r) {
            std::swap(work[r], work[piv]);
        }
        for (int i = 0; i < nrows; ++i) {
            if (i != r && bv256_get(work[i], col)) {
                bv256_xor_inplace(work[i], work[r]);
            }
        }
        res.piv_cols.push_back(col);
        ++r;
    }
    res.rank = r;
    res.rows.assign(work.begin(), work.begin() + r);
    return res;
}

std::vector<int> natural_col_order(int n) {
    std::vector<int> cols(n);
    for (int i = 0; i < n; ++i) cols[i] = i;
    return cols;
}

// Standalone independent GF(2) rowspace membership check from raw matrix
bool is_in_rowspace_indep(const std::vector<Bv256> &H_raw, int n, Bv256 v) {
    RrefResult rr = gf2_rref(H_raw, natural_col_order(n));
    for (int a = 0; a < rr.rank; ++a) {
        int pc = rr.piv_cols[a];
        if (bv256_get(v, pc)) {
            bv256_xor_inplace(v, rr.rows[a]);
        }
    }
    return bv256_is_zero(v);
}

// Verify Hx * Hz^T == 0 (mod 2)
void verify_css_orthogonality_or_die(const CssCode &code) {
    for (size_t rx = 0; rx < code.Hx_raw.size(); ++rx) {
        for (size_t rz = 0; rz < code.Hz_raw.size(); ++rz) {
            if (bv256_dot_mod2(code.Hx_raw[rx], code.Hz_raw[rz]) != 0) {
                std::fprintf(stderr,
                             "ERROR: CSS orthogonality check failed: Hx[%zu] . Hz[%zu] == 1 (mod 2)\n",
                             rx, rz);
                std::exit(1);
            }
        }
    }
}

// Cyclic block-shift: q -> (q / m) * m + ((q % m) + 1) % m
Bv256 cyclic_block_shift_vec(const Bv256 &v, int m) {
    Bv256 out;
    for (int b = 0; b < 2; ++b) {
        int base = b * m;
        for (int i = 0; i < m; ++i) {
            if (bv256_get(v, base + i)) {
                int dst = base + ((i + 1) % m);
                bv256_set(out, dst);
            }
        }
    }
    return out;
}

bool is_cyclic_block_shift_invariant(const std::vector<Bv256> &H_raw, int n, int m) {
    RrefResult rr = gf2_rref(H_raw, natural_col_order(n));
    auto check_in_rs = [&](Bv256 v) -> bool {
        for (int a = 0; a < rr.rank; ++a) {
            int pc = rr.piv_cols[a];
            if (bv256_get(v, pc)) {
                bv256_xor_inplace(v, rr.rows[a]);
            }
        }
        return bv256_is_zero(v);
    };
    for (const Bv256 &row : H_raw) {
        if (!check_in_rs(cyclic_block_shift_vec(row, m))) return false;
    }
    for (const Bv256 &row : rr.rows) {
        if (!check_in_rs(cyclic_block_shift_vec(row, m))) return false;
    }
    return true;
}

// Compute nullspace basis of H_chk (dimension = n - rank(H_chk))
std::vector<Bv256> gf2_nullspace_basis(const std::vector<Bv256> &H_chk_raw, int n) {
    RrefResult rr = gf2_rref(H_chk_raw, natural_col_order(n));
    std::vector<Bv256> basis;
    basis.reserve(rr.free_cols.size());
    for (int fc : rr.free_cols) {
        Bv256 vec;
        bv256_set(vec, fc);
        for (int a = 0; a < rr.rank; ++a) {
            if (bv256_get(rr.rows[a], fc)) {
                bv256_set(vec, rr.piv_cols[a]);
            }
        }
        basis.push_back(vec);
    }
    return basis;
}

// Build k-dimensional dual quotient linear map L_rows[0..k-1] on F_2^n such that:
//   (1) L_rows[r] . s == 0 (mod 2) for all s in rowspace(H_stab)
//   (2) For every v in ker(H_chk), (L_rows * v^T == 0 mod 2) <==> (v in rowspace(H_stab))
//   (3) logical_reps[0..k-1] in ker(H_chk) \ rowspace(H_stab) satisfy L_rows[r'] . logical_reps[r] == delta_{r',r}.
struct QuotientMap {
    int k = 0;
    int r_chk = 0;
    int r_stab = 0;
    std::vector<Bv256> L_rows;
    std::vector<Bv256> logical_reps;
};

QuotientMap build_dual_quotient_map(const std::vector<Bv256> &H_chk_raw,
                                    const std::vector<Bv256> &H_stab_raw,
                                    int n) {
    std::vector<int> nat = natural_col_order(n);
    RrefResult rr_chk = gf2_rref(H_chk_raw, nat);
    RrefResult rr_stab = gf2_rref(H_stab_raw, nat);

    const int dim_ker = n - rr_chk.rank;
    const int k = dim_ker - rr_stab.rank;
    if (k < 0 || k > MAX_K) {
        std::fprintf(stderr,
                     "ERROR: unsupported logical dimension k=%d (n=%d, r_chk=%d, r_stab=%d; require 0 <= k <= %d)\n",
                     k, n, rr_chk.rank, rr_stab.rank, MAX_K);
        std::exit(1);
    }

    QuotientMap qm;
    qm.k = k;
    qm.r_chk = rr_chk.rank;
    qm.r_stab = rr_stab.rank;
    if (k == 0) {
        return qm;
    }

    // Projection pi_S(v): reduce v modulo RREF(H_stab)
    auto pi_S = [&](Bv256 v) -> Bv256 {
        for (int a = 0; a < rr_stab.rank; ++a) {
            int pc = rr_stab.piv_cols[a];
            if (bv256_get(v, pc)) {
                bv256_xor_inplace(v, rr_stab.rows[a]);
            }
        }
        return v;
    };

    std::vector<Bv256> ker_basis = gf2_nullspace_basis(H_chk_raw, n);
    if (static_cast<int>(ker_basis.size()) != dim_ker) {
        std::fprintf(stderr, "INTERNAL ERROR: ker_basis size mismatch\n");
        std::exit(2);
    }

    // Perform RREF on M = [pi_S(ker_basis[j])] while tracking preimages in ker(H_chk)
    std::vector<Bv256> M(dim_ker);
    std::vector<Bv256> preimg = ker_basis;
    for (int j = 0; j < dim_ker; ++j) {
        M[j] = pi_S(ker_basis[j]);
    }

    std::vector<int> q_piv_cols;
    int r = 0;
    for (int col = 0; col < n; ++col) {
        int piv = -1;
        for (int i = r; i < dim_ker; ++i) {
            if (bv256_get(M[i], col)) {
                piv = i;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != r) {
            std::swap(M[r], M[piv]);
            std::swap(preimg[r], preimg[piv]);
        }
        for (int i = 0; i < dim_ker; ++i) {
            if (i != r && bv256_get(M[i], col)) {
                bv256_xor_inplace(M[i], M[r]);
                bv256_xor_inplace(preimg[i], preimg[r]);
            }
        }
        q_piv_cols.push_back(col);
        ++r;
    }

    if (r != k) {
        std::fprintf(stderr,
                     "INTERNAL ERROR: quotient rank r=%d != k=%d (H_stab not contained in ker(H_chk)?)\n",
                     r, k);
        std::exit(2);
    }

    // Linear functional L_t(v) = (pi_S(v))[ell_t] = v[ell_t] ^ XOR_{a : rr_stab.rows[a][ell_t]==1} v[c_a]
    qm.L_rows.resize(k);
    qm.logical_reps.assign(preimg.begin(), preimg.begin() + k);
    for (int t = 0; t < k; ++t) {
        int ell = q_piv_cols[t];
        Bv256 L;
        bv256_set(L, ell);
        for (int a = 0; a < rr_stab.rank; ++a) {
            if (bv256_get(rr_stab.rows[a], ell)) {
                bv256_set(L, rr_stab.piv_cols[a]);
            }
        }
        qm.L_rows[t] = L;
    }

    // Verify L_rows vanish on every raw row of H_stab and produce identity matrix on logical_reps
    for (size_t idx = 0; idx < H_stab_raw.size(); ++idx) {
        for (int t = 0; t < k; ++t) {
            if (bv256_dot_mod2(qm.L_rows[t], H_stab_raw[idx]) != 0) {
                std::fprintf(stderr, "INTERNAL ERROR: L_rows[%d] nonzero on H_stab_raw[%zu]\n", t, idx);
                std::exit(2);
            }
        }
    }
    for (int r_idx = 0; r_idx < k; ++r_idx) {
        const Bv256 &rep = qm.logical_reps[r_idx];
        for (const Bv256 &chk : H_chk_raw) {
            if (bv256_dot_mod2(chk, rep) != 0) {
                std::fprintf(stderr, "INTERNAL ERROR: logical_rep[%d] not in ker(H_chk)\n", r_idx);
                std::exit(2);
            }
        }
        for (int t = 0; t < k; ++t) {
            int expected = (t == r_idx) ? 1 : 0;
            if (bv256_dot_mod2(qm.L_rows[t], rep) != expected) {
                std::fprintf(stderr, "INTERNAL ERROR: L_rows[%d] . logical_rep[%d] != %d\n",
                             t, r_idx, expected);
                std::exit(2);
            }
        }
    }

    return qm;
}

uint32_t eval_L_syndrome(const std::vector<Bv256> &L_rows, const Bv256 &v) {
    uint32_t sig = 0u;
    for (size_t t = 0; t < L_rows.size(); ++t) {
        if (bv256_dot_mod2(L_rows[t], v)) {
            sig |= (1u << t);
        }
    }
    return sig;
}

// -----------------------------------------------------------------------------
// Pass 0 / Pass 1 Pure GF(2) RREF Block Elimination & Pre-flight Host Checks
// -----------------------------------------------------------------------------

struct PassElimination {
    int pass_id = 0; // 0: x_0 primary (block 0), x_1 eliminated (block 1); 1: symmetric
    int m = 0;
    int r_chk = 0;
    int d_free = 0;
    int num_f = 0;
    std::vector<int> sec_piv_bits;  // length r_chk, in [0..m-1]
    std::vector<int> sec_free_bits; // length d_free, in [0..m-1]
    Bv128 A[MAX_M];                 // A[i] contribution of pri[i] to sec[0..m-1]
    Bv128 F_basis[MAX_DFREE];       // F_basis[t] basis vector in sec[0..m-1]
    uint32_t sig_x[MAX_M] = {0};    // k-bit quotient syndrome of (e_i, A[i]) or (A[i], e_i)
    uint32_t sig_f_basis[MAX_DFREE] = {0};
    Bv128 F_comb[MAX_F_COMB];       // precomputed XOR over all ff in [0, 2^{d_free})
    uint32_t sig_f_comb[MAX_F_COMB] = {0};
};

PassElimination build_and_verify_pass_elimination(
    const std::vector<Bv256> &H_chk_raw,
    const std::vector<Bv256> &H_stab_raw,
    const QuotientMap &qm,
    int m,
    int pass_id,
    const char *side_label) {

    const int n = 2 * m;
    const int pri_offset = (pass_id == 0) ? 0 : m;
    const int sec_offset = (pass_id == 0) ? m : 0;

    // Column order: secondary block FIRST, primary block SECOND
    std::vector<int> col_order;
    col_order.reserve(n);
    for (int j = 0; j < m; ++j) col_order.push_back(sec_offset + j);
    for (int i = 0; i < m; ++i) col_order.push_back(pri_offset + i);

    RrefResult rr = gf2_rref(H_chk_raw, col_order);

    // Verify ALL r_chk pivots lie inside the secondary block
    for (int r = 0; r < rr.rank; ++r) {
        int pc = rr.piv_cols[r];
        if (pc < sec_offset || pc >= sec_offset + m) {
            std::fprintf(stderr,
                         "ERROR [%s pass %d]: pivot %d (col %d) fell outside secondary block [%d..%d]; "
                         "rank(H_chk)=%d cannot be eliminated purely via secondary block.\n",
                         side_label, pass_id, r, pc, sec_offset, sec_offset + m - 1, rr.rank);
            std::exit(1);
        }
    }

    const int d_free = m - rr.rank;
    if (d_free < 0 || d_free > MAX_DFREE) {
        std::fprintf(stderr,
                     "ERROR [%s pass %d]: d_free = m - r_chk = %d - %d = %d exceeds supported limit [0..%d]\n",
                     side_label, pass_id, m, rr.rank, d_free, MAX_DFREE);
        std::exit(1);
    }

    PassElimination pe;
    pe.pass_id = pass_id;
    pe.m = m;
    pe.r_chk = rr.rank;
    pe.d_free = d_free;
    pe.num_f = (1 << d_free);

    std::vector<bool> is_piv_sec(m, false);
    for (int r = 0; r < rr.rank; ++r) {
        int bit = rr.piv_cols[r] - sec_offset;
        pe.sec_piv_bits.push_back(bit);
        is_piv_sec[bit] = true;
    }
    for (int j = 0; j < m; ++j) {
        if (!is_piv_sec[j]) {
            pe.sec_free_bits.push_back(j);
        }
    }
    if (static_cast<int>(pe.sec_free_bits.size()) != d_free) {
        std::fprintf(stderr, "INTERNAL ERROR: sec_free_bits count mismatch\n");
        std::exit(2);
    }

    // Build A[i] for i in [0..m-1]
    for (int i = 0; i < m; ++i) {
        Bv128 a_vec;
        int pri_col = pri_offset + i;
        for (int r = 0; r < rr.rank; ++r) {
            if (bv256_get(rr.rows[r], pri_col)) {
                bv128_set(a_vec, pe.sec_piv_bits[r]);
            }
        }
        pe.A[i] = a_vec;

        Bv128 e_i;
        bv128_set(e_i, i);
        Bv256 full_u = (pass_id == 0) ? pack_blocks_to_bv256(e_i, a_vec, m)
                                      : pack_blocks_to_bv256(a_vec, e_i, m);
        pe.sig_x[i] = eval_L_syndrome(qm.L_rows, full_u);
    }

    // Build F_basis[t] for t in [0..d_free-1]
    for (int t = 0; t < d_free; ++t) {
        Bv128 f_vec;
        int free_bit = pe.sec_free_bits[t];
        int free_col = sec_offset + free_bit;
        bv128_set(f_vec, free_bit);
        for (int r = 0; r < rr.rank; ++r) {
            if (bv256_get(rr.rows[r], free_col)) {
                bv128_set(f_vec, pe.sec_piv_bits[r]);
            }
        }
        pe.F_basis[t] = f_vec;

        Bv128 zero128;
        Bv256 full_w = (pass_id == 0) ? pack_blocks_to_bv256(zero128, f_vec, m)
                                      : pack_blocks_to_bv256(f_vec, zero128, m);
        pe.sig_f_basis[t] = eval_L_syndrome(qm.L_rows, full_w);
    }

    // Precompute all 2^{d_free} combinations
    for (int ff = 0; ff < pe.num_f; ++ff) {
        Bv128 fc;
        uint32_t sc = 0u;
        for (int t = 0; t < d_free; ++t) {
            if ((ff >> t) & 1) {
                fc = bv128_xor(fc, pe.F_basis[t]);
                sc ^= pe.sig_f_basis[t];
            }
        }
        pe.F_comb[ff] = fc;
        pe.sig_f_comb[ff] = sc;
    }
    if (pe.F_comb[0].lo != 0ULL || pe.F_comb[0].hi != 0ULL || pe.sig_f_comb[0] != 0u) {
        std::fprintf(stderr, "INTERNAL ERROR: nonzero F_comb[0]\n");
        std::exit(2);
    }

    auto eval_from_pri_and_ff = [&](const Bv128 &x_pri, int ff, Bv128 &x_sec_out,
                                    uint32_t &sig_out, Bv256 &full_out) {
        Bv128 sec = pe.F_comb[ff];
        uint32_t sig = pe.sig_f_comb[ff];
        for (int i = 0; i < m; ++i) {
            if (bv128_get(x_pri, i)) {
                sec = bv128_xor(sec, pe.A[i]);
                sig ^= pe.sig_x[i];
            }
        }
        x_sec_out = sec;
        sig_out = sig;
        full_out = (pass_id == 0) ? pack_blocks_to_bv256(x_pri, sec, m)
                                  : pack_blocks_to_bv256(sec, x_pri, m);
    };

    // Host self-check 1: 50 random (x_pri, f) vectors satisfy H_chk * v^T == 0
    // AND ((sig != 0) == !is_in_rowspace_indep(H_stab_raw, v))
    std::mt19937_64 rng(0xC0DEC711ULL + static_cast<uint64_t>(pass_id * 997));
    for (int trial = 0; trial < 50; ++trial) {
        Bv128 x_pri;
        for (int i = 0; i < m; ++i) {
            if (rng() & 1ULL) bv128_set(x_pri, i);
        }
        int ff = static_cast<int>(rng() % static_cast<uint64_t>(pe.num_f));
        Bv128 x_sec;
        uint32_t sig = 0u;
        Bv256 full_v;
        eval_from_pri_and_ff(x_pri, ff, x_sec, sig, full_v);

        for (size_t c = 0; c < H_chk_raw.size(); ++c) {
            if (bv256_dot_mod2(H_chk_raw[c], full_v) != 0) {
                std::fprintf(stderr,
                             "INTERNAL ERROR [%s pass %d]: random trial %d failed H_chk * v^T == 0\n",
                             side_label, pass_id, trial);
                std::exit(2);
            }
        }
        bool in_stab = is_in_rowspace_indep(H_stab_raw, n, full_v);
        if ((sig == 0u) != in_stab) {
            std::fprintf(stderr,
                         "INTERNAL ERROR [%s pass %d]: random trial %d sig=%u disagrees with in_stab=%d\n",
                         side_label, pass_id, trial, sig, static_cast<int>(in_stab));
            std::exit(2);
        }
    }

    // Host self-check 2: Every row of H_stab_raw reconstructs exactly and yields sig == 0
    for (size_t r_idx = 0; r_idx < H_stab_raw.size(); ++r_idx) {
        Bv128 x0, x1;
        unpack_bv256_to_blocks(H_stab_raw[r_idx], m, x0, x1);
        const Bv128 &x_pri = (pass_id == 0) ? x0 : x1;
        const Bv128 &x_sec_true = (pass_id == 0) ? x1 : x0;
        int ff = 0;
        for (int t = 0; t < d_free; ++t) {
            if (bv128_get(x_sec_true, pe.sec_free_bits[t])) {
                ff |= (1 << t);
            }
        }
        Bv128 x_sec_rec;
        uint32_t sig = 0u;
        Bv256 full_rec;
        eval_from_pri_and_ff(x_pri, ff, x_sec_rec, sig, full_rec);
        if (!bv256_eq(full_rec, H_stab_raw[r_idx]) || sig != 0u) {
            std::fprintf(stderr,
                         "INTERNAL ERROR [%s pass %d]: H_stab_raw[%zu] reconstruction/sig check failed (sig=%u)\n",
                         side_label, pass_id, r_idx, sig);
            std::exit(2);
        }
    }

    // Host self-check 3: Every logical basis vector reconstructs exactly and yields sig == (1u << t) != 0
    for (int t = 0; t < qm.k; ++t) {
        Bv128 x0, x1;
        unpack_bv256_to_blocks(qm.logical_reps[t], m, x0, x1);
        const Bv128 &x_pri = (pass_id == 0) ? x0 : x1;
        const Bv128 &x_sec_true = (pass_id == 0) ? x1 : x0;
        int ff = 0;
        for (int b = 0; b < d_free; ++b) {
            if (bv128_get(x_sec_true, pe.sec_free_bits[b])) {
                ff |= (1 << b);
            }
        }
        Bv128 x_sec_rec;
        uint32_t sig = 0u;
        Bv256 full_rec;
        eval_from_pri_and_ff(x_pri, ff, x_sec_rec, sig, full_rec);
        if (!bv256_eq(full_rec, qm.logical_reps[t]) || sig != (1u << t)) {
            std::fprintf(stderr,
                         "INTERNAL ERROR [%s pass %d]: logical_rep[%d] sig=%u != expected %u\n",
                         side_label, pass_id, t, sig, (1u << t));
            std::exit(2);
        }
    }

    return pe;
}

// -----------------------------------------------------------------------------
// CUDA __constant__ tables & Reversed Pinning Kernels (x_pri[m - 1] = 1 pinned)
// -----------------------------------------------------------------------------

__constant__ uint64_t c_A_lo[MAX_M];
__constant__ uint64_t c_A_hi[MAX_M];
__constant__ uint32_t c_sig_x[MAX_M];

__constant__ uint64_t c_F_lo[MAX_F_COMB];
__constant__ uint64_t c_F_hi[MAX_F_COMB];
__constant__ uint32_t c_sig_f[MAX_F_COMB];

struct GpuHit {
    uint8_t pass_id;
    uint8_t w_pri;
    uint8_t w_sec;
    uint8_t total_wt;
    uint16_t ff;
    uint16_t pad;
    uint8_t pri_idx[MAX_M];
};

__device__ __forceinline__ void emit_hit_record(
    const GpuHit &hit,
    GpuHit *d_hits,
    uint32_t max_hits,
    uint32_t *d_total_hits,
    uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt,
    uint32_t *d_has_wt) {

    uint32_t slot = atomicAdd(d_total_hits, 1u);
    if (slot < max_hits) {
        d_hits[slot] = hit;
    } else {
        atomicAdd(d_hit_ovf, 1u);
    }
    uint32_t tw = static_cast<uint32_t>(hit.total_wt);
    if (tw <= MAX_N) {
        if (atomicCAS(&d_has_wt[tw], 0u, 1u) == 0u) {
            d_best_by_wt[tw] = hit;
        }
    }
}

__device__ __noinline__ void record_hit_fixed(
    int pass_id, int w_pri, int w_sec, int ff,
    int idx0, int idx1, int idx2, int idx3, int idx4,
    int idx5, int idx6, int idx7, int idx8, int idx9,
    GpuHit *d_hits, uint32_t max_hits,
    uint32_t *d_total_hits, uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt, uint32_t *d_has_wt) {

    GpuHit h;
    h.pass_id = static_cast<uint8_t>(pass_id);
    h.w_pri = static_cast<uint8_t>(w_pri);
    h.w_sec = static_cast<uint8_t>(w_sec);
    h.total_wt = static_cast<uint8_t>(w_pri + w_sec);
    h.ff = static_cast<uint16_t>(ff);
    h.pad = 0;
    if (w_pri > 0) h.pri_idx[0] = static_cast<uint8_t>(idx0);
    if (w_pri > 1) h.pri_idx[1] = static_cast<uint8_t>(idx1);
    if (w_pri > 2) h.pri_idx[2] = static_cast<uint8_t>(idx2);
    if (w_pri > 3) h.pri_idx[3] = static_cast<uint8_t>(idx3);
    if (w_pri > 4) h.pri_idx[4] = static_cast<uint8_t>(idx4);
    if (w_pri > 5) h.pri_idx[5] = static_cast<uint8_t>(idx5);
    if (w_pri > 6) h.pri_idx[6] = static_cast<uint8_t>(idx6);
    if (w_pri > 7) h.pri_idx[7] = static_cast<uint8_t>(idx7);
    if (w_pri > 8) h.pri_idx[8] = static_cast<uint8_t>(idx8);
    if (w_pri > 9) h.pri_idx[9] = static_cast<uint8_t>(idx9);
    emit_hit_record(h, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
}

template <int D_FREE>
__device__ __forceinline__ void eval_leaf_fixed(
    uint64_t lo, uint64_t hi, uint32_t sg,
    int pass_id, int w_pri, int max_w_sec, int dyn_num_f,
    const uint64_t *reg_flo,
    int idx0, int idx1, int idx2, int idx3, int idx4,
    int idx5, int idx6, int idx7, int idx8, int idx9,
    GpuHit *d_hits, uint32_t max_hits,
    uint32_t *d_total_hits, uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt, uint32_t *d_has_wt) {

    if constexpr (D_FREE >= 0) {
        constexpr int NF = (1 << D_FREE);
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int ff = 0; ff < NF; ++ff) {
            uint64_t xlo = (ff == 0) ? lo : (lo ^ reg_flo[ff]);
            int w_lo = __popcll(xlo);
            if (w_lo <= max_w_sec) {
                uint32_t s = (ff == 0) ? sg : (sg ^ c_sig_f[ff]);
                if (s != 0u) {
                    uint64_t xhi = (ff == 0) ? hi : (hi ^ c_F_hi[ff]);
                    int w_sec = w_lo + __popcll(xhi);
                    if (w_sec <= max_w_sec) {
                        record_hit_fixed(pass_id, w_pri, w_sec, ff,
                                         idx0, idx1, idx2, idx3, idx4,
                                         idx5, idx6, idx7, idx8, idx9,
                                         d_hits, max_hits, d_total_hits, d_hit_ovf,
                                         d_best_by_wt, d_has_wt);
                    }
                }
            }
        }
    } else {
        (void)reg_flo;
        for (int ff = 0; ff < dyn_num_f; ++ff) {
            uint64_t xlo = lo ^ c_F_lo[ff];
            int w_lo = __popcll(xlo);
            if (w_lo <= max_w_sec) {
                uint32_t s = sg ^ c_sig_f[ff];
                if (s != 0u) {
                    int w_sec = w_lo + __popcll(hi ^ c_F_hi[ff]);
                    if (w_sec <= max_w_sec) {
                        record_hit_fixed(pass_id, w_pri, w_sec, ff,
                                         idx0, idx1, idx2, idx3, idx4,
                                         idx5, idx6, idx7, idx8, idx9,
                                         d_hits, max_hits, d_total_hits, d_hit_ovf,
                                         d_best_by_wt, d_has_wt);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void cta_reduce_visited(unsigned long long local_vis,
                                                   unsigned long long *d_visited) {
    __shared__ unsigned long long s_vis[GPU_BLOCK_SIZE];
    int tx = threadIdx.x;
    s_vis[tx] = local_vis;
    __syncthreads();
    for (int stride = GPU_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            s_vis[tx] += s_vis[tx + stride];
        }
        __syncthreads();
    }
    if (tx == 0) {
        atomicAdd(d_visited, s_vis[0]);
    }
}

__device__ __forceinline__ void load_shared_A(int m,
                                              uint64_t *s_A_lo,
                                              uint64_t *s_A_hi,
                                              uint32_t *s_sig_x) {
    for (int i = threadIdx.x; i < m; i += GPU_BLOCK_SIZE) {
        s_A_lo[i] = c_A_lo[i];
        s_A_hi[i] = c_A_hi[i];
        s_sig_x[i] = c_sig_x[i];
    }
    __syncthreads();
}

// w = 4..7 kernels over 3-tuples packed as j0 | (j1 << 8) | (j2 << 16), with 0 <= j2 < j1 < j0 <= m - 2
template <int W_PRI, int D_FREE>
__global__ void __launch_bounds__(GPU_BLOCK_SIZE) kernel_tuples3(
    const uint32_t * __restrict__ d_tuples3,
    uint32_t num_tuples,
    int m,
    int pass_id,
    int max_w_sec,
    int dyn_num_f,
    unsigned long long *d_visited,
    GpuHit *d_hits,
    uint32_t max_hits,
    uint32_t *d_total_hits,
    uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt,
    uint32_t *d_has_wt) {

    __shared__ uint64_t s_A_lo[MAX_M];
    __shared__ uint64_t s_A_hi[MAX_M];
    __shared__ uint32_t s_sig_x[MAX_M];
    load_shared_A(m, s_A_lo, s_A_hi, s_sig_x);

    uint64_t reg_flo[(D_FREE >= 0) ? (1 << D_FREE) : 1];
    if constexpr (D_FREE >= 0) {
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int ff = 0; ff < (1 << D_FREE); ++ff) {
            reg_flo[ff] = c_F_lo[ff];
        }
    } else {
        reg_flo[0] = 0ULL;
    }

    const int pin = m - 1;
    unsigned long long local_vis = 0ULL;
    uint32_t tid = blockIdx.x * GPU_BLOCK_SIZE + threadIdx.x;

    if (tid < num_tuples) {
        uint32_t pk = d_tuples3[tid];
        int j0 = static_cast<int>(pk & 0xFFu);
        int j1 = static_cast<int>((pk >> 8) & 0xFFu);
        int j2 = static_cast<int>((pk >> 16) & 0xFFu);

        uint64_t lo2 = s_A_lo[pin] ^ s_A_lo[j0] ^ s_A_lo[j1] ^ s_A_lo[j2];
        uint64_t hi2 = s_A_hi[pin] ^ s_A_hi[j0] ^ s_A_hi[j1] ^ s_A_hi[j2];
        uint32_t sg2 = s_sig_x[pin] ^ s_sig_x[j0] ^ s_sig_x[j1] ^ s_sig_x[j2];

        if constexpr (W_PRI == 4) {
            local_vis += 1ULL;
            eval_leaf_fixed<D_FREE>(lo2, hi2, sg2, pass_id, 4, max_w_sec, dyn_num_f, reg_flo,
                                    pin, j0, j1, j2, 0, 0, 0, 0, 0, 0,
                                    d_hits, max_hits, d_total_hits, d_hit_ovf,
                                    d_best_by_wt, d_has_wt);
        } else if constexpr (W_PRI == 5) {
            for (int j3 = 0; j3 < j2; ++j3) {
                local_vis += 1ULL;
                eval_leaf_fixed<D_FREE>(lo2 ^ s_A_lo[j3], hi2 ^ s_A_hi[j3], sg2 ^ s_sig_x[j3],
                                        pass_id, 5, max_w_sec, dyn_num_f, reg_flo,
                                        pin, j0, j1, j2, j3, 0, 0, 0, 0, 0,
                                        d_hits, max_hits, d_total_hits, d_hit_ovf,
                                        d_best_by_wt, d_has_wt);
            }
        } else if constexpr (W_PRI == 6) {
            for (int j3 = 1; j3 < j2; ++j3) {
                uint64_t lo3 = lo2 ^ s_A_lo[j3];
                uint64_t hi3 = hi2 ^ s_A_hi[j3];
                uint32_t sg3 = sg2 ^ s_sig_x[j3];
                for (int j4 = 0; j4 < j3; ++j4) {
                    local_vis += 1ULL;
                    eval_leaf_fixed<D_FREE>(lo3 ^ s_A_lo[j4], hi3 ^ s_A_hi[j4], sg3 ^ s_sig_x[j4],
                                            pass_id, 6, max_w_sec, dyn_num_f, reg_flo,
                                            pin, j0, j1, j2, j3, j4, 0, 0, 0, 0,
                                            d_hits, max_hits, d_total_hits, d_hit_ovf,
                                            d_best_by_wt, d_has_wt);
                }
            }
        } else if constexpr (W_PRI == 7) {
            for (int j3 = 2; j3 < j2; ++j3) {
                uint64_t lo3 = lo2 ^ s_A_lo[j3];
                uint64_t hi3 = hi2 ^ s_A_hi[j3];
                uint32_t sg3 = sg2 ^ s_sig_x[j3];
                for (int j4 = 1; j4 < j3; ++j4) {
                    uint64_t lo4 = lo3 ^ s_A_lo[j4];
                    uint64_t hi4 = hi3 ^ s_A_hi[j4];
                    uint32_t sg4 = sg3 ^ s_sig_x[j4];
                    for (int j5 = 0; j5 < j4; ++j5) {
                        local_vis += 1ULL;
                        eval_leaf_fixed<D_FREE>(lo4 ^ s_A_lo[j5], hi4 ^ s_A_hi[j5], sg4 ^ s_sig_x[j5],
                                                pass_id, 7, max_w_sec, dyn_num_f, reg_flo,
                                                pin, j0, j1, j2, j3, j4, j5, 0, 0, 0,
                                                d_hits, max_hits, d_total_hits, d_hit_ovf,
                                                d_best_by_wt, d_has_wt);
                    }
                }
            }
        }
    }

    cta_reduce_visited(local_vis, d_visited);
}

// w = 8..10 kernels over 4-tuples packed as j0 | (j1 << 8) | (j2 << 16) | (j3 << 24),
// sorted by j3 descending so warps execute identical inner loop bounds in lockstep.
template <int W_PRI, int D_FREE>
__global__ void __launch_bounds__(GPU_BLOCK_SIZE) kernel_tuples4(
    const uint32_t * __restrict__ d_tuples4,
    uint32_t num_tuples,
    int m,
    int pass_id,
    int max_w_sec,
    int dyn_num_f,
    unsigned long long *d_visited,
    GpuHit *d_hits,
    uint32_t max_hits,
    uint32_t *d_total_hits,
    uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt,
    uint32_t *d_has_wt) {

    __shared__ uint64_t s_A_lo[MAX_M];
    __shared__ uint64_t s_A_hi[MAX_M];
    __shared__ uint32_t s_sig_x[MAX_M];
    load_shared_A(m, s_A_lo, s_A_hi, s_sig_x);

    uint64_t reg_flo[(D_FREE >= 0) ? (1 << D_FREE) : 1];
    if constexpr (D_FREE >= 0) {
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int ff = 0; ff < (1 << D_FREE); ++ff) {
            reg_flo[ff] = c_F_lo[ff];
        }
    } else {
        reg_flo[0] = 0ULL;
    }

    const int pin = m - 1;
    unsigned long long local_vis = 0ULL;
    uint32_t tid = blockIdx.x * GPU_BLOCK_SIZE + threadIdx.x;

    if (tid < num_tuples) {
        uint32_t pk = d_tuples4[tid];
        int j0 = static_cast<int>(pk & 0xFFu);
        int j1 = static_cast<int>((pk >> 8) & 0xFFu);
        int j2 = static_cast<int>((pk >> 16) & 0xFFu);
        int j3 = static_cast<int>((pk >> 24) & 0xFFu);

        uint64_t lo3 = s_A_lo[pin] ^ s_A_lo[j0] ^ s_A_lo[j1] ^ s_A_lo[j2] ^ s_A_lo[j3];
        uint64_t hi3 = s_A_hi[pin] ^ s_A_hi[j0] ^ s_A_hi[j1] ^ s_A_hi[j2] ^ s_A_hi[j3];
        uint32_t sg3 = s_sig_x[pin] ^ s_sig_x[j0] ^ s_sig_x[j1] ^ s_sig_x[j2] ^ s_sig_x[j3];

        if constexpr (W_PRI == 8) {
            for (int j4 = 2; j4 < j3; ++j4) {
                uint64_t lo4 = lo3 ^ s_A_lo[j4];
                uint64_t hi4 = hi3 ^ s_A_hi[j4];
                uint32_t sg4 = sg3 ^ s_sig_x[j4];
                for (int j5 = 1; j5 < j4; ++j5) {
                    uint64_t lo5 = lo4 ^ s_A_lo[j5];
                    uint64_t hi5 = hi4 ^ s_A_hi[j5];
                    uint32_t sg5 = sg4 ^ s_sig_x[j5];
                    for (int j6 = 0; j6 < j5; ++j6) {
                        local_vis += 1ULL;
                        eval_leaf_fixed<D_FREE>(lo5 ^ s_A_lo[j6], hi5 ^ s_A_hi[j6], sg5 ^ s_sig_x[j6],
                                                pass_id, 8, max_w_sec, dyn_num_f, reg_flo,
                                                pin, j0, j1, j2, j3, j4, j5, j6, 0, 0,
                                                d_hits, max_hits, d_total_hits, d_hit_ovf,
                                                d_best_by_wt, d_has_wt);
                    }
                }
            }
        } else if constexpr (W_PRI == 9) {
            for (int j4 = 3; j4 < j3; ++j4) {
                uint64_t lo4 = lo3 ^ s_A_lo[j4];
                uint64_t hi4 = hi3 ^ s_A_hi[j4];
                uint32_t sg4 = sg3 ^ s_sig_x[j4];
                for (int j5 = 2; j5 < j4; ++j5) {
                    uint64_t lo5 = lo4 ^ s_A_lo[j5];
                    uint64_t hi5 = hi4 ^ s_A_hi[j5];
                    uint32_t sg5 = sg4 ^ s_sig_x[j5];
                    for (int j6 = 1; j6 < j5; ++j6) {
                        uint64_t lo6 = lo5 ^ s_A_lo[j6];
                        uint64_t hi6 = hi5 ^ s_A_hi[j6];
                        uint32_t sg6 = sg5 ^ s_sig_x[j6];
                        for (int j7 = 0; j7 < j6; ++j7) {
                            local_vis += 1ULL;
                            eval_leaf_fixed<D_FREE>(lo6 ^ s_A_lo[j7], hi6 ^ s_A_hi[j7], sg6 ^ s_sig_x[j7],
                                                    pass_id, 9, max_w_sec, dyn_num_f, reg_flo,
                                                    pin, j0, j1, j2, j3, j4, j5, j6, j7, 0,
                                                    d_hits, max_hits, d_total_hits, d_hit_ovf,
                                                    d_best_by_wt, d_has_wt);
                        }
                    }
                }
            }
        } else if constexpr (W_PRI == 10) {
            for (int j4 = 4; j4 < j3; ++j4) {
                uint64_t lo4 = lo3 ^ s_A_lo[j4];
                uint64_t hi4 = hi3 ^ s_A_hi[j4];
                uint32_t sg4 = sg3 ^ s_sig_x[j4];
                for (int j5 = 3; j5 < j4; ++j5) {
                    uint64_t lo5 = lo4 ^ s_A_lo[j5];
                    uint64_t hi5 = hi4 ^ s_A_hi[j5];
                    uint32_t sg5 = sg4 ^ s_sig_x[j5];
                    for (int j6 = 2; j6 < j5; ++j6) {
                        uint64_t lo6 = lo5 ^ s_A_lo[j6];
                        uint64_t hi6 = hi5 ^ s_A_hi[j6];
                        uint32_t sg6 = sg5 ^ s_sig_x[j6];
                        for (int j7 = 1; j7 < j6; ++j7) {
                            uint64_t lo7 = lo6 ^ s_A_lo[j7];
                            uint64_t hi7 = hi6 ^ s_A_hi[j7];
                            uint32_t sg7 = sg6 ^ s_sig_x[j7];
                            for (int j8 = 0; j8 < j7; ++j8) {
                                local_vis += 1ULL;
                                eval_leaf_fixed<D_FREE>(lo7 ^ s_A_lo[j8], hi7 ^ s_A_hi[j8], sg7 ^ s_sig_x[j8],
                                                        pass_id, 10, max_w_sec, dyn_num_f, reg_flo,
                                                        pin, j0, j1, j2, j3, j4, j5, j6, j7, j8,
                                                        d_hits, max_hits, d_total_hits, d_hit_ovf,
                                                        d_best_by_wt, d_has_wt);
                            }
                        }
                    }
                }
            }
        }
    }

    cta_reduce_visited(local_vis, d_visited);
}

// General iterative GPU kernel fallback for w >= 11 (up to w = m <= 128)
__global__ void __launch_bounds__(GPU_BLOCK_SIZE) kernel_tuples4_general(
    const uint32_t * __restrict__ d_tuples4,
    uint32_t num_tuples,
    int m,
    int pass_id,
    int w_pri,
    int max_w_sec,
    int num_f,
    unsigned long long *d_visited,
    GpuHit *d_hits,
    uint32_t max_hits,
    uint32_t *d_total_hits,
    uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt,
    uint32_t *d_has_wt) {

    __shared__ uint64_t s_A_lo[MAX_M];
    __shared__ uint64_t s_A_hi[MAX_M];
    __shared__ uint32_t s_sig_x[MAX_M];
    load_shared_A(m, s_A_lo, s_A_hi, s_sig_x);

    const int pin = m - 1;
    const int rem = w_pri - 5; // number of inner indices below j3 (rem >= 6 for w_pri >= 11)
    unsigned long long local_vis = 0ULL;
    uint32_t tid = blockIdx.x * GPU_BLOCK_SIZE + threadIdx.x;

    if (tid < num_tuples) {
        uint32_t pk = d_tuples4[tid];
        int j0 = static_cast<int>(pk & 0xFFu);
        int j1 = static_cast<int>((pk >> 8) & 0xFFu);
        int j2 = static_cast<int>((pk >> 16) & 0xFFu);
        int j3 = static_cast<int>((pk >> 24) & 0xFFu);

        if (j3 >= rem) {
            uint8_t cur[MAX_M];
            uint64_t st_lo[MAX_M];
            uint64_t st_hi[MAX_M];
            uint32_t st_sg[MAX_M];

            uint64_t base_lo = s_A_lo[pin] ^ s_A_lo[j0] ^ s_A_lo[j1] ^ s_A_lo[j2] ^ s_A_lo[j3];
            uint64_t base_hi = s_A_hi[pin] ^ s_A_hi[j0] ^ s_A_hi[j1] ^ s_A_hi[j2] ^ s_A_hi[j3];
            uint32_t base_sg = s_sig_x[pin] ^ s_sig_x[j0] ^ s_sig_x[j1] ^ s_sig_x[j2] ^ s_sig_x[j3];

            // Iterative lexicographic stack: depth d in [0 .. rem - 1],
            // cur[d] ranges from (rem - 1 - d) up to bound(d) - 1
            int d = 0;
            cur[0] = static_cast<uint8_t>(rem - 1);
            while (d >= 0) {
                int upper = (d == 0) ? j3 : static_cast<int>(cur[d - 1]);
                int idx = static_cast<int>(cur[d]);
                if (idx >= upper) {
                    --d;
                    if (d >= 0) ++cur[d];
                    continue;
                }
                uint64_t plo = (d == 0) ? base_lo : st_lo[d - 1];
                uint64_t phi = (d == 0) ? base_hi : st_hi[d - 1];
                uint32_t psg = (d == 0) ? base_sg : st_sg[d - 1];

                uint64_t nlo = plo ^ s_A_lo[idx];
                uint64_t nhi = phi ^ s_A_hi[idx];
                uint32_t nsg = psg ^ s_sig_x[idx];

                if (d == rem - 1) {
                    local_vis += 1ULL;
                    for (int ff = 0; ff < num_f; ++ff) {
                        uint64_t xlo = nlo ^ c_F_lo[ff];
                        int w_lo = __popcll(xlo);
                        if (w_lo <= max_w_sec) {
                            uint32_t s = nsg ^ c_sig_f[ff];
                            if (s != 0u) {
                                int w_sec = w_lo + __popcll(nhi ^ c_F_hi[ff]);
                                if (w_sec <= max_w_sec) {
                                    GpuHit h;
                                    h.pass_id = static_cast<uint8_t>(pass_id);
                                    h.w_pri = static_cast<uint8_t>(w_pri);
                                    h.w_sec = static_cast<uint8_t>(w_sec);
                                    h.total_wt = static_cast<uint8_t>(w_pri + w_sec);
                                    h.ff = static_cast<uint16_t>(ff);
                                    h.pad = 0;
                                    h.pri_idx[0] = static_cast<uint8_t>(pin);
                                    h.pri_idx[1] = static_cast<uint8_t>(j0);
                                    h.pri_idx[2] = static_cast<uint8_t>(j1);
                                    h.pri_idx[3] = static_cast<uint8_t>(j2);
                                    h.pri_idx[4] = static_cast<uint8_t>(j3);
                                    for (int q = 0; q < rem; ++q) {
                                        h.pri_idx[5 + q] = cur[q];
                                    }
                                    emit_hit_record(h, d_hits, max_hits, d_total_hits, d_hit_ovf,
                                                    d_best_by_wt, d_has_wt);
                                }
                            }
                        }
                    }
                    ++cur[d];
                } else {
                    st_lo[d] = nlo;
                    st_hi[d] = nhi;
                    st_sg[d] = nsg;
                    ++d;
                    cur[d] = static_cast<uint8_t>(rem - 1 - d);
                }
            }
        }
    }

    cta_reduce_visited(local_vis, d_visited);
}

// Dispatch helpers for w in [4..10] + general w >= 11 across d_free in [0..10]
#ifdef __CUDACC__
#define CUDA_LAUNCH_T2(kname, t1, t2, grid, block, ...) \
    kname<t1, t2><<<(grid), (block)>>>(__VA_ARGS__)
#define CUDA_LAUNCH_PLAIN(kname, grid, block, ...) \
    kname<<<(grid), (block)>>>(__VA_ARGS__)
#else
#define CUDA_LAUNCH_T2(kname, t1, t2, grid, block, ...) \
    do { (void)(grid); (void)(block); kname<t1, t2>(__VA_ARGS__); } while (0)
#define CUDA_LAUNCH_PLAIN(kname, grid, block, ...) \
    do { (void)(grid); (void)(block); kname(__VA_ARGS__); } while (0)
#endif

template <int W_PRI>
void launch_w_tuples3_dispatch(
    int d_free, uint32_t grid,
    const uint32_t *d_tuples3, uint32_t num_tuples,
    int m, int pass_id, int max_w_sec,
    unsigned long long *d_visited,
    GpuHit *d_hits, uint32_t max_hits,
    uint32_t *d_total_hits, uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt, uint32_t *d_has_wt) {

    const int num_f = (1 << d_free);
    switch (d_free) {
        case 0:
            CUDA_LAUNCH_T2(kernel_tuples3, W_PRI, 0, grid, GPU_BLOCK_SIZE,
                d_tuples3, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 1:
            CUDA_LAUNCH_T2(kernel_tuples3, W_PRI, 1, grid, GPU_BLOCK_SIZE,
                d_tuples3, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 2:
            CUDA_LAUNCH_T2(kernel_tuples3, W_PRI, 2, grid, GPU_BLOCK_SIZE,
                d_tuples3, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 3:
            CUDA_LAUNCH_T2(kernel_tuples3, W_PRI, 3, grid, GPU_BLOCK_SIZE,
                d_tuples3, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 4:
            CUDA_LAUNCH_T2(kernel_tuples3, W_PRI, 4, grid, GPU_BLOCK_SIZE,
                d_tuples3, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        default:
            CUDA_LAUNCH_T2(kernel_tuples3, W_PRI, -1, grid, GPU_BLOCK_SIZE,
                d_tuples3, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
    }
}

template <int W_PRI>
void launch_w_tuples4_dispatch(
    int d_free, uint32_t grid,
    const uint32_t *d_tuples4, uint32_t num_tuples,
    int m, int pass_id, int max_w_sec,
    unsigned long long *d_visited,
    GpuHit *d_hits, uint32_t max_hits,
    uint32_t *d_total_hits, uint32_t *d_hit_ovf,
    GpuHit *d_best_by_wt, uint32_t *d_has_wt) {

    const int num_f = (1 << d_free);
    switch (d_free) {
        case 0:
            CUDA_LAUNCH_T2(kernel_tuples4, W_PRI, 0, grid, GPU_BLOCK_SIZE,
                d_tuples4, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 1:
            CUDA_LAUNCH_T2(kernel_tuples4, W_PRI, 1, grid, GPU_BLOCK_SIZE,
                d_tuples4, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 2:
            CUDA_LAUNCH_T2(kernel_tuples4, W_PRI, 2, grid, GPU_BLOCK_SIZE,
                d_tuples4, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 3:
            CUDA_LAUNCH_T2(kernel_tuples4, W_PRI, 3, grid, GPU_BLOCK_SIZE,
                d_tuples4, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        case 4:
            CUDA_LAUNCH_T2(kernel_tuples4, W_PRI, 4, grid, GPU_BLOCK_SIZE,
                d_tuples4, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
        default:
            CUDA_LAUNCH_T2(kernel_tuples4, W_PRI, -1, grid, GPU_BLOCK_SIZE,
                d_tuples4, num_tuples, m, pass_id, max_w_sec, num_f,
                d_visited, d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            break;
    }
}

// -----------------------------------------------------------------------------
// Witness Verification & Side Certification Orchestrator
// -----------------------------------------------------------------------------

struct VerifiedWitness {
    bool valid = false;
    std::string side;
    int pass_id = 0;
    int w_pri = 0;
    int w_sec = 0;
    int total_wt = 0;
    std::vector<int> supp; // sorted qubit indices in [0..n-1]
};

VerifiedWitness reconstruct_and_verify_hit_or_die(
    const GpuHit &hit,
    const PassElimination &pe,
    const std::vector<Bv256> &H_chk_raw,
    const std::vector<Bv256> &H_stab_raw,
    int target_d,
    const std::string &side_name) {

    const int m = pe.m;
    const int n = 2 * m;
    if (hit.pass_id != pe.pass_id) {
        std::fprintf(stderr, "INTERNAL ERROR: hit.pass_id=%u != pe.pass_id=%d\n",
                     static_cast<unsigned>(hit.pass_id), pe.pass_id);
        std::exit(2);
    }
    if (hit.w_pri > m || hit.ff >= pe.num_f) {
        std::fprintf(stderr, "INTERNAL ERROR: invalid hit metadata (w_pri=%u, ff=%u)\n",
                     static_cast<unsigned>(hit.w_pri), static_cast<unsigned>(hit.ff));
        std::exit(2);
    }

    Bv128 x_pri;
    for (int q = 0; q < static_cast<int>(hit.w_pri); ++q) {
        int bit = static_cast<int>(hit.pri_idx[q]);
        if (bit < 0 || bit >= m || bv128_get(x_pri, bit) != 0) {
            std::fprintf(stderr,
                         "INTERNAL ERROR [%s]: invalid or duplicate primary bit %d in hit\n",
                         side_name.c_str(), bit);
            std::exit(2);
        }
        bv128_set(x_pri, bit);
    }

    Bv128 x_sec = pe.F_comb[hit.ff];
    for (int i = 0; i < m; ++i) {
        if (bv128_get(x_pri, i)) {
            x_sec = bv128_xor(x_sec, pe.A[i]);
        }
    }

    Bv256 full_v = (pe.pass_id == 0) ? pack_blocks_to_bv256(x_pri, x_sec, m)
                                     : pack_blocks_to_bv256(x_sec, x_pri, m);

    std::vector<int> supp;
    for (int q = 0; q < n; ++q) {
        if (bv256_get(full_v, q)) supp.push_back(q);
    }
    int wt = static_cast<int>(supp.size());
    if (wt <= 0 || wt >= target_d || wt != static_cast<int>(hit.total_wt)) {
        std::fprintf(stderr,
                     "HOST WITNESS VERIFY FAILED [%s]: wt=%d (recorded=%u, target_d=%d)\n",
                     side_name.c_str(), wt, static_cast<unsigned>(hit.total_wt), target_d);
        std::exit(2);
    }

    // Check raw H_chk * v^T == 0 (mod 2)
    for (size_t c = 0; c < H_chk_raw.size(); ++c) {
        if (bv256_dot_mod2(H_chk_raw[c], full_v) != 0) {
            std::fprintf(stderr,
                         "HOST WITNESS VERIFY FAILED [%s]: H_chk_raw[%zu] . v != 0\n",
                         side_name.c_str(), c);
            std::exit(2);
        }
    }

    // Independent fresh GF(2) RREF check: v NOT in rowspace(H_stab_raw)
    if (is_in_rowspace_indep(H_stab_raw, n, full_v)) {
        std::fprintf(stderr,
                     "HOST WITNESS VERIFY FAILED [%s]: emitted witness lies inside rowspace(H_stab_raw)!\n",
                     side_name.c_str());
        std::exit(2);
    }

    VerifiedWitness vw;
    vw.valid = true;
    vw.side = side_name;
    vw.pass_id = pe.pass_id;
    vw.w_pri = static_cast<int>(hit.w_pri);
    vw.w_sec = bv128_popc(x_sec);
    vw.total_wt = wt;
    vw.supp = std::move(supp);
    return vw;
}

struct SideCertResult {
    std::string side;
    int k = 0;
    int d_free_pass0 = 0;
    int d_free_pass1 = 0;
    bool aut_chk_cyclic = false;
    bool aut_stab_cyclic = false;
    uint64_t pass0_visited = 0ULL;
    uint64_t pass0_expected = 0ULL;
    uint64_t pass1_visited = 0ULL;
    uint64_t pass1_expected = 0ULL;
    std::vector<uint64_t> pass0_w_visited; // indexed by w in [0..w_max]
    std::vector<uint64_t> pass1_w_visited;
    uint64_t hits_total = 0ULL;
    uint64_t hits_stored = 0ULL;
    uint64_t hits_overflow = 0ULL;
    bool passed = true;
    VerifiedWitness best_witness;
    double elapsed_sec = 0.0;
};

struct GpuTupleBuffers {
    uint32_t *d_tuples3 = nullptr;
    uint32_t num_tuples3 = 0;
    uint32_t *d_tuples4 = nullptr;
    uint32_t num_tuples4 = 0;

    ~GpuTupleBuffers() {
        if (d_tuples3) cudaFree(d_tuples3);
        if (d_tuples4) cudaFree(d_tuples4);
    }
};

void build_gpu_tuple_buffers(int m, int w_max, GpuTupleBuffers &bufs) {
    // 3-tuples (0 <= j2 < j1 < j0 <= m - 2), sorted by j2 descending
    if (w_max >= 4 && (m - 1) >= 3) {
        uint64_t cnt3 = binom_u64(m - 1, 3);
        std::vector<uint32_t> h3;
        h3.reserve(static_cast<size_t>(cnt3));
        for (int j2 = m - 4; j2 >= 0; --j2) {
            for (int j1 = m - 3; j1 > j2; --j1) {
                for (int j0 = m - 2; j0 > j1; --j0) {
                    uint32_t pk = static_cast<uint32_t>(j0) |
                                  (static_cast<uint32_t>(j1) << 8) |
                                  (static_cast<uint32_t>(j2) << 16);
                    h3.push_back(pk);
                }
            }
        }
        if (h3.size() != cnt3) {
            std::fprintf(stderr, "INTERNAL ERROR: tuples3 size %zu != %llu\n",
                         h3.size(), static_cast<unsigned long long>(cnt3));
            std::exit(2);
        }
        bufs.num_tuples3 = static_cast<uint32_t>(h3.size());
        CUDA_CHECK(cudaMalloc(&bufs.d_tuples3, h3.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(bufs.d_tuples3, h3.data(), h3.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
    }

    // 4-tuples (0 <= j3 < j2 < j1 < j0 <= m - 2), sorted by j3 descending
    if (w_max >= 8 && (m - 1) >= 4) {
        uint64_t cnt4 = binom_u64(m - 1, 4);
        std::vector<uint32_t> h4;
        h4.reserve(static_cast<size_t>(cnt4));
        for (int j3 = m - 5; j3 >= 0; --j3) {
            for (int j2 = m - 4; j2 > j3; --j2) {
                for (int j1 = m - 3; j1 > j2; --j1) {
                    for (int j0 = m - 2; j0 > j1; --j0) {
                        uint32_t pk = static_cast<uint32_t>(j0) |
                                      (static_cast<uint32_t>(j1) << 8) |
                                      (static_cast<uint32_t>(j2) << 16) |
                                      (static_cast<uint32_t>(j3) << 24);
                        h4.push_back(pk);
                    }
                }
            }
        }
        if (h4.size() != cnt4) {
            std::fprintf(stderr, "INTERNAL ERROR: tuples4 size %zu != %llu\n",
                         h4.size(), static_cast<unsigned long long>(cnt4));
            std::exit(2);
        }
        bufs.num_tuples4 = static_cast<uint32_t>(h4.size());
        CUDA_CHECK(cudaMalloc(&bufs.d_tuples4, h4.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(bufs.d_tuples4, h4.data(), h4.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
    }
}

void run_single_pass(
    const PassElimination &pe,
    const std::vector<Bv256> &H_chk_raw,
    const std::vector<Bv256> &H_stab_raw,
    int target_d,
    uint32_t max_hits,
    const GpuTupleBuffers &tuple_bufs,
    const std::string &side_name,
    uint64_t &out_visited,
    uint64_t &out_expected,
    std::vector<uint64_t> &out_w_visited,
    uint64_t &io_hits_total,
    uint64_t &io_hits_stored,
    uint64_t &io_hits_ovf,
    VerifiedWitness &io_best_witness) {

    const int m = pe.m;
    const int half = (target_d - 1) / 2;
    const int w_max = std::min(half, m);

    out_visited = 0ULL;
    out_expected = 0ULL;
    out_w_visited.assign(w_max + 1, 0ULL);

    auto consider_witness = [&](const GpuHit &h) {
        VerifiedWitness vw = reconstruct_and_verify_hit_or_die(
            h, pe, H_chk_raw, H_stab_raw, target_d, side_name);
        if (!io_best_witness.valid || vw.total_wt < io_best_witness.total_wt ||
            (vw.total_wt == io_best_witness.total_wt && vw.supp < io_best_witness.supp)) {
            io_best_witness = std::move(vw);
        }
    };

    auto record_host_hit = [&](int w_pri, int w_sec, int ff, const int *idxs) {
        GpuHit h{};
        h.pass_id = static_cast<uint8_t>(pe.pass_id);
        h.w_pri = static_cast<uint8_t>(w_pri);
        h.w_sec = static_cast<uint8_t>(w_sec);
        h.total_wt = static_cast<uint8_t>(w_pri + w_sec);
        h.ff = static_cast<uint16_t>(ff);
        for (int q = 0; q < w_pri; ++q) {
            h.pri_idx[q] = static_cast<uint8_t>(idxs[q]);
        }
        ++io_hits_total;
        if (io_hits_stored < max_hits) {
            ++io_hits_stored;
        } else {
            ++io_hits_ovf;
        }
        consider_witness(h);
    };

    // Case w = 0: check all 2^{d_free} - 1 nonzero combinations of f on host
    for (int ff = 1; ff < pe.num_f; ++ff) {
        if (pe.sig_f_comb[ff] != 0u) {
            int w_sec = bv128_popc(pe.F_comb[ff]);
            if (w_sec < target_d) {
                record_host_hit(0, w_sec, ff, nullptr);
            }
        }
    }

    const int pin = m - 1;
    auto eval_host_leaf = [&](Bv128 base_sec, uint32_t base_sig, int w_pri, const int *idxs) {
        int max_w_sec = target_d - 1 - w_pri;
        for (int ff = 0; ff < pe.num_f; ++ff) {
            uint32_t s = base_sig ^ pe.sig_f_comb[ff];
            if (s != 0u) {
                int w_sec = bv128_popc(bv128_xor(base_sec, pe.F_comb[ff]));
                if (w_sec <= max_w_sec) {
                    record_host_hit(w_pri, w_sec, ff, idxs);
                }
            }
        }
    };

    // Cases w = 1, 2, 3 on host with bit (m - 1) pinned to 1
    for (int w = 1; w <= std::min(w_max, 3); ++w) {
        uint64_t exp_w = binom_u64(m - 1, w - 1);
        uint64_t vis_w = 0ULL;

        if (w == 1) {
            int idxs[1] = {pin};
            vis_w += 1ULL;
            eval_host_leaf(pe.A[pin], pe.sig_x[pin], 1, idxs);
        } else if (w == 2) {
            for (int j0 = 0; j0 <= m - 2; ++j0) {
                int idxs[2] = {pin, j0};
                vis_w += 1ULL;
                eval_host_leaf(bv128_xor(pe.A[pin], pe.A[j0]),
                               pe.sig_x[pin] ^ pe.sig_x[j0], 2, idxs);
            }
        } else if (w == 3) {
            for (int j0 = 1; j0 <= m - 2; ++j0) {
                Bv128 a0 = bv128_xor(pe.A[pin], pe.A[j0]);
                uint32_t s0 = pe.sig_x[pin] ^ pe.sig_x[j0];
                for (int j1 = 0; j1 < j0; ++j1) {
                    int idxs[3] = {pin, j0, j1};
                    vis_w += 1ULL;
                    eval_host_leaf(bv128_xor(a0, pe.A[j1]), s0 ^ pe.sig_x[j1], 3, idxs);
                }
            }
        }

        if (vis_w != exp_w) {
            std::fprintf(stderr,
                         "CONSERVATION ASSERT FAILED [%s pass %d host w=%d]: visited=%llu != expected=%llu\n",
                         side_name.c_str(), pe.pass_id, w,
                         static_cast<unsigned long long>(vis_w),
                         static_cast<unsigned long long>(exp_w));
            std::exit(2);
        }
        out_w_visited[w] = vis_w;
        out_visited += vis_w;
        out_expected += exp_w;
    }

    if (w_max < 4) {
        return;
    }

    // Upload __constant__ tables for GPU kernels (w >= 4)
    uint64_t h_A_lo[MAX_M] = {0ULL};
    uint64_t h_A_hi[MAX_M] = {0ULL};
    uint32_t h_sig_x[MAX_M] = {0u};
    for (int i = 0; i < m; ++i) {
        h_A_lo[i] = pe.A[i].lo;
        h_A_hi[i] = pe.A[i].hi;
        h_sig_x[i] = pe.sig_x[i];
    }
    uint64_t h_F_lo[MAX_F_COMB] = {0ULL};
    uint64_t h_F_hi[MAX_F_COMB] = {0ULL};
    uint32_t h_sig_f[MAX_F_COMB] = {0u};
    for (int ff = 0; ff < pe.num_f; ++ff) {
        h_F_lo[ff] = pe.F_comb[ff].lo;
        h_F_hi[ff] = pe.F_comb[ff].hi;
        h_sig_f[ff] = pe.sig_f_comb[ff];
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_A_lo, h_A_lo, sizeof(uint64_t) * m));
    CUDA_CHECK(cudaMemcpyToSymbol(c_A_hi, h_A_hi, sizeof(uint64_t) * m));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sig_x, h_sig_x, sizeof(uint32_t) * m));
    CUDA_CHECK(cudaMemcpyToSymbol(c_F_lo, h_F_lo, sizeof(uint64_t) * pe.num_f));
    CUDA_CHECK(cudaMemcpyToSymbol(c_F_hi, h_F_hi, sizeof(uint64_t) * pe.num_f));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sig_f, h_sig_f, sizeof(uint32_t) * pe.num_f));

    // Allocate device hit & counter buffers
    unsigned long long *d_visited = nullptr;
    GpuHit *d_hits = nullptr;
    uint32_t *d_total_hits = nullptr;
    uint32_t *d_hit_ovf = nullptr;
    GpuHit *d_best_by_wt = nullptr;
    uint32_t *d_has_wt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_visited, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_hits, sizeof(GpuHit) * max_hits));
    CUDA_CHECK(cudaMalloc(&d_total_hits, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_hit_ovf, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_best_by_wt, sizeof(GpuHit) * (MAX_N + 1)));
    CUDA_CHECK(cudaMalloc(&d_has_wt, sizeof(uint32_t) * (MAX_N + 1)));

    CUDA_CHECK(cudaMemset(d_total_hits, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hit_ovf, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_has_wt, 0, sizeof(uint32_t) * (MAX_N + 1)));

    for (int w = 4; w <= w_max; ++w) {
        uint64_t exp_w = binom_u64(m - 1, w - 1);
        out_expected += exp_w;
        if (exp_w == 0ULL) {
            out_w_visited[w] = 0ULL;
            continue;
        }

        CUDA_CHECK(cudaMemset(d_visited, 0, sizeof(unsigned long long)));
        const int max_w_sec = target_d - 1 - w;

        if (w <= 7) {
            uint32_t grid = (tuple_bufs.num_tuples3 + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE;
            if (w == 4) {
                launch_w_tuples3_dispatch<4>(
                    pe.d_free, grid, tuple_bufs.d_tuples3, tuple_bufs.num_tuples3,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            } else if (w == 5) {
                launch_w_tuples3_dispatch<5>(
                    pe.d_free, grid, tuple_bufs.d_tuples3, tuple_bufs.num_tuples3,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            } else if (w == 6) {
                launch_w_tuples3_dispatch<6>(
                    pe.d_free, grid, tuple_bufs.d_tuples3, tuple_bufs.num_tuples3,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            } else {
                launch_w_tuples3_dispatch<7>(
                    pe.d_free, grid, tuple_bufs.d_tuples3, tuple_bufs.num_tuples3,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            }
        } else {
            uint32_t grid = (tuple_bufs.num_tuples4 + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE;
            if (w == 8) {
                launch_w_tuples4_dispatch<8>(
                    pe.d_free, grid, tuple_bufs.d_tuples4, tuple_bufs.num_tuples4,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            } else if (w == 9) {
                launch_w_tuples4_dispatch<9>(
                    pe.d_free, grid, tuple_bufs.d_tuples4, tuple_bufs.num_tuples4,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            } else if (w == 10) {
                launch_w_tuples4_dispatch<10>(
                    pe.d_free, grid, tuple_bufs.d_tuples4, tuple_bufs.num_tuples4,
                    m, pe.pass_id, max_w_sec, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            } else {
                CUDA_LAUNCH_PLAIN(kernel_tuples4_general, grid, GPU_BLOCK_SIZE,
                    tuple_bufs.d_tuples4, tuple_bufs.num_tuples4,
                    m, pe.pass_id, w, max_w_sec, pe.num_f, d_visited,
                    d_hits, max_hits, d_total_hits, d_hit_ovf, d_best_by_wt, d_has_wt);
            }
        }

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        unsigned long long h_vis = 0ULL;
        CUDA_CHECK(cudaMemcpy(&h_vis, d_visited, sizeof(unsigned long long),
                              cudaMemcpyDeviceToHost));
        if (static_cast<uint64_t>(h_vis) != exp_w) {
            std::fprintf(stderr,
                         "CONSERVATION ASSERT FAILED [%s pass %d GPU w=%d]: visited=%llu != expected=%llu\n",
                         side_name.c_str(), pe.pass_id, w, h_vis,
                         static_cast<unsigned long long>(exp_w));
            std::exit(2);
        }
        out_w_visited[w] = static_cast<uint64_t>(h_vis);
        out_visited += static_cast<uint64_t>(h_vis);
    }

    // Download GPU hits and re-verify EVERY stored hit + per-weight best hit on host
    uint32_t h_total_hits = 0u;
    uint32_t h_hit_ovf = 0u;
    CUDA_CHECK(cudaMemcpy(&h_total_hits, d_total_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_hit_ovf, d_hit_ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    uint32_t stored_gpu = std::min(h_total_hits, max_hits);
    if (h_total_hits != stored_gpu + h_hit_ovf) {
        std::fprintf(stderr, "INTERNAL ERROR: GPU hit count accounting mismatch (%u != %u + %u)\n",
                     h_total_hits, stored_gpu, h_hit_ovf);
        std::exit(2);
    }

    io_hits_total += h_total_hits;
    io_hits_stored += stored_gpu;
    io_hits_ovf += h_hit_ovf;

    if (stored_gpu > 0) {
        std::vector<GpuHit> h_hits(stored_gpu);
        CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, sizeof(GpuHit) * stored_gpu,
                              cudaMemcpyDeviceToHost));
        for (uint32_t idx = 0; idx < stored_gpu; ++idx) {
            consider_witness(h_hits[idx]);
        }
    }

    if (h_total_hits > 0) {
        std::vector<uint32_t> h_has_wt(MAX_N + 1, 0u);
        std::vector<GpuHit> h_best_by_wt(MAX_N + 1);
        CUDA_CHECK(cudaMemcpy(h_has_wt.data(), d_has_wt, sizeof(uint32_t) * (MAX_N + 1),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_best_by_wt.data(), d_best_by_wt, sizeof(GpuHit) * (MAX_N + 1),
                              cudaMemcpyDeviceToHost));
        for (int wt = 1; wt <= MAX_N; ++wt) {
            if (h_has_wt[wt]) {
                consider_witness(h_best_by_wt[wt]);
            }
        }
    }

    CUDA_CHECK(cudaFree(d_visited));
    CUDA_CHECK(cudaFree(d_hits));
    CUDA_CHECK(cudaFree(d_total_hits));
    CUDA_CHECK(cudaFree(d_hit_ovf));
    CUDA_CHECK(cudaFree(d_best_by_wt));
    CUDA_CHECK(cudaFree(d_has_wt));
}

SideCertResult certify_single_side(
    const CssCode &code,
    const std::string &side_name,
    int target_d,
    uint32_t max_hits,
    bool hx_cyclic,
    bool hz_cyclic,
    const GpuTupleBuffers &tuple_bufs) {

    auto t0 = std::chrono::steady_clock::now();

    const bool is_x = (side_name == "X");
    const std::vector<Bv256> &H_chk_raw = is_x ? code.Hz_raw : code.Hx_raw;
    const std::vector<Bv256> &H_stab_raw = is_x ? code.Hx_raw : code.Hz_raw;

    SideCertResult res;
    res.side = side_name;
    res.aut_chk_cyclic = is_x ? hz_cyclic : hx_cyclic;
    res.aut_stab_cyclic = is_x ? hx_cyclic : hz_cyclic;

    QuotientMap qm = build_dual_quotient_map(H_chk_raw, H_stab_raw, code.n);
    res.k = qm.k;

    PassElimination pe0 = build_and_verify_pass_elimination(
        H_chk_raw, H_stab_raw, qm, code.m, 0, side_name.c_str());
    PassElimination pe1 = build_and_verify_pass_elimination(
        H_chk_raw, H_stab_raw, qm, code.m, 1, side_name.c_str());

    res.d_free_pass0 = pe0.d_free;
    res.d_free_pass1 = pe1.d_free;

    run_single_pass(pe0, H_chk_raw, H_stab_raw, target_d, max_hits, tuple_bufs, side_name,
                    res.pass0_visited, res.pass0_expected, res.pass0_w_visited,
                    res.hits_total, res.hits_stored, res.hits_overflow, res.best_witness);

    run_single_pass(pe1, H_chk_raw, H_stab_raw, target_d, max_hits, tuple_bufs, side_name,
                    res.pass1_visited, res.pass1_expected, res.pass1_w_visited,
                    res.hits_total, res.hits_stored, res.hits_overflow, res.best_witness);

    if (res.pass0_visited != res.pass0_expected || res.pass1_visited != res.pass1_expected) {
        std::fprintf(stderr, "INTERNAL ERROR: pass total conservation mismatch on side %s\n",
                     side_name.c_str());
        std::exit(2);
    }
    if ((res.hits_total > 0) != res.best_witness.valid) {
        std::fprintf(stderr, "INTERNAL ERROR: hits_total=%llu vs best_witness.valid=%d\n",
                     static_cast<unsigned long long>(res.hits_total),
                     static_cast<int>(res.best_witness.valid));
        std::exit(2);
    }

    res.passed = (res.hits_total == 0ULL);
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

// -----------------------------------------------------------------------------
// Top-level Certification Report & JSON Serialization
// -----------------------------------------------------------------------------

struct FullCertReport {
    int n = 0;
    int m = 0;
    int k = 0;
    int target_d = 0;
    std::string side;
    std::string aut_mode;
    bool no_aut = false;
    bool hx_cyclic = false;
    bool hz_cyclic = false;
    bool aut_chk_cyclic = false;
    bool aut_stab_cyclic = false;
    bool passed = true;
    std::string verdict = "PASS";
    int d_lb = 0;
    uint64_t pass0_visited = 0ULL;
    uint64_t pass0_expected = 0ULL;
    uint64_t pass1_visited = 0ULL;
    uint64_t pass1_expected = 0ULL;
    uint64_t hits = 0ULL;
    uint64_t hits_stored = 0ULL;
    uint64_t hits_overflow = 0ULL;
    VerifiedWitness best_witness;
    bool ran_x = false;
    bool ran_z = false;
    SideCertResult x_res;
    SideCertResult z_res;
    double x_sec = 0.0;
    double z_sec = 0.0;
    double elapsed_sec = 0.0;
};

FullCertReport run_certification(
    const CssCode &code,
    int target_d,
    const std::string &side_req,
    bool no_aut,
    uint32_t max_hits) {

    auto t_start = std::chrono::steady_clock::now();

    if (code.n < 4 || (code.n % 2) != 0 || code.m <= 0 || code.m > MAX_M) {
        std::fprintf(stderr, "ERROR: require even n = 2*m with 2 <= m <= %d (got n=%d, m=%d)\n",
                     MAX_M, code.n, code.m);
        std::exit(1);
    }
    if (target_d < 1) {
        std::fprintf(stderr, "ERROR: target distance D must be >= 1 (got %d)\n", target_d);
        std::exit(1);
    }

    verify_css_orthogonality_or_die(code);

    std::vector<int> nat = natural_col_order(code.n);
    RrefResult rr_hx = gf2_rref(code.Hx_raw, nat);
    RrefResult rr_hz = gf2_rref(code.Hz_raw, nat);
    int k_code = code.n - rr_hx.rank - rr_hz.rank;
    if (k_code < 0 || k_code > MAX_K) {
        std::fprintf(stderr, "ERROR: logical dimension k=%d outside [0..%d]\n", k_code, MAX_K);
        std::exit(1);
    }

    bool hx_cyclic = is_cyclic_block_shift_invariant(code.Hx_raw, code.n, code.m);
    bool hz_cyclic = is_cyclic_block_shift_invariant(code.Hz_raw, code.n, code.m);

    if (!no_aut && (!hx_cyclic || !hz_cyclic)) {
        std::fprintf(stderr,
                     "ERROR: cyclic block-shift check failed (hx_cyclic=%s, hz_cyclic=%s). "
                     "Pass --no-aut to inspect non-cyclic matrices.\n",
                     hx_cyclic ? "true" : "false", hz_cyclic ? "true" : "false");
        std::exit(1);
    }

    FullCertReport rep;
    rep.n = code.n;
    rep.m = code.m;
    rep.k = k_code;
    rep.target_d = target_d;
    rep.side = side_req;
    rep.no_aut = no_aut;
    rep.aut_mode = no_aut ? "no_aut_pinned_m_minus_1" : "cyclic_pinned_m_minus_1";
    rep.hx_cyclic = hx_cyclic;
    rep.hz_cyclic = hz_cyclic;

    const int half = (target_d - 1) / 2;
    const int w_max = std::min(half, code.m);
    GpuTupleBuffers tuple_bufs;
    build_gpu_tuple_buffers(code.m, w_max, tuple_bufs);

    auto merge_side = [&](const SideCertResult &sr) {
        rep.pass0_visited += sr.pass0_visited;
        rep.pass0_expected += sr.pass0_expected;
        rep.pass1_visited += sr.pass1_visited;
        rep.pass1_expected += sr.pass1_expected;
        rep.hits += sr.hits_total;
        rep.hits_stored += sr.hits_stored;
        rep.hits_overflow += sr.hits_overflow;
        if (!sr.passed) {
            rep.passed = false;
            if (!rep.best_witness.valid ||
                sr.best_witness.total_wt < rep.best_witness.total_wt ||
                (sr.best_witness.total_wt == rep.best_witness.total_wt &&
                 sr.best_witness.supp < rep.best_witness.supp)) {
                rep.best_witness = sr.best_witness;
            }
        }
    };

    if (side_req == "X" || side_req == "both") {
        rep.ran_x = true;
        rep.x_res = certify_single_side(code, "X", target_d, max_hits, hx_cyclic, hz_cyclic, tuple_bufs);
        rep.x_sec = rep.x_res.elapsed_sec;
        merge_side(rep.x_res);
    }
    if (side_req == "Z" || side_req == "both") {
        rep.ran_z = true;
        rep.z_res = certify_single_side(code, "Z", target_d, max_hits, hx_cyclic, hz_cyclic, tuple_bufs);
        rep.z_sec = rep.z_res.elapsed_sec;
        merge_side(rep.z_res);
    }

    if (side_req == "X") {
        rep.aut_chk_cyclic = rep.x_res.aut_chk_cyclic;
        rep.aut_stab_cyclic = rep.x_res.aut_stab_cyclic;
    } else if (side_req == "Z") {
        rep.aut_chk_cyclic = rep.z_res.aut_chk_cyclic;
        rep.aut_stab_cyclic = rep.z_res.aut_stab_cyclic;
    } else {
        rep.aut_chk_cyclic = hx_cyclic && hz_cyclic;
        rep.aut_stab_cyclic = hx_cyclic && hz_cyclic;
    }

    rep.verdict = rep.passed ? "PASS" : "FAIL";
    rep.d_lb = rep.passed ? target_d : rep.best_witness.total_wt;

    auto t_end = std::chrono::steady_clock::now();
    rep.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    return rep;
}

std::string format_report_json(const FullCertReport &rep) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n";
    oss << "  \"engine\": \"cert_gb_rref_indep_gpu_r11\",\n";
    oss << "  \"n\": " << rep.n << ",\n";
    oss << "  \"m\": " << rep.m << ",\n";
    oss << "  \"k\": " << rep.k << ",\n";
    oss << "  \"target_d\": " << rep.target_d << ",\n";
    oss << "  \"side\": \"" << json_escape(rep.side) << "\",\n";
    oss << "  \"aut_mode\": \"" << json_escape(rep.aut_mode) << "\",\n";
    oss << "  \"passed\": " << (rep.passed ? "true" : "false") << ",\n";
    oss << "  \"verdict\": \"" << rep.verdict << "\",\n";
    oss << "  \"d_lb\": " << rep.d_lb << ",\n";
    oss << "  \"aut_chk_cyclic\": " << (rep.aut_chk_cyclic ? "true" : "false") << ",\n";
    oss << "  \"aut_stab_cyclic\": " << (rep.aut_stab_cyclic ? "true" : "false") << ",\n";
    oss << "  \"hx_cyclic\": " << (rep.hx_cyclic ? "true" : "false") << ",\n";
    oss << "  \"hz_cyclic\": " << (rep.hz_cyclic ? "true" : "false") << ",\n";
    oss << "  \"pass0_visited\": " << rep.pass0_visited << ",\n";
    oss << "  \"pass0_expected\": " << rep.pass0_expected << ",\n";
    oss << "  \"pass1_visited\": " << rep.pass1_visited << ",\n";
    oss << "  \"pass1_expected\": " << rep.pass1_expected << ",\n";
    oss << "  \"hits\": " << rep.hits << ",\n";
    oss << "  \"hits_stored\": " << rep.hits_stored << ",\n";
    oss << "  \"hits_overflow\": " << rep.hits_overflow << ",\n";
    if (!rep.passed && rep.best_witness.valid) {
        oss << "  \"witness_side\": \"" << json_escape(rep.best_witness.side) << "\",\n";
        oss << "  \"witness_wt\": " << rep.best_witness.total_wt << ",\n";
        oss << "  \"witness_supp\": [";
        for (size_t i = 0; i < rep.best_witness.supp.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << rep.best_witness.supp[i];
        }
        oss << "],\n";
        oss << "  \"witness_verified_host\": true,\n";
    } else {
        oss << "  \"witness_side\": null,\n";
        oss << "  \"witness_wt\": null,\n";
        oss << "  \"witness_supp\": [],\n";
        oss << "  \"witness_verified_host\": false,\n";
    }
    oss << "  \"x_sec\": " << rep.x_sec << ",\n";
    oss << "  \"z_sec\": " << rep.z_sec << ",\n";
    oss << "  \"elapsed_sec\": " << rep.elapsed_sec << "\n";
    oss << "}\n";
    return oss.str();
}

CssCode load_css_code_json(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open input JSON file '%s'\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream buf;
    buf << ifs.rdbuf();
    MiniJsonParser parser(buf.str());
    JsonVal root = parser.parse_document();
    if (root.type != JsonVal::J_OBJ) {
        std::fprintf(stderr, "ERROR: JSON root must be an object\n");
        std::exit(1);
    }

    const JsonVal *fn = root.find_obj_field("n");
    if (!fn || fn->type != JsonVal::J_INT) {
        std::fprintf(stderr, "ERROR: JSON missing integer field \"n\"\n");
        std::exit(1);
    }
    int n = static_cast<int>(fn->i_val);
    if (n < 4 || (n % 2) != 0 || (n / 2) > MAX_M) {
        std::fprintf(stderr, "ERROR: invalid n=%d (require even 4 <= n <= %d)\n", n, MAX_N);
        std::exit(1);
    }

    auto parse_mat = [&](const char *field) -> std::vector<Bv256> {
        const JsonVal *fm = root.find_obj_field(field);
        if (!fm || fm->type != JsonVal::J_ARR) {
            std::fprintf(stderr, "ERROR: JSON missing matrix array field \"%s\"\n", field);
            std::exit(1);
        }
        const auto &rows = fm->arr;
        if (rows.empty()) {
            std::fprintf(stderr, "ERROR: matrix \"%s\" cannot be empty\n", field);
            std::exit(1);
        }
        std::vector<Bv256> out;
        out.reserve(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            if (rows[r].type != JsonVal::J_ARR || static_cast<int>(rows[r].arr.size()) != n) {
                std::fprintf(stderr, "ERROR: \"%s\"[%zu] must be an array of length n=%d\n",
                             field, r, n);
                std::exit(1);
            }
            Bv256 bv;
            for (int c = 0; c < n; ++c) {
                const JsonVal &cell = rows[r].arr[c];
                if (cell.type != JsonVal::J_INT || (cell.i_val != 0 && cell.i_val != 1)) {
                    std::fprintf(stderr,
                                 "ERROR: \"%s\"[%zu][%d] must be integer 0 or 1\n",
                                 field, r, c);
                    std::exit(1);
                }
                if (cell.i_val == 1) bv256_set(bv, c);
            }
            out.push_back(bv);
        }
        return out;
    };

    CssCode code;
    code.n = n;
    code.m = n / 2;
    code.Hx_raw = parse_mat("Hx");
    code.Hz_raw = parse_mat("Hz");
    return code;
}

// -----------------------------------------------------------------------------
// Built-in --selftest (Synthetic C_21 GB code + exact d_true + drop-1 + conservation)
// -----------------------------------------------------------------------------

CssCode build_synthetic_c21_code() {
    // m = 21, n = 42
    // a(x) = (1 + x^3)(1 + x^2 + x^5) = 1 + x^2 + x^3 + x^8  -> shifts {0, 2, 3, 8}
    // b(x) = (1 + x^3)(1 + x + x^4)   = 1 + x + x^3 + x^7    -> shifts {0, 1, 3, 7}
    // gcd(a, x^21 - 1) = gcd(b, x^21 - 1) = 1 + x^3 (degree 3) => r_chk = 18, d_free = 3, k = 6.
    const int m = 21;
    const int n = 42;
    const int a_shifts[4] = {0, 2, 3, 8};
    const int b_shifts[4] = {0, 1, 3, 7};

    CssCode code;
    code.n = n;
    code.m = m;
    code.Hx_raw.resize(m);
    code.Hz_raw.resize(m);

    // Hx = [A | B], where A_{r, (r + s) % m} = 1, B_{r, (r + s) % m} = 1
    // Hz = [B^T | A^T], where (B^T)_{r, (r - s + m) % m} = 1, (A^T)_{r, (r - s + m) % m} = 1
    for (int r = 0; r < m; ++r) {
        Bv256 rx, rz;
        for (int s : a_shifts) {
            bv256_set(rx, (r + s) % m);
            bv256_set(rz, m + ((r - s + m) % m));
        }
        for (int s : b_shifts) {
            bv256_set(rx, m + ((r + s) % m));
            bv256_set(rz, (r - s + m) % m);
        }
        code.Hx_raw[r] = rx;
        code.Hz_raw[r] = rz;
    }
    return code;
}

// Exhaustive unpinned host minimum-distance solver for small m (C_21) to obtain ground-truth d_true
int compute_exact_side_distance_bruteforce(const std::vector<Bv256> &H_chk_raw,
                                           const std::vector<Bv256> &H_stab_raw,
                                           int m) {
    QuotientMap qm = build_dual_quotient_map(H_chk_raw, H_stab_raw, 2 * m);
    if (qm.k == 0) return 2 * m + 1;

    PassElimination pe0 = build_and_verify_pass_elimination(H_chk_raw, H_stab_raw, qm, m, 0, "BF0");
    PassElimination pe1 = build_and_verify_pass_elimination(H_chk_raw, H_stab_raw, qm, m, 1, "BF1");

    int best_d = 2 * m + 1;

    auto search_unpinned = [&](const PassElimination &pe, int max_w_pri) {
        // Recursive enumeration of ALL subsets of {0..m-1} of size <= max_w_pri (NO pinning!)
        auto dfs = [&](auto &self, int start_idx, int cur_w, Bv128 cur_sec, uint32_t cur_sig) -> void {
            for (int ff = 0; ff < pe.num_f; ++ff) {
                uint32_t s = cur_sig ^ pe.sig_f_comb[ff];
                if (s != 0u) {
                    int wt = cur_w + bv128_popc(bv128_xor(cur_sec, pe.F_comb[ff]));
                    if (wt > 0 && wt < best_d) {
                        best_d = wt;
                    }
                }
            }
            if (cur_w >= max_w_pri || cur_w + 1 >= best_d) return;
            for (int i = start_idx; i < m; ++i) {
                self(self, i + 1, cur_w + 1,
                     bv128_xor(cur_sec, pe.A[i]),
                     cur_sig ^ pe.sig_x[i]);
            }
        };
        dfs(dfs, 0, 0, Bv128{}, 0u);
    };

    // Upper bound 8 on C_21 => max_w_pri = 4 covers all weights <= 9 exhaustively
    search_unpinned(pe0, 5);
    search_unpinned(pe1, 5);
    return best_d;
}

int run_selftest() {
    auto die_st = [](const std::string &msg) {
        std::fprintf(stderr, "SELFTEST FAILED: %s\n", msg.c_str());
        std::exit(2);
    };

    // 1. Construct C_21 (n=42, m=21) with r_chk=18, d_free=3, k=6
    CssCode c21 = build_synthetic_c21_code();
    verify_css_orthogonality_or_die(c21);

    std::vector<int> nat = natural_col_order(c21.n);
    RrefResult rrx = gf2_rref(c21.Hx_raw, nat);
    RrefResult rrz = gf2_rref(c21.Hz_raw, nat);
    if (rrx.rank != 18 || rrz.rank != 18) {
        die_st("expected rank(Hx)=18 and rank(Hz)=18 on C_21");
    }
    if ((c21.m - rrx.rank) != 3 || (c21.m - rrz.rank) != 3) {
        die_st("expected d_free == 3 on C_21");
    }
    if (!is_cyclic_block_shift_invariant(c21.Hx_raw, c21.n, c21.m) ||
        !is_cyclic_block_shift_invariant(c21.Hz_raw, c21.n, c21.m)) {
        die_st("expected C_21 to be cyclic block-shift invariant");
    }

    int dx_true = compute_exact_side_distance_bruteforce(c21.Hz_raw, c21.Hx_raw, c21.m);
    int dz_true = compute_exact_side_distance_bruteforce(c21.Hx_raw, c21.Hz_raw, c21.m);
    int d_true = std::min(dx_true, dz_true);
    if (d_true < 3 || d_true > 8) {
        die_st("unexpected d_true=" + std::to_string(d_true) + " on C_21");
    }

    // 2. Assert PASS at D = d_true and FAIL with verified witness of weight d_true at D = d_true + 1
    FullCertReport rep_pass = run_certification(c21, d_true, "both", false, 64);
    if (!rep_pass.passed || rep_pass.verdict != "PASS" || rep_pass.d_lb != d_true || rep_pass.hits != 0) {
        die_st("C_21 failed to PASS at D = d_true = " + std::to_string(d_true));
    }

    FullCertReport rep_fail = run_certification(c21, d_true + 1, "both", false, 64);
    if (rep_fail.passed || rep_fail.verdict != "FAIL" || !rep_fail.best_witness.valid ||
        rep_fail.best_witness.total_wt != d_true || rep_fail.d_lb != d_true) {
        die_st("C_21 failed to find exact witness of weight d_true at D = d_true + 1");
    }

    // 3. Verify exact GPU kernel conservation on w = 4 (C(20, 3) = 1140) and w = 5 (C(20, 4) = 4845)
    // D = 9 => half = 4 => runs w = 1, 2, 3, 4
    FullCertReport rep_w4 = run_certification(c21, 9, "X", false, 64);
    if (rep_w4.x_res.pass0_w_visited.size() <= 4 ||
        rep_w4.x_res.pass0_w_visited[4] != 1140ULL ||
        rep_w4.x_res.pass1_w_visited[4] != 1140ULL) {
        die_st("w = 4 conservation check C(20, 3) == 1140 failed");
    }

    // D = 11 => half = 5 => runs w = 1, 2, 3, 4, 5
    FullCertReport rep_w5 = run_certification(c21, 11, "X", false, 64);
    if (rep_w5.x_res.pass0_w_visited.size() <= 5 ||
        rep_w5.x_res.pass0_w_visited[4] != 1140ULL ||
        rep_w5.x_res.pass0_w_visited[5] != 4845ULL ||
        rep_w5.x_res.pass1_w_visited[4] != 1140ULL ||
        rep_w5.x_res.pass1_w_visited[5] != 4845ULL) {
        die_st("w = 5 conservation check C(20, 4) == 4845 failed");
    }

    // 4a. Non-cyclic drop-1 submatrix of C_21 (select 18 independent rows of Hx, drop 1 containing bit m - 1 = 20)
    std::vector<Bv256> hx_indep;
    int cur_rk = 0;
    for (const Bv256 &row : c21.Hx_raw) {
        std::vector<Bv256> cand = hx_indep;
        cand.push_back(row);
        int rk = gf2_rref(cand, nat).rank;
        if (rk > cur_rk) {
            hx_indep.push_back(row);
            cur_rk = rk;
        }
    }
    if (cur_rk != 18) die_st("failed to extract 18 independent rows of Hx");

    int drop_idx = -1;
    for (int i = 0; i < 18; ++i) {
        if (bv256_get(hx_indep[i], c21.m - 1) == 1) {
            drop_idx = i;
            break;
        }
    }
    if (drop_idx < 0) die_st("no independent Hx row contains bit m - 1");

    Bv256 dropped_hx_row = hx_indep[drop_idx];
    int dropped_hx_wt = bv256_popc(dropped_hx_row);

    CssCode c21_drop1 = c21;
    c21_drop1.Hx_raw.clear();
    for (int i = 0; i < 18; ++i) {
        if (i != drop_idx) c21_drop1.Hx_raw.push_back(hx_indep[i]);
    }
    if (is_cyclic_block_shift_invariant(c21_drop1.Hx_raw, c21_drop1.n, c21_drop1.m)) {
        die_st("expected c21_drop1 Hx to be non-cyclic");
    }

    // Run --no-aut on BOTH sides of c21_drop1 (tests d_free=3 on X-side and d_free=4 on Z-side!)
    FullCertReport rep_drop1 = run_certification(c21_drop1, dropped_hx_wt + 1, "both", true, 64);
    if (rep_drop1.passed || rep_drop1.verdict != "FAIL" ||
        !rep_drop1.best_witness.valid || rep_drop1.best_witness.total_wt > dropped_hx_wt ||
        rep_drop1.hx_cyclic || !rep_drop1.hz_cyclic ||
        rep_drop1.z_res.d_free_pass0 != 4 || rep_drop1.z_res.d_free_pass1 != 4) {
        die_st("c21_drop1 --no-aut test failed");
    }

    // 4b. Contrast drop-1 test: augment Hx with all 6 logical X basis vectors (so X-side k=0 => PASS at D=9),
    // then drop ONE basis row containing bit m - 1 = 20 (namely dropped_hx_row of weight 8),
    // and assert --no-aut FAILS at D = 9 catching the exact planted weight-8 logical!
    QuotientMap qm_x = build_dual_quotient_map(c21.Hz_raw, c21.Hx_raw, c21.n);
    CssCode c21_closed = c21;
    c21_closed.Hx_raw = hx_indep;
    for (const Bv256 &lrep : qm_x.logical_reps) {
        c21_closed.Hx_raw.push_back(lrep);
    }
    FullCertReport rep_closed = run_certification(c21_closed, dropped_hx_wt + 1, "X", true, 64);
    if (!rep_closed.passed || rep_closed.k != 0) {
        die_st("closed C_21 X-side expected PASS with k=0");
    }

    CssCode c21_planted = c21_closed;
    c21_planted.Hx_raw.erase(c21_planted.Hx_raw.begin() + drop_idx);
    FullCertReport rep_planted = run_certification(c21_planted, dropped_hx_wt + 1, "X", true, 64);
    if (rep_planted.passed || rep_planted.k != 1 || !rep_planted.best_witness.valid ||
        rep_planted.best_witness.total_wt > dropped_hx_wt) {
        die_st("planted drop-1 contrast test failed to catch dropped row containing bit m - 1");
    }

    // 5. Mini JSON parser & report JSON round-trip check
    std::string js = format_report_json(rep_fail);
    MiniJsonParser jp(js);
    JsonVal parsed_rep = jp.parse_document();
    const JsonVal *f_eng = parsed_rep.find_obj_field("engine");
    const JsonVal *f_ver = parsed_rep.find_obj_field("verdict");
    if (parsed_rep.type != JsonVal::J_OBJ || !f_eng || !f_ver ||
        f_eng->s_val != "cert_gb_rref_indep_gpu_r11" ||
        f_ver->s_val != "FAIL") {
        die_st("report JSON round-trip parse failed");
    }

    std::printf("SELFTEST_CERT_GB_RREF_INDEP_R11_PASS\n");
    return 0;
}

void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage:\n"
                 "  %s --selftest\n"
                 "  %s <code.json> <D> [--side X|Z|both] [--no-aut] [--out <out.json>] [--max-hits 64]\n",
                 prog, prog);
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    std::string json_path = argv[1];
    int target_d = 0;
    try {
        size_t idx = 0;
        target_d = std::stoi(argv[2], &idx);
        if (idx != std::strlen(argv[2]) || target_d < 1) {
            throw std::invalid_argument("invalid D");
        }
    } catch (...) {
        std::fprintf(stderr, "ERROR: <D> must be a positive integer (got '%s')\n", argv[2]);
        return 1;
    }

    std::string side_req = "both";
    bool no_aut = false;
    std::string out_path;
    uint32_t max_hits = 64u;

    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--no-aut") {
            no_aut = true;
        } else if (arg == "--side") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --side requires an argument (X|Z|both)\n");
                return 1;
            }
            std::string s = argv[++i];
            if (s == "X" || s == "x") side_req = "X";
            else if (s == "Z" || s == "z") side_req = "Z";
            else if (s == "both" || s == "BOTH") side_req = "both";
            else {
                std::fprintf(stderr, "ERROR: invalid --side '%s' (expected X, Z, or both)\n", s.c_str());
                return 1;
            }
        } else if (arg == "--out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --out requires a file path\n");
                return 1;
            }
            out_path = argv[++i];
        } else if (arg == "--max-hits") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --max-hits requires a positive integer\n");
                return 1;
            }
            int mh = std::atoi(argv[++i]);
            if (mh < 1) {
                std::fprintf(stderr, "ERROR: --max-hits must be >= 1\n");
                return 1;
            }
            max_hits = static_cast<uint32_t>(mh);
        } else {
            std::fprintf(stderr, "ERROR: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    CssCode code = load_css_code_json(json_path);
    std::fprintf(stderr,
                 "[cert_gb_rref_indep_gpu_r11] file=%s n=%d m=%d D=%d side=%s aut_mode=%s max_hits=%u\n",
                 json_path.c_str(), code.n, code.m, target_d, side_req.c_str(),
                 no_aut ? "no_aut_pinned_m_minus_1" : "cyclic_pinned_m_minus_1", max_hits);
    FullCertReport rep = run_certification(code, target_d, side_req, no_aut, max_hits);
    std::fprintf(stderr,
                 "[cert_gb_rref_indep_gpu_r11] verdict=%s d_lb=%d hits=%llu pass0=%llu/%llu pass1=%llu/%llu elapsed=%.3fs\n",
                 rep.verdict.c_str(), rep.d_lb,
                 static_cast<unsigned long long>(rep.hits),
                 static_cast<unsigned long long>(rep.pass0_visited),
                 static_cast<unsigned long long>(rep.pass0_expected),
                 static_cast<unsigned long long>(rep.pass1_visited),
                 static_cast<unsigned long long>(rep.pass1_expected),
                 rep.elapsed_sec);
    std::string report_json = format_report_json(rep);

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::fprintf(stderr, "ERROR: failed to open output JSON path '%s' for writing\n",
                         out_path.c_str());
            return 1;
        }
        ofs << report_json;
        ofs.close();
    }

    std::cout << report_json;
    return 0;
}
