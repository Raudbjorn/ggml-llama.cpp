#!/usr/bin/env python3
"""Reproducible Objective 2 benchmark task suites for llama-fission (#143).

Contains:
- CODING_TASKS: 100 executable C++17 algorithmic & systems coding tasks with
  automated unit test harnesses (executed inside scripts/fission-verify.sh)
  and verified reference solutions.
- TOOL_CALL_TASKS: 50 strict JSON / multi-tool schema validity tasks.
- ROUTE_TASKS: 9 mode-routing prompts (3 coding, 3 creative, 3 analysis).
"""

from __future__ import annotations

COMMON_PROMPT_SUFFIX = (
    "\n\nRequirements:\n"
    "- Write concise, idiomatic standard C++17 (include all needed standard headers; avoid C++20-only features).\n"
    "- Do NOT define main(). Only provide the requested declarations and definitions.\n"
    "- Output ONLY the complete C++17 code inside a single ```cpp ... ``` fenced code block, with no surrounding prose or verbose comments."
)

CODING_TASKS: list[dict[str, str]] = [
    # =========================================================================
    # Category 1: Bitwise & Low-Level Systems (C001 - C010)
    # =========================================================================
    {
        "id": "C001",
        "category": "bitwise_systems",
        "title": "Morton 2D Encode/Decode",
        "prompt": (
            "Implement two C++17 functions:\n"
            "  uint32_t morton2d_encode(uint16_t x, uint16_t y);\n"
            "  std::pair<uint16_t, uint16_t> morton2d_decode(uint32_t code);\n"
            "morton2d_encode interleaves the bits of x (even bit positions 0,2,4,...) "
            "and y (odd bit positions 1,3,5,...). morton2d_decode recovers {x, y}."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
int main() {
    assert(morton2d_encode(0, 0) == 0u);
    assert(morton2d_encode(1, 0) == 1u);
    assert(morton2d_encode(0, 1) == 2u);
    assert(morton2d_encode(1, 1) == 3u);
    assert(morton2d_encode(5, 3) == 0x1Bu);
    assert(morton2d_encode(7, 3) == 0x1Fu);
    assert(morton2d_encode(0xFFFFu, 0u) == 0x55555555u);
    assert(morton2d_encode(0u, 0xFFFFu) == 0xAAAAAAAAu);
    assert(morton2d_encode(0xFFFFu, 0xFFFFu) == 0xFFFFFFFFu);
    for (uint32_t i = 0; i < 1000; ++i) {
        uint16_t x = static_cast<uint16_t>((i * 2654435761u) & 0xFFFFu);
        uint16_t y = static_cast<uint16_t>(((i * 1597334677u) >> 7) & 0xFFFFu);
        auto code = morton2d_encode(x, y);
        auto [dx, dy] = morton2d_decode(code);
        assert(dx == x && dy == y);
    }
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <utility>
static uint32_t part1by1(uint32_t n) {
    n &= 0x0000FFFFu;
    n = (n ^ (n << 8)) & 0x00FF00FFu;
    n = (n ^ (n << 4)) & 0x0F0F0F0Fu;
    n = (n ^ (n << 2)) & 0x33333333u;
    n = (n ^ (n << 1)) & 0x55555555u;
    return n;
}
static uint16_t compact1by1(uint32_t n) {
    n &= 0x55555555u;
    n = (n ^ (n >> 1)) & 0x33333333u;
    n = (n ^ (n >> 2)) & 0x0F0F0F0Fu;
    n = (n ^ (n >> 4)) & 0x00FF00FFu;
    n = (n ^ (n >> 8)) & 0x0000FFFFu;
    return static_cast<uint16_t>(n);
}
uint32_t morton2d_encode(uint16_t x, uint16_t y) {
    return part1by1(x) | (part1by1(y) << 1);
}
std::pair<uint16_t, uint16_t> morton2d_decode(uint32_t code) {
    return { compact1by1(code), compact1by1(code >> 1) };
}
""",
    },
    {
        "id": "C002",
        "category": "bitwise_systems",
        "title": "Strict UTF-8 Decoder",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<uint32_t>> utf8_decode_strict(const std::string & s);\n"
            "Decode UTF-8 bytes into Unicode scalar values. Reject overlong encodings, "
            "UTF-16 surrogates (U+D800..U+DFFF), codepoints > U+10FFFF, truncated sequences, "
            "and invalid continuation bytes by returning std::nullopt."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
int main() {
    auto r1 = utf8_decode_strict("Hi");
    assert(r1 && *r1 == std::vector<uint32_t>({72, 105}));
    auto r2 = utf8_decode_strict("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80");
    assert(r2 && *r2 == std::vector<uint32_t>({0xE9u, 0x20ACu, 0x1F600u}));
    assert(utf8_decode_strict("") && utf8_decode_strict("")->empty());
    assert(!utf8_decode_strict("\xC0\xAF"));          // overlong '/'
    assert(!utf8_decode_strict("\xE0\x80\xAF"));      // overlong 3-byte
    assert(!utf8_decode_strict("\xF0\x80\x80\xAF"));  // overlong 4-byte
    assert(!utf8_decode_strict("\xED\xA0\x80"));      // U+D800 surrogate
    assert(!utf8_decode_strict("\xED\xBF\xBF"));      // U+DFFF surrogate
    assert(!utf8_decode_strict("\xF4\x90\x80\x80"));  // > U+10FFFF
    assert(!utf8_decode_strict("\x80"));              // stray continuation
    assert(!utf8_decode_strict("\xE2\x82"));          // truncated
    auto r3 = utf8_decode_strict("\xF4\x8F\xBF\xBF"); // U+10FFFF valid
    assert(r3 && *r3 == std::vector<uint32_t>({0x10FFFFu}));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
std::optional<std::vector<uint32_t>> utf8_decode_strict(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            out.push_back(b0);
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= n) return std::nullopt;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return std::nullopt;
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp < 0x80u) return std::nullopt;
            out.push_back(cp);
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= n) return std::nullopt;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return std::nullopt;
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return std::nullopt;
            out.push_back(cp);
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= n) return std::nullopt;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return std::nullopt;
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return std::nullopt;
            out.push_back(cp);
            i += 4;
        } else {
            return std::nullopt;
        }
    }
    return out;
}
""",
    },
    {
        "id": "C003",
        "category": "bitwise_systems",
        "title": "IEEE-754 Half (FP16) to Float32",
        "prompt": (
            "Implement:\n"
            "  float fp16_to_fp32(uint16_t h);\n"
            "Convert an IEEE-754 binary16 bit pattern to float32, accurately handling "
            "+0, -0, normal numbers, subnormal numbers, +Inf, -Inf, and NaN."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cmath>
#include <cstdint>
int main() {
    assert(fp16_to_fp32(0x0000) == 0.0f && !std::signbit(fp16_to_fp32(0x0000)));
    assert(fp16_to_fp32(0x8000) == 0.0f && std::signbit(fp16_to_fp32(0x8000)));
    assert(fp16_to_fp32(0x3C00) == 1.0f);
    assert(fp16_to_fp32(0xBC00) == -1.0f);
    assert(fp16_to_fp32(0x3E00) == 1.5f);
    assert(fp16_to_fp32(0x7BFF) == 65504.0f);
    assert(std::isinf(fp16_to_fp32(0x7C00)) && !std::signbit(fp16_to_fp32(0x7C00)));
    assert(std::isinf(fp16_to_fp32(0xFC00)) && std::signbit(fp16_to_fp32(0xFC00)));
    assert(std::isnan(fp16_to_fp32(0x7E00)));
    assert(std::isnan(fp16_to_fp32(0x7C01)));
    // Smallest positive subnormal: 2^-24
    assert(fp16_to_fp32(0x0001) == std::ldexp(1.0f, -24));
    // Largest subnormal: 1023 * 2^-24
    assert(fp16_to_fp32(0x03FF) == std::ldexp(1023.0f, -24));
    // Negative subnormal
    assert(fp16_to_fp32(0x8001) == -std::ldexp(1.0f, -24));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <cstring>
float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
        if (mant != 0 && (bits & 0x007FFFFFu) == 0) bits |= 1u;
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
""",
    },
    {
        "id": "C004",
        "category": "bitwise_systems",
        "title": "CRC32 IEEE 802.3",
        "prompt": (
            "Implement:\n"
            "  uint32_t crc32_ieee(const uint8_t * data, size_t len);\n"
            "Compute the standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320, "
            "initial value 0xFFFFFFFF, final XOR 0xFFFFFFFF). Handle len == 0 safely."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
int main() {
    assert(crc32_ieee(nullptr, 0) == 0x00000000u);
    const uint8_t check[] = {'1','2','3','4','5','6','7','8','9'};
    assert(crc32_ieee(check, sizeof(check)) == 0xCBF43926u);
    const uint8_t z[4] = {0, 0, 0, 0};
    assert(crc32_ieee(z, 4) == 0x2144DF1Cu);
    const uint8_t hi[] = {'h','e','l','l','o'};
    assert(crc32_ieee(hi, 5) == 0x3610A686u);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
uint32_t crc32_ieee(const uint8_t * data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}
""",
    },
    {
        "id": "C005",
        "category": "bitwise_systems",
        "title": "ULEB128 Varint Codec with Overflow Check",
        "prompt": (
            "Implement:\n"
            "  std::vector<uint8_t> uleb128_encode(uint64_t value);\n"
            "  std::optional<std::pair<uint64_t, size_t>> uleb128_decode(const std::vector<uint8_t> & buf, size_t offset);\n"
            "uleb128_decode returns {value, bytes_consumed} starting at offset, or std::nullopt if truncated "
            "or if the encoded value overflows uint64_t (e.g., 10th byte > 1 or >10 bytes)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>
int main() {
    std::vector<uint64_t> vals = {0, 1, 127, 128, 255, 624485, (1ULL << 63), std::numeric_limits<uint64_t>::max()};
    for (uint64_t v : vals) {
        auto enc = uleb128_encode(v);
        auto dec = uleb128_decode(enc, 0);
        assert(dec && dec->first == v && dec->second == enc.size());
    }
    assert(uleb128_encode(624485) == std::vector<uint8_t>({0xE5, 0x8E, 0x26}));
    // Truncated
    assert(!uleb128_decode({0x80}, 0));
    assert(!uleb128_decode({}, 0));
    // Overflow on 10th byte (0x02 sets bit 64)
    std::vector<uint8_t> ovf(9, 0xFF);
    ovf.push_back(0x02);
    assert(!uleb128_decode(ovf, 0));
    // Non-zero offset
    std::vector<uint8_t> multi = {0x00, 0xE5, 0x8E, 0x26, 0x05};
    auto d2 = uleb128_decode(multi, 1);
    assert(d2 && d2->first == 624485 && d2->second == 3);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
std::vector<uint8_t> uleb128_encode(uint64_t value) {
    std::vector<uint8_t> out;
    do {
        uint8_t byte = static_cast<uint8_t>(value & 0x7Fu);
        value >>= 7;
        if (value != 0) byte |= 0x80u;
        out.push_back(byte);
    } while (value != 0);
    return out;
}
std::optional<std::pair<uint64_t, size_t>> uleb128_decode(const std::vector<uint8_t> & buf, size_t offset) {
    uint64_t result = 0;
    unsigned shift = 0;
    size_t consumed = 0;
    while (offset + consumed < buf.size()) {
        uint8_t byte = buf[offset + consumed];
        ++consumed;
        if (shift == 63 && (byte & 0x7Fu) > 1u) return std::nullopt;
        if (shift > 63) return std::nullopt;
        result |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0) {
            return std::make_pair(result, consumed);
        }
        shift += 7;
    }
    return std::nullopt;
}
""",
    },
    {
        "id": "C006",
        "category": "bitwise_systems",
        "title": "Strict Base64 Encode/Decode",
        "prompt": (
            "Implement:\n"
            "  std::string base64_encode(const std::vector<uint8_t> & data);\n"
            "  std::optional<std::vector<uint8_t>> base64_decode_strict(const std::string & b64);\n"
            "Use standard RFC-4648 alphabet (A-Z, a-z, 0-9, +, /) with '=' padding. "
            "base64_decode_strict must reject invalid characters, wrong lengths (not multiple of 4), "
            "misplaced padding, and non-zero trailing pad bits."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
int main() {
    auto to_vec = [](const std::string & s) { return std::vector<uint8_t>(s.begin(), s.end()); };
    assert(base64_encode({}) == "");
    assert(base64_encode(to_vec("f")) == "Zg==");
    assert(base64_encode(to_vec("fo")) == "Zm8=");
    assert(base64_encode(to_vec("foo")) == "Zm9v");
    assert(base64_encode(to_vec("foobar")) == "Zm9vYmFy");
    assert(base64_decode_strict("") == std::vector<uint8_t>{});
    assert(base64_decode_strict("Zm9vYmFy") == to_vec("foobar"));
    assert(base64_decode_strict("Zg==") == to_vec("f"));
    assert(base64_decode_strict("Zm8=") == to_vec("fo"));
    assert(!base64_decode_strict("Zg="));     // bad length
    assert(!base64_decode_strict("Z==g"));    // misplaced pad
    assert(!base64_decode_strict("Zh=="));    // non-zero trailing bits ('h' = 33, low 4 bits != 0)
    assert(!base64_decode_strict("Zm9="));    // non-zero trailing bits ('9' = 61, low 2 bits != 0)
    assert(!base64_decode_strict("Zm9!"));    // invalid char
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
std::string base64_encode(const std::vector<uint8_t> & data) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < data.size()) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < data.size()) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? tbl[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < data.size()) ? tbl[v & 63] : '=');
    }
    return out;
}
std::optional<std::vector<uint8_t>> base64_decode_strict(const std::string & b64) {
    if (b64.size() % 4 != 0) return std::nullopt;
    auto dec = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() / 4) * 3);
    for (size_t i = 0; i < b64.size(); i += 4) {
        bool last = (i + 4 == b64.size());
        int v0 = dec(b64[i]);
        int v1 = dec(b64[i + 1]);
        if (v0 < 0 || v1 < 0) return std::nullopt;
        if (b64[i + 2] == '=' && b64[i + 3] == '=') {
            if (!last || (v1 & 0x0F) != 0) return std::nullopt;
            out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
        } else if (b64[i + 3] == '=') {
            int v2 = dec(b64[i + 2]);
            if (!last || v2 < 0 || (v2 & 0x03) != 0) return std::nullopt;
            out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
            out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
        } else {
            int v2 = dec(b64[i + 2]);
            int v3 = dec(b64[i + 3]);
            if (v2 < 0 || v3 < 0) return std::nullopt;
            out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
            out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
            out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
        }
    }
    return out;
}
""",
    },
    {
        "id": "C007",
        "category": "bitwise_systems",
        "title": "Fixed-Capacity Ring Buffer",
        "prompt": (
            "Implement a C++17 template class:\n"
            "  template <typename T> class RingBuffer {\n"
            "  public:\n"
            "      explicit RingBuffer(size_t capacity);\n"
            "      bool push(const T & item);           // fails and returns false if full\n"
            "      void push_overwrite(const T & item); // overwrites oldest if full (no-op if capacity==0)\n"
            "      std::optional<T> pop();              // returns oldest or std::nullopt if empty\n"
            "      size_t size() const;\n"
            "      size_t capacity() const;\n"
            "      bool empty() const;\n"
            "      bool full() const;\n"
            "  };\n"
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstddef>
#include <optional>
int main() {
    RingBuffer<int> rb(3);
    assert(rb.empty() && !rb.full() && rb.size() == 0 && rb.capacity() == 3);
    assert(rb.push(10) && rb.push(20) && rb.push(30));
    assert(rb.full() && !rb.push(40));
    rb.push_overwrite(40);
    assert(rb.size() == 3);
    assert(*rb.pop() == 20);
    assert(*rb.pop() == 30);
    assert(*rb.pop() == 40);
    assert(!rb.pop().has_value() && rb.empty());
    for (int i = 0; i < 100; ++i) {
        rb.push_overwrite(i);
    }
    assert(rb.size() == 3);
    assert(*rb.pop() == 97 && *rb.pop() == 98 && *rb.pop() == 99);
    RingBuffer<int> z(0);
    assert(!z.push(1));
    z.push_overwrite(1);
    assert(z.empty() && z.full() && !z.pop().has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <optional>
#include <vector>
template <typename T>
class RingBuffer {
public:
    explicit RingBuffer(size_t capacity) : buf_(capacity), cap_(capacity) {}
    bool push(const T & item) {
        if (count_ == cap_) return false;
        buf_[tail_] = item;
        tail_ = (tail_ + 1) % cap_;
        ++count_;
        return true;
    }
    void push_overwrite(const T & item) {
        if (cap_ == 0) return;
        if (count_ == cap_) {
            buf_[tail_] = item;
            tail_ = (tail_ + 1) % cap_;
            head_ = tail_;
        } else {
            buf_[tail_] = item;
            tail_ = (tail_ + 1) % cap_;
            ++count_;
        }
    }
    std::optional<T> pop() {
        if (count_ == 0) return std::nullopt;
        T v = buf_[head_];
        head_ = (head_ + 1) % cap_;
        --count_;
        return v;
    }
    size_t size() const { return count_; }
    size_t capacity() const { return cap_; }
    bool empty() const { return count_ == 0; }
    bool full() const { return count_ == cap_; }
private:
    std::vector<T> buf_;
    size_t cap_ = 0;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;
};
""",
    },
    {
        "id": "C008",
        "category": "bitwise_systems",
        "title": "Fixed-Block Freelist Pool Allocator",
        "prompt": (
            "Implement class FixedPool:\n"
            "  class FixedPool {\n"
            "  public:\n"
            "      FixedPool(size_t block_size, size_t block_count);\n"
            "      void * allocate();             // returns nullptr if exhausted\n"
            "      bool deallocate(void * ptr);   // returns false if nullptr, out-of-range, misaligned, or double-free\n"
            "      size_t available() const;\n"
            "  };\n"
            "Support any block_size >= 1 and block_count >= 0, guaranteeing non-overlapping aligned blocks."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
int main() {
    FixedPool pool(13, 4);
    assert(pool.available() == 4);
    std::vector<void *> ptrs;
    for (int i = 0; i < 4; ++i) {
        void * p = pool.allocate();
        assert(p != nullptr);
        std::memset(p, i + 1, 13);
        ptrs.push_back(p);
    }
    assert(pool.available() == 0);
    assert(pool.allocate() == nullptr);
    assert(!pool.deallocate(nullptr));
    int stack_var = 0;
    assert(!pool.deallocate(&stack_var));
    assert(!pool.deallocate(static_cast<char *>(ptrs[0]) + 1));
    assert(pool.deallocate(ptrs[1]));
    assert(!pool.deallocate(ptrs[1])); // double free rejected
    assert(pool.available() == 1);
    void * reused = pool.allocate();
    assert(reused == ptrs[1]);
    assert(pool.deallocate(reused));
    assert(pool.deallocate(ptrs[0]) && pool.deallocate(ptrs[2]) && pool.deallocate(ptrs[3]));
    assert(pool.available() == 4);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
class FixedPool {
public:
    FixedPool(size_t block_size, size_t block_count)
        : stride_(align_up(std::max<size_t>(block_size, 1), alignof(std::max_align_t))),
          count_(block_count),
          storage_(stride_ * block_count),
          in_use_(block_count, false) {
        free_list_.reserve(block_count);
        for (size_t i = block_count; i > 0; --i) {
            free_list_.push_back(i - 1);
        }
    }
    void * allocate() {
        if (free_list_.empty()) return nullptr;
        size_t idx = free_list_.back();
        free_list_.pop_back();
        in_use_[idx] = true;
        return storage_.data() + idx * stride_;
    }
    bool deallocate(void * ptr) {
        if (!ptr || count_ == 0) return false;
        uintptr_t base = reinterpret_cast<uintptr_t>(storage_.data());
        uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        if (p < base || p >= base + stride_ * count_) return false;
        uintptr_t diff = p - base;
        if (diff % stride_ != 0) return false;
        size_t idx = static_cast<size_t>(diff / stride_);
        if (!in_use_[idx]) return false;
        in_use_[idx] = false;
        free_list_.push_back(idx);
        return true;
    }
    size_t available() const { return free_list_.size(); }
private:
    static size_t align_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }
    size_t stride_;
    size_t count_;
    std::vector<uint8_t> storage_;
    std::vector<bool> in_use_;
    std::vector<size_t> free_list_;
};
""",
    },
    {
        "id": "C009",
        "category": "bitwise_systems",
        "title": "COBS (Consistent Overhead Byte Stuffing)",
        "prompt": (
            "Implement:\n"
            "  std::vector<uint8_t> cobs_encode(const std::vector<uint8_t> & input);\n"
            "  std::optional<std::vector<uint8_t>> cobs_decode(const std::vector<uint8_t> & encoded);\n"
            "Implement standard COBS framing (without the trailing 0x00 delimiter). "
            "Encoded output must never contain 0x00. cobs_decode must return std::nullopt on "
            "malformed input (empty, containing 0x00, or code byte jumping past end)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    std::vector<std::vector<uint8_t>> cases = {
        {},
        {0x00},
        {0x00, 0x00},
        {0x11, 0x22, 0x00, 0x33},
        {0x11, 0x22, 0x33, 0x44},
        std::vector<uint8_t>(254, 0x42),
        std::vector<uint8_t>(255, 0x42),
        std::vector<uint8_t>(520, 0x01)
    };
    cases.back()[254] = 0x00;
    for (const auto & c : cases) {
        auto enc = cobs_encode(c);
        assert(!enc.empty());
        assert(std::find(enc.begin(), enc.end(), 0x00) == enc.end());
        auto dec = cobs_decode(enc);
        assert(dec && *dec == c);
    }
    assert(cobs_encode({0x00}) == std::vector<uint8_t>({0x01, 0x01}));
    assert(cobs_encode({0x11, 0x22, 0x00, 0x33}) == std::vector<uint8_t>({0x03, 0x11, 0x22, 0x02, 0x33}));
    assert(!cobs_decode({}));
    assert(!cobs_decode({0x00}));
    assert(!cobs_decode({0x05, 0x01, 0x02}));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
std::vector<uint8_t> cobs_encode(const std::vector<uint8_t> & input) {
    std::vector<uint8_t> out;
    out.push_back(0);
    size_t code_idx = 0;
    uint8_t code = 1;
    for (uint8_t b : input) {
        if (b == 0) {
            out[code_idx] = code;
            code_idx = out.size();
            out.push_back(0);
            code = 1;
        } else {
            out.push_back(b);
            ++code;
            if (code == 0xFF) {
                out[code_idx] = code;
                code_idx = out.size();
                out.push_back(0);
                code = 1;
            }
        }
    }
    out[code_idx] = code;
    return out;
}
std::optional<std::vector<uint8_t>> cobs_decode(const std::vector<uint8_t> & encoded) {
    if (encoded.empty()) return std::nullopt;
    std::vector<uint8_t> out;
    size_t i = 0;
    while (i < encoded.size()) {
        uint8_t code = encoded[i++];
        if (code == 0) return std::nullopt;
        size_t copy_len = code - 1;
        if (i + copy_len > encoded.size()) return std::nullopt;
        for (size_t j = 0; j < copy_len; ++j) {
            if (encoded[i + j] == 0) return std::nullopt;
            out.push_back(encoded[i + j]);
        }
        i += copy_len;
        if (code < 0xFF && i < encoded.size()) {
            out.push_back(0);
        }
    }
    return out;
}
""",
    },
    {
        "id": "C010",
        "category": "bitwise_systems",
        "title": "ZigZag + Delta-Varint Signed Stream Codec",
        "prompt": (
            "Implement:\n"
            "  std::vector<uint8_t> delta_zigzag_encode(const std::vector<int64_t> & values);\n"
            "  std::optional<std::vector<int64_t>> delta_zigzag_decode(const std::vector<uint8_t> & bytes);\n"
            "Encode a sequence of signed int64_t values using wrapping two's-complement deltas "
            "(first element delta is values[0] - 0, then values[i] - values[i-1]), ZigZag mapping "
            "to uint64_t, and ULEB128 varint encoding. Must handle INT64_MIN and INT64_MAX without UB."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
int main() {
    std::vector<std::vector<int64_t>> tests = {
        {},
        {0},
        {-1, 0, 1, -100, 100, 101, 102},
        {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()}
    };
    for (const auto & t : tests) {
        auto enc = delta_zigzag_encode(t);
        auto dec = delta_zigzag_decode(enc);
        assert(dec && *dec == t);
    }
    assert(!delta_zigzag_decode({0x80}));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <vector>
static uint64_t zz_enc(uint64_t u) { return (u << 1) ^ (0ULL - (u >> 63)); }
static uint64_t zz_dec(uint64_t z) { return (z >> 1) ^ (0ULL - (z & 1ULL)); }
std::vector<uint8_t> delta_zigzag_encode(const std::vector<int64_t> & values) {
    std::vector<uint8_t> out;
    uint64_t prev = 0;
    for (int64_t sv : values) {
        uint64_t cur = static_cast<uint64_t>(sv);
        uint64_t delta = cur - prev;
        prev = cur;
        uint64_t z = zz_enc(delta);
        do {
            uint8_t b = static_cast<uint8_t>(z & 0x7Fu);
            z >>= 7;
            if (z) b |= 0x80u;
            out.push_back(b);
        } while (z);
    }
    return out;
}
std::optional<std::vector<int64_t>> delta_zigzag_decode(const std::vector<uint8_t> & bytes) {
    std::vector<int64_t> out;
    uint64_t prev = 0;
    size_t i = 0;
    while (i < bytes.size()) {
        uint64_t z = 0;
        unsigned shift = 0;
        bool done = false;
        while (i < bytes.size()) {
            uint8_t b = bytes[i++];
            if (shift == 63 && (b & 0x7Fu) > 1u) return std::nullopt;
            if (shift > 63) return std::nullopt;
            z |= static_cast<uint64_t>(b & 0x7Fu) << shift;
            if ((b & 0x80u) == 0) { done = true; break; }
            shift += 7;
        }
        if (!done) return std::nullopt;
        uint64_t cur = prev + zz_dec(z);
        prev = cur;
        out.push_back(static_cast<int64_t>(cur));
    }
    return out;
}
""",
    },
    # =========================================================================
    # Category 2: Parsing & Text Processing (C011 - C020)
    # =========================================================================
    {
        "id": "C011",
        "category": "parsing_text",
        "title": "RFC-4180 CSV Parser",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<std::vector<std::string>>> parse_csv(const std::string & text);\n"
            "Parse RFC-4180 CSV supporting quoted fields, escaped quotes (\"\"), embedded commas and "
            "newlines inside quotes, CRLF and LF line endings, and empty trailing fields (e.g. \"a,b,\"). "
            "Return std::nullopt on unclosed quotes or invalid characters after a closing quote."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
#include <vector>
int main() {
    auto r1 = parse_csv("a,b,c\n1,2,3\n");
    assert(r1 && r1->size() == 2 && (*r1)[0] == std::vector<std::string>({"a","b","c"}));
    assert((*r1)[1] == std::vector<std::string>({"1","2","3"}));
    auto r2 = parse_csv("\"hello, \"\"world\"\"\",\"line1\nline2\",\r\n");
    assert(r2 && r2->size() == 1 && (*r2)[0].size() == 3);
    assert((*r2)[0][0] == "hello, \"world\"");
    assert((*r2)[0][1] == "line1\nline2");
    assert((*r2)[0][2] == "");
    auto r3 = parse_csv("");
    assert(r3 && r3->empty());
    assert(!parse_csv("\"unclosed"));
    assert(!parse_csv("\"abc\"def,1"));
    return 0;
}
""",
        "reference_solution": r"""
#include <optional>
#include <string>
#include <vector>
std::optional<std::vector<std::vector<std::string>>> parse_csv(const std::string & text) {
    std::vector<std::vector<std::string>> rows;
    if (text.empty()) return rows;
    size_t i = 0, n = text.size();
    while (i < n) {
        std::vector<std::string> row;
        while (true) {
            std::string field;
            if (i < n && text[i] == '"') {
                ++i;
                bool closed = false;
                while (i < n) {
                    if (text[i] == '"') {
                        if (i + 1 < n && text[i + 1] == '"') {
                            field.push_back('"');
                            i += 2;
                        } else {
                            ++i;
                            closed = true;
                            break;
                        }
                    } else {
                        field.push_back(text[i++]);
                    }
                }
                if (!closed) return std::nullopt;
                if (i < n && text[i] != ',' && text[i] != '\n' && text[i] != '\r') {
                    return std::nullopt;
                }
            } else {
                while (i < n && text[i] != ',' && text[i] != '\n' && text[i] != '\r') {
                    if (text[i] == '"') return std::nullopt;
                    field.push_back(text[i++]);
                }
            }
            row.push_back(std::move(field));
            if (i < n && text[i] == ',') {
                ++i;
                continue;
            }
            if (i < n && text[i] == '\r') {
                ++i;
                if (i < n && text[i] == '\n') ++i;
            } else if (i < n && text[i] == '\n') {
                ++i;
            }
            break;
        }
        rows.push_back(std::move(row));
    }
    return rows;
}
""",
    },
    {
        "id": "C012",
        "category": "parsing_text",
        "title": "JSON String Unescaper with UTF-16 Surrogates",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::string> json_unescape_string(const std::string & raw);\n"
            "Given a JSON string literal INCLUDING its outer double quotes (e.g. \"\\\"a\\\\nb\\\"\"), "
            "decode escapes (\\\", \\\\, \\/, \\b, \\f, \\n, \\r, \\t, \\uXXXX including UTF-16 surrogate pairs "
            "encoded as UTF-8). Reject unescaped control chars (< 0x20), lone surrogates, invalid escapes, "
            "or missing/extra quotes."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
int main() {
    auto r1 = json_unescape_string("\"hello\\n\\t\\\"\\\\\\/\"");
    assert(r1 && *r1 == "hello\n\t\"\\/");
    auto r2 = json_unescape_string("\"\\u0041\\u00E9\\u20AC\"");
    assert(r2 && *r2 == "A\xC3\xA9\xE2\x82\xAC");
    auto r3 = json_unescape_string("\"\\uD83D\\uDE00\""); // U+1F600
    assert(r3 && *r3 == "\xF0\x9F\x98\x80");
    assert(!json_unescape_string("\"\\uD83D\""));        // lone high surrogate
    assert(!json_unescape_string("\"\\uDE00\""));        // lone low surrogate
    assert(!json_unescape_string("\"a\nb\""));           // unescaped control char
    assert(!json_unescape_string("\"\\x41\""));          // invalid escape
    assert(!json_unescape_string("noquotes"));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <string>
static void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}
static std::optional<uint32_t> parse_hex4(const std::string & s, size_t pos) {
    if (pos + 4 > s.size()) return std::nullopt;
    uint32_t v = 0;
    for (size_t k = 0; k < 4; ++k) {
        char c = s[pos + k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else return std::nullopt;
    }
    return v;
}
std::optional<std::string> json_unescape_string(const std::string & raw) {
    if (raw.size() < 2 || raw.front() != '"' || raw.back() != '"') return std::nullopt;
    std::string out;
    size_t i = 1, end = raw.size() - 1;
    while (i < end) {
        unsigned char c = static_cast<unsigned char>(raw[i++]);
        if (c < 0x20u || c == '"') return std::nullopt;
        if (c != '\\') {
            out.push_back(static_cast<char>(c));
            continue;
        }
        if (i >= end) return std::nullopt;
        char e = raw[i++];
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
                auto u1 = parse_hex4(raw, i);
                if (!u1) return std::nullopt;
                i += 4;
                if (*u1 >= 0xD800u && *u1 <= 0xDBFFu) {
                    if (i + 6 > end || raw[i] != '\\' || raw[i + 1] != 'u') return std::nullopt;
                    auto u2 = parse_hex4(raw, i + 2);
                    if (!u2 || *u2 < 0xDC00u || *u2 > 0xDFFFu) return std::nullopt;
                    i += 6;
                    uint32_t cp = 0x10000u + (((*u1 - 0xD800u) << 10) | (*u2 - 0xDC00u));
                    append_utf8(out, cp);
                } else if (*u1 >= 0xDC00u && *u1 <= 0xDFFFu) {
                    return std::nullopt;
                } else {
                    append_utf8(out, *u1);
                }
                break;
            }
            default: return std::nullopt;
        }
    }
    return out;
}
""",
    },
    {
        "id": "C013",
        "category": "parsing_text",
        "title": "Glob Matcher with Character Classes",
        "prompt": (
            "Implement:\n"
            "  bool glob_match(const std::string & pattern, const std::string & text);\n"
            "Support '*' (matches 0 or more of any char), '?' (matches any 1 char), "
            "and character classes '[abc]', '[a-z]', '[!0-9]' (negated class). "
            "Avoid exponential backtracking on patterns like '*a*a*a*a*b'."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(glob_match("*.cpp", "main.cpp"));
    assert(!glob_match("*.cpp", "main.hpp"));
    assert(glob_match("a?c", "abc"));
    assert(glob_match("[a-z][0-9]", "k7"));
    assert(!glob_match("[a-z][0-9]", "K7"));
    assert(glob_match("[!0-9]*", "abc123"));
    assert(!glob_match("[!0-9]*", "9abc"));
    assert(glob_match("*", ""));
    assert(glob_match("", ""));
    assert(!glob_match("?", ""));
    // Anti-backtracking test
    std::string long_a(40, 'a');
    assert(!glob_match("*a*a*a*a*a*a*a*a*b", long_a));
    assert(glob_match("*a*a*a*a*a*a*a*a*a", long_a));
    return 0;
}
""",
        "reference_solution": r"""
#include <string>
#include <vector>
struct GlobAtom {
    enum Kind { STAR, ANY, LITERAL, CLASS } kind;
    char ch = 0;
    bool negate = false;
    std::string singles;
    std::vector<std::pair<char, char>> ranges;
    bool matches(char c) const {
        if (kind == ANY) return true;
        if (kind == LITERAL) return c == ch;
        bool hit = (singles.find(c) != std::string::npos);
        for (auto [lo, hi] : ranges) {
            if (c >= lo && c <= hi) { hit = true; break; }
        }
        return negate ? !hit : hit;
    }
};
bool glob_match(const std::string & pattern, const std::string & text) {
    std::vector<GlobAtom> atoms;
    for (size_t i = 0; i < pattern.size(); ) {
        if (pattern[i] == '*') {
            if (atoms.empty() || atoms.back().kind != GlobAtom::STAR) {
                atoms.push_back({GlobAtom::STAR, 0, false, "", {}});
            }
            ++i;
        } else if (pattern[i] == '?') {
            atoms.push_back({GlobAtom::ANY, 0, false, "", {}});
            ++i;
        } else if (pattern[i] == '[') {
            size_t j = i + 1;
            GlobAtom a{GlobAtom::CLASS, 0, false, "", {}};
            if (j < pattern.size() && (pattern[j] == '!' || pattern[j] == '^')) {
                a.negate = true;
                ++j;
            }
            bool closed = false;
            while (j < pattern.size()) {
                if (pattern[j] == ']' && (!a.singles.empty() || !a.ranges.empty())) {
                    closed = true;
                    ++j;
                    break;
                }
                if (j + 2 < pattern.size() && pattern[j + 1] == '-' && pattern[j + 2] != ']') {
                    a.ranges.push_back({pattern[j], pattern[j + 2]});
                    j += 3;
                } else {
                    a.singles.push_back(pattern[j++]);
                }
            }
            if (closed) {
                atoms.push_back(std::move(a));
                i = j;
            } else {
                atoms.push_back({GlobAtom::LITERAL, '[', false, "", {}});
                ++i;
            }
        } else {
            atoms.push_back({GlobAtom::LITERAL, pattern[i++], false, "", {}});
        }
    }
    size_t m = atoms.size(), n = text.size();
    std::vector<char> dp(n + 1, 0), ndp(n + 1, 0);
    dp[0] = 1;
    for (size_t i = 0; i < m; ++i) {
        std::fill(ndp.begin(), ndp.end(), 0);
        if (atoms[i].kind == GlobAtom::STAR) {
            bool seen = false;
            for (size_t j = 0; j <= n; ++j) {
                if (dp[j]) seen = true;
                if (seen) ndp[j] = 1;
            }
        } else {
            for (size_t j = 0; j < n; ++j) {
                if (dp[j] && atoms[i].matches(text[j])) ndp[j + 1] = 1;
            }
        }
        dp.swap(ndp);
    }
    return dp[n] != 0;
}
""",
    },
    {
        "id": "C014",
        "category": "parsing_text",
        "title": "Integer Arithmetic Expression Evaluator",
        "prompt": (
            "Implement:\n"
            "  std::optional<int64_t> eval_expr(const std::string & expr);\n"
            "Evaluate integer expressions supporting +, -, *, / (truncating toward zero), "
            "unary + and -, parentheses (), and whitespace. Return std::nullopt on syntax "
            "errors, empty input, mismatched parentheses, or division by zero."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
int main() {
    assert(eval_expr("1 + 2 * 3") == 7);
    assert(eval_expr("(1 + 2) * 3") == 9);
    assert(eval_expr("-5 + -(3 - 10)") == 2);
    assert(eval_expr("--42") == 42);
    assert(eval_expr("20 / 3") == 6);
    assert(eval_expr("-20 / 3") == -6);
    assert(eval_expr("10 - 3 - 2") == 5);
    assert(!eval_expr("10 / (5 - 5)"));
    assert(!eval_expr("(1 + 2"));
    assert(!eval_expr("1 + * 2"));
    assert(!eval_expr(""));
    assert(!eval_expr("1 2"));
    return 0;
}
""",
        "reference_solution": r"""
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
namespace {
struct ExprParser {
    const std::string & s;
    size_t p = 0;
    bool err = false;
    void skip_ws() {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }
    int64_t parse_expr() {
        int64_t v = parse_term();
        while (!err) {
            skip_ws();
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) {
                char op = s[p++];
                int64_t r = parse_term();
                v = (op == '+') ? (v + r) : (v - r);
            } else break;
        }
        return v;
    }
    int64_t parse_term() {
        int64_t v = parse_unary();
        while (!err) {
            skip_ws();
            if (p < s.size() && (s[p] == '*' || s[p] == '/')) {
                char op = s[p++];
                int64_t r = parse_unary();
                if (op == '*') v *= r;
                else {
                    if (r == 0) { err = true; return 0; }
                    v /= r;
                }
            } else break;
        }
        return v;
    }
    int64_t parse_unary() {
        skip_ws();
        if (p < s.size() && s[p] == '+') { ++p; return parse_unary(); }
        if (p < s.size() && s[p] == '-') { ++p; return -parse_unary(); }
        return parse_primary();
    }
    int64_t parse_primary() {
        skip_ws();
        if (p < s.size() && s[p] == '(') {
            ++p;
            int64_t v = parse_expr();
            skip_ws();
            if (p >= s.size() || s[p] != ')') { err = true; return 0; }
            ++p;
            return v;
        }
        if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) {
            err = true;
            return 0;
        }
        int64_t v = 0;
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
            v = v * 10 + (s[p++] - '0');
        }
        return v;
    }
};
}
std::optional<int64_t> eval_expr(const std::string & expr) {
    ExprParser ep{expr, 0, false};
    int64_t v = ep.parse_expr();
    ep.skip_ws();
    if (ep.err || ep.p != expr.size()) return std::nullopt;
    return v;
}
""",
    },
    {
        "id": "C015",
        "category": "parsing_text",
        "title": "URL Query String Parser",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<std::pair<std::string, std::string>>> parse_query_string(const std::string & qs);\n"
            "Parse application/x-www-form-urlencoded query strings (strip optional leading '?'). "
            "Decode '+' as space and '%XX' hex escapes. Empty segments between '&' are ignored; "
            "keys without '=' map to empty value \"\". Return std::nullopt on malformed '%' escapes."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
#include <utility>
#include <vector>
int main() {
    auto r1 = parse_query_string("?a=1&b=hello+world&c=%2Fpath%201&flag");
    assert(r1 && r1->size() == 4);
    assert((*r1)[0] == std::make_pair(std::string("a"), std::string("1")));
    assert((*r1)[1] == std::make_pair(std::string("b"), std::string("hello world")));
    assert((*r1)[2] == std::make_pair(std::string("c"), std::string("/path 1")));
    assert((*r1)[3] == std::make_pair(std::string("flag"), std::string("")));
    auto r2 = parse_query_string("");
    assert(r2 && r2->empty());
    assert(!parse_query_string("a=%2"));
    assert(!parse_query_string("a=%ZZ"));
    return 0;
}
""",
        "reference_solution": r"""
#include <optional>
#include <string>
#include <utility>
#include <vector>
static std::optional<std::string> pct_decode(const std::string & s) {
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') out.push_back(' ');
        else if (s[i] == '%') {
            if (i + 2 >= s.size()) return std::nullopt;
            int h = hv(s[i + 1]), l = hv(s[i + 2]);
            if (h < 0 || l < 0) return std::nullopt;
            out.push_back(static_cast<char>((h << 4) | l));
            i += 2;
        } else out.push_back(s[i]);
    }
    return out;
}
std::optional<std::vector<std::pair<std::string, std::string>>> parse_query_string(const std::string & qs) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t i = (!qs.empty() && qs[0] == '?') ? 1 : 0;
    while (i < qs.size()) {
        size_t amp = qs.find('&', i);
        std::string seg = (amp == std::string::npos) ? qs.substr(i) : qs.substr(i, amp - i);
        i = (amp == std::string::npos) ? qs.size() : amp + 1;
        if (seg.empty()) continue;
        size_t eq = seg.find('=');
        std::string k = (eq == std::string::npos) ? seg : seg.substr(0, eq);
        std::string v = (eq == std::string::npos) ? "" : seg.substr(eq + 1);
        auto dk = pct_decode(k);
        auto dv = pct_decode(v);
        if (!dk || !dv) return std::nullopt;
        out.push_back({std::move(*dk), std::move(*dv)});
    }
    return out;
}
""",
    },
    {
        "id": "C016",
        "category": "parsing_text",
        "title": "SemVer 2.0 Comparator",
        "prompt": (
            "Implement:\n"
            "  std::optional<int> semver_compare(const std::string & a, const std::string & b);\n"
            "Return -1 if a < b, 0 if a == b, +1 if a > b per SemVer 2.0.0 rules (MAJOR.MINOR.PATCH"
            "[-PRERELEASE][+BUILD]). Build metadata (+...) is ignored for precedence; prerelease has "
            "lower precedence than release; numeric prerelease identifiers compare numerically and "
            "have lower precedence than alphanumeric identifiers; reject leading zeros on numeric "
            "version or numeric prerelease identifiers by returning std::nullopt."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
int main() {
    assert(semver_compare("1.0.0-alpha", "1.0.0-alpha.1") == -1);
    assert(semver_compare("1.0.0-alpha.1", "1.0.0-alpha.beta") == -1);
    assert(semver_compare("1.0.0-beta.2", "1.0.0-beta.11") == -1);
    assert(semver_compare("1.0.0-rc.1", "1.0.0") == -1);
    assert(semver_compare("1.0.0+build.1", "1.0.0+build.2") == 0);
    assert(semver_compare("2.0.0", "1.99.99") == 1);
    assert(!semver_compare("01.0.0", "1.0.0"));
    assert(!semver_compare("1.0.0-01", "1.0.0"));
    assert(!semver_compare("1.0", "1.0.0"));
    return 0;
}
""",
        "reference_solution": r"""
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
namespace {
struct SemVer {
    uint64_t maj = 0, min = 0, pat = 0;
    std::vector<std::string> pre;
};
bool is_num_str(const std::string & s) {
    if (s.empty()) return false;
    for (char c : s) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    return true;
}
std::optional<uint64_t> parse_num_strict(const std::string & s) {
    if (!is_num_str(s) || (s.size() > 1 && s[0] == '0')) return std::nullopt;
    uint64_t v = 0;
    for (char c : s) v = v * 10 + static_cast<uint64_t>(c - '0');
    return v;
}
std::optional<SemVer> parse_sv(const std::string & s) {
    if (s.empty()) return std::nullopt;
    size_t plus = s.find('+');
    std::string core_pre = (plus == std::string::npos) ? s : s.substr(0, plus);
    if (plus != std::string::npos && plus + 1 == s.size()) return std::nullopt;
    size_t dash = core_pre.find('-');
    std::string core = (dash == std::string::npos) ? core_pre : core_pre.substr(0, dash);
    std::string pre_str = (dash == std::string::npos) ? "" : core_pre.substr(dash + 1);
    size_t d1 = core.find('.'), d2 = (d1 == std::string::npos) ? std::string::npos : core.find('.', d1 + 1);
    if (d1 == std::string::npos || d2 == std::string::npos || core.find('.', d2 + 1) != std::string::npos) return std::nullopt;
    auto m1 = parse_num_strict(core.substr(0, d1));
    auto m2 = parse_num_strict(core.substr(d1 + 1, d2 - d1 - 1));
    auto m3 = parse_num_strict(core.substr(d2 + 1));
    if (!m1 || !m2 || !m3) return std::nullopt;
    SemVer sv{*m1, *m2, *m3, {}};
    if (dash != std::string::npos) {
        if (pre_str.empty()) return std::nullopt;
        size_t pos = 0;
        while (pos <= pre_str.size()) {
            size_t dot = pre_str.find('.', pos);
            std::string tok = (dot == std::string::npos) ? pre_str.substr(pos) : pre_str.substr(pos, dot - pos);
            if (tok.empty()) return std::nullopt;
            if (is_num_str(tok) && tok.size() > 1 && tok[0] == '0') return std::nullopt;
            sv.pre.push_back(tok);
            if (dot == std::string::npos) break;
            pos = dot + 1;
        }
    }
    return sv;
}
}
std::optional<int> semver_compare(const std::string & a, const std::string & b) {
    auto sa = parse_sv(a), sb = parse_sv(b);
    if (!sa || !sb) return std::nullopt;
    auto cmp_u = [](uint64_t x, uint64_t y) { return (x < y) ? -1 : (x > y ? 1 : 0); };
    if (int c = cmp_u(sa->maj, sb->maj)) return c;
    if (int c = cmp_u(sa->min, sb->min)) return c;
    if (int c = cmp_u(sa->pat, sb->pat)) return c;
    if (sa->pre.empty() && sb->pre.empty()) return 0;
    if (sa->pre.empty()) return 1;
    if (sb->pre.empty()) return -1;
    size_t n = std::min(sa->pre.size(), sb->pre.size());
    for (size_t i = 0; i < n; ++i) {
        if (sa->pre[i] == sb->pre[i]) continue;
        bool na = is_num_str(sa->pre[i]), nb = is_num_str(sb->pre[i]);
        if (na && nb) {
            return cmp_u(*parse_num_strict(sa->pre[i]), *parse_num_strict(sb->pre[i]));
        }
        if (na != nb) return na ? -1 : 1;
        return (sa->pre[i] < sb->pre[i]) ? -1 : 1;
    }
    return cmp_u(sa->pre.size(), sb->pre.size());
}
""",
    },
    {
        "id": "C017",
        "category": "parsing_text",
        "title": "Balanced Brackets Ignoring C++ Strings & Comments",
        "prompt": (
            "Implement:\n"
            "  bool cpp_brackets_balanced(const std::string & src);\n"
            "Check whether (), [], and {} are properly balanced in C++ source text, "
            "ignoring brackets inside double-quoted strings (with \\\" escapes), single-quoted "
            "char literals (with \\' escapes), // line comments, and /* ... */ block comments. "
            "Return false on unterminated strings, char literals, or block comments."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(cpp_brackets_balanced("int f() { return a[0]; }"));
    assert(cpp_brackets_balanced("const char * s = \"([{\"; // )\n /* ] */ int x = '{';"));
    assert(cpp_brackets_balanced("const char * s = \"escaped \\\" ] quote\";"));
    assert(!cpp_brackets_balanced("int f() { return a[0); }"));
    assert(!cpp_brackets_balanced("/* unterminated comment"));
    assert(!cpp_brackets_balanced("const char * s = \"unterminated"));
    assert(!cpp_brackets_balanced("}"));
    return 0;
}
""",
        "reference_solution": r"""
#include <string>
#include <vector>
bool cpp_brackets_balanced(const std::string & src) {
    std::vector<char> st;
    size_t i = 0, n = src.size();
    while (i < n) {
        char c = src[i];
        if (c == '/' && i + 1 < n && src[i + 1] == '/') {
            i += 2;
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && src[i + 1] == '*') {
            i += 2;
            bool closed = false;
            while (i + 1 < n) {
                if (src[i] == '*' && src[i + 1] == '/') { i += 2; closed = true; break; }
                ++i;
            }
            if (!closed) return false;
            continue;
        }
        if (c == '"' || c == '\'') {
            char q = c;
            ++i;
            bool closed = false;
            while (i < n) {
                if (src[i] == '\\') { i += 2; continue; }
                if (src[i] == q) { ++i; closed = true; break; }
                if (src[i] == '\n') return false;
                ++i;
            }
            if (!closed) return false;
            continue;
        }
        if (c == '(' || c == '[' || c == '{') st.push_back(c);
        else if (c == ')' || c == ']' || c == '}') {
            if (st.empty()) return false;
            char top = st.back();
            st.pop_back();
            if ((c == ')' && top != '(') || (c == ']' && top != '[') || (c == '}' && top != '{')) return false;
        }
        ++i;
    }
    return st.empty();
}
""",
    },
    {
        "id": "C018",
        "category": "parsing_text",
        "title": "INI Configuration Parser",
        "prompt": (
            "Implement:\n"
            "  std::map<std::string, std::map<std::string, std::string>> parse_ini(const std::string & text);\n"
            "Parse INI text: blank lines and lines starting (after optional whitespace) with '#' or ';' "
            "are comments; '[section]' switches the active section (keys before any section go to section \"\"); "
            "'key = value' trims surrounding whitespace from both key and value (if value is wrapped in "
            "matching double quotes, strip the quotes without trimming interior spaces). Later duplicate keys overwrite."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <map>
#include <string>
int main() {
    auto m = parse_ini(
        "global = 1\n"
        "; comment\n"
        "  # another comment\n"
        "[server]\n"
        "host = 127.0.0.1\n"
        "banner = \"  hi there  \"\n"
        "host = 0.0.0.0\n"
    );
    assert(m[""]["global"] == "1");
    assert(m["server"]["host"] == "0.0.0.0");
    assert(m["server"]["banner"] == "  hi there  ");
    return 0;
}
""",
        "reference_solution": r"""
#include <cctype>
#include <map>
#include <sstream>
#include <string>
static std::string trim_ws(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}
std::map<std::string, std::map<std::string, std::string>> parse_ini(const std::string & text) {
    std::map<std::string, std::map<std::string, std::string>> out;
    std::istringstream iss(text);
    std::string line, section;
    while (std::getline(iss, line)) {
        std::string t = trim_ws(line);
        if (t.empty() || t[0] == '#' || t[0] == ';') continue;
        if (t.front() == '[' && t.back() == ']') {
            section = trim_ws(t.substr(1, t.size() - 2));
            continue;
        }
        size_t eq = t.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim_ws(t.substr(0, eq));
        std::string v = trim_ws(t.substr(eq + 1));
        if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
            v = v.substr(1, v.size() - 2);
        }
        if (!k.empty()) out[section][k] = v;
    }
    return out;
}
""",
    },
    {
        "id": "C019",
        "category": "parsing_text",
        "title": "Cron Field Matcher",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<int>> parse_cron_field(const std::string & spec, int min_val, int max_val);\n"
            "Parse a single cron field into a sorted deduplicated list of matching integers in [min_val, max_val]. "
            "Support comma-separated items where each item is '*', '*/step', 'a', 'a-b', or 'a-b/step'. "
            "Return std::nullopt if step <= 0, a > b, any value is out of [min_val, max_val], or syntax is invalid."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
#include <vector>
int main() {
    auto r1 = parse_cron_field("*/15", 0, 59);
    assert(r1 && *r1 == std::vector<int>({0, 15, 30, 45}));
    auto r2 = parse_cron_field("1-5/2,4,10-12", 0, 23);
    assert(r2 && *r2 == std::vector<int>({1, 3, 4, 5, 10, 11, 12}));
    auto r3 = parse_cron_field("*", 1, 3);
    assert(r3 && *r3 == std::vector<int>({1, 2, 3}));
    assert(!parse_cron_field("*/0", 0, 59));
    assert(!parse_cron_field("10-5", 0, 59));
    assert(!parse_cron_field("60", 0, 59));
    assert(!parse_cron_field("", 0, 59));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <vector>
static std::optional<int> parse_nonneg(const std::string & s) {
    if (s.empty()) return std::nullopt;
    int v = 0;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
        if (v > 100000) return std::nullopt;
        v = v * 10 + (c - '0');
    }
    return v;
}
std::optional<std::vector<int>> parse_cron_field(const std::string & spec, int min_val, int max_val) {
    if (spec.empty() || min_val > max_val) return std::nullopt;
    std::vector<int> out;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string item = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        if (item.empty()) return std::nullopt;
        int step = 1;
        size_t slash = item.find('/');
        std::string base = item;
        if (slash != std::string::npos) {
            auto st = parse_nonneg(item.substr(slash + 1));
            if (!st || *st <= 0) return std::nullopt;
            step = *st;
            base = item.substr(0, slash);
        }
        int lo = 0, hi = 0;
        if (base == "*") {
            lo = min_val;
            hi = max_val;
        } else {
            size_t dash = base.find('-');
            if (dash != std::string::npos) {
                auto a = parse_nonneg(base.substr(0, dash));
                auto b = parse_nonneg(base.substr(dash + 1));
                if (!a || !b || *a > *b || *a < min_val || *b > max_val) return std::nullopt;
                lo = *a; hi = *b;
            } else {
                auto a = parse_nonneg(base);
                if (!a || *a < min_val || *a > max_val) return std::nullopt;
                if (slash != std::string::npos) return std::nullopt;
                lo = hi = *a;
            }
        }
        for (int v = lo; v <= hi; v += step) out.push_back(v);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
""",
    },
    {
        "id": "C020",
        "category": "parsing_text",
        "title": "Anchored Regex Matcher (. * + ?)",
        "prompt": (
            "Implement:\n"
            "  bool simple_regex_full_match(const std::string & pattern, const std::string & text);\n"
            "Support full-string regex matching with literal characters, '.' (any single char), "
            "'*' (0 or more of preceding atom), '+' (1 or more of preceding atom), and '?' (0 or 1 of preceding atom). "
            "Must run in polynomial time (no exponential backtracking)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(simple_regex_full_match("a+b*c?", "aaac"));
    assert(!simple_regex_full_match("a+b*c?", "bc"));
    assert(simple_regex_full_match(".*foo.+bar", "xxfoo123bar"));
    assert(!simple_regex_full_match(".*foo.+bar", "xxfoobar"));
    assert(simple_regex_full_match("a?a?a?aaa", "aaa"));
    std::string s(30, 'a');
    assert(!simple_regex_full_match("a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?b", s));
    return 0;
}
""",
        "reference_solution": r"""
#include <string>
#include <vector>
bool simple_regex_full_match(const std::string & pattern, const std::string & text) {
    struct Tok { char ch; char q; };
    std::vector<Tok> toks;
    for (size_t i = 0; i < pattern.size(); ++i) {
        char c = pattern[i];
        char q = 0;
        if (i + 1 < pattern.size() && (pattern[i + 1] == '*' || pattern[i + 1] == '+' || pattern[i + 1] == '?')) {
            q = pattern[++i];
        }
        toks.push_back({c, q});
    }
    size_t m = toks.size(), n = text.size();
    auto mchar = [](char p, char t) { return p == '.' || p == t; };
    std::vector<char> dp(n + 1, 0), ndp(n + 1, 0);
    dp[0] = 1;
    for (size_t i = 0; i < m; ++i) {
        std::fill(ndp.begin(), ndp.end(), 0);
        char c = toks[i].ch, q = toks[i].q;
        if (q == 0) {
            for (size_t j = 0; j < n; ++j) if (dp[j] && mchar(c, text[j])) ndp[j + 1] = 1;
        } else if (q == '?') {
            for (size_t j = 0; j <= n; ++j) {
                if (dp[j]) {
                    ndp[j] = 1;
                    if (j < n && mchar(c, text[j])) ndp[j + 1] = 1;
                }
            }
        } else if (q == '*') {
            for (size_t j = 0; j <= n; ++j) {
                if (dp[j]) ndp[j] = 1;
                if (ndp[j] && j < n && mchar(c, text[j])) ndp[j + 1] = 1;
            }
        } else if (q == '+') {
            for (size_t j = 0; j < n; ++j) {
                if ((dp[j] || ndp[j]) && mchar(c, text[j])) ndp[j + 1] = 1;
            }
        }
        dp.swap(ndp);
    }
    return dp[n] != 0;
}
""",
    },
    # =========================================================================
    # Category 3: Graph Algorithms (C021 - C030)
    # =========================================================================
    {
        "id": "C021",
        "category": "graphs",
        "title": "Lexicographically Smallest Topological Sort",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<int>> topo_sort_lex_smallest(int n, const std::vector<std::pair<int, int>> & edges);\n"
            "Vertices are 0..n-1; each directed edge {u, v} means u must appear before v. "
            "Return the lexicographically smallest topological ordering, or std::nullopt if a cycle exists. "
            "Handle duplicate edges gracefully."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <utility>
#include <vector>
int main() {
    auto r1 = topo_sort_lex_smallest(4, {{2, 0}, {2, 1}, {1, 3}, {2, 1}});
    assert(r1 && *r1 == std::vector<int>({2, 0, 1, 3}));
    auto r2 = topo_sort_lex_smallest(3, {{0, 1}, {1, 2}, {2, 0}});
    assert(!r2.has_value());
    auto r3 = topo_sort_lex_smallest(3, {});
    assert(r3 && *r3 == std::vector<int>({0, 1, 2}));
    return 0;
}
""",
        "reference_solution": r"""
#include <functional>
#include <optional>
#include <queue>
#include <utility>
#include <vector>
std::optional<std::vector<int>> topo_sort_lex_smallest(int n, const std::vector<std::pair<int, int>> & edges) {
    std::vector<std::vector<int>> adj(n);
    std::vector<int> indeg(n, 0);
    for (auto [u, v] : edges) {
        adj[u].push_back(v);
        ++indeg[v];
    }
    std::priority_queue<int, std::vector<int>, std::greater<int>> pq;
    for (int i = 0; i < n; ++i) if (indeg[i] == 0) pq.push(i);
    std::vector<int> order;
    order.reserve(n);
    while (!pq.empty()) {
        int u = pq.top();
        pq.pop();
        order.push_back(u);
        for (int v : adj[u]) {
            if (--indeg[v] == 0) pq.push(v);
        }
    }
    if (static_cast<int>(order.size()) != n) return std::nullopt;
    return order;
}
""",
    },
    {
        "id": "C022",
        "category": "graphs",
        "title": "Dijkstra Shortest Path with Reconstruction",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::pair<int64_t, std::vector<int>>> dijkstra_path(\n"
            "      int n, const std::vector<std::tuple<int, int, int64_t>> & edges, int src, int dst);\n"
            "Directed graph on 0..n-1 with non-negative edge weights {u, v, w}. "
            "Return {min_distance, path_from_src_to_dst} or std::nullopt if dst is unreachable."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
int main() {
    auto r1 = dijkstra_path(5, {{0,1,2},{0,2,5},{1,2,1},{1,3,4},{2,3,1},{3,4,2}}, 0, 4);
    assert(r1 && r1->first == 6 && r1->second == std::vector<int>({0,1,2,3,4}));
    auto r2 = dijkstra_path(3, {{0,1,1}}, 0, 2);
    assert(!r2.has_value());
    auto r3 = dijkstra_path(3, {}, 1, 1);
    assert(r3 && r3->first == 0 && r3->second == std::vector<int>({1}));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>
std::optional<std::pair<int64_t, std::vector<int>>> dijkstra_path(
    int n, const std::vector<std::tuple<int, int, int64_t>> & edges, int src, int dst) {
    std::vector<std::vector<std::pair<int, int64_t>>> adj(n);
    for (auto [u, v, w] : edges) adj[u].push_back({v, w});
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist(n, INF);
    std::vector<int> parent(n, -1);
    using P = std::pair<int64_t, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    dist[src] = 0;
    pq.push({0, src});
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        for (auto [v, w] : adj[u]) {
            if (d + w < dist[v]) {
                dist[v] = d + w;
                parent[v] = u;
                pq.push({dist[v], v});
            }
        }
    }
    if (dist[dst] >= INF) return std::nullopt;
    std::vector<int> path;
    for (int cur = dst; cur != -1; cur = parent[cur]) path.push_back(cur);
    std::reverse(path.begin(), path.end());
    return std::make_pair(dist[dst], path);
}
""",
    },
    {
        "id": "C023",
        "category": "graphs",
        "title": "Bellman-Ford with Reachable Negative Cycle Detection",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<std::optional<int64_t>>> bellman_ford(\n"
            "      int n, const std::vector<std::tuple<int, int, int64_t>> & edges, int src);\n"
            "Compute shortest distances from src in a directed graph with possibly negative weights. "
            "Return std::nullopt if a negative-weight cycle is REACHABLE from src (ignore unreachable negative cycles!). "
            "Otherwise return a vector of length n where entry i is dist[i] or std::nullopt if unreachable."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>
int main() {
    auto r1 = bellman_ford(4, {{0,1,4},{0,2,5},{2,1,-3},{1,3,2}}, 0);
    assert(r1 && (*r1)[0] == 0 && (*r1)[1] == 2 && (*r1)[2] == 5 && (*r1)[3] == 4);
    // Unreachable negative cycle (2 <-> 3) must NOT fail when src = 0
    auto r2 = bellman_ford(4, {{0,1,3},{2,3,-2},{3,2,-2}}, 0);
    assert(r2 && (*r2)[0] == 0 && (*r2)[1] == 3 && !(*r2)[2].has_value() && !(*r2)[3].has_value());
    // Reachable negative cycle must return nullopt
    auto r3 = bellman_ford(3, {{0,1,1},{1,2,-2},{2,1,-2}}, 0);
    assert(!r3.has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>
std::optional<std::vector<std::optional<int64_t>>> bellman_ford(
    int n, const std::vector<std::tuple<int, int, int64_t>> & edges, int src) {
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist(n, INF);
    dist[src] = 0;
    for (int it = 0; it < n - 1; ++it) {
        bool changed = false;
        for (auto [u, v, w] : edges) {
            if (dist[u] < INF && dist[u] + w < dist[v]) {
                dist[v] = dist[u] + w;
                changed = true;
            }
        }
        if (!changed) break;
    }
    for (auto [u, v, w] : edges) {
        if (dist[u] < INF && dist[u] + w < dist[v]) return std::nullopt;
    }
    std::vector<std::optional<int64_t>> out(n);
    for (int i = 0; i < n; ++i) {
        if (dist[i] < INF) out[i] = dist[i];
    }
    return out;
}
""",
    },
    {
        "id": "C024",
        "category": "graphs",
        "title": "Tarjan Strongly Connected Components",
        "prompt": (
            "Implement:\n"
            "  std::vector<std::vector<int>> tarjan_scc(int n, const std::vector<std::pair<int, int>> & edges);\n"
            "Return all strongly connected components of the directed graph on 0..n-1. "
            "Sort vertices ascending within each SCC, and sort the list of SCCs ascending by their smallest vertex."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <utility>
#include <vector>
int main() {
    auto sccs = tarjan_scc(6, {{0,1},{1,2},{2,0},{2,3},{3,4},{4,3},{5,4}});
    assert(sccs.size() == 3);
    assert(sccs[0] == std::vector<int>({0,1,2}));
    assert(sccs[1] == std::vector<int>({3,4}));
    assert(sccs[2] == std::vector<int>({5}));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>
std::vector<std::vector<int>> tarjan_scc(int n, const std::vector<std::pair<int, int>> & edges) {
    std::vector<std::vector<int>> adj(n);
    for (auto [u, v] : edges) adj[u].push_back(v);
    std::vector<int> idx(n, -1), low(n, 0), st;
    std::vector<char> on_st(n, 0);
    std::vector<std::vector<int>> sccs;
    int timer = 0;
    std::function<void(int)> dfs = [&](int u) {
        idx[u] = low[u] = timer++;
        st.push_back(u);
        on_st[u] = 1;
        for (int v : adj[u]) {
            if (idx[v] == -1) {
                dfs(v);
                low[u] = std::min(low[u], low[v]);
            } else if (on_st[v]) {
                low[u] = std::min(low[u], idx[v]);
            }
        }
        if (low[u] == idx[u]) {
            std::vector<int> comp;
            while (true) {
                int w = st.back();
                st.pop_back();
                on_st[w] = 0;
                comp.push_back(w);
                if (w == u) break;
            }
            std::sort(comp.begin(), comp.end());
            sccs.push_back(std::move(comp));
        }
    };
    for (int i = 0; i < n; ++i) if (idx[i] == -1) dfs(i);
    std::sort(sccs.begin(), sccs.end());
    return sccs;
}
""",
    },
    {
        "id": "C025",
        "category": "graphs",
        "title": "Kruskal Minimum Spanning Tree",
        "prompt": (
            "Implement:\n"
            "  std::optional<int64_t> kruskal_mst_weight(int n, const std::vector<std::tuple<int, int, int64_t>> & edges);\n"
            "Undirected weighted graph on 0..n-1. Return total weight of the minimum spanning tree, "
            "or std::nullopt if the graph is disconnected (for n == 0 or n == 1, return 0)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>
int main() {
    assert(kruskal_mst_weight(4, {{0,1,10},{0,2,6},{0,3,5},{1,3,15},{2,3,4}}) == 19);
    assert(!kruskal_mst_weight(4, {{0,1,1},{2,3,1}}).has_value());
    assert(kruskal_mst_weight(1, {}) == 0);
    assert(kruskal_mst_weight(0, {}) == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <tuple>
#include <vector>
std::optional<int64_t> kruskal_mst_weight(int n, const std::vector<std::tuple<int, int, int64_t>> & edges) {
    if (n <= 1) return 0;
    auto e = edges;
    std::sort(e.begin(), e.end(), [](const auto & a, const auto & b) { return std::get<2>(a) < std::get<2>(b); });
    std::vector<int> p(n), sz(n, 1);
    std::iota(p.begin(), p.end(), 0);
    auto find = [&](int x) {
        while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
        return x;
    };
    int64_t total = 0;
    int used = 0;
    for (auto [u, v, w] : e) {
        int ru = find(u), rv = find(v);
        if (ru != rv) {
            if (sz[ru] < sz[rv]) std::swap(ru, rv);
            p[rv] = ru;
            sz[ru] += sz[rv];
            total += w;
            if (++used == n - 1) break;
        }
    }
    if (used != n - 1) return std::nullopt;
    return total;
}
""",
    },
    {
        "id": "C026",
        "category": "graphs",
        "title": "Bipartite 2-Coloring Checker",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<int>> bipartite_coloring(int n, const std::vector<std::pair<int, int>> & edges);\n"
            "Given an undirected graph on 0..n-1 (possibly disconnected or with self-loops), return a 0/1 coloring "
            "where every edge connects different colors, or std::nullopt if not bipartite."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <utility>
#include <vector>
int main() {
    std::vector<std::pair<int,int>> e1 = {{0,1},{1,2},{2,3},{3,0},{4,5}};
    auto c1 = bipartite_coloring(6, e1);
    assert(c1 && c1->size() == 6);
    for (auto [u, v] : e1) assert((*c1)[u] != (*c1)[v] && ((*c1)[u] == 0 || (*c1)[u] == 1));
    assert(!bipartite_coloring(3, {{0,1},{1,2},{2,0}}).has_value());
    assert(!bipartite_coloring(2, {{0,0}}).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <optional>
#include <queue>
#include <utility>
#include <vector>
std::optional<std::vector<int>> bipartite_coloring(int n, const std::vector<std::pair<int, int>> & edges) {
    std::vector<std::vector<int>> adj(n);
    for (auto [u, v] : edges) {
        if (u == v) return std::nullopt;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    std::vector<int> col(n, -1);
    std::queue<int> q;
    for (int i = 0; i < n; ++i) {
        if (col[i] != -1) continue;
        col[i] = 0;
        q.push(i);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (col[v] == -1) { col[v] = col[u] ^ 1; q.push(v); }
                else if (col[v] == col[u]) return std::nullopt;
            }
        }
    }
    return col;
}
""",
    },
    {
        "id": "C027",
        "category": "graphs",
        "title": "Articulation Points (Cut Vertices)",
        "prompt": (
            "Implement:\n"
            "  std::vector<int> articulation_points(int n, const std::vector<std::pair<int, int>> & edges);\n"
            "Return all articulation points (cut vertices) of an undirected graph on 0..n-1 in sorted ascending order. "
            "Handle disconnected graphs and parallel edges."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <utility>
#include <vector>
int main() {
    assert(articulation_points(5, {{0,1},{1,2},{2,0},{1,3},{3,4}}) == std::vector<int>({1, 3}));
    assert(articulation_points(4, {{0,1},{1,2},{2,3},{3,0}}).empty());
    assert(articulation_points(3, {{0,1},{1,2}}) == std::vector<int>({1}));
    assert(articulation_points(3, {{0,1},{0,1},{1,2}}) == std::vector<int>({1}));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <functional>
#include <utility>
#include <vector>
std::vector<int> articulation_points(int n, const std::vector<std::pair<int, int>> & edges) {
    std::vector<std::vector<int>> adj(n);
    for (auto [u, v] : edges) {
        if (u == v) continue;
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    std::vector<int> disc(n, -1), low(n, 0);
    std::vector<char> is_ap(n, 0);
    int timer = 0;
    std::function<void(int, int)> dfs = [&](int u, int p) {
        disc[u] = low[u] = timer++;
        int children = 0;
        bool skipped_parent = false;
        for (int v : adj[u]) {
            if (v == p && !skipped_parent) { skipped_parent = true; continue; }
            if (disc[v] == -1) {
                ++children;
                dfs(v, u);
                low[u] = std::min(low[u], low[v]);
                if (p != -1 && low[v] >= disc[u]) is_ap[u] = 1;
            } else {
                low[u] = std::min(low[u], disc[v]);
            }
        }
        if (p == -1 && children > 1) is_ap[u] = 1;
    };
    for (int i = 0; i < n; ++i) if (disc[i] == -1) dfs(i, -1);
    std::vector<int> out;
    for (int i = 0; i < n; ++i) if (is_ap[i]) out.push_back(i);
    return out;
}
""",
    },
    {
        "id": "C028",
        "category": "graphs",
        "title": "Directed Eulerian Path (Hierholzer)",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<int>> directed_eulerian_path(int n, const std::vector<std::pair<int, int>> & edges);\n"
            "Given a directed multigraph on 0..n-1 with at least 1 edge, return a vertex sequence of length "
            "edges.size() + 1 traversing every edge exactly once, or std::nullopt if no Eulerian path exists."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <map>
#include <optional>
#include <utility>
#include <vector>
static void check_path(const std::vector<std::pair<int,int>> & edges, const std::vector<int> & path) {
    assert(path.size() == edges.size() + 1);
    std::map<std::pair<int,int>, int> need, got;
    for (auto e : edges) ++need[e];
    for (size_t i = 0; i + 1 < path.size(); ++i) ++got[{path[i], path[i + 1]}];
    assert(need == got);
}
int main() {
    std::vector<std::pair<int,int>> e1 = {{0,1},{1,2},{2,0},{0,2},{2,3}};
    auto p1 = directed_eulerian_path(4, e1);
    assert(p1); check_path(e1, *p1);
    // Disconnected edge components -> impossible
    assert(!directed_eulerian_path(4, {{0,1},{1,0},{2,3},{3,2}}).has_value());
    // Unbalanced degrees -> impossible
    assert(!directed_eulerian_path(3, {{0,1},{0,2}}).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <optional>
#include <utility>
#include <vector>
std::optional<std::vector<int>> directed_eulerian_path(int n, const std::vector<std::pair<int, int>> & edges) {
    if (edges.empty()) return std::nullopt;
    std::vector<std::vector<int>> adj(n);
    std::vector<int> indeg(n, 0), outdeg(n, 0);
    for (auto [u, v] : edges) {
        adj[u].push_back(v);
        ++outdeg[u];
        ++indeg[v];
    }
    int start = -1, plus1 = 0, minus1 = 0;
    for (int i = 0; i < n; ++i) {
        int diff = outdeg[i] - indeg[i];
        if (diff == 1) { ++plus1; start = i; }
        else if (diff == -1) { ++minus1; }
        else if (diff != 0) return std::nullopt;
    }
    if (!((plus1 == 0 && minus1 == 0) || (plus1 == 1 && minus1 == 1))) return std::nullopt;
    if (start == -1) {
        for (int i = 0; i < n; ++i) if (outdeg[i] > 0) { start = i; break; }
    }
    std::vector<int> st = {start}, path;
    while (!st.empty()) {
        int u = st.back();
        if (!adj[u].empty()) {
            int v = adj[u].back();
            adj[u].pop_back();
            st.push_back(v);
        } else {
            path.push_back(u);
            st.pop_back();
        }
    }
    if (path.size() != edges.size() + 1) return std::nullopt;
    std::reverse(path.begin(), path.end());
    return path;
}
""",
    },
    {
        "id": "C029",
        "category": "graphs",
        "title": "0-1 BFS Grid Shortest Path",
        "prompt": (
            "Implement:\n"
            "  int grid_min_cost_01(const std::vector<std::string> & grid);\n"
            "Given an R x C grid of characters: '.' costs 0 to enter, '#' costs 1 to enter (wall break), "
            "'X' is impassable. Starting at (0,0) (always '.'), return minimum cost to reach (R-1, C-1) "
            "moving 4-directionally, or -1 if unreachable."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
int main() {
    assert(grid_min_cost_01({".#.", ".#.", "..#"}) == 1);
    assert(grid_min_cost_01({".X.", ".X.", ".X."}) == -1);
    assert(grid_min_cost_01({"..."}) == 0);
    assert(grid_min_cost_01({".##.", "###.", ".##."}) == 2);
    return 0;
}
""",
        "reference_solution": r"""
#include <deque>
#include <limits>
#include <string>
#include <utility>
#include <vector>
int grid_min_cost_01(const std::vector<std::string> & grid) {
    int R = static_cast<int>(grid.size());
    if (R == 0) return -1;
    int C = static_cast<int>(grid[0].size());
    if (C == 0 || grid[0][0] == 'X' || grid[R - 1][C - 1] == 'X') return -1;
    const int INF = std::numeric_limits<int>::max() / 4;
    std::vector<std::vector<int>> dist(R, std::vector<int>(C, INF));
    std::deque<std::pair<int, int>> dq;
    dist[0][0] = 0;
    dq.push_front({0, 0});
    const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    while (!dq.empty()) {
        auto [r, c] = dq.front(); dq.pop_front();
        for (int k = 0; k < 4; ++k) {
            int nr = r + dr[k], nc = c + dc[k];
            if (nr < 0 || nr >= R || nc < 0 || nc >= C || grid[nr][nc] == 'X') continue;
            int w = (grid[nr][nc] == '#') ? 1 : 0;
            if (dist[r][c] + w < dist[nr][nc]) {
                dist[nr][nc] = dist[r][c] + w;
                if (w == 0) dq.push_front({nr, nc});
                else dq.push_back({nr, nc});
            }
        }
    }
    return dist[R - 1][C - 1] >= INF ? -1 : dist[R - 1][C - 1];
}
""",
    },
    {
        "id": "C030",
        "category": "graphs",
        "title": "Lowest Common Ancestor (Binary Lifting)",
        "prompt": (
            "Implement class TreeLCA:\n"
            "  class TreeLCA {\n"
            "  public:\n"
            "      TreeLCA(int n, int root, const std::vector<std::pair<int, int>> & edges);\n"
            "      int lca(int u, int v) const;\n"
            "      int distance(int u, int v) const;\n"
            "  };\n"
            "Answer lca(u, v) and tree edge-distance(u, v) in O(log n) per query."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <utility>
#include <vector>
int main() {
    TreeLCA t(7, 0, {{0,1},{0,2},{1,3},{1,4},{2,5},{4,6}});
    assert(t.lca(3, 6) == 1);
    assert(t.distance(3, 6) == 3);
    assert(t.lca(6, 5) == 0);
    assert(t.distance(6, 5) == 5);
    assert(t.lca(4, 6) == 4);
    assert(t.distance(4, 4) == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <queue>
#include <utility>
#include <vector>
class TreeLCA {
public:
    TreeLCA(int n, int root, const std::vector<std::pair<int, int>> & edges) : n_(n), depth_(n, 0) {
        log_ = 1;
        while ((1 << log_) <= n) ++log_;
        up_.assign(log_, std::vector<int>(n, root));
        std::vector<std::vector<int>> adj(n);
        for (auto [u, v] : edges) { adj[u].push_back(v); adj[v].push_back(u); }
        std::vector<char> vis(n, 0);
        std::queue<int> q;
        vis[root] = 1;
        up_[0][root] = root;
        q.push(root);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = 1;
                    depth_[v] = depth_[u] + 1;
                    up_[0][v] = u;
                    q.push(v);
                }
            }
        }
        for (int k = 1; k < log_; ++k) {
            for (int i = 0; i < n; ++i) up_[k][i] = up_[k - 1][up_[k - 1][i]];
        }
    }
    int lca(int u, int v) const {
        if (depth_[u] < depth_[v]) std::swap(u, v);
        int diff = depth_[u] - depth_[v];
        for (int k = 0; k < log_; ++k) if (diff & (1 << k)) u = up_[k][u];
        if (u == v) return u;
        for (int k = log_ - 1; k >= 0; --k) {
            if (up_[k][u] != up_[k][v]) { u = up_[k][u]; v = up_[k][v]; }
        }
        return up_[0][u];
    }
    int distance(int u, int v) const {
        return depth_[u] + depth_[v] - 2 * depth_[lca(u, v)];
    }
private:
    int n_ = 0, log_ = 1;
    std::vector<int> depth_;
    std::vector<std::vector<int>> up_;
};
""",
    },
    # =========================================================================
    # Category 4: Dynamic Programming (C031 - C040)
    # =========================================================================
    {
        "id": "C031",
        "category": "dp",
        "title": "Optimal String Alignment (Damerau-Levenshtein)",
        "prompt": (
            "Implement:\n"
            "  int osa_distance(const std::string & a, const std::string & b);\n"
            "Compute Optimal String Alignment distance supporting insertion, deletion, substitution, "
            "and transposition of two adjacent characters (each cost 1)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(osa_distance("", "") == 0);
    assert(osa_distance("abc", "acb") == 1);
    assert(osa_distance("kitten", "sitting") == 3);
    assert(osa_distance("ca", "abc") == 3); // OSA (no substring edited twice) = 3
    assert(osa_distance("abcdef", "abcfed") == 2);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <string>
#include <vector>
int osa_distance(const std::string & a, const std::string & b) {
    size_t m = a.size(), n = b.size();
    std::vector<std::vector<int>> dp(m + 1, std::vector<int>(n + 1, 0));
    for (size_t i = 0; i <= m; ++i) dp[i][0] = static_cast<int>(i);
    for (size_t j = 0; j <= n; ++j) dp[0][j] = static_cast<int>(j);
    for (size_t i = 1; i <= m; ++i) {
        for (size_t j = 1; j <= n; ++j) {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            dp[i][j] = std::min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
                dp[i][j] = std::min(dp[i][j], dp[i - 2][j - 2] + 1);
            }
        }
    }
    return dp[m][n];
}
""",
    },
    {
        "id": "C032",
        "category": "dp",
        "title": "Longest Strictly Increasing Subsequence (O(N log N))",
        "prompt": (
            "Implement:\n"
            "  std::vector<int> lis_reconstruct(const std::vector<int> & nums);\n"
            "Return one longest STRICTLY increasing subsequence of nums in O(N log N) time."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <vector>
int main() {
    auto r1 = lis_reconstruct({10, 9, 2, 5, 3, 7, 101, 18});
    assert(r1.size() == 4);
    for (size_t i = 1; i < r1.size(); ++i) assert(r1[i - 1] < r1[i]);
    assert(lis_reconstruct({}).empty());
    assert(lis_reconstruct({5, 5, 5}).size() == 1);
    std::vector<int> big(20000);
    for (int i = 0; i < 20000; ++i) big[i] = (i % 100) * 1000 + (i / 100);
    auto r2 = lis_reconstruct(big);
    assert(r2.size() == 299);
    for (size_t i = 1; i < r2.size(); ++i) assert(r2[i - 1] < r2[i]);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <vector>
std::vector<int> lis_reconstruct(const std::vector<int> & nums) {
    if (nums.empty()) return {};
    std::vector<int> tails, tail_idx, prev(nums.size(), -1);
    for (size_t i = 0; i < nums.size(); ++i) {
        auto it = std::lower_bound(tails.begin(), tails.end(), nums[i]);
        size_t pos = static_cast<size_t>(it - tails.begin());
        if (it == tails.end()) {
            tails.push_back(nums[i]);
            tail_idx.push_back(static_cast<int>(i));
        } else {
            *it = nums[i];
            tail_idx[pos] = static_cast<int>(i);
        }
        if (pos > 0) prev[i] = tail_idx[pos - 1];
    }
    std::vector<int> seq;
    for (int cur = tail_idx.back(); cur != -1; cur = prev[cur]) seq.push_back(nums[cur]);
    std::reverse(seq.begin(), seq.end());
    return seq;
}
""",
    },
    {
        "id": "C033",
        "category": "dp",
        "title": "0/1 Knapsack with Item Index Reconstruction",
        "prompt": (
            "Implement:\n"
            "  std::pair<int64_t, std::vector<int>> knapsack_01(\n"
            "      int capacity, const std::vector<int> & weights, const std::vector<int64_t> & values);\n"
            "Return {max_value, sorted_item_indices} for standard 0/1 knapsack."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    std::vector<int> w = {2, 3, 4, 5};
    std::vector<int64_t> v = {3, 4, 5, 8};
    auto [best, idx] = knapsack_01(7, w, v);
    assert(best == 11);
    int tw = 0; int64_t tv = 0;
    for (int i : idx) { tw += w[i]; tv += v[i]; }
    assert(tw <= 7 && tv == 11);
    auto [b0, i0] = knapsack_01(0, w, v);
    assert(b0 == 0 && i0.empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
std::pair<int64_t, std::vector<int>> knapsack_01(
    int capacity, const std::vector<int> & weights, const std::vector<int64_t> & values) {
    int n = static_cast<int>(weights.size());
    std::vector<std::vector<int64_t>> dp(n + 1, std::vector<int64_t>(capacity + 1, 0));
    for (int i = 1; i <= n; ++i) {
        for (int c = 0; c <= capacity; ++c) {
            dp[i][c] = dp[i - 1][c];
            if (weights[i - 1] <= c) {
                dp[i][c] = std::max(dp[i][c], dp[i - 1][c - weights[i - 1]] + values[i - 1]);
            }
        }
    }
    std::vector<int> chosen;
    int c = capacity;
    for (int i = n; i >= 1; --i) {
        if (dp[i][c] != dp[i - 1][c]) {
            chosen.push_back(i - 1);
            c -= weights[i - 1];
        }
    }
    std::reverse(chosen.begin(), chosen.end());
    return {dp[n][capacity], chosen};
}
""",
    },
    {
        "id": "C034",
        "category": "dp",
        "title": "Coin Change: Min Coins & Unordered Ways",
        "prompt": (
            "Implement:\n"
            "  std::pair<int, int64_t> coin_change_stats(const std::vector<int> & coins, int amount);\n"
            "Return {min_coins, num_combinations_mod_1e9_7} to make exact amount using unlimited supply "
            "of each coin denomination (coins are positive and distinct). If unreachable, min_coins = -1 and ways = 0. "
            "For amount == 0, return {0, 1}."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    auto r1 = coin_change_stats({1, 2, 5}, 5);
    assert(r1.first == 1 && r1.second == 4);
    auto r2 = coin_change_stats({2}, 3);
    assert(r2.first == -1 && r2.second == 0);
    auto r3 = coin_change_stats({2, 5}, 0);
    assert(r3.first == 0 && r3.second == 1);
    auto r4 = coin_change_stats({1, 3, 4}, 6);
    assert(r4.first == 2 && r4.second == 4);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
std::pair<int, int64_t> coin_change_stats(const std::vector<int> & coins, int amount) {
    constexpr int INF = 1e9;
    constexpr int64_t MOD = 1000000007LL;
    std::vector<int> mc(amount + 1, INF);
    std::vector<int64_t> ways(amount + 1, 0);
    mc[0] = 0;
    ways[0] = 1;
    for (int c : coins) {
        for (int a = c; a <= amount; ++a) {
            if (mc[a - c] + 1 < mc[a]) mc[a] = mc[a - c] + 1;
            ways[a] = (ways[a] + ways[a - c]) % MOD;
        }
    }
    if (mc[amount] >= INF) return {-1, 0};
    return {mc[amount], ways[amount]};
}
""",
    },
    {
        "id": "C035",
        "category": "dp",
        "title": "Matrix Chain Multiplication Min Cost",
        "prompt": (
            "Implement:\n"
            "  int64_t matrix_chain_min_ops(const std::vector<int64_t> & dims);\n"
            "Given dimensions dims of length n+1 where matrix i has shape dims[i] x dims[i+1], "
            "return the minimum number of scalar multiplications needed to compute the product. "
            "Return 0 if dims.size() < 3."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    assert(matrix_chain_min_ops({10, 30, 5, 60}) == 4500);
    assert(matrix_chain_min_ops({40, 20, 30, 10, 30}) == 26000);
    assert(matrix_chain_min_ops({10, 20}) == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
int64_t matrix_chain_min_ops(const std::vector<int64_t> & dims) {
    if (dims.size() < 3) return 0;
    size_t n = dims.size() - 1;
    std::vector<std::vector<int64_t>> dp(n, std::vector<int64_t>(n, 0));
    for (size_t len = 2; len <= n; ++len) {
        for (size_t i = 0; i + len <= n; ++i) {
            size_t j = i + len - 1;
            int64_t best = std::numeric_limits<int64_t>::max();
            for (size_t k = i; k < j; ++k) {
                int64_t cost = dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1];
                if (cost < best) best = cost;
            }
            dp[i][j] = best;
        }
    }
    return dp[0][n - 1];
}
""",
    },
    {
        "id": "C036",
        "category": "dp",
        "title": "Burst Balloons Max Coins",
        "prompt": (
            "Implement:\n"
            "  int64_t max_burst_coins(const std::vector<int> & nums);\n"
            "Bursting balloon i yields nums[i-1]*nums[i]*nums[i+1] coins (out-of-bounds treated as 1). "
            "Return the maximum coins obtainable by bursting all balloons wisely."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    assert(max_burst_coins({3, 1, 5, 8}) == 167);
    assert(max_burst_coins({1, 5}) == 10);
    assert(max_burst_coins({}) == 0);
    assert(max_burst_coins({7}) == 7);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <vector>
int64_t max_burst_coins(const std::vector<int> & nums) {
    std::vector<int64_t> a;
    a.reserve(nums.size() + 2);
    a.push_back(1);
    for (int x : nums) a.push_back(x);
    a.push_back(1);
    size_t n = a.size();
    std::vector<std::vector<int64_t>> dp(n, std::vector<int64_t>(n, 0));
    for (size_t len = 2; len < n; ++len) {
        for (size_t l = 0; l + len < n; ++l) {
            size_t r = l + len;
            int64_t best = 0;
            for (size_t k = l + 1; k < r; ++k) {
                best = std::max(best, dp[l][k] + dp[k][r] + a[l] * a[k] * a[r]);
            }
            dp[l][r] = best;
        }
    }
    return dp[0][n - 1];
}
""",
    },
    {
        "id": "C037",
        "category": "dp",
        "title": "Palindrome Partitioning Minimum Cuts",
        "prompt": (
            "Implement:\n"
            "  int min_palindrome_cuts(const std::string & s);\n"
            "Return the minimum number of cuts needed to partition s into substrings that are all palindromes. "
            "Return 0 for empty or single-character strings."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(min_palindrome_cuts("aab") == 1);
    assert(min_palindrome_cuts("a") == 0);
    assert(min_palindrome_cuts("") == 0);
    assert(min_palindrome_cuts("ab") == 1);
    assert(min_palindrome_cuts("ababbbabbababa") == 3);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <string>
#include <vector>
int min_palindrome_cuts(const std::string & s) {
    int n = static_cast<int>(s.size());
    if (n <= 1) return 0;
    std::vector<int> cuts(n + 1, 0);
    for (int i = 0; i <= n; ++i) cuts[i] = i - 1;
    for (int c = 0; c < n; ++c) {
        for (int r = 0; c - r >= 0 && c + r < n && s[c - r] == s[c + r]; ++r) {
            cuts[c + r + 1] = std::min(cuts[c + r + 1], cuts[c - r] + 1);
        }
        for (int r = 0; c - r >= 0 && c + 1 + r < n && s[c - r] == s[c + 1 + r]; ++r) {
            cuts[c + 1 + r + 1] = std::min(cuts[c + 1 + r + 1], cuts[c - r] + 1);
        }
    }
    return cuts[n];
}
""",
    },
    {
        "id": "C038",
        "category": "dp",
        "title": "Weighted Tree Diameter",
        "prompt": (
            "Implement:\n"
            "  int64_t weighted_tree_diameter(int n, const std::vector<std::tuple<int, int, int64_t>> & edges);\n"
            "Given a tree on 0..n-1 with edge weights (possibly negative or positive), return the maximum "
            "weight of any simple path in the tree (a 0-edge single-vertex path has weight 0)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <tuple>
#include <vector>
int main() {
    assert(weighted_tree_diameter(5, {{0,1,3},{1,2,4},{1,3,5},{3,4,-10}}) == 9);
    assert(weighted_tree_diameter(3, {{0,1,-5},{1,2,-3}}) == 0);
    assert(weighted_tree_diameter(1, {}) == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>
int64_t weighted_tree_diameter(int n, const std::vector<std::tuple<int, int, int64_t>> & edges) {
    if (n <= 1) return 0;
    std::vector<std::vector<std::pair<int, int64_t>>> adj(n);
    for (auto [u, v, w] : edges) { adj[u].push_back({v, w}); adj[v].push_back({u, w}); }
    int64_t ans = 0;
    std::function<int64_t(int, int)> dfs = [&](int u, int p) -> int64_t {
        int64_t top1 = 0, top2 = 0;
        for (auto [v, w] : adj[u]) {
            if (v == p) continue;
            int64_t d = dfs(v, u) + w;
            if (d > top1) { top2 = top1; top1 = d; }
            else if (d > top2) { top2 = d; }
        }
        ans = std::max(ans, top1 + top2);
        return top1;
    };
    dfs(0, -1);
    return ans;
}
""",
    },
    {
        "id": "C039",
        "category": "dp",
        "title": "Maximum Weight Independent Set on a Tree",
        "prompt": (
            "Implement:\n"
            "  int64_t tree_max_independent_set(const std::vector<int64_t> & weights, const std::vector<std::pair<int, int>> & edges);\n"
            "Given a tree on 0..n-1 with vertex weights (possibly negative), return the maximum total weight "
            "of a subset of vertices with no two adjacent (empty set has weight 0)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    assert(tree_max_independent_set({10, 5, 5, 20}, {{0,1},{1,2},{2,3}}) == 30);
    assert(tree_max_independent_set({10, 100, 10}, {{0,1},{1,2}}) == 100);
    assert(tree_max_independent_set({-5, -2, -3}, {{0,1},{1,2}}) == 0);
    assert(tree_max_independent_set({}, {}) == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>
int64_t tree_max_independent_set(const std::vector<int64_t> & weights, const std::vector<std::pair<int, int>> & edges) {
    int n = static_cast<int>(weights.size());
    if (n == 0) return 0;
    std::vector<std::vector<int>> adj(n);
    for (auto [u, v] : edges) { adj[u].push_back(v); adj[v].push_back(u); }
    std::function<std::pair<int64_t, int64_t>(int, int)> dfs = [&](int u, int p) -> std::pair<int64_t, int64_t> {
        int64_t take = weights[u], skip = 0;
        for (int v : adj[u]) {
            if (v == p) continue;
            auto [ct, cs] = dfs(v, u);
            take += cs;
            skip += std::max(ct, cs);
        }
        return {std::max<int64_t>(0, take), skip};
    };
    auto [t, s] = dfs(0, -1);
    return std::max(t, s);
}
""",
    },
    {
        "id": "C040",
        "category": "dp",
        "title": "Distinct Subsequences Count mod 10^9+7",
        "prompt": (
            "Implement:\n"
            "  int64_t count_distinct_subsequences(const std::string & s, const std::string & t);\n"
            "Return the number of distinct subsequences of s that equal t, modulo 1000000007."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <string>
int main() {
    assert(count_distinct_subsequences("rabbbit", "rabbit") == 3);
    assert(count_distinct_subsequences("babgbag", "bag") == 5);
    assert(count_distinct_subsequences("abc", "") == 1);
    assert(count_distinct_subsequences("", "a") == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <string>
#include <vector>
int64_t count_distinct_subsequences(const std::string & s, const std::string & t) {
    constexpr int64_t MOD = 1000000007LL;
    size_t m = t.size();
    std::vector<int64_t> dp(m + 1, 0);
    dp[0] = 1;
    for (char ch : s) {
        for (size_t j = m; j >= 1; --j) {
            if (ch == t[j - 1]) dp[j] = (dp[j] + dp[j - 1]) % MOD;
        }
    }
    return dp[m];
}
""",
    },
    # =========================================================================
    # Category 5: Data Structures (C041 - C050)
    # =========================================================================
    {
        "id": "C041",
        "category": "data_structures",
        "title": "O(1) LRU Cache",
        "prompt": (
            "Implement class LRUCache:\n"
            "  class LRUCache {\n"
            "  public:\n"
            "      explicit LRUCache(size_t capacity);\n"
            "      std::optional<int> get(int key);\n"
            "      void put(int key, int value);\n"
            "      size_t size() const;\n"
            "  };\n"
            "Both get and put must run in O(1) average time. Handle capacity == 0 safely."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
int main() {
    LRUCache c(2);
    c.put(1, 10);
    c.put(2, 20);
    assert(c.get(1) == 10);
    c.put(3, 30); // evicts 2
    assert(!c.get(2).has_value());
    assert(c.get(3) == 30);
    c.put(1, 100); // updates 1 and refreshes
    c.put(4, 40);  // evicts 3
    assert(!c.get(3).has_value());
    assert(c.get(1) == 100 && c.get(4) == 40 && c.size() == 2);
    LRUCache z(0);
    z.put(1, 1);
    assert(!z.get(1).has_value() && z.size() == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>
class LRUCache {
public:
    explicit LRUCache(size_t capacity) : cap_(capacity) {}
    std::optional<int> get(int key) {
        auto it = map_.find(key);
        if (it == map_.end()) return std::nullopt;
        list_.splice(list_.begin(), list_, it->second);
        return it->second->second;
    }
    void put(int key, int value) {
        if (cap_ == 0) return;
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = value;
            list_.splice(list_.begin(), list_, it->second);
            return;
        }
        if (list_.size() == cap_) {
            map_.erase(list_.back().first);
            list_.pop_back();
        }
        list_.emplace_front(key, value);
        map_[key] = list_.begin();
    }
    size_t size() const { return list_.size(); }
private:
    size_t cap_ = 0;
    std::list<std::pair<int, int>> list_;
    std::unordered_map<int, std::list<std::pair<int, int>>::iterator> map_;
};
""",
    },
    {
        "id": "C042",
        "category": "data_structures",
        "title": "O(1) LFU Cache with LRU Tie-Break",
        "prompt": (
            "Implement class LFUCache:\n"
            "  class LFUCache {\n"
            "  public:\n"
            "      explicit LFUCache(size_t capacity);\n"
            "      std::optional<int> get(int key);\n"
            "      void put(int key, int value);\n"
            "  };\n"
            "Evict the least frequently used key; break frequency ties by evicting least recently used. "
            "Both get and put must run in O(1) average time."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
int main() {
    LFUCache c(2);
    c.put(1, 1);
    c.put(2, 2);
    assert(c.get(1) == 1); // freq(1)=2, freq(2)=1
    c.put(3, 3);           // evicts 2
    assert(!c.get(2).has_value());
    assert(c.get(3) == 3); // freq(3)=2, more recent than 1
    c.put(4, 4);           // evicts 1 (LRU among freq=2)
    assert(!c.get(1).has_value());
    assert(c.get(3) == 3 && c.get(4) == 4);
    LFUCache z(0);
    z.put(1, 1);
    assert(!z.get(1).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <list>
#include <optional>
#include <unordered_map>
class LFUCache {
    struct Node { int key, val, freq; };
public:
    explicit LFUCache(size_t capacity) : cap_(capacity) {}
    std::optional<int> get(int key) {
        auto it = nodes_.find(key);
        if (it == nodes_.end()) return std::nullopt;
        touch(it->second);
        return it->second->val;
    }
    void put(int key, int value) {
        if (cap_ == 0) return;
        auto it = nodes_.find(key);
        if (it != nodes_.end()) {
            it->second->val = value;
            touch(it->second);
            return;
        }
        if (nodes_.size() == cap_) {
            auto & lst = freqs_[min_freq_];
            nodes_.erase(lst.back().key);
            lst.pop_back();
            if (lst.empty()) freqs_.erase(min_freq_);
        }
        min_freq_ = 1;
        freqs_[1].push_front({key, value, 1});
        nodes_[key] = freqs_[1].begin();
    }
private:
    void touch(std::list<Node>::iterator it) {
        int f = it->freq;
        Node n = *it;
        n.freq = f + 1;
        freqs_[f].erase(it);
        if (freqs_[f].empty()) {
            freqs_.erase(f);
            if (min_freq_ == f) ++min_freq_;
        }
        freqs_[n.freq].push_front(n);
        nodes_[n.key] = freqs_[n.freq].begin();
    }
    size_t cap_ = 0;
    int min_freq_ = 0;
    std::unordered_map<int, std::list<Node>> freqs_;
    std::unordered_map<int, std::list<Node>::iterator> nodes_;
};
""",
    },
    {
        "id": "C043",
        "category": "data_structures",
        "title": "Trie with Prefix Count and Deletion",
        "prompt": (
            "Implement class PrefixTrie:\n"
            "  class PrefixTrie {\n"
            "  public:\n"
            "      void insert(const std::string & word);\n"
            "      bool erase(const std::string & word); // removes one occurrence; returns false if absent\n"
            "      int count_equal(const std::string & word) const;\n"
            "      int count_prefix(const std::string & prefix) const;\n"
            "  };\n"
            "Support duplicate insertions and arbitrary ASCII strings (including empty string)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    PrefixTrie t;
    t.insert("apple");
    t.insert("apple");
    t.insert("app");
    t.insert("apricot");
    assert(t.count_equal("apple") == 2);
    assert(t.count_prefix("app") == 3);
    assert(t.count_prefix("ap") == 4);
    assert(t.erase("apple"));
    assert(t.count_equal("apple") == 1 && t.count_prefix("app") == 2);
    assert(!t.erase("banana"));
    assert(t.erase("apple") && !t.erase("apple"));
    assert(t.count_prefix("apple") == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <map>
#include <memory>
#include <string>
class PrefixTrie {
    struct Node {
        int pass = 0;
        int end = 0;
        std::map<char, std::unique_ptr<Node>> ch;
    };
public:
    PrefixTrie() : root_(std::make_unique<Node>()) {}
    void insert(const std::string & word) {
        Node * cur = root_.get();
        ++cur->pass;
        for (char c : word) {
            auto & nxt = cur->ch[c];
            if (!nxt) nxt = std::make_unique<Node>();
            cur = nxt.get();
            ++cur->pass;
        }
        ++cur->end;
    }
    bool erase(const std::string & word) {
        if (count_equal(word) == 0) return false;
        Node * cur = root_.get();
        --cur->pass;
        for (char c : word) {
            cur = cur->ch[c].get();
            --cur->pass;
        }
        --cur->end;
        return true;
    }
    int count_equal(const std::string & word) const {
        const Node * cur = root_.get();
        for (char c : word) {
            auto it = cur->ch.find(c);
            if (it == cur->ch.end()) return 0;
            cur = it->second.get();
        }
        return cur->end;
    }
    int count_prefix(const std::string & prefix) const {
        const Node * cur = root_.get();
        for (char c : prefix) {
            auto it = cur->ch.find(c);
            if (it == cur->ch.end()) return 0;
            cur = it->second.get();
        }
        return cur->pass;
    }
private:
    std::unique_ptr<Node> root_;
};
""",
    },
    {
        "id": "C044",
        "category": "data_structures",
        "title": "Fenwick Tree with Prefix Lower-Bound",
        "prompt": (
            "Implement class FenwickTree:\n"
            "  class FenwickTree {\n"
            "  public:\n"
            "      explicit FenwickTree(size_t n);\n"
            "      void add(size_t idx, int64_t delta);           // 0-based\n"
            "      int64_t prefix_sum(size_t idx) const;          // sum of [0..idx]\n"
            "      int64_t range_sum(size_t l, size_t r) const;   // sum of [l..r]\n"
            "      size_t lower_bound(int64_t target) const;      // smallest idx with prefix_sum(idx) >= target, or n if none (assumes non-negative entries)\n"
            "  };\n"
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    FenwickTree ft(6);
    int vals[6] = {2, 0, 5, 3, 1, 4};
    for (size_t i = 0; i < 6; ++i) ft.add(i, vals[i]);
    assert(ft.prefix_sum(0) == 2);
    assert(ft.prefix_sum(3) == 10);
    assert(ft.range_sum(2, 4) == 9);
    assert(ft.lower_bound(1) == 0);
    assert(ft.lower_bound(2) == 0);
    assert(ft.lower_bound(3) == 2);
    assert(ft.lower_bound(15) == 5);
    assert(ft.lower_bound(16) == 6);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
#include <vector>
class FenwickTree {
public:
    explicit FenwickTree(size_t n) : n_(n), bit_(n + 1, 0) {}
    void add(size_t idx, int64_t delta) {
        for (size_t i = idx + 1; i <= n_; i += i & (~i + 1)) bit_[i] += delta;
    }
    int64_t prefix_sum(size_t idx) const {
        int64_t s = 0;
        for (size_t i = idx + 1; i > 0; i -= i & (~i + 1)) s += bit_[i];
        return s;
    }
    int64_t range_sum(size_t l, size_t r) const {
        if (l > r) return 0;
        return prefix_sum(r) - (l > 0 ? prefix_sum(l - 1) : 0);
    }
    size_t lower_bound(int64_t target) const {
        if (target <= 0) return 0;
        size_t pos = 0;
        size_t step = 1;
        while ((step << 1) <= n_) step <<= 1;
        int64_t acc = 0;
        for (; step > 0; step >>= 1) {
            if (pos + step <= n_ && acc + bit_[pos + step] < target) {
                acc += bit_[pos + step];
                pos += step;
            }
        }
        return pos;
    }
private:
    size_t n_;
    std::vector<int64_t> bit_;
};
""",
    },
    {
        "id": "C045",
        "category": "data_structures",
        "title": "Lazy Segment Tree (Range Add & Range Sum)",
        "prompt": (
            "Implement class LazySegTree:\n"
            "  class LazySegTree {\n"
            "  public:\n"
            "      explicit LazySegTree(const std::vector<int64_t> & init);\n"
            "      void range_add(size_t l, size_t r, int64_t delta); // inclusive [l, r]\n"
            "      int64_t range_sum(size_t l, size_t r);             // inclusive [l, r]\n"
            "  };\n"
            "Both operations must run in O(log n)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    LazySegTree st({1, 2, 3, 4, 5});
    assert(st.range_sum(0, 4) == 15);
    st.range_add(1, 3, 10);
    assert(st.range_sum(0, 4) == 45);
    assert(st.range_sum(2, 4) == 32);
    st.range_add(0, 2, -5);
    assert(st.range_sum(0, 2) == 11);
    assert(st.range_sum(1, 1) == 7);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
#include <vector>
class LazySegTree {
public:
    explicit LazySegTree(const std::vector<int64_t> & init) : n_(init.size()) {
        if (n_ > 0) {
            tree_.assign(4 * n_, 0);
            lazy_.assign(4 * n_, 0);
            build(1, 0, n_ - 1, init);
        }
    }
    void range_add(size_t l, size_t r, int64_t delta) {
        if (n_ == 0 || l > r) return;
        update(1, 0, n_ - 1, l, r, delta);
    }
    int64_t range_sum(size_t l, size_t r) {
        if (n_ == 0 || l > r) return 0;
        return query(1, 0, n_ - 1, l, r);
    }
private:
    void build(size_t node, size_t s, size_t e, const std::vector<int64_t> & a) {
        if (s == e) { tree_[node] = a[s]; return; }
        size_t m = (s + e) / 2;
        build(node * 2, s, m, a);
        build(node * 2 + 1, m + 1, e, a);
        tree_[node] = tree_[node * 2] + tree_[node * 2 + 1];
    }
    void push(size_t node, size_t s, size_t e) {
        if (lazy_[node] != 0) {
            size_t m = (s + e) / 2;
            int64_t v = lazy_[node];
            tree_[node * 2] += v * static_cast<int64_t>(m - s + 1);
            lazy_[node * 2] += v;
            tree_[node * 2 + 1] += v * static_cast<int64_t>(e - m);
            lazy_[node * 2 + 1] += v;
            lazy_[node] = 0;
        }
    }
    void update(size_t node, size_t s, size_t e, size_t l, size_t r, int64_t d) {
        if (l <= s && e <= r) {
            tree_[node] += d * static_cast<int64_t>(e - s + 1);
            lazy_[node] += d;
            return;
        }
        push(node, s, e);
        size_t m = (s + e) / 2;
        if (l <= m) update(node * 2, s, m, l, r, d);
        if (r > m) update(node * 2 + 1, m + 1, e, l, r, d);
        tree_[node] = tree_[node * 2] + tree_[node * 2 + 1];
    }
    int64_t query(size_t node, size_t s, size_t e, size_t l, size_t r) {
        if (l <= s && e <= r) return tree_[node];
        push(node, s, e);
        size_t m = (s + e) / 2;
        int64_t sum = 0;
        if (l <= m) sum += query(node * 2, s, m, l, r);
        if (r > m) sum += query(node * 2 + 1, m + 1, e, l, r);
        return sum;
    }
    size_t n_;
    std::vector<int64_t> tree_, lazy_;
};
""",
    },
    {
        "id": "C046",
        "category": "data_structures",
        "title": "Rollback Disjoint Set Union",
        "prompt": (
            "Implement class RollbackDSU:\n"
            "  class RollbackDSU {\n"
            "  public:\n"
            "      explicit RollbackDSU(int n);\n"
            "      int find(int x) const;\n"
            "      bool unite(int a, int b);\n"
            "      size_t snapshot() const;\n"
            "      void rollback(size_t snap);\n"
            "      int components() const;\n"
            "  };\n"
            "Support O(log n) find/unite (union by size without path compression) and exact rollback to any snapshot."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
int main() {
    RollbackDSU d(5);
    assert(d.components() == 5);
    assert(d.unite(0, 1));
    assert(d.components() == 4);
    size_t s1 = d.snapshot();
    assert(d.unite(1, 2));
    assert(!d.unite(0, 2));
    assert(d.components() == 3);
    assert(d.find(0) == d.find(2));
    d.rollback(s1);
    assert(d.components() == 4);
    assert(d.find(0) == d.find(1));
    assert(d.find(0) != d.find(2));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>
class RollbackDSU {
public:
    explicit RollbackDSU(int n) : parent_(n), sz_(n, 1), comps_(n) {
        std::iota(parent_.begin(), parent_.end(), 0);
    }
    int find(int x) const {
        while (parent_[x] != x) x = parent_[x];
        return x;
    }
    bool unite(int a, int b) {
        a = find(a); b = find(b);
        if (a == b) return false;
        if (sz_[a] < sz_[b]) std::swap(a, b);
        hist_.push_back({b, sz_[a]});
        parent_[b] = a;
        sz_[a] += sz_[b];
        --comps_;
        return true;
    }
    size_t snapshot() const { return hist_.size(); }
    void rollback(size_t snap) {
        while (hist_.size() > snap) {
            auto [b, old_sz] = hist_.back();
            hist_.pop_back();
            int a = parent_[b];
            parent_[b] = b;
            sz_[a] = old_sz;
            ++comps_;
        }
    }
    int components() const { return comps_; }
private:
    std::vector<int> parent_, sz_;
    std::vector<std::pair<int, int>> hist_;
    int comps_;
};
""",
    },
    {
        "id": "C047",
        "category": "data_structures",
        "title": "Indexed Min-Heap with Decrease-Key",
        "prompt": (
            "Implement class IndexedMinHeap:\n"
            "  class IndexedMinHeap {\n"
            "  public:\n"
            "      explicit IndexedMinHeap(int max_id);\n"
            "      void push_or_update(int id, int64_t key); // inserts or updates key for id in [0, max_id)\n"
            "      std::pair<int, int64_t> pop_min();        // returns {id, key}\n"
            "      bool contains(int id) const;\n"
            "      bool empty() const;\n"
            "      size_t size() const;\n"
            "  };\n"
            "All operations must run in O(log n)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    IndexedMinHeap h(5);
    h.push_or_update(0, 50);
    h.push_or_update(1, 30);
    h.push_or_update(2, 40);
    h.push_or_update(0, 10); // decrease-key
    h.push_or_update(1, 60); // increase-key
    assert(h.size() == 3 && h.contains(0) && !h.contains(4));
    auto p1 = h.pop_min(); assert(p1.first == 0 && p1.second == 10);
    auto p2 = h.pop_min(); assert(p2.first == 2 && p2.second == 40);
    auto p3 = h.pop_min(); assert(p3.first == 1 && p3.second == 60);
    assert(h.empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
class IndexedMinHeap {
public:
    explicit IndexedMinHeap(int max_id) : pos_(max_id, -1), keys_(max_id, 0) {}
    void push_or_update(int id, int64_t key) {
        if (pos_[id] == -1) {
            keys_[id] = key;
            pos_[id] = static_cast<int>(heap_.size());
            heap_.push_back(id);
            sift_up(pos_[id]);
        } else {
            int64_t old = keys_[id];
            keys_[id] = key;
            if (key < old) sift_up(pos_[id]);
            else if (key > old) sift_down(pos_[id]);
        }
    }
    std::pair<int, int64_t> pop_min() {
        int id = heap_[0];
        int64_t k = keys_[id];
        int last = heap_.back();
        heap_.pop_back();
        pos_[id] = -1;
        if (!heap_.empty()) {
            heap_[0] = last;
            pos_[last] = 0;
            sift_down(0);
        }
        return {id, k};
    }
    bool contains(int id) const { return id >= 0 && id < static_cast<int>(pos_.size()) && pos_[id] != -1; }
    bool empty() const { return heap_.empty(); }
    size_t size() const { return heap_.size(); }
private:
    void swap_at(int i, int j) {
        std::swap(heap_[i], heap_[j]);
        pos_[heap_[i]] = i;
        pos_[heap_[j]] = j;
    }
    void sift_up(int i) {
        while (i > 0) {
            int p = (i - 1) / 2;
            if (keys_[heap_[i]] < keys_[heap_[p]]) { swap_at(i, p); i = p; }
            else break;
        }
    }
    void sift_down(int i) {
        int n = static_cast<int>(heap_.size());
        while (true) {
            int l = 2 * i + 1, r = 2 * i + 2, m = i;
            if (l < n && keys_[heap_[l]] < keys_[heap_[m]]) m = l;
            if (r < n && keys_[heap_[r]] < keys_[heap_[m]]) m = r;
            if (m != i) { swap_at(i, m); i = m; }
            else break;
        }
    }
    std::vector<int> heap_, pos_;
    std::vector<int64_t> keys_;
};
""",
    },
    {
        "id": "C048",
        "category": "data_structures",
        "title": "Open-Addressing Hash Map with Backshift Delete",
        "prompt": (
            "Implement class OpenHashMap:\n"
            "  class OpenHashMap {\n"
            "  public:\n"
            "      void put(int64_t key, int64_t value);\n"
            "      std::optional<int64_t> get(int64_t key) const;\n"
            "      bool erase(int64_t key);\n"
            "      size_t size() const;\n"
            "  };\n"
            "Implement using linear probing or Robin Hood hashing with automatic resizing (do NOT wrap "
            "std::unordered_map or std::map). Must survive heavy insert/delete churn cleanly."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
int main() {
    OpenHashMap m;
    for (int64_t i = -500; i < 500; ++i) m.put(i, i * 3 + 1);
    assert(m.size() == 1000);
    for (int64_t i = -500; i < 500; ++i) assert(m.get(i) == i * 3 + 1);
    for (int64_t i = -500; i < 500; i += 2) assert(m.erase(i));
    assert(m.size() == 500);
    for (int64_t i = -500; i < 500; ++i) {
        if (i % 2 == 0) assert(!m.get(i).has_value());
        else assert(m.get(i) == i * 3 + 1);
    }
    m.put(1, 999);
    assert(m.get(1) == 999 && m.size() == 500);
    assert(!m.erase(123456));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
class OpenHashMap {
    struct Slot { int64_t k = 0, v = 0; bool used = false; };
public:
    OpenHashMap() : tbl_(16) {}
    void put(int64_t key, int64_t value) {
        if ((size_ + 1) * 10 >= tbl_.size() * 7) rehash(tbl_.size() * 2);
        size_t mask = tbl_.size() - 1;
        size_t i = hash(key) & mask;
        while (tbl_[i].used) {
            if (tbl_[i].k == key) { tbl_[i].v = value; return; }
            i = (i + 1) & mask;
        }
        tbl_[i] = {key, value, true};
        ++size_;
    }
    std::optional<int64_t> get(int64_t key) const {
        size_t mask = tbl_.size() - 1;
        size_t i = hash(key) & mask;
        while (tbl_[i].used) {
            if (tbl_[i].k == key) return tbl_[i].v;
            i = (i + 1) & mask;
        }
        return std::nullopt;
    }
    bool erase(int64_t key) {
        size_t mask = tbl_.size() - 1;
        size_t i = hash(key) & mask;
        while (tbl_[i].used && tbl_[i].k != key) i = (i + 1) & mask;
        if (!tbl_[i].used) return false;
        --size_;
        size_t hole = i;
        size_t cur = (hole + 1) & mask;
        while (tbl_[cur].used) {
            size_t home = hash(tbl_[cur].k) & mask;
            if (((cur - home) & mask) >= ((cur - hole) & mask)) {
                tbl_[hole] = tbl_[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        tbl_[hole].used = false;
        return true;
    }
    size_t size() const { return size_; }
private:
    static size_t hash(int64_t key) {
        uint64_t x = static_cast<uint64_t>(key);
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<size_t>(x);
    }
    void rehash(size_t ncap) {
        std::vector<Slot> old = std::move(tbl_);
        tbl_.assign(ncap, Slot{});
        size_ = 0;
        for (const auto & s : old) if (s.used) put(s.k, s.v);
    }
    std::vector<Slot> tbl_;
    size_t size_ = 0;
};
""",
    },
    {
        "id": "C049",
        "category": "data_structures",
        "title": "Merged Interval Set",
        "prompt": (
            "Implement class IntervalSet:\n"
            "  class IntervalSet {\n"
            "  public:\n"
            "      void add(int64_t l, int64_t r);      // half-open [l, r); ignore if l >= r\n"
            "      void remove(int64_t l, int64_t r);   // removes [l, r); ignore if l >= r\n"
            "      bool contains(int64_t x) const;\n"
            "      int64_t total_length() const;\n"
            "      std::vector<std::pair<int64_t, int64_t>> intervals() const;\n"
            "  };\n"
            "Maintain disjoint, non-adjacent sorted half-open intervals."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    IntervalSet s;
    s.add(1, 5);
    s.add(5, 10);
    s.add(12, 15);
    assert(s.intervals() == (std::vector<std::pair<int64_t,int64_t>>{{1,10},{12,15}}));
    assert(s.total_length() == 12);
    s.remove(3, 13);
    assert(s.intervals() == (std::vector<std::pair<int64_t,int64_t>>{{1,3},{13,15}}));
    assert(s.contains(2) && !s.contains(3) && s.contains(13) && !s.contains(15));
    assert(s.total_length() == 4);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>
class IntervalSet {
public:
    void add(int64_t l, int64_t r) {
        if (l >= r) return;
        auto it = iv_.upper_bound(l);
        if (it != iv_.begin()) {
            auto prev = std::prev(it);
            if (prev->second >= l) { l = prev->first; r = std::max(r, prev->second); total_ -= prev->second - prev->first; iv_.erase(prev); }
        }
        while (it != iv_.end() && it->first <= r) {
            r = std::max(r, it->second);
            total_ -= it->second - it->first;
            it = iv_.erase(it);
        }
        iv_[l] = r;
        total_ += r - l;
    }
    void remove(int64_t l, int64_t r) {
        if (l >= r) return;
        auto it = iv_.upper_bound(l);
        if (it != iv_.begin()) {
            auto prev = std::prev(it);
            if (prev->second > l) {
                int64_t pl = prev->first, pr = prev->second;
                total_ -= pr - pl;
                iv_.erase(prev);
                if (pl < l) { iv_[pl] = l; total_ += l - pl; }
                if (pr > r) { iv_[r] = pr; total_ += pr - r; return; }
            }
        }
        while (it != iv_.end() && it->first < r) {
            int64_t il = it->first, ir = it->second;
            total_ -= ir - il;
            it = iv_.erase(it);
            if (ir > r) { iv_[r] = ir; total_ += ir - r; break; }
        }
    }
    bool contains(int64_t x) const {
        auto it = iv_.upper_bound(x);
        if (it == iv_.begin()) return false;
        --it;
        return x >= it->first && x < it->second;
    }
    int64_t total_length() const { return total_; }
    std::vector<std::pair<int64_t, int64_t>> intervals() const {
        return {iv_.begin(), iv_.end()};
    }
private:
    std::map<int64_t, int64_t> iv_;
    int64_t total_ = 0;
};
""",
    },
    {
        "id": "C050",
        "category": "data_structures",
        "title": "Gap Buffer Text Editor",
        "prompt": (
            "Implement class GapBuffer:\n"
            "  class GapBuffer {\n"
            "  public:\n"
            "      void insert(const std::string & s); // inserts at cursor, advances cursor\n"
            "      void erase_left(size_t count);      // deletes up to count chars before cursor\n"
            "      void move_cursor(size_t pos);       // clamps pos to [0, size()]\n"
            "      size_t cursor() const;\n"
            "      size_t size() const;\n"
            "      std::string text() const;\n"
            "  };\n"
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    GapBuffer gb;
    gb.insert("hello world");
    assert(gb.cursor() == 11 && gb.text() == "hello world");
    gb.move_cursor(5);
    gb.insert(" brave");
    assert(gb.text() == "hello brave world");
    gb.erase_left(6);
    assert(gb.text() == "hello world" && gb.cursor() == 5);
    gb.move_cursor(999);
    assert(gb.cursor() == 11);
    gb.erase_left(50);
    assert(gb.text().empty() && gb.size() == 0 && gb.cursor() == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>
class GapBuffer {
public:
    GapBuffer() : buf_(16), gap_start_(0), gap_end_(16) {}
    void insert(const std::string & s) {
        ensure_gap(s.size());
        for (char c : s) buf_[gap_start_++] = c;
    }
    void erase_left(size_t count) {
        gap_start_ -= std::min(count, gap_start_);
    }
    void move_cursor(size_t pos) {
        pos = std::min(pos, size());
        while (pos < gap_start_) buf_[--gap_end_] = buf_[--gap_start_];
        while (pos > gap_start_) buf_[gap_start_++] = buf_[gap_end_++];
    }
    size_t cursor() const { return gap_start_; }
    size_t size() const { return buf_.size() - (gap_end_ - gap_start_); }
    std::string text() const {
        std::string out;
        out.reserve(size());
        out.append(buf_.data(), gap_start_);
        out.append(buf_.data() + gap_end_, buf_.size() - gap_end_);
        return out;
    }
private:
    void ensure_gap(size_t need) {
        if (gap_end_ - gap_start_ >= need) return;
        size_t after = buf_.size() - gap_end_;
        size_t ncap = std::max(buf_.size() * 2, size() + need + 16);
        std::vector<char> nb(ncap);
        std::copy(buf_.begin(), buf_.begin() + gap_start_, nb.begin());
        std::copy(buf_.begin() + gap_end_, buf_.end(), nb.end() - after);
        gap_end_ = ncap - after;
        buf_ = std::move(nb);
    }
    std::vector<char> buf_;
    size_t gap_start_, gap_end_;
};
""",
    },
]

CODING_TASKS.extend([
    # =========================================================================
    # Category 6: Geometry & Numerical (C051 - C060)
    # =========================================================================
    {
        "id": "C051",
        "category": "geometry_numerical",
        "title": "2D Convex Hull (Monotone Chain)",
        "prompt": (
            "Implement:\n"
            "  std::vector<std::pair<int64_t, int64_t>> convex_hull(std::vector<std::pair<int64_t, int64_t>> pts);\n"
            "Return the strictly convex hull vertices in counter-clockwise order starting from the "
            "lexicographically smallest (x, y) point. Deduplicate points and omit strictly collinear "
            "interior boundary points. Handle 0, 1, 2, or all-collinear points cleanly."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    auto h1 = convex_hull({{0,0},{1,0},{2,0},{2,2},{1,1},{0,2},{0,0}});
    assert(h1 == (std::vector<std::pair<int64_t,int64_t>>{{0,0},{2,0},{2,2},{0,2}}));
    auto h2 = convex_hull({{0,0},{1,1},{2,2},{3,3}});
    assert(h2 == (std::vector<std::pair<int64_t,int64_t>>{{0,0},{3,3}}));
    auto h3 = convex_hull({{5,5},{5,5}});
    assert(h3 == (std::vector<std::pair<int64_t,int64_t>>{{5,5}}));
    assert(convex_hull({}).empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
std::vector<std::pair<int64_t, int64_t>> convex_hull(std::vector<std::pair<int64_t, int64_t>> pts) {
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    if (pts.size() <= 1) return pts;
    auto cross = [](auto o, auto a, auto b) -> __int128 {
        return static_cast<__int128>(a.first - o.first) * (b.second - o.second) -
               static_cast<__int128>(a.second - o.second) * (b.first - o.first);
    };
    std::vector<std::pair<int64_t, int64_t>> lower, upper;
    for (auto p : pts) {
        while (lower.size() >= 2 && cross(lower[lower.size() - 2], lower.back(), p) <= 0) lower.pop_back();
        lower.push_back(p);
    }
    for (auto it = pts.rbegin(); it != pts.rend(); ++it) {
        while (upper.size() >= 2 && cross(upper[upper.size() - 2], upper.back(), *it) <= 0) upper.pop_back();
        upper.push_back(*it);
    }
    lower.pop_back();
    upper.pop_back();
    lower.insert(lower.end(), upper.begin(), upper.end());
    return lower;
}
""",
    },
    {
        "id": "C052",
        "category": "geometry_numerical",
        "title": "Closed Line Segment Intersection",
        "prompt": (
            "Implement:\n"
            "  bool segments_intersect(int64_t x1, int64_t y1, int64_t x2, int64_t y2,\n"
            "                          int64_t x3, int64_t y3, int64_t x4, int64_t y4);\n"
            "Return true iff closed segments [(x1,y1),(x2,y2)] and [(x3,y3),(x4,y4)] share at least one point "
            "(including endpoint touches and collinear overlaps). Avoid 64-bit integer overflow."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    assert(segments_intersect(0,0, 4,4, 0,4, 4,0));
    assert(segments_intersect(0,0, 2,2, 2,2, 4,0));     // endpoint touch
    assert(segments_intersect(0,0, 4,0, 2,0, 6,0));     // collinear overlap
    assert(!segments_intersect(0,0, 2,0, 3,0, 5,0));    // collinear disjoint
    assert(!segments_intersect(0,0, 4,0, 0,1, 4,1));    // parallel
    assert(segments_intersect(1000000000LL, 0, 0, 1000000000LL, 0, 0, 1000000000LL, 1000000000LL));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
bool segments_intersect(int64_t x1, int64_t y1, int64_t x2, int64_t y2,
                        int64_t x3, int64_t y3, int64_t x4, int64_t y4) {
    auto sgn = [](__int128 v) { return (v > 0) - (v < 0); };
    auto orient = [&](int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t cx, int64_t cy) {
        return sgn(static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax));
    };
    auto on_seg = [](int64_t ax, int64_t ay, int64_t bx, int64_t by, int64_t px, int64_t py) {
        return px >= std::min(ax, bx) && px <= std::max(ax, bx) &&
               py >= std::min(ay, by) && py <= std::max(ay, by);
    };
    int o1 = orient(x1, y1, x2, y2, x3, y3);
    int o2 = orient(x1, y1, x2, y2, x4, y4);
    int o3 = orient(x3, y3, x4, y4, x1, y1);
    int o4 = orient(x3, y3, x4, y4, x2, y2);
    if (o1 * o2 < 0 && o3 * o4 < 0) return true;
    if (o1 == 0 && on_seg(x1, y1, x2, y2, x3, y3)) return true;
    if (o2 == 0 && on_seg(x1, y1, x2, y2, x4, y4)) return true;
    if (o3 == 0 && on_seg(x3, y3, x4, y4, x1, y1)) return true;
    if (o4 == 0 && on_seg(x3, y3, x4, y4, x2, y2)) return true;
    return false;
}
""",
    },
    {
        "id": "C053",
        "category": "geometry_numerical",
        "title": "Point in Simple Polygon (Boundary Inclusive)",
        "prompt": (
            "Implement:\n"
            "  int point_in_polygon(int64_t px, int64_t py, const std::vector<std::pair<int64_t, int64_t>> & poly);\n"
            "Given a simple polygon (possibly concave) as vertices in cyclic order, return:\n"
            "  1 if strictly inside, 0 if on an edge or vertex, -1 if strictly outside."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    // Concave L-shape
    std::vector<std::pair<int64_t,int64_t>> L = {{0,0},{4,0},{4,2},{2,2},{2,4},{0,4}};
    assert(point_in_polygon(1, 1, L) == 1);
    assert(point_in_polygon(1, 3, L) == 1);
    assert(point_in_polygon(3, 3, L) == -1);
    assert(point_in_polygon(2, 2, L) == 0);
    assert(point_in_polygon(3, 2, L) == 0);
    assert(point_in_polygon(0, 2, L) == 0);
    assert(point_in_polygon(-1, 2, L) == -1);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
int point_in_polygon(int64_t px, int64_t py, const std::vector<std::pair<int64_t, int64_t>> & poly) {
    size_t n = poly.size();
    if (n < 3) return -1;
    bool inside = false;
    for (size_t i = 0; i < n; ++i) {
        auto [x1, y1] = poly[i];
        auto [x2, y2] = poly[(i + 1) % n];
        __int128 cross = static_cast<__int128>(x2 - x1) * (py - y1) - static_cast<__int128>(y2 - y1) * (px - x1);
        if (cross == 0 && px >= std::min(x1, x2) && px <= std::max(x1, x2) &&
            py >= std::min(y1, y2) && py <= std::max(y1, y2)) {
            return 0;
        }
        if ((y1 > py) != (y2 > py)) {
            __int128 lhs = static_cast<__int128>(px - x1) * (y2 - y1);
            __int128 rhs = static_cast<__int128>(x2 - x1) * (py - y1);
            if ((y2 > y1 && lhs < rhs) || (y2 < y1 && lhs > rhs)) inside = !inside;
        }
    }
    return inside ? 1 : -1;
}
""",
    },
    {
        "id": "C054",
        "category": "geometry_numerical",
        "title": "Closest Pair of Points (Squared Distance)",
        "prompt": (
            "Implement:\n"
            "  int64_t closest_pair_dist2(std::vector<std::pair<int64_t, int64_t>> pts);\n"
            "Return the minimum squared Euclidean distance between any two distinct indices i != j "
            "in O(N log N) time (N >= 2). Duplicate points yield 0."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    assert(closest_pair_dist2({{0,0},{3,4},{1,1},{10,10}}) == 2);
    assert(closest_pair_dist2({{5,5},{1,2},{5,5}}) == 0);
    std::vector<std::pair<int64_t,int64_t>> grid;
    for (int i = 0; i < 40; ++i)
        for (int j = 0; j < 40; ++j) grid.push_back({i * 10, j * 10});
    grid.push_back({103, 204}); // dist2 to (100,200) is 25
    assert(closest_pair_dist2(grid) == 25);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>
int64_t closest_pair_dist2(std::vector<std::pair<int64_t, int64_t>> pts) {
    std::sort(pts.begin(), pts.end());
    auto d2 = [](auto a, auto b) -> int64_t {
        int64_t dx = a.first - b.first, dy = a.second - b.second;
        return dx * dx + dy * dy;
    };
    std::vector<std::pair<int64_t, int64_t>> tmp(pts.size());
    std::function<int64_t(size_t, size_t)> solve = [&](size_t l, size_t r) -> int64_t {
        if (r - l <= 3) {
            int64_t best = std::numeric_limits<int64_t>::max();
            for (size_t i = l; i < r; ++i)
                for (size_t j = i + 1; j < r; ++j) best = std::min(best, d2(pts[i], pts[j]));
            std::sort(pts.begin() + l, pts.begin() + r, [](auto a, auto b) { return a.second < b.second; });
            return best;
        }
        size_t m = (l + r) / 2;
        int64_t midx = pts[m].first;
        int64_t best = std::min(solve(l, m), solve(m, r));
        std::merge(pts.begin() + l, pts.begin() + m, pts.begin() + m, pts.begin() + r, tmp.begin() + l,
                   [](auto a, auto b) { return a.second < b.second; });
        std::copy(tmp.begin() + l, tmp.begin() + r, pts.begin() + l);
        std::vector<std::pair<int64_t, int64_t>> strip;
        for (size_t i = l; i < r; ++i) {
            int64_t dx = pts[i].first - midx;
            if (dx * dx < best) strip.push_back(pts[i]);
        }
        for (size_t i = 0; i < strip.size(); ++i) {
            for (size_t j = i + 1; j < strip.size(); ++j) {
                int64_t dy = strip[j].second - strip[i].second;
                if (dy * dy >= best) break;
                best = std::min(best, d2(strip[i], strip[j]));
            }
        }
        return best;
    };
    return solve(0, pts.size());
}
""",
    },
    {
        "id": "C055",
        "category": "geometry_numerical",
        "title": "Axis-Aligned Rectangle Union Area (Sweep Line)",
        "prompt": (
            "Implement:\n"
            "  int64_t rect_union_area(const std::vector<std::array<int64_t, 4>> & rects);\n"
            "Each rectangle is {x1, y1, x2, y2} with x1 < x2 and y1 < y2. "
            "Return the exact total area of their union."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    assert(rect_union_area({}) == 0);
    assert(rect_union_area({{0,0,2,2},{1,1,3,3}}) == 7);
    assert(rect_union_area({{0,0,10,10},{2,2,5,5},{10,0,12,5}}) == 110);
    assert(rect_union_area({{-5,-5,5,5},{-2,-10,2,10}}) == 140);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
int64_t rect_union_area(const std::vector<std::array<int64_t, 4>> & rects) {
    if (rects.empty()) return 0;
    struct Ev { int64_t x, y1, y2; int d; };
    std::vector<Ev> evs;
    std::vector<int64_t> ys;
    for (const auto & r : rects) {
        if (r[0] >= r[2] || r[1] >= r[3]) continue;
        evs.push_back({r[0], r[1], r[3], 1});
        evs.push_back({r[2], r[1], r[3], -1});
        ys.push_back(r[1]);
        ys.push_back(r[3]);
    }
    if (evs.empty()) return 0;
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    std::sort(evs.begin(), evs.end(), [](const Ev & a, const Ev & b) { return a.x < b.x; });
    std::vector<int> cnt(ys.size(), 0);
    int64_t area = 0;
    for (size_t i = 0; i + 1 < evs.size(); ++i) {
        size_t l = static_cast<size_t>(std::lower_bound(ys.begin(), ys.end(), evs[i].y1) - ys.begin());
        size_t r = static_cast<size_t>(std::lower_bound(ys.begin(), ys.end(), evs[i].y2) - ys.begin());
        for (size_t k = l; k < r; ++k) cnt[k] += evs[i].d;
        int64_t dx = evs[i + 1].x - evs[i].x;
        if (dx > 0) {
            int64_t cy = 0;
            for (size_t k = 0; k + 1 < ys.size(); ++k) if (cnt[k] > 0) cy += ys[k + 1] - ys[k];
            area += dx * cy;
        }
    }
    return area;
}
""",
    },
    {
        "id": "C056",
        "category": "geometry_numerical",
        "title": "Matrix Determinant (Partial Pivoting)",
        "prompt": (
            "Implement:\n"
            "  double matrix_det(std::vector<std::vector<double>> a);\n"
            "Compute the determinant of an n x n matrix using Gaussian elimination with partial pivoting. "
            "For n == 0 return 1.0."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cmath>
#include <vector>
int main() {
    assert(std::abs(matrix_det({}) - 1.0) < 1e-9);
    assert(std::abs(matrix_det({{0, 1}, {1, 0}}) - (-1.0)) < 1e-9);
    assert(std::abs(matrix_det({{6,1,1},{4,-2,5},{2,8,7}}) - (-306.0)) < 1e-7);
    assert(std::abs(matrix_det({{1,2,3},{2,4,6},{7,8,9}})) < 1e-9);
    return 0;
}
""",
        "reference_solution": r"""
#include <cmath>
#include <utility>
#include <vector>
double matrix_det(std::vector<std::vector<double>> a) {
    size_t n = a.size();
    double det = 1.0;
    for (size_t col = 0; col < n; ++col) {
        size_t piv = col;
        for (size_t r = col + 1; r < n; ++r) {
            if (std::abs(a[r][col]) > std::abs(a[piv][col])) piv = r;
        }
        if (std::abs(a[piv][col]) < 1e-12) return 0.0;
        if (piv != col) { std::swap(a[piv], a[col]); det = -det; }
        det *= a[col][col];
        for (size_t r = col + 1; r < n; ++r) {
            double f = a[r][col] / a[col][col];
            for (size_t c = col + 1; c < n; ++c) a[r][c] -= f * a[col][c];
        }
    }
    return det;
}
""",
    },
    {
        "id": "C057",
        "category": "geometry_numerical",
        "title": "Exact Reduced Rational Arithmetic",
        "prompt": (
            "Implement struct Rational:\n"
            "  struct Rational {\n"
            "      int64_t num, den; // always reduced with den > 0; 0 represented as 0/1\n"
            "      Rational(int64_t n = 0, int64_t d = 1);\n"
            "      Rational operator+(const Rational & o) const;\n"
            "      Rational operator-(const Rational & o) const;\n"
            "      Rational operator*(const Rational & o) const;\n"
            "      Rational operator/(const Rational & o) const;\n"
            "      bool operator==(const Rational & o) const;\n"
            "      bool operator<(const Rational & o) const;\n"
            "  };\n"
            "Use __int128 internally for comparison/intermediate products to avoid 64-bit overflow."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    Rational a(-4, -6), b(1, 3), c(0, -5);
    assert(a.num == 2 && a.den == 3);
    assert(c.num == 0 && c.den == 1);
    assert((a + b) == Rational(1, 1));
    assert((b - a) == Rational(-1, 3));
    assert((a * Rational(3, 4)) == Rational(1, 2));
    assert((a / Rational(-2, 5)) == Rational(-5, 3));
    assert(Rational(1000000000LL, 1000000001LL) < Rational(1000000001LL, 1000000002LL));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <numeric>
struct Rational {
    int64_t num = 0, den = 1;
    Rational(int64_t n = 0, int64_t d = 1) {
        if (d < 0) { n = -n; d = -d; }
        if (n == 0) { num = 0; den = 1; return; }
        int64_t g = std::gcd(n < 0 ? -n : n, d);
        num = n / g;
        den = d / g;
    }
    Rational operator+(const Rational & o) const {
        int64_t g = std::gcd(den, o.den);
        __int128 n = static_cast<__int128>(num) * (o.den / g) + static_cast<__int128>(o.num) * (den / g);
        __int128 d = static_cast<__int128>(den / g) * o.den;
        return Rational(static_cast<int64_t>(n), static_cast<int64_t>(d));
    }
    Rational operator-(const Rational & o) const { return *this + Rational(-o.num, o.den); }
    Rational operator*(const Rational & o) const {
        int64_t g1 = std::gcd(num < 0 ? -num : num, o.den);
        int64_t g2 = std::gcd(o.num < 0 ? -o.num : o.num, den);
        return Rational((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
    }
    Rational operator/(const Rational & o) const { return *this * Rational(o.den, o.num); }
    bool operator==(const Rational & o) const { return num == o.num && den == o.den; }
    bool operator<(const Rational & o) const {
        return static_cast<__int128>(num) * o.den < static_cast<__int128>(o.num) * den;
    }
};
""",
    },
    {
        "id": "C058",
        "category": "geometry_numerical",
        "title": "Exact 64-bit Integer Floor Square Root & Cube Root",
        "prompt": (
            "Implement:\n"
            "  uint64_t isqrt_u64(uint64_t x);\n"
            "  uint64_t icbrt_u64(uint64_t x);\n"
            "Return exact floor(sqrt(x)) and floor(cbrt(x)) for ALL uint64_t values up to UINT64_MAX "
            "(no double precision loss on 64-bit boundaries, no integer overflow)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <limits>
int main() {
    assert(isqrt_u64(0) == 0 && isqrt_u64(1) == 1 && isqrt_u64(15) == 3 && isqrt_u64(16) == 4);
    uint64_t s = 4294967295ULL;
    assert(isqrt_u64(s * s) == s);
    assert(isqrt_u64(s * s - 1) == s - 1);
    assert(isqrt_u64(std::numeric_limits<uint64_t>::max()) == 4294967295ULL);
    assert(icbrt_u64(0) == 0 && icbrt_u64(26) == 2 && icbrt_u64(27) == 3);
    uint64_t c = 2642245ULL;
    assert(icbrt_u64(c * c * c) == c);
    assert(icbrt_u64(c * c * c - 1) == c - 1);
    assert(icbrt_u64(std::numeric_limits<uint64_t>::max()) == 2642245ULL);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
uint64_t isqrt_u64(uint64_t x) {
    uint64_t lo = 0, hi = 4294967295ULL;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo + 1) / 2;
        if (mid * mid <= x) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}
uint64_t icbrt_u64(uint64_t x) {
    uint64_t lo = 0, hi = 2642245ULL;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo + 1) / 2;
        if (static_cast<unsigned __int128>(mid) * mid * mid <= x) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}
""",
    },
    {
        "id": "C059",
        "category": "geometry_numerical",
        "title": "Linear System Solver (Ax = b)",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<double>> solve_linear_system(\n"
            "      std::vector<std::vector<double>> a, std::vector<double> b);\n"
            "Solve the n x n linear system Ax = b via Gaussian elimination with partial pivoting. "
            "Return std::nullopt if A is singular (pivot magnitude < 1e-12)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cmath>
#include <optional>
#include <vector>
int main() {
    auto x = solve_linear_system({{2, 1, -1}, {-3, -1, 2}, {-2, 1, 2}}, {8, -11, -3});
    assert(x && x->size() == 3);
    assert(std::abs((*x)[0] - 2.0) < 1e-8 && std::abs((*x)[1] - 3.0) < 1e-8 && std::abs((*x)[2] - (-1.0)) < 1e-8);
    assert(!solve_linear_system({{1, 2}, {2, 4}}, {3, 6}).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cmath>
#include <optional>
#include <utility>
#include <vector>
std::optional<std::vector<double>> solve_linear_system(std::vector<std::vector<double>> a, std::vector<double> b) {
    size_t n = a.size();
    for (size_t col = 0; col < n; ++col) {
        size_t piv = col;
        for (size_t r = col + 1; r < n; ++r) {
            if (std::abs(a[r][col]) > std::abs(a[piv][col])) piv = r;
        }
        if (std::abs(a[piv][col]) < 1e-12) return std::nullopt;
        if (piv != col) { std::swap(a[piv], a[col]); std::swap(b[piv], b[col]); }
        for (size_t r = col + 1; r < n; ++r) {
            double f = a[r][col] / a[col][col];
            for (size_t c = col; c < n; ++c) a[r][c] -= f * a[col][c];
            b[r] -= f * b[col];
        }
    }
    std::vector<double> x(n, 0.0);
    for (size_t i = n; i-- > 0; ) {
        double s = b[i];
        for (size_t j = i + 1; j < n; ++j) s -= a[i][j] * x[j];
        x[i] = s / a[i][i];
    }
    return x;
}
""",
    },
    {
        "id": "C060",
        "category": "geometry_numerical",
        "title": "2D Polygon Signed Twice-Area & Centroid",
        "prompt": (
            "Implement:\n"
            "  int64_t polygon_twice_signed_area(const std::vector<std::pair<int64_t, int64_t>> & poly);\n"
            "  std::optional<std::pair<double, double>> polygon_centroid(const std::vector<std::pair<int64_t, int64_t>> & poly);\n"
            "Return exact 2 * signed_area (positive for CCW, negative for CW) and the geometric centroid "
            "(or std::nullopt if area == 0)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
int main() {
    std::vector<std::pair<int64_t,int64_t>> sq = {{0,0},{4,0},{4,4},{0,4}};
    assert(polygon_twice_signed_area(sq) == 32);
    auto c = polygon_centroid(sq);
    assert(c && std::abs(c->first - 2.0) < 1e-9 && std::abs(c->second - 2.0) < 1e-9);
    std::vector<std::pair<int64_t,int64_t>> tri = {{0,0},{0,3},{6,0}}; // CW
    assert(polygon_twice_signed_area(tri) == -18);
    auto c2 = polygon_centroid(tri);
    assert(c2 && std::abs(c2->first - 2.0) < 1e-9 && std::abs(c2->second - 1.0) < 1e-9);
    assert(!polygon_centroid({{0,0},{1,1},{2,2}}).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
int64_t polygon_twice_signed_area(const std::vector<std::pair<int64_t, int64_t>> & poly) {
    size_t n = poly.size();
    if (n < 3) return 0;
    __int128 s = 0;
    for (size_t i = 0; i < n; ++i) {
        auto [x1, y1] = poly[i];
        auto [x2, y2] = poly[(i + 1) % n];
        s += static_cast<__int128>(x1) * y2 - static_cast<__int128>(x2) * y1;
    }
    return static_cast<int64_t>(s);
}
std::optional<std::pair<double, double>> polygon_centroid(const std::vector<std::pair<int64_t, int64_t>> & poly) {
    int64_t a2 = polygon_twice_signed_area(poly);
    if (a2 == 0) return std::nullopt;
    double cx = 0.0, cy = 0.0;
    size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        double x1 = static_cast<double>(poly[i].first), y1 = static_cast<double>(poly[i].second);
        double x2 = static_cast<double>(poly[(i + 1) % n].first), y2 = static_cast<double>(poly[(i + 1) % n].second);
        double cr = x1 * y2 - x2 * y1;
        cx += (x1 + x2) * cr;
        cy += (y1 + y2) * cr;
    }
    return std::make_pair(cx / (3.0 * a2), cy / (3.0 * a2));
}
""",
    },
    # =========================================================================
    # Category 7: State Machines & Protocols (C061 - C070)
    # =========================================================================
    {
        "id": "C061",
        "category": "protocols_fsm",
        "title": "HTTP/1.1 Chunked Transfer-Encoding Decoder",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::string> decode_http_chunked(const std::string & wire);\n"
            "Decode an HTTP/1.1 chunked body: '<hex-size>[;ext]\\r\\n<data>\\r\\n...0[;ext]\\r\\n\\r\\n'. "
            "Support lowercase/uppercase hex, optional chunk extensions after ';', and reject malformed "
            "sizes, missing CRLFs, truncated payloads, or missing terminating 0-chunk."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
int main() {
    auto r1 = decode_http_chunked("4\r\nWiki\r\n5;ext=1\r\npedia\r\nE\r\n in\r\n\r\nchunks.\r\n0\r\n\r\n");
    assert(r1 && *r1 == "Wikipedia in\r\n\r\nchunks.");
    auto r2 = decode_http_chunked("0\r\n\r\n");
    assert(r2 && r2->empty());
    assert(!decode_http_chunked("4\r\nWik\r\n0\r\n\r\n"));
    assert(!decode_http_chunked("ZZ\r\n\r\n"));
    assert(!decode_http_chunked("4\r\nWiki\r\n"));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <optional>
#include <string>
std::optional<std::string> decode_http_chunked(const std::string & wire) {
    std::string out;
    size_t i = 0, n = wire.size();
    while (true) {
        size_t crlf = wire.find("\r\n", i);
        if (crlf == std::string::npos) return std::nullopt;
        std::string hdr = wire.substr(i, crlf - i);
        size_t semi = hdr.find(';');
        if (semi != std::string::npos) hdr.resize(semi);
        while (!hdr.empty() && (hdr.back() == ' ' || hdr.back() == '\t')) hdr.pop_back();
        if (hdr.empty()) return std::nullopt;
        size_t sz = 0;
        for (char c : hdr) {
            size_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<size_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<size_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<size_t>(c - 'A' + 10);
            else return std::nullopt;
            if (sz > (n / 16) + 1) return std::nullopt;
            sz = sz * 16 + d;
        }
        i = crlf + 2;
        if (sz == 0) {
            if (i + 2 > n || wire[i] != '\r' || wire[i + 1] != '\n') return std::nullopt;
            if (i + 2 != n) return std::nullopt;
            return out;
        }
        if (i + sz + 2 > n) return std::nullopt;
        out.append(wire, i, sz);
        i += sz;
        if (wire[i] != '\r' || wire[i + 1] != '\n') return std::nullopt;
        i += 2;
    }
}
""",
    },
    {
        "id": "C062",
        "category": "protocols_fsm",
        "title": "RESP2 (Redis) Command Array Parser",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<std::string>> parse_resp_command(const std::string & wire);\n"
            "Parse a single RESP2 array of bulk strings (e.g. '*2\\r\\n$3\\r\\nGET\\r\\n$3\\r\\nkey\\r\\n') "
            "into its string elements (allowing embedded \\r\\n or binary bytes inside bulk strings). "
            "Return std::nullopt on malformed framing, negative lengths, or trailing garbage."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
#include <vector>
int main() {
    auto r1 = parse_resp_command("*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$5\r\na\r\nb\n\r\n");
    assert(r1 && *r1 == std::vector<std::string>({"SET", "k", "a\r\nb\n"}));
    auto r2 = parse_resp_command("*0\r\n");
    assert(r2 && r2->empty());
    assert(!parse_resp_command("*1\r\n$4\r\nabc\r\n"));
    assert(!parse_resp_command("*1\r\n$-1\r\n"));
    assert(!parse_resp_command("*1\r\n$1\r\na\r\nextra"));
    return 0;
}
""",
        "reference_solution": r"""
#include <cctype>
#include <optional>
#include <string>
#include <vector>
std::optional<std::vector<std::string>> parse_resp_command(const std::string & wire) {
    auto parse_u = [](const std::string & s) -> std::optional<size_t> {
        if (s.empty()) return std::nullopt;
        size_t v = 0;
        for (char c : s) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
            if (v > 100000000) return std::nullopt;
            v = v * 10 + static_cast<size_t>(c - '0');
        }
        return v;
    };
    if (wire.empty() || wire[0] != '*') return std::nullopt;
    size_t eol = wire.find("\r\n", 1);
    if (eol == std::string::npos) return std::nullopt;
    auto cnt = parse_u(wire.substr(1, eol - 1));
    if (!cnt) return std::nullopt;
    size_t i = eol + 2;
    std::vector<std::string> out;
    out.reserve(*cnt);
    for (size_t k = 0; k < *cnt; ++k) {
        if (i >= wire.size() || wire[i] != '$') return std::nullopt;
        size_t leol = wire.find("\r\n", i + 1);
        if (leol == std::string::npos) return std::nullopt;
        auto blen = parse_u(wire.substr(i + 1, leol - i - 1));
        if (!blen) return std::nullopt;
        i = leol + 2;
        if (i + *blen + 2 > wire.size()) return std::nullopt;
        out.emplace_back(wire, i, *blen);
        i += *blen;
        if (wire[i] != '\r' || wire[i + 1] != '\n') return std::nullopt;
        i += 2;
    }
    if (i != wire.size()) return std::nullopt;
    return out;
}
""",
    },
    {
        "id": "C063",
        "category": "protocols_fsm",
        "title": "Token Bucket Rate Limiter",
        "prompt": (
            "Implement class TokenBucket:\n"
            "  class TokenBucket {\n"
            "  public:\n"
            "      TokenBucket(double capacity, double refill_per_sec, double initial_time = 0.0);\n"
            "      bool allow(double now, double cost = 1.0); // refills up to capacity, consumes cost if available\n"
            "      double tokens(double now) const;\n"
            "  };\n"
            "Bucket starts full at capacity. Clamp backward timestamps (now < last_time) to zero elapsed time."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cmath>
int main() {
    TokenBucket tb(5.0, 2.0, 10.0);
    assert(tb.allow(10.0, 3.0));
    assert(std::abs(tb.tokens(10.0) - 2.0) < 1e-9);
    assert(!tb.allow(10.0, 3.0));
    assert(tb.allow(10.5, 3.0)); // +1.0 token -> 3.0
    assert(std::abs(tb.tokens(10.5)) < 1e-9);
    assert(std::abs(tb.tokens(100.0) - 5.0) < 1e-9); // capped at capacity
    assert(!tb.allow(9.0, 1.0)); // backward timestamp does not refill
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
class TokenBucket {
public:
    TokenBucket(double capacity, double refill_per_sec, double initial_time = 0.0)
        : cap_(capacity), rate_(refill_per_sec), tok_(capacity), last_(initial_time) {}
    double tokens(double now) const {
        double dt = (now > last_) ? (now - last_) : 0.0;
        return std::min(cap_, tok_ + dt * rate_);
    }
    bool allow(double now, double cost = 1.0) {
        double cur = tokens(now);
        if (now > last_) last_ = now;
        tok_ = cur;
        if (cost <= tok_ + 1e-12) {
            tok_ = std::max(0.0, tok_ - cost);
            return true;
        }
        return false;
    }
private:
    double cap_, rate_, tok_, last_;
};
""",
    },
    {
        "id": "C064",
        "category": "protocols_fsm",
        "title": "Circuit Breaker State Machine",
        "prompt": (
            "Implement class CircuitBreaker:\n"
            "  enum class CBState { CLOSED, OPEN, HALF_OPEN };\n"
            "  class CircuitBreaker {\n"
            "  public:\n"
            "      CircuitBreaker(int fail_threshold, int success_threshold, int64_t open_duration_ms);\n"
            "      bool allow_request(int64_t now_ms);\n"
            "      void record_success(int64_t now_ms);\n"
            "      void record_failure(int64_t now_ms);\n"
            "      CBState state(int64_t now_ms) const;\n"
            "  };\n"
            "Rules:\n"
            "- Starts CLOSED. fail_threshold consecutive failures -> OPEN (records opened_at = now_ms).\n"
            "- While OPEN and (now_ms - opened_at < open_duration_ms), allow_request returns false.\n"
            "- Once (now_ms - opened_at >= open_duration_ms), state becomes HALF_OPEN and allow_request returns true.\n"
            "- In HALF_OPEN: any failure immediately re-opens (OPEN, opened_at = now_ms); "
            "success_threshold consecutive successes return to CLOSED (resetting failure count)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    CircuitBreaker cb(3, 2, 1000);
    assert(cb.state(0) == CBState::CLOSED && cb.allow_request(0));
    cb.record_failure(10);
    cb.record_failure(20);
    assert(cb.state(25) == CBState::CLOSED);
    cb.record_failure(30);
    assert(cb.state(30) == CBState::OPEN && !cb.allow_request(500));
    assert(cb.state(1029) == CBState::OPEN);
    assert(cb.state(1030) == CBState::HALF_OPEN && cb.allow_request(1030));
    cb.record_success(1040);
    assert(cb.state(1040) == CBState::HALF_OPEN);
    cb.record_failure(1050); // back to OPEN
    assert(cb.state(1050) == CBState::OPEN && !cb.allow_request(1500));
    assert(cb.allow_request(2050));
    cb.record_success(2060);
    cb.record_success(2070);
    assert(cb.state(2070) == CBState::CLOSED);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
enum class CBState { CLOSED, OPEN, HALF_OPEN };
class CircuitBreaker {
public:
    CircuitBreaker(int fail_threshold, int success_threshold, int64_t open_duration_ms)
        : fail_th_(fail_threshold), succ_th_(success_threshold), open_dur_(open_duration_ms) {}
    CBState state(int64_t now_ms) const {
        if (st_ == CBState::OPEN && now_ms - opened_at_ >= open_dur_) return CBState::HALF_OPEN;
        return st_;
    }
    bool allow_request(int64_t now_ms) {
        if (st_ == CBState::OPEN && now_ms - opened_at_ >= open_dur_) {
            st_ = CBState::HALF_OPEN;
            succs_ = 0;
        }
        return st_ != CBState::OPEN;
    }
    void record_success(int64_t now_ms) {
        CBState cur = state(now_ms);
        if (cur == CBState::HALF_OPEN) {
            st_ = CBState::HALF_OPEN;
            if (++succs_ >= succ_th_) { st_ = CBState::CLOSED; fails_ = 0; succs_ = 0; }
        } else if (cur == CBState::CLOSED) {
            fails_ = 0;
        }
    }
    void record_failure(int64_t now_ms) {
        CBState cur = state(now_ms);
        if (cur == CBState::HALF_OPEN) {
            st_ = CBState::OPEN;
            opened_at_ = now_ms;
            succs_ = 0;
        } else if (cur == CBState::CLOSED) {
            if (++fails_ >= fail_th_) { st_ = CBState::OPEN; opened_at_ = now_ms; fails_ = 0; }
        }
    }
private:
    int fail_th_, succ_th_;
    int64_t open_dur_;
    CBState st_ = CBState::CLOSED;
    int fails_ = 0, succs_ = 0;
    int64_t opened_at_ = 0;
};
""",
    },
    {
        "id": "C065",
        "category": "protocols_fsm",
        "title": "Raft Majority Commit Index Calculation",
        "prompt": (
            "Implement:\n"
            "  int64_t raft_compute_commit_index(\n"
            "      const std::vector<int64_t> & log_terms, // 1-based: log_terms[i] is term of index i+1\n"
            "      const std::vector<int64_t> & match_index, // replicated index for every server incl. leader\n"
            "      int64_t current_term,\n"
            "      int64_t current_commit_index);\n"
            "Per Raft Figure 2 (Leader rule): advance commit_index to the largest N > current_commit_index "
            "such that a strict majority (> servers/2) have match_index[i] >= N AND log_terms[N-1] == current_term. "
            "Never decrease current_commit_index and never commit an index from a previous term directly."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    // Index 3 is from old term 1; even though all 3 nodes have it, leader in term 2 cannot commit it directly!
    assert(raft_compute_commit_index({1, 1, 1}, {3, 3, 3}, 2, 1) == 1);
    // Index 4 is from current term 2 and replicated on 2/3 nodes -> commits up to 4
    assert(raft_compute_commit_index({1, 1, 1, 2, 2}, {5, 4, 2}, 2, 1) == 4);
    // 4 servers: majority requires 3
    assert(raft_compute_commit_index({1, 2, 2}, {3, 3, 2, 1}, 2, 0) == 2);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <vector>
int64_t raft_compute_commit_index(
    const std::vector<int64_t> & log_terms,
    const std::vector<int64_t> & match_index,
    int64_t current_term,
    int64_t current_commit_index) {
    if (match_index.empty()) return current_commit_index;
    auto sorted = match_index;
    std::sort(sorted.begin(), sorted.end(), std::greater<int64_t>());
    size_t maj_idx = sorted.size() / 2; // 0-based: index floor(n/2) has floor(n/2)+1 >= that value
    int64_t max_rep = std::min<int64_t>(sorted[maj_idx], static_cast<int64_t>(log_terms.size()));
    for (int64_t n = max_rep; n > current_commit_index; --n) {
        if (log_terms[static_cast<size_t>(n - 1)] == current_term) return n;
    }
    return current_commit_index;
}
""",
    },
    {
        "id": "C066",
        "category": "protocols_fsm",
        "title": "S3-FIFO Small/Main/Ghost Cache Simulator",
        "prompt": (
            "Implement class S3FIFOCache:\n"
            "  class S3FIFOCache {\n"
            "  public:\n"
            "      S3FIFOCache(size_t small_cap, size_t main_cap, size_t ghost_cap);\n"
            "      bool access(int key); // returns true on hit (in small or main), false on miss\n"
            "      size_t size() const;  // total resident keys (small + main)\n"
            "  };\n"
            "Rules (simplified S3-FIFO):\n"
            "- Each resident entry has a 2-bit freq counter capped at 3 (starts at 0).\n"
            "- Hit: increment freq (cap 3) and return true.\n"
            "- Miss: if key is in ghost queue, remove from ghost and insert into MAIN (evicting from MAIN first if full);\n"
            "  else insert into SMALL (evicting from SMALL first if full).\n"
            "- Evict SMALL: pop oldest from SMALL; if freq > 0, reset freq=0 and move to MAIN (evicting MAIN if full),\n"
            "  else record key in GHOST (FIFO capped at ghost_cap, no-op if ghost_cap==0).\n"
            "- Evict MAIN: pop oldest from MAIN; if freq > 0, decrement freq and re-push to back of MAIN; repeat until evicted."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
int main() {
    S3FIFOCache c(2, 2, 4);
    assert(!c.access(1)); // S:[1(0)]
    assert(!c.access(2)); // S:[1(0),2(0)]
    assert(c.access(1));  // S:[1(1),2(0)] hit
    assert(!c.access(3)); // evict S -> 1 promoted to M:[1(0)], S:[2(0),3(0)]
    assert(c.size() == 3);
    assert(c.access(1));  // hit in M -> M:[1(1)]
    assert(!c.access(4)); // evict S -> 2 goes to G:[2], S:[3(0),4(0)]
    assert(!c.access(2)); // miss, found in G -> inserted into M:[1(1),2(0)]
    assert(c.size() == 4 && c.access(2) && c.access(1));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstddef>
#include <deque>
#include <unordered_map>
#include <unordered_set>
class S3FIFOCache {
    struct Entry { int key; int freq; };
public:
    S3FIFOCache(size_t small_cap, size_t main_cap, size_t ghost_cap)
        : scap_(small_cap), mcap_(main_cap), gcap_(ghost_cap) {}
    bool access(int key) {
        auto it = freq_.find(key);
        if (it != freq_.end()) {
            it->second = std::min(3, it->second + 1);
            return true;
        }
        if (ghost_set_.count(key)) {
            ghost_set_.erase(key);
            insert_main(key);
        } else if (scap_ > 0) {
            while (small_.size() >= scap_) evict_small();
            small_.push_back(key);
            freq_[key] = 0;
        } else if (mcap_ > 0) {
            insert_main(key);
        }
        return false;
    }
    size_t size() const { return freq_.size(); }
private:
    void push_ghost(int key) {
        if (gcap_ == 0) return;
        ghost_q_.push_back(key);
        ghost_set_.insert(key);
        while (ghost_set_.size() > gcap_) {
            int old = ghost_q_.front();
            ghost_q_.pop_front();
            ghost_set_.erase(old);
        }
    }
    void evict_main() {
        while (!main_.empty()) {
            int k = main_.front(); main_.pop_front();
            if (freq_[k] > 0) {
                --freq_[k];
                main_.push_back(k);
            } else {
                freq_.erase(k);
                return;
            }
        }
    }
    void insert_main(int key) {
        if (mcap_ == 0) { freq_.erase(key); return; }
        while (main_.size() >= mcap_) evict_main();
        main_.push_back(key);
        freq_[key] = 0;
    }
    void evict_small() {
        while (!small_.empty()) {
            int k = small_.front(); small_.pop_front();
            if (freq_[k] > 0) {
                freq_[k] = 0;
                insert_main(k);
                if (small_.size() < scap_) return;
            } else {
                freq_.erase(k);
                push_ghost(k);
                return;
            }
        }
    }
    size_t scap_, mcap_, gcap_;
    std::deque<int> small_, main_, ghost_q_;
    std::unordered_map<int, int> freq_;
    std::unordered_set<int> ghost_set_;
};
""",
    },
    {
        "id": "C067",
        "category": "protocols_fsm",
        "title": "DFA Equivalence Checker",
        "prompt": (
            "Implement:\n"
            "  struct DFA {\n"
            "      int n_states;\n"
            "      int start;\n"
            "      std::vector<bool> accept;\n"
            "      std::vector<std::array<int, 2>> next; // transitions on symbols 0 and 1\n"
            "  };\n"
            "  bool dfa_equivalent(const DFA & a, const DFA & b);\n"
            "Return true iff DFAs a and b accept the exact same language over {0, 1}*."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <array>
#include <cassert>
#include <vector>
int main() {
    // Even number of 1s (2 states) vs redundant 4-state version
    DFA a{2, 0, {true, false}, {{{0, 1}, {1, 0}}}};
    DFA b{4, 0, {true, false, true, false}, {{{2, 1}, {1, 2}, {0, 3}, {3, 0}}}};
    DFA c{2, 0, {false, true}, {{{0, 1}, {1, 0}}}};
    assert(dfa_equivalent(a, b));
    assert(!dfa_equivalent(a, c));
    return 0;
}
""",
        "reference_solution": r"""
#include <array>
#include <queue>
#include <utility>
#include <vector>
struct DFA {
    int n_states;
    int start;
    std::vector<bool> accept;
    std::vector<std::array<int, 2>> next;
};
bool dfa_equivalent(const DFA & a, const DFA & b) {
    std::vector<std::vector<char>> vis(a.n_states, std::vector<char>(b.n_states, 0));
    std::queue<std::pair<int, int>> q;
    vis[a.start][b.start] = 1;
    q.push({a.start, b.start});
    while (!q.empty()) {
        auto [sa, sb] = q.front(); q.pop();
        if (a.accept[sa] != b.accept[sb]) return false;
        for (int sym = 0; sym < 2; ++sym) {
            int na = a.next[sa][sym], nb = b.next[sb][sym];
            if (!vis[na][nb]) { vis[na][nb] = 1; q.push({na, nb}); }
        }
    }
    return true;
}
""",
    },
    {
        "id": "C068",
        "category": "protocols_fsm",
        "title": "Hex Codec with Whitespace Tolerance",
        "prompt": (
            "Implement:\n"
            "  std::string hex_encode(const std::vector<uint8_t> & data, bool uppercase = false);\n"
            "  std::optional<std::vector<uint8_t>> hex_decode(const std::string & hex);\n"
            "hex_decode ignores ASCII whitespace (space, tab, \\r, \\n) between or around bytes, "
            "accepts both upper and lower hex digits, and returns std::nullopt on odd hex digit count "
            "or any non-hex, non-whitespace character."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
int main() {
    assert(hex_encode({0x00, 0xAB, 0x0f}) == "00ab0f");
    assert(hex_encode({0x00, 0xAB, 0x0f}, true) == "00AB0F");
    auto d = hex_decode(" 00 ab\n0F\t12 ");
    assert(d && *d == std::vector<uint8_t>({0x00, 0xAB, 0x0F, 0x12}));
    assert(hex_decode("   ") == std::vector<uint8_t>{});
    assert(!hex_decode("abc"));
    assert(!hex_decode("0g"));
    return 0;
}
""",
        "reference_solution": r"""
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
std::string hex_encode(const std::vector<uint8_t> & data, bool uppercase = false) {
    const char * dig = uppercase ? "0123456789ABCDEF" : "0123456789abcdef";
    std::string out;
    out.reserve(data.size() * 2);
    for (uint8_t b : data) { out.push_back(dig[b >> 4]); out.push_back(dig[b & 0xF]); }
    return out;
}
std::optional<std::vector<uint8_t>> hex_decode(const std::string & hex) {
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::vector<uint8_t> out;
    int hi = -1;
    for (char c : hex) {
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        int v = hv(c);
        if (v < 0) return std::nullopt;
        if (hi < 0) hi = v;
        else { out.push_back(static_cast<uint8_t>((hi << 4) | v)); hi = -1; }
    }
    if (hi >= 0) return std::nullopt;
    return out;
}
""",
    },
    {
        "id": "C069",
        "category": "protocols_fsm",
        "title": "Minimal Line Edit Script (LCS Diff)",
        "prompt": (
            "Implement:\n"
            "  struct DiffOp { char kind; std::string line; }; // ' ' keep, '-' delete, '+' insert\n"
            "  std::vector<DiffOp> diff_lines(const std::vector<std::string> & a, const std::vector<std::string> & b);\n"
            "Produce a shortest edit script transforming a into b (minimizing total '-' and '+' operations)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
static void verify_diff(const std::vector<std::string> & a, const std::vector<std::string> & b, int expected_edits) {
    auto ops = diff_lines(a, b);
    std::vector<std::string> ra, rb;
    int edits = 0;
    for (const auto & op : ops) {
        if (op.kind == ' ') { ra.push_back(op.line); rb.push_back(op.line); }
        else if (op.kind == '-') { ra.push_back(op.line); ++edits; }
        else if (op.kind == '+') { rb.push_back(op.line); ++edits; }
        else assert(false);
    }
    assert(ra == a && rb == b && edits == expected_edits);
}
int main() {
    verify_diff({"a","b","c","d"}, {"a","x","c","y","d"}, 3);
    verify_diff({}, {"1","2"}, 2);
    verify_diff({"1","2"}, {}, 2);
    verify_diff({"same"}, {"same"}, 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <string>
#include <vector>
struct DiffOp { char kind; std::string line; };
std::vector<DiffOp> diff_lines(const std::vector<std::string> & a, const std::vector<std::string> & b) {
    size_t m = a.size(), n = b.size();
    std::vector<std::vector<int>> dp(m + 1, std::vector<int>(n + 1, 0));
    for (size_t i = m; i-- > 0; ) {
        for (size_t j = n; j-- > 0; ) {
            if (a[i] == b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
            else dp[i][j] = std::max(dp[i + 1][j], dp[i][j + 1]);
        }
    }
    std::vector<DiffOp> ops;
    size_t i = 0, j = 0;
    while (i < m && j < n) {
        if (a[i] == b[j]) { ops.push_back({' ', a[i]}); ++i; ++j; }
        else if (dp[i + 1][j] >= dp[i][j + 1]) { ops.push_back({'-', a[i++]}); }
        else { ops.push_back({'+', b[j++]}); }
    }
    while (i < m) ops.push_back({'-', a[i++]});
    while (j < n) ops.push_back({'+', b[j++]});
    return ops;
}
""",
    },
    {
        "id": "C070",
        "category": "protocols_fsm",
        "title": "Sliding Window Rate Limiter",
        "prompt": (
            "Implement class SlidingWindowLimiter:\n"
            "  class SlidingWindowLimiter {\n"
            "  public:\n"
            "      SlidingWindowLimiter(int max_requests, int64_t window_ms);\n"
            "      bool allow(int64_t now_ms); // monotonic timestamps; window is (now_ms - window_ms, now_ms]\n"
            "      int current_count(int64_t now_ms) const;\n"
            "  };\n"
            "A request at t is expired once now_ms - t >= window_ms."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    SlidingWindowLimiter lim(3, 100);
    assert(lim.allow(10));
    assert(lim.allow(50));
    assert(lim.allow(90));
    assert(!lim.allow(109));
    assert(lim.current_count(109) == 3);
    assert(lim.current_count(110) == 2); // t=10 expired at 110
    assert(lim.allow(110));
    assert(!lim.allow(149));
    assert(lim.allow(150));              // t=50 expired at 150
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <deque>
class SlidingWindowLimiter {
public:
    SlidingWindowLimiter(int max_requests, int64_t window_ms) : max_req_(max_requests), win_(window_ms) {}
    bool allow(int64_t now_ms) {
        while (!ts_.empty() && now_ms - ts_.front() >= win_) ts_.pop_front();
        if (static_cast<int>(ts_.size()) >= max_req_) return false;
        ts_.push_back(now_ms);
        return true;
    }
    int current_count(int64_t now_ms) const {
        int c = 0;
        for (int64_t t : ts_) if (now_ms - t < win_) ++c;
        return c;
    }
private:
    int max_req_;
    int64_t win_;
    std::deque<int64_t> ts_;
};
""",
    },
    # =========================================================================
    # Category 8: Math & Number Theory (C071 - C080)
    # =========================================================================
    {
        "id": "C071",
        "category": "math_nt",
        "title": "Deterministic 64-bit Miller-Rabin Primality Test",
        "prompt": (
            "Implement:\n"
            "  bool is_prime_u64(uint64_t n);\n"
            "Return exact primality for ALL 64-bit unsigned integers using deterministic Miller-Rabin "
            "with __uint128_t modular multiplication."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    assert(!is_prime_u64(0) && !is_prime_u64(1) && is_prime_u64(2) && is_prime_u64(3));
    assert(!is_prime_u64(561));            // Carmichael number
    assert(!is_prime_u64(341550071728321ULL)); // strong pseudoprime to bases <= 17
    assert(is_prime_u64(1000000007ULL));
    assert(is_prime_u64(2305843009213693951ULL)); // 2^61 - 1 Mersenne prime
    assert(is_prime_u64(18446744073709551557ULL)); // largest 64-bit prime
    assert(!is_prime_u64(18446744073709551615ULL));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
static uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
}
static uint64_t pow_mod(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        e >>= 1;
    }
    return r;
}
bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    for (uint64_t a : small) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}
""",
    },
    {
        "id": "C072",
        "category": "math_nt",
        "title": "Modular Inverse via Extended Euclidean Algorithm",
        "prompt": (
            "Implement:\n"
            "  std::optional<int64_t> mod_inverse(int64_t a, int64_t m);\n"
            "Return x in [0, m-1] such that (a * x) % m == 1 (handling negative a), "
            "or std::nullopt if m <= 0 or gcd(a, m) != 1. For m == 1 return 0."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
int main() {
    assert(mod_inverse(3, 11) == 4);
    assert(mod_inverse(-3, 11) == 7);
    assert(!mod_inverse(6, 9).has_value());
    assert(!mod_inverse(5, 0).has_value());
    assert(mod_inverse(42, 1) == 0);
    auto inv = mod_inverse(123456789LL, 1000000007LL);
    assert(inv && (static_cast<__int128>(123456789LL) * (*inv)) % 1000000007LL == 1);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
std::optional<int64_t> mod_inverse(int64_t a, int64_t m) {
    if (m <= 0) return std::nullopt;
    if (m == 1) return 0;
    int64_t r0 = m, r1 = ((a % m) + m) % m;
    int64_t t0 = 0, t1 = 1;
    while (r1 != 0) {
        int64_t q = r0 / r1;
        int64_t nr = r0 - q * r1; r0 = r1; r1 = nr;
        int64_t nt = t0 - q * t1; t0 = t1; t1 = nt;
    }
    if (r0 != 1) return std::nullopt;
    return (t0 % m + m) % m;
}
""",
    },
    {
        "id": "C073",
        "category": "math_nt",
        "title": "General Chinese Remainder Theorem (Non-Coprime Moduli)",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::pair<int64_t, int64_t>> crt_general(\n"
            "      const std::vector<std::pair<int64_t, int64_t>> & congruences);\n"
            "Each pair is {rem, mod} (mod > 0) representing x === rem (mod mod). "
            "Return {x, L} with 0 <= x < L where L = lcm of moduli, or std::nullopt if inconsistent. "
            "Handle non-coprime moduli and empty input ({0, 1})."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
int main() {
    auto r1 = crt_general({{2, 3}, {3, 5}, {2, 7}});
    assert(r1 && r1->first == 23 && r1->second == 105);
    // Non-coprime consistent: x === 2 (mod 6) and x === 5 (mod 9) -> x === 14 (mod 18)
    auto r2 = crt_general({{2, 6}, {5, 9}});
    assert(r2 && r2->first == 14 && r2->second == 18);
    // Non-coprime inconsistent
    assert(!crt_general({{1, 6}, {2, 9}}).has_value());
    auto r3 = crt_general({});
    assert(r3 && r3->first == 0 && r3->second == 1);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
static int64_t ext_gcd(int64_t a, int64_t b, int64_t & x, int64_t & y) {
    if (b == 0) { x = 1; y = 0; return a; }
    int64_t x1 = 0, y1 = 0;
    int64_t g = ext_gcd(b, a % b, x1, y1);
    x = y1;
    y = x1 - (a / b) * y1;
    return g;
}
std::optional<std::pair<int64_t, int64_t>> crt_general(const std::vector<std::pair<int64_t, int64_t>> & congruences) {
    int64_t r = 0, m = 1;
    for (auto [ri, mi] : congruences) {
        if (mi <= 0) return std::nullopt;
        ri = ((ri % mi) + mi) % mi;
        int64_t x = 0, y = 0;
        int64_t g = ext_gcd(m, mi, x, y);
        if ((ri - r) % g != 0) return std::nullopt;
        int64_t m2 = mi / g;
        __int128 k = (static_cast<__int128>((ri - r) / g) * x) % m2;
        if (k < 0) k += m2;
        int64_t lcm = static_cast<int64_t>(static_cast<__int128>(m) * m2);
        r = static_cast<int64_t>((r + static_cast<__int128>(m) * k) % lcm);
        m = lcm;
    }
    return std::make_pair(r, m);
}
""",
    },
    {
        "id": "C074",
        "category": "math_nt",
        "title": "Prime Factorization with Multiplicity",
        "prompt": (
            "Implement:\n"
            "  std::vector<std::pair<uint64_t, int>> factorize_u64(uint64_t n);\n"
            "Return ascending {prime, exponent} pairs whose product equals n (for n <= 1 return empty)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    assert(factorize_u64(0).empty() && factorize_u64(1).empty());
    assert(factorize_u64(360) == (std::vector<std::pair<uint64_t,int>>{{2,3},{3,2},{5,1}}));
    assert(factorize_u64(999999937ULL) == (std::vector<std::pair<uint64_t,int>>{{999999937ULL, 1}}));
    assert(factorize_u64(1000000007ULL * 1000000009ULL) == (std::vector<std::pair<uint64_t,int>>{{1000000007ULL, 1}, {1000000009ULL, 1}}));
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <utility>
#include <vector>
std::vector<std::pair<uint64_t, int>> factorize_u64(uint64_t n) {
    std::vector<std::pair<uint64_t, int>> out;
    if (n <= 1) return out;
    int c = 0;
    while ((n & 1) == 0) { n >>= 1; ++c; }
    if (c) out.push_back({2, c});
    for (uint64_t d = 3; d <= n / d; d += 2) {
        if (n % d == 0) {
            int e = 0;
            while (n % d == 0) { n /= d; ++e; }
            out.push_back({d, e});
        }
    }
    if (n > 1) out.push_back({n, 1});
    return out;
}
""",
    },
    {
        "id": "C075",
        "category": "math_nt",
        "title": "Fast Matrix Exponentiation for Fibonacci mod M",
        "prompt": (
            "Implement:\n"
            "  uint64_t fib_mod(uint64_t n, uint64_t mod);\n"
            "Return F(n) % mod in O(log n) time where F(0)=0, F(1)=1, F(k)=F(k-1)+F(k-2). "
            "Handle mod == 1 (return 0) and n up to 10^18 with mod up to 10^12 without overflow."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
int main() {
    assert(fib_mod(0, 1000000007ULL) == 0);
    assert(fib_mod(1, 1000000007ULL) == 1);
    assert(fib_mod(10, 1000000007ULL) == 55);
    assert(fib_mod(50, 1000000007ULL) == 586268941ULL);
    assert(fib_mod(1000000000000000000ULL, 1000000007ULL) == 209783453ULL);
    assert(fib_mod(100, 1) == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <utility>
uint64_t fib_mod(uint64_t n, uint64_t mod) {
    if (mod <= 1) return 0;
    auto mul = [&](uint64_t a, uint64_t b) -> uint64_t {
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
    };
    auto fast = [&](auto && self, uint64_t k) -> std::pair<uint64_t, uint64_t> {
        if (k == 0) return {0, 1 % mod};
        auto [a, b] = self(self, k >> 1);
        uint64_t two_b_minus_a = (2 * b % mod + mod - a) % mod;
        uint64_t c = mul(a, two_b_minus_a);
        uint64_t d = (mul(a, a) + mul(b, b)) % mod;
        if (k & 1) return {d, (c + d) % mod};
        return {c, d};
    };
    return fast(fast, n).first;
}
""",
    },
    {
        "id": "C076",
        "category": "math_nt",
        "title": "Arbitrary-Precision Signed Decimal Addition & Multiplication",
        "prompt": (
            "Implement:\n"
            "  std::string bigint_add(const std::string & a, const std::string & b);\n"
            "  std::string bigint_mul(const std::string & a, const std::string & b);\n"
            "Both inputs are optional-'-' signed decimal integers of arbitrary length. "
            "Normalize outputs (no leading zeros, never '-0')."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(bigint_add("99999999999999999999", "1") == "100000000000000000000");
    assert(bigint_add("-100", "45") == "-55");
    assert(bigint_add("-100", "100") == "0");
    assert(bigint_add("45", "-100") == "-55");
    assert(bigint_mul("12345678901234567890", "-98765432109876543210") == "-1219326311370217952237463801111263526900");
    assert(bigint_mul("-12345", "0") == "0");
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <string>
#include <vector>
namespace {
std::string strip_z(const std::string & s) {
    size_t i = 0;
    while (i + 1 < s.size() && s[i] == '0') ++i;
    return s.substr(i);
}
int cmp_abs(const std::string & a, const std::string & b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    return a.compare(b);
}
std::string add_abs(const std::string & a, const std::string & b) {
    std::string out;
    int i = static_cast<int>(a.size()) - 1, j = static_cast<int>(b.size()) - 1, carry = 0;
    while (i >= 0 || j >= 0 || carry) {
        int s = carry + (i >= 0 ? a[i--] - '0' : 0) + (j >= 0 ? b[j--] - '0' : 0);
        out.push_back(static_cast<char>('0' + (s % 10)));
        carry = s / 10;
    }
    std::reverse(out.begin(), out.end());
    return strip_z(out);
}
std::string sub_abs(const std::string & a, const std::string & b) { // assumes a >= b
    std::string out;
    int i = static_cast<int>(a.size()) - 1, j = static_cast<int>(b.size()) - 1, borrow = 0;
    while (i >= 0) {
        int d = (a[i--] - '0') - (j >= 0 ? b[j--] - '0' : 0) - borrow;
        if (d < 0) { d += 10; borrow = 1; } else borrow = 0;
        out.push_back(static_cast<char>('0' + d));
    }
    std::reverse(out.begin(), out.end());
    return strip_z(out);
}
}
std::string bigint_add(const std::string & a, const std::string & b) {
    bool na = !a.empty() && a[0] == '-';
    bool nb = !b.empty() && b[0] == '-';
    std::string ua = strip_z(na ? a.substr(1) : a);
    std::string ub = strip_z(nb ? b.substr(1) : b);
    if (na == nb) {
        std::string r = add_abs(ua, ub);
        return (na && r != "0") ? ("-" + r) : r;
    }
    int c = cmp_abs(ua, ub);
    if (c == 0) return "0";
    if (c > 0) {
        std::string r = sub_abs(ua, ub);
        return na ? ("-" + r) : r;
    }
    std::string r = sub_abs(ub, ua);
    return nb ? ("-" + r) : r;
}
std::string bigint_mul(const std::string & a, const std::string & b) {
    bool na = !a.empty() && a[0] == '-';
    bool nb = !b.empty() && b[0] == '-';
    std::string ua = strip_z(na ? a.substr(1) : a);
    std::string ub = strip_z(nb ? b.substr(1) : b);
    if (ua == "0" || ub == "0") return "0";
    std::vector<int> prod(ua.size() + ub.size(), 0);
    for (size_t i = ua.size(); i-- > 0; ) {
        for (size_t j = ub.size(); j-- > 0; ) {
            int p = (ua[i] - '0') * (ub[j] - '0') + prod[i + j + 1];
            prod[i + j + 1] = p % 10;
            prod[i + j] += p / 10;
        }
    }
    std::string out;
    for (int d : prod) if (!(out.empty() && d == 0)) out.push_back(static_cast<char>('0' + d));
    if (out.empty()) return "0";
    return (na != nb) ? ("-" + out) : out;
}
""",
    },
    {
        "id": "C077",
        "category": "math_nt",
        "title": "Fraction to Recurring Decimal",
        "prompt": (
            "Implement:\n"
            "  std::string fraction_to_decimal(int64_t num, int64_t den);\n"
            "Convert num/den (den != 0) to exact decimal string, wrapping any repeating fractional cycle "
            "in parentheses (e.g. 1/3 -> \"0.(3)\", -1/6 -> \"-0.1(6)\", 4/2 -> \"2\", 0/-5 -> \"0\"). "
            "Handle INT64_MIN safely."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <limits>
#include <string>
int main() {
    assert(fraction_to_decimal(1, 2) == "0.5");
    assert(fraction_to_decimal(4, 2) == "2");
    assert(fraction_to_decimal(1, 3) == "0.(3)");
    assert(fraction_to_decimal(-1, 6) == "-0.1(6)");
    assert(fraction_to_decimal(0, -5) == "0");
    assert(fraction_to_decimal(1, 7) == "0.(142857)");
    assert(fraction_to_decimal(std::numeric_limits<int64_t>::min(), -1) == "9223372036854775808");
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
std::string fraction_to_decimal(int64_t num, int64_t den) {
    if (num == 0) return "0";
    bool neg = (num < 0) ^ (den < 0);
    unsigned __int128 un = (num < 0) ? (0u - static_cast<unsigned __int128>(num)) : static_cast<unsigned __int128>(num);
    unsigned __int128 ud = (den < 0) ? (0u - static_cast<unsigned __int128>(den)) : static_cast<unsigned __int128>(den);
    unsigned __int128 q = un / ud, r = un % ud;
    auto u128_str = [](unsigned __int128 v) {
        if (v == 0) return std::string("0");
        std::string s;
        while (v > 0) { s.push_back(static_cast<char>('0' + (v % 10))); v /= 10; }
        std::reverse(s.begin(), s.end());
        return s;
    };
    std::string out = (neg ? "-" : "") + u128_str(q);
    if (r == 0) return out;
    out.push_back('.');
    std::unordered_map<uint64_t, size_t> seen;
    while (r != 0) {
        uint64_t key = static_cast<uint64_t>(r);
        auto it = seen.find(key);
        if (it != seen.end()) {
            out.insert(it->second, "(");
            out.push_back(')');
            break;
        }
        seen[key] = out.size();
        r *= 10;
        out.push_back(static_cast<char>('0' + (r / ud)));
        r %= ud;
    }
    return out;
}
""",
    },
    {
        "id": "C078",
        "category": "math_nt",
        "title": "Permutation Lehmer Rank & Unrank",
        "prompt": (
            "Implement:\n"
            "  uint64_t perm_rank(const std::vector<int> & p);           // 0-based lex rank of perm of 0..n-1 (n <= 20)\n"
            "  std::vector<int> perm_unrank(int n, uint64_t rank);       // inverse of perm_rank\n"
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    assert(perm_rank({0, 1, 2}) == 0);
    assert(perm_rank({2, 1, 0}) == 5);
    assert(perm_unrank(3, 3) == std::vector<int>({1, 2, 0}));
    std::vector<int> p = {4, 0, 3, 1, 2, 5};
    uint64_t r = perm_rank(p);
    assert(perm_unrank(6, r) == p);
    auto big = perm_unrank(15, 123456789012ULL);
    assert(perm_rank(big) == 123456789012ULL);
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <numeric>
#include <vector>
uint64_t perm_rank(const std::vector<int> & p) {
    int n = static_cast<int>(p.size());
    std::vector<uint64_t> fact(n + 1, 1);
    for (int i = 1; i <= n; ++i) fact[i] = fact[i - 1] * i;
    uint64_t rank = 0;
    for (int i = 0; i < n; ++i) {
        int smaller = 0;
        for (int j = i + 1; j < n; ++j) if (p[j] < p[i]) ++smaller;
        rank += static_cast<uint64_t>(smaller) * fact[n - 1 - i];
    }
    return rank;
}
std::vector<int> perm_unrank(int n, uint64_t rank) {
    std::vector<uint64_t> fact(n + 1, 1);
    for (int i = 1; i <= n; ++i) fact[i] = fact[i - 1] * i;
    std::vector<int> avail(n);
    std::iota(avail.begin(), avail.end(), 0);
    std::vector<int> out;
    out.reserve(n);
    for (int i = 0; i < n; ++i) {
        uint64_t f = fact[n - 1 - i];
        size_t idx = static_cast<size_t>(rank / f);
        rank %= f;
        out.push_back(avail[idx]);
        avail.erase(avail.begin() + idx);
    }
    return out;
}
""",
    },
    {
        "id": "C079",
        "category": "math_nt",
        "title": "Strict Canonical Roman Numeral Codec",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::string> int_to_roman(int n);      // valid only for 1..3999\n"
            "  std::optional<int> roman_to_int_strict(const std::string & s);\n"
            "roman_to_int_strict must reject non-canonical forms like \"IIII\", \"VV\", \"IL\", \"IC\", "
            "lowercase letters, or empty strings."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <string>
int main() {
    assert(int_to_roman(1994) == "MCMXCIV");
    assert(int_to_roman(3999) == "MMMCMXCIX");
    assert(!int_to_roman(0).has_value() && !int_to_roman(4000).has_value());
    for (int n = 1; n <= 3999; ++n) {
        auto s = int_to_roman(n);
        assert(s && roman_to_int_strict(*s) == n);
    }
    assert(!roman_to_int_strict("IIII"));
    assert(!roman_to_int_strict("VV"));
    assert(!roman_to_int_strict("IL"));
    assert(!roman_to_int_strict(""));
    assert(!roman_to_int_strict("iv"));
    return 0;
}
""",
        "reference_solution": r"""
#include <optional>
#include <string>
#include <utility>
std::optional<std::string> int_to_roman(int n) {
    if (n < 1 || n > 3999) return std::nullopt;
    static const std::pair<int, const char *> tbl[] = {
        {1000,"M"},{900,"CM"},{500,"D"},{400,"CD"},{100,"C"},{90,"XC"},
        {50,"L"},{40,"XL"},{10,"X"},{9,"IX"},{5,"V"},{4,"IV"},{1,"I"}
    };
    std::string out;
    for (auto [v, sym] : tbl) {
        while (n >= v) { out += sym; n -= v; }
    }
    return out;
}
std::optional<int> roman_to_int_strict(const std::string & s) {
    if (s.empty()) return std::nullopt;
    auto val = [](char c) -> int {
        switch (c) {
            case 'I': return 1; case 'V': return 5; case 'X': return 10;
            case 'L': return 50; case 'C': return 100; case 'D': return 500;
            case 'M': return 1000; default: return 0;
        }
    };
    int total = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        int v = val(s[i]);
        if (v == 0) return std::nullopt;
        if (i + 1 < s.size() && val(s[i + 1]) > v) total -= v;
        else total += v;
    }
    auto canon = int_to_roman(total);
    if (!canon || *canon != s) return std::nullopt;
    return total;
}
""",
    },
    {
        "id": "C080",
        "category": "math_nt",
        "title": "Linear System Solver Modulo Prime p",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<int64_t>> solve_mod_p(\n"
            "      std::vector<std::vector<int64_t>> a, std::vector<int64_t> b, int64_t p);\n"
            "Solve Ax === b (mod p) for prime p >= 2, returning x with entries in [0, p-1], "
            "or std::nullopt if A is singular mod p."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    auto x = solve_mod_p({{2, 3}, {1, 4}}, {5, 6}, 7);
    assert(x && x->size() == 2);
    assert((2 * (*x)[0] + 3 * (*x)[1]) % 7 == 5);
    assert((1 * (*x)[0] + 4 * (*x)[1]) % 7 == 6);
    assert(!solve_mod_p({{2, 4}, {1, 2}}, {1, 2}, 7).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
static int64_t mpow(int64_t a, int64_t e, int64_t p) {
    int64_t r = 1;
    a = ((a % p) + p) % p;
    while (e > 0) {
        if (e & 1) r = static_cast<int64_t>((static_cast<__int128>(r) * a) % p);
        a = static_cast<int64_t>((static_cast<__int128>(a) * a) % p);
        e >>= 1;
    }
    return r;
}
std::optional<std::vector<int64_t>> solve_mod_p(std::vector<std::vector<int64_t>> a, std::vector<int64_t> b, int64_t p) {
    size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        b[i] = ((b[i] % p) + p) % p;
        for (size_t j = 0; j < n; ++j) a[i][j] = ((a[i][j] % p) + p) % p;
    }
    for (size_t col = 0; col < n; ++col) {
        size_t piv = n;
        for (size_t r = col; r < n; ++r) if (a[r][col] != 0) { piv = r; break; }
        if (piv == n) return std::nullopt;
        if (piv != col) { std::swap(a[piv], a[col]); std::swap(b[piv], b[col]); }
        int64_t inv = mpow(a[col][col], p - 2, p);
        for (size_t c = col; c < n; ++c) a[col][c] = static_cast<int64_t>((static_cast<__int128>(a[col][c]) * inv) % p);
        b[col] = static_cast<int64_t>((static_cast<__int128>(b[col]) * inv) % p);
        for (size_t r = 0; r < n; ++r) {
            if (r == col || a[r][col] == 0) continue;
            int64_t f = a[r][col];
            for (size_t c = col; c < n; ++c) {
                a[r][c] = (a[r][c] - static_cast<int64_t>((static_cast<__int128>(f) * a[col][c]) % p) + p) % p;
            }
            b[r] = (b[r] - static_cast<int64_t>((static_cast<__int128>(f) * b[col]) % p) + p) % p;
        }
    }
    return b;
}
""",
    },
    # =========================================================================
    # Category 9: Strings & Compression (C081 - C090)
    # =========================================================================
    {
        "id": "C081",
        "category": "strings_compression",
        "title": "KMP All Overlapping Occurrences",
        "prompt": (
            "Implement:\n"
            "  std::vector<size_t> kmp_find_all(const std::string & text, const std::string & pattern);\n"
            "Return all 0-based start indices where non-empty pattern occurs in text (including overlaps) in O(N+M). "
            "Return empty vector if pattern is empty."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
int main() {
    assert(kmp_find_all("aaaaa", "aa") == std::vector<size_t>({0, 1, 2, 3}));
    assert(kmp_find_all("ababcababa", "aba") == std::vector<size_t>({0, 5, 7}));
    assert(kmp_find_all("abc", "").empty());
    assert(kmp_find_all("abc", "abcd").empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstddef>
#include <string>
#include <vector>
std::vector<size_t> kmp_find_all(const std::string & text, const std::string & pattern) {
    std::vector<size_t> out;
    if (pattern.empty() || pattern.size() > text.size()) return out;
    std::vector<size_t> pi(pattern.size(), 0);
    for (size_t i = 1, k = 0; i < pattern.size(); ++i) {
        while (k > 0 && pattern[k] != pattern[i]) k = pi[k - 1];
        if (pattern[k] == pattern[i]) ++k;
        pi[i] = k;
    }
    for (size_t i = 0, k = 0; i < text.size(); ++i) {
        while (k > 0 && pattern[k] != text[i]) k = pi[k - 1];
        if (pattern[k] == text[i]) ++k;
        if (k == pattern.size()) {
            out.push_back(i + 1 - pattern.size());
            k = pi[k - 1];
        }
    }
    return out;
}
""",
    },
    {
        "id": "C082",
        "category": "strings_compression",
        "title": "Manacher Longest Palindromic Substring",
        "prompt": (
            "Implement:\n"
            "  std::string longest_palindrome_manacher(const std::string & s);\n"
            "Return a longest palindromic substring of s in O(N) time."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <algorithm>
#include <cassert>
#include <string>
static bool is_pal(const std::string & x) {
    return std::equal(x.begin(), x.begin() + x.size() / 2, x.rbegin());
}
int main() {
    auto r1 = longest_palindrome_manacher("babad");
    assert(r1.size() == 3 && is_pal(r1));
    assert(longest_palindrome_manacher("cbbd") == "bb");
    assert(longest_palindrome_manacher("").empty());
    std::string big(20000, 'x');
    big[10000] = 'y';
    assert(longest_palindrome_manacher(big).size() == 19999);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <string>
#include <vector>
std::string longest_palindrome_manacher(const std::string & s) {
    if (s.empty()) return "";
    std::string t = "^";
    t.reserve(s.size() * 2 + 3);
    for (char c : s) { t.push_back('#'); t.push_back(c); }
    t += "#$";
    std::vector<int> p(t.size(), 0);
    int c = 0, r = 0, best_len = 0, best_c = 0;
    for (int i = 1; i + 1 < static_cast<int>(t.size()); ++i) {
        int mir = 2 * c - i;
        if (i < r) p[i] = std::min(r - i, p[mir]);
        while (t[i + 1 + p[i]] == t[i - 1 - p[i]]) ++p[i];
        if (i + p[i] > r) { c = i; r = i + p[i]; }
        if (p[i] > best_len) { best_len = p[i]; best_c = i; }
    }
    return s.substr(static_cast<size_t>((best_c - best_len) / 2), static_cast<size_t>(best_len));
}
""",
    },
    {
        "id": "C083",
        "category": "strings_compression",
        "title": "Suffix Array & Kasai LCP Array",
        "prompt": (
            "Implement:\n"
            "  std::pair<std::vector<int>, std::vector<int>> suffix_and_lcp(const std::string & s);\n"
            "Return {sa, lcp} where sa is the sorted suffix starting indices (length n) and "
            "lcp[i] = LCP(s[sa[i]..], s[sa[i+1]..]) of length max(0, n-1)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
int main() {
    auto [sa, lcp] = suffix_and_lcp("banana");
    assert(sa == std::vector<int>({5, 3, 1, 0, 4, 2}));
    assert(lcp == std::vector<int>({1, 3, 0, 0, 2}));
    auto [sa0, lcp0] = suffix_and_lcp("");
    assert(sa0.empty() && lcp0.empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
std::pair<std::vector<int>, std::vector<int>> suffix_and_lcp(const std::string & s) {
    int n = static_cast<int>(s.size());
    if (n == 0) return {{}, {}};
    std::vector<int> sa(n), rnk(n), tmp(n);
    std::iota(sa.begin(), sa.end(), 0);
    for (int i = 0; i < n; ++i) rnk[i] = static_cast<unsigned char>(s[i]);
    for (int k = 1; k < n; k <<= 1) {
        auto cmp = [&](int i, int j) {
            if (rnk[i] != rnk[j]) return rnk[i] < rnk[j];
            int ri = (i + k < n) ? rnk[i + k] : -1;
            int rj = (j + k < n) ? rnk[j + k] : -1;
            return ri < rj;
        };
        std::sort(sa.begin(), sa.end(), cmp);
        tmp[sa[0]] = 0;
        for (int i = 1; i < n; ++i) tmp[sa[i]] = tmp[sa[i - 1]] + (cmp(sa[i - 1], sa[i]) ? 1 : 0);
        rnk = tmp;
        if (rnk[sa[n - 1]] == n - 1) break;
    }
    std::vector<int> lcp(n > 0 ? n - 1 : 0, 0);
    int h = 0;
    for (int i = 0; i < n; ++i) {
        if (rnk[i] == n - 1) { h = 0; continue; }
        int j = sa[rnk[i] + 1];
        while (i + h < n && j + h < n && s[i + h] == s[j + h]) ++h;
        lcp[rnk[i]] = h;
        if (h > 0) --h;
    }
    return {sa, lcp};
}
""",
    },
    {
        "id": "C084",
        "category": "strings_compression",
        "title": "PackBits Run-Length Codec",
        "prompt": (
            "Implement:\n"
            "  std::vector<uint8_t> packbits_encode(const std::vector<uint8_t> & in);\n"
            "  std::optional<std::vector<uint8_t>> packbits_decode(const std::vector<uint8_t> & in);\n"
            "Implement Apple PackBits RLE: header byte h as int8_t:\n"
            "- 0..127: copy next h+1 literal bytes;\n"
            "- -127..-1: repeat next single byte (1 - h) times;\n"
            "- -128 (0x80): no-op.\n"
            "Return std::nullopt if decode sees truncated input."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    std::vector<std::vector<uint8_t>> tests = {
        {},
        {42},
        {1, 2, 3, 4, 5},
        std::vector<uint8_t>(200, 0xAA),
        {1, 1, 1, 2, 3, 4, 5, 5, 5, 5, 6}
    };
    for (const auto & t : tests) {
        auto enc = packbits_encode(t);
        auto dec = packbits_decode(enc);
        assert(dec && *dec == t);
    }
    assert(packbits_encode(std::vector<uint8_t>(200, 0xAA)).size() < 20);
    assert(!packbits_decode({0x02, 0x10})); // truncated literal
    assert(!packbits_decode({0xFE}));       // truncated repeat
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>
std::vector<uint8_t> packbits_encode(const std::vector<uint8_t> & in) {
    std::vector<uint8_t> out;
    size_t i = 0, n = in.size();
    while (i < n) {
        size_t run = 1;
        while (i + run < n && run < 128 && in[i + run] == in[i]) ++run;
        if (run >= 3) {
            out.push_back(static_cast<uint8_t>(static_cast<int8_t>(1 - static_cast<int>(run))));
            out.push_back(in[i]);
            i += run;
        } else {
            size_t lit = i;
            while (lit < n && lit - i < 128) {
                size_t r = 1;
                while (lit + r < n && r < 3 && in[lit + r] == in[lit]) ++r;
                if (r >= 3) break;
                ++lit;
            }
            size_t len = lit - i;
            out.push_back(static_cast<uint8_t>(len - 1));
            out.insert(out.end(), in.begin() + i, in.begin() + lit);
            i = lit;
        }
    }
    return out;
}
std::optional<std::vector<uint8_t>> packbits_decode(const std::vector<uint8_t> & in) {
    std::vector<uint8_t> out;
    size_t i = 0, n = in.size();
    while (i < n) {
        int8_t h = static_cast<int8_t>(in[i++]);
        if (h == -128) continue;
        if (h >= 0) {
            size_t cnt = static_cast<size_t>(h) + 1;
            if (i + cnt > n) return std::nullopt;
            out.insert(out.end(), in.begin() + i, in.begin() + i + cnt);
            i += cnt;
        } else {
            if (i >= n) return std::nullopt;
            size_t cnt = static_cast<size_t>(1 - static_cast<int>(h));
            out.insert(out.end(), cnt, in[i++]);
        }
    }
    return out;
}
""",
    },
    {
        "id": "C085",
        "category": "strings_compression",
        "title": "LZ77 Sliding-Window Compress & Decompress",
        "prompt": (
            "Implement:\n"
            "  struct LZToken { uint16_t dist; uint16_t len; uint8_t next; bool has_next; };\n"
            "  std::vector<LZToken> lz77_compress(const std::vector<uint8_t> & data, size_t window = 4096);\n"
            "  std::optional<std::vector<uint8_t>> lz77_decompress(const std::vector<LZToken> & tokens);\n"
            "Support overlapping copies (len > dist, e.g. repeating runs). Return std::nullopt if a token "
            "references dist == 0 with len > 0 or dist > current output size."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
int main() {
    std::string s = "abracadabra abracadabra aaaaaaaaaaaaaaaa hello world hello world!";
    std::vector<uint8_t> raw(s.begin(), s.end());
    auto toks = lz77_compress(raw);
    assert(toks.size() < raw.size() / 2);
    auto dec = lz77_decompress(toks);
    assert(dec && *dec == raw);
    // Explicit overlapping run test: emit 'a', then dist=1, len=5 -> "aaaaaa"
    auto ov = lz77_decompress({{0, 0, 'a', true}, {1, 5, 'b', true}});
    assert(ov && std::string(ov->begin(), ov->end()) == "aaaaaab");
    assert(!lz77_decompress({{1, 1, 0, false}}).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
struct LZToken { uint16_t dist; uint16_t len; uint8_t next; bool has_next; };
std::vector<LZToken> lz77_compress(const std::vector<uint8_t> & data, size_t window = 4096) {
    std::vector<LZToken> out;
    size_t i = 0, n = data.size();
    while (i < n) {
        size_t best_len = 0, best_dist = 0;
        size_t start = (i > window) ? (i - window) : 0;
        for (size_t j = start; j < i; ++j) {
            size_t len = 0;
            while (i + len < n && len < 65535 && data[j + len] == data[i + len]) ++len;
            if (len > best_len) { best_len = len; best_dist = i - j; }
        }
        if (best_len >= 3) {
            i += best_len;
            if (i < n) out.push_back({static_cast<uint16_t>(best_dist), static_cast<uint16_t>(best_len), data[i++], true});
            else out.push_back({static_cast<uint16_t>(best_dist), static_cast<uint16_t>(best_len), 0, false});
        } else {
            out.push_back({0, 0, data[i++], true});
        }
    }
    return out;
}
std::optional<std::vector<uint8_t>> lz77_decompress(const std::vector<LZToken> & tokens) {
    std::vector<uint8_t> out;
    for (const auto & t : tokens) {
        if (t.len > 0) {
            if (t.dist == 0 || t.dist > out.size()) return std::nullopt;
            size_t base = out.size() - t.dist;
            for (uint16_t k = 0; k < t.len; ++k) out.push_back(out[base + k]);
        }
        if (t.has_next) out.push_back(t.next);
    }
    return out;
}
""",
    },
    {
        "id": "C086",
        "category": "strings_compression",
        "title": "Huffman Optimal Bit-Length & Roundtrip Codec",
        "prompt": (
            "Implement:\n"
            "  std::vector<uint8_t> huffman_compress(const std::vector<uint8_t> & data);\n"
            "  std::optional<std::vector<uint8_t>> huffman_decompress(const std::vector<uint8_t> & blob);\n"
            "Compress and decompress arbitrary byte streams (including empty input and single-symbol repeated input) "
            "using a self-contained Huffman format that achieves real compression on skewed inputs."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    std::vector<uint8_t> skewed;
    for (int i = 0; i < 400; ++i) skewed.push_back('A');
    for (int i = 0; i < 100; ++i) skewed.push_back('B');
    for (int i = 0; i < 20; ++i) skewed.push_back('C');
    auto c1 = huffman_compress(skewed);
    assert(c1.size() < skewed.size() / 2);
    auto d1 = huffman_decompress(c1);
    assert(d1 && *d1 == skewed);
    auto d0 = huffman_decompress(huffman_compress({}));
    assert(d0 && d0->empty());
    std::vector<uint8_t> single(50, 0x77);
    auto ds = huffman_decompress(huffman_compress(single));
    assert(ds && *ds == single);
    return 0;
}
""",
        "reference_solution": r"""
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <utility>
#include <vector>
namespace {
struct HNode { uint64_t freq; int sym; int l, r; };
void write_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int k = 0; k < 4; ++k) b.push_back(static_cast<uint8_t>((v >> (k * 8)) & 0xFF));
}
uint32_t read_u32(const std::vector<uint8_t> & b, size_t off) {
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) v |= static_cast<uint32_t>(b[off + k]) << (k * 8);
    return v;
}
int build_tree(const std::array<uint32_t, 256> & freq, std::vector<HNode> & nodes) {
    using P = std::pair<uint64_t, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            int id = static_cast<int>(nodes.size());
            nodes.push_back({freq[s], s, -1, -1});
            pq.push({freq[s], id});
        }
    }
    if (pq.empty()) return -1;
    if (pq.size() == 1) {
        auto [f, id] = pq.top(); pq.pop();
        int root = static_cast<int>(nodes.size());
        nodes.push_back({f, -1, id, -1});
        return root;
    }
    while (pq.size() > 1) {
        auto [f1, i1] = pq.top(); pq.pop();
        auto [f2, i2] = pq.top(); pq.pop();
        int p = static_cast<int>(nodes.size());
        nodes.push_back({f1 + f2, -1, i1, i2});
        pq.push({f1 + f2, p});
    }
    return pq.top().second;
}
}
std::vector<uint8_t> huffman_compress(const std::vector<uint8_t> & data) {
    std::vector<uint8_t> out;
    write_u32(out, static_cast<uint32_t>(data.size()));
    if (data.empty()) return out;
    std::array<uint32_t, 256> freq{};
    for (uint8_t b : data) ++freq[b];
    uint16_t nsym = 0;
    for (int s = 0; s < 256; ++s) if (freq[s]) ++nsym;
    out.push_back(static_cast<uint8_t>(nsym & 0xFF));
    out.push_back(static_cast<uint8_t>(nsym >> 8));
    for (int s = 0; s < 256; ++s) {
        if (freq[s]) { out.push_back(static_cast<uint8_t>(s)); write_u32(out, freq[s]); }
    }
    std::vector<HNode> nodes;
    int root = build_tree(freq, nodes);
    std::array<std::vector<uint8_t>, 256> codes;
    std::vector<uint8_t> path;
    std::function<void(int)> dfs = [&](int u) {
        if (u < 0) return;
        if (nodes[u].sym >= 0) { codes[nodes[u].sym] = path; return; }
        path.push_back(0); dfs(nodes[u].l); path.pop_back();
        path.push_back(1); dfs(nodes[u].r); path.pop_back();
    };
    dfs(root);
    uint8_t cur = 0;
    int bits = 0;
    for (uint8_t b : data) {
        for (uint8_t bit : codes[b]) {
            cur = static_cast<uint8_t>((cur << 1) | bit);
            if (++bits == 8) { out.push_back(cur); cur = 0; bits = 0; }
        }
    }
    if (bits > 0) out.push_back(static_cast<uint8_t>(cur << (8 - bits)));
    return out;
}
std::optional<std::vector<uint8_t>> huffman_decompress(const std::vector<uint8_t> & blob) {
    if (blob.size() < 4) return std::nullopt;
    uint32_t total = read_u32(blob, 0);
    if (total == 0) return std::vector<uint8_t>{};
    if (blob.size() < 6) return std::nullopt;
    uint16_t nsym = static_cast<uint16_t>(blob[4] | (blob[5] << 8));
    size_t pos = 6;
    if (pos + static_cast<size_t>(nsym) * 5 > blob.size()) return std::nullopt;
    std::array<uint32_t, 256> freq{};
    for (uint16_t i = 0; i < nsym; ++i) {
        uint8_t s = blob[pos++];
        freq[s] = read_u32(blob, pos);
        pos += 4;
    }
    std::vector<HNode> nodes;
    int root = build_tree(freq, nodes);
    if (root < 0) return std::nullopt;
    std::vector<uint8_t> out;
    out.reserve(total);
    int cur = root;
    for (size_t i = pos; i < blob.size() && out.size() < total; ++i) {
        for (int b = 7; b >= 0 && out.size() < total; --b) {
            int bit = (blob[i] >> b) & 1;
            cur = (bit == 0) ? nodes[cur].l : nodes[cur].r;
            if (cur < 0) return std::nullopt;
            if (nodes[cur].sym >= 0) {
                out.push_back(static_cast<uint8_t>(nodes[cur].sym));
                cur = root;
            }
        }
    }
    if (out.size() != total) return std::nullopt;
    return out;
}
""",
    },
    {
        "id": "C087",
        "category": "strings_compression",
        "title": "Burrows-Wheeler Transform Forward & Inverse",
        "prompt": (
            "Implement:\n"
            "  std::pair<std::string, size_t> bwt_forward(const std::string & s);\n"
            "  std::string bwt_inverse(const std::string & last_col, size_t primary_index);\n"
            "Compute the BWT last column and 0-based index of the original rotation in the sorted rotations, "
            "and invert it in O(N) / O(N log N) time (handle empty string cleanly)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    auto [b1, idx1] = bwt_forward("banana");
    assert(bwt_inverse(b1, idx1) == "banana");
    assert(b1 == "nnbaaa");
    auto [b2, idx2] = bwt_forward("mississippi");
    assert(bwt_inverse(b2, idx2) == "mississippi");
    auto [b3, idx3] = bwt_forward("");
    assert(b3.empty() && bwt_inverse(b3, idx3).empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <array>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
std::pair<std::string, size_t> bwt_forward(const std::string & s) {
    size_t n = s.size();
    if (n == 0) return {"", 0};
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        for (size_t k = 0; k < n; ++k) {
            unsigned char ca = static_cast<unsigned char>(s[(a + k) % n]);
            unsigned char cb = static_cast<unsigned char>(s[(b + k) % n]);
            if (ca != cb) return ca < cb;
        }
        return a < b;
    });
    std::string last(n, '\0');
    size_t prim = 0;
    for (size_t i = 0; i < n; ++i) {
        if (idx[i] == 0) prim = i;
        last[i] = s[(idx[i] + n - 1) % n];
    }
    return {last, prim};
}
std::string bwt_inverse(const std::string & last_col, size_t primary_index) {
    size_t n = last_col.size();
    if (n == 0) return "";
    std::array<size_t, 256> cnt{};
    for (unsigned char c : last_col) ++cnt[c];
    std::array<size_t, 256> start{};
    size_t acc = 0;
    for (int c = 0; c < 256; ++c) { start[c] = acc; acc += cnt[c]; }
    std::vector<size_t> lf(n);
    std::array<size_t, 256> seen{};
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = static_cast<unsigned char>(last_col[i]);
        lf[i] = start[c] + seen[c]++;
    }
    std::string out(n, '\0');
    size_t cur = primary_index;
    for (size_t i = n; i-- > 0; ) {
        out[i] = last_col[cur];
        cur = lf[cur];
    }
    return out;
}
""",
    },
    {
        "id": "C088",
        "category": "strings_compression",
        "title": "Aho-Corasick Multi-Pattern Match Counter",
        "prompt": (
            "Implement:\n"
            "  std::vector<int> aho_corasick_count(const std::string & text, const std::vector<std::string> & patterns);\n"
            "Return counts[i] = number of occurrences (including overlapping) of patterns[i] in text. "
            "Handle duplicate patterns in the patterns vector and lowercase/ASCII strings."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
int main() {
    auto c = aho_corasick_count("ushers", {"he", "she", "his", "hers", "he"});
    assert(c == std::vector<int>({1, 1, 0, 1, 1}));
    auto c2 = aho_corasick_count("aaaa", {"aa", "aaa", "a"});
    assert(c2 == std::vector<int>({3, 2, 4}));
    return 0;
}
""",
        "reference_solution": r"""
#include <array>
#include <queue>
#include <string>
#include <vector>
std::vector<int> aho_corasick_count(const std::string & text, const std::vector<std::string> & patterns) {
    struct Node {
        std::array<int, 128> nxt;
        int fail = 0;
        std::vector<int> out;
        Node() { nxt.fill(-1); }
    };
    std::vector<Node> tr(1);
    for (int pi = 0; pi < static_cast<int>(patterns.size()); ++pi) {
        if (patterns[pi].empty()) continue;
        int u = 0;
        for (unsigned char c : patterns[pi]) {
            if (tr[u].nxt[c] == -1) { tr[u].nxt[c] = static_cast<int>(tr.size()); tr.emplace_back(); }
            u = tr[u].nxt[c];
        }
        tr[u].out.push_back(pi);
    }
    std::queue<int> q;
    for (int c = 0; c < 128; ++c) {
        if (tr[0].nxt[c] != -1) q.push(tr[0].nxt[c]);
        else tr[0].nxt[c] = 0;
    }
    while (!q.empty()) {
        int u = q.front(); q.pop();
        for (int c = 0; c < 128; ++c) {
            int v = tr[u].nxt[c];
            if (v != -1) {
                tr[v].fail = tr[tr[u].fail].nxt[c];
                for (int id : tr[tr[v].fail].out) tr[v].out.push_back(id);
                q.push(v);
            } else {
                tr[u].nxt[c] = tr[tr[u].fail].nxt[c];
            }
        }
    }
    std::vector<int> cnt(patterns.size(), 0);
    int u = 0;
    for (unsigned char c : text) {
        u = tr[u].nxt[c];
        for (int id : tr[u].out) ++cnt[id];
    }
    return cnt;
}
""",
    },
    {
        "id": "C089",
        "category": "strings_compression",
        "title": "Optimal Word Wrap (Minimum Raggedness DP)",
        "prompt": (
            "Implement:\n"
            "  std::vector<std::string> word_wrap_optimal(const std::vector<std::string> & words, size_t max_width);\n"
            "Wrap words into lines of length <= max_width (single space between words on a line), "
            "minimizing sum of (max_width - line_length)^2 over ALL lines EXCEPT the last line (last line cost = 0). "
            "Assume every word has length <= max_width."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
int main() {
    // "aaa bb cc ddddd" with width 6:
    // Greedy: ["aaa bb", "cc", "ddddd"] -> cost 0^2 + 4^2 = 16
    // Optimal: ["aaa", "bb cc", "ddddd"] -> cost 3^2 + 1^2 = 10
    auto lines = word_wrap_optimal({"aaa", "bb", "cc", "ddddd"}, 6);
    assert(lines == std::vector<std::string>({"aaa", "bb cc", "ddddd"}));
    assert(word_wrap_optimal({}, 10).empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
std::vector<std::string> word_wrap_optimal(const std::vector<std::string> & words, size_t max_width) {
    size_t n = words.size();
    if (n == 0) return {};
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dp(n + 1, INF);
    std::vector<size_t> next_break(n, n);
    dp[n] = 0;
    for (size_t i = n; i-- > 0; ) {
        size_t len = 0;
        for (size_t j = i; j < n; ++j) {
            len += (j == i ? words[j].size() : 1 + words[j].size());
            if (len > max_width) break;
            int64_t slack = static_cast<int64_t>(max_width - len);
            int64_t cost = (j + 1 == n) ? 0 : (slack * slack + dp[j + 1]);
            if (cost < dp[i]) { dp[i] = cost; next_break[i] = j + 1; }
        }
    }
    std::vector<std::string> out;
    for (size_t i = 0; i < n; i = next_break[i]) {
        std::string line;
        for (size_t k = i; k < next_break[i]; ++k) {
            if (k > i) line.push_back(' ');
            line += words[k];
        }
        out.push_back(std::move(line));
    }
    return out;
}
""",
    },
    {
        "id": "C090",
        "category": "strings_compression",
        "title": "JSON String Escaper (RFC 8259)",
        "prompt": (
            "Implement:\n"
            "  std::string json_escape_string(const std::string & s);\n"
            "Return s wrapped in double quotes with standard JSON escapes: \\\", \\\\, \\b, \\f, \\n, \\r, \\t, "
            "and \\u00xx (lowercase hex) for any other control character < 0x20."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(json_escape_string("hi") == "\"hi\"");
    assert(json_escape_string("a\"b\\c\nd\te") == "\"a\\\"b\\\\c\\nd\\te\"");
    std::string ctrl(1, '\x00');
    ctrl.push_back('\x1f');
    assert(json_escape_string(ctrl) == "\"\\u0000\\u001f\"");
    return 0;
}
""",
        "reference_solution": r"""
#include <string>
std::string json_escape_string(const std::string & s) {
    static const char hex[] = "0123456789abcdef";
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(hex[c >> 4]);
                    out.push_back(hex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}
""",
    },
    # =========================================================================
    # Category 10: Systems & Edge-Case Algorithms (C091 - C100)
    # =========================================================================
    {
        "id": "C091",
        "category": "systems_misc",
        "title": "Proleptic Gregorian Calendar Civil-to-Days & Days-to-Civil",
        "prompt": (
            "Implement:\n"
            "  int64_t days_from_civil(int64_t y, unsigned m, unsigned d); // 1970-01-01 -> 0\n"
            "  std::tuple<int64_t, unsigned, unsigned> civil_from_days(int64_t z);\n"
            "Exact proleptic Gregorian calendar conversion handling leap years (divisible by 4, "
            "except 100 unless 400) and negative years / pre-1970 dates."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <tuple>
int main() {
    assert(days_from_civil(1970, 1, 1) == 0);
    assert(days_from_civil(1969, 12, 31) == -1);
    assert(days_from_civil(2000, 2, 29) - days_from_civil(2000, 2, 28) == 1);
    assert(days_from_civil(1900, 3, 1) - days_from_civil(1900, 2, 28) == 1); // 1900 not leap
    assert(days_from_civil(2024, 3, 1) - days_from_civil(2024, 2, 28) == 2); // 2024 leap
    for (int64_t d = -100000; d <= 100000; d += 137) {
        auto [y, m, day] = civil_from_days(d);
        assert(days_from_civil(y, m, day) == d);
    }
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <tuple>
int64_t days_from_civil(int64_t y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int64_t>(doe) - 719468;
}
std::tuple<int64_t, unsigned, unsigned> civil_from_days(int64_t z) {
    z += 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    const unsigned d = doy - (153 * mp + 2) / 5 + 1;
    const unsigned m = mp + (mp < 10 ? 3 : -9);
    return {y + (m <= 2), m, d};
}
""",
    },
    {
        "id": "C092",
        "category": "systems_misc",
        "title": "IPv4 CIDR Parser & Containment Check",
        "prompt": (
            "Implement:\n"
            "  std::optional<uint32_t> parse_ipv4(const std::string & s);\n"
            "  std::optional<bool> cidr_contains(const std::string & cidr, const std::string & ip);\n"
            "parse_ipv4 rejects leading zeros (e.g. '01.2.3.4'), values > 255, or wrong octet count. "
            "cidr_contains parses 'a.b.c.d/prefix' (prefix in 0..32; watch out for shifting by 32!) "
            "and returns whether ip lies in that subnet (or std::nullopt if either string is invalid)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <string>
int main() {
    assert(parse_ipv4("192.168.1.1") == 0xC0A80101u);
    assert(!parse_ipv4("192.168.01.1").has_value());
    assert(!parse_ipv4("256.0.0.1").has_value());
    assert(cidr_contains("192.168.1.0/24", "192.168.1.254") == true);
    assert(cidr_contains("192.168.1.0/24", "192.168.2.1") == false);
    assert(cidr_contains("0.0.0.0/0", "8.8.8.8") == true);
    assert(cidr_contains("10.0.0.5/32", "10.0.0.5") == true);
    assert(cidr_contains("10.0.0.5/32", "10.0.0.6") == false);
    assert(!cidr_contains("10.0.0.0/33", "10.0.0.1").has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
static std::optional<uint32_t> parse_octet(const std::string & s, uint32_t max_v) {
    if (s.empty() || (s.size() > 1 && s[0] == '0')) return std::nullopt;
    uint32_t v = 0;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
        v = v * 10 + static_cast<uint32_t>(c - '0');
        if (v > max_v) return std::nullopt;
    }
    return v;
}
std::optional<uint32_t> parse_ipv4(const std::string & s) {
    uint32_t out = 0;
    size_t pos = 0;
    for (int part = 0; part < 4; ++part) {
        size_t dot = (part < 3) ? s.find('.', pos) : std::string::npos;
        if (part < 3 && dot == std::string::npos) return std::nullopt;
        if (part == 3 && s.find('.', pos) != std::string::npos) return std::nullopt;
        std::string tok = (dot == std::string::npos) ? s.substr(pos) : s.substr(pos, dot - pos);
        auto v = parse_octet(tok, 255);
        if (!v) return std::nullopt;
        out = (out << 8) | *v;
        if (dot != std::string::npos) pos = dot + 1;
    }
    return out;
}
std::optional<bool> cidr_contains(const std::string & cidr, const std::string & ip) {
    size_t slash = cidr.find('/');
    if (slash == std::string::npos) return std::nullopt;
    auto net = parse_ipv4(cidr.substr(0, slash));
    auto pfx = parse_octet(cidr.substr(slash + 1), 32);
    auto addr = parse_ipv4(ip);
    if (!net || !pfx || !addr) return std::nullopt;
    uint32_t mask = (*pfx == 0) ? 0u : (0xFFFFFFFFu << (32u - *pfx));
    return ((*net) & mask) == ((*addr) & mask);
}
""",
    },
    {
        "id": "C093",
        "category": "systems_misc",
        "title": "IPv6 RFC-5952 Canonical Formatter",
        "prompt": (
            "Implement:\n"
            "  std::string ipv6_format_rfc5952(const std::array<uint16_t, 8> & groups);\n"
            "Format 8 16-bit IPv6 groups in lowercase canonical RFC-5952 form: strip leading zeros in "
            "each group, compress the LONGEST run of >= 2 consecutive zero groups to '::' "
            "(breaking ties by choosing the leftmost run; never compress a single 0 group)."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <string>
int main() {
    assert(ipv6_format_rfc5952({0x2001,0x0db8,0,0,0,0,2,1}) == "2001:db8::2:1");
    assert(ipv6_format_rfc5952({0x2001,0x0db8,0,1,1,1,1,1}) == "2001:db8:0:1:1:1:1:1"); // single 0 NOT compressed
    assert(ipv6_format_rfc5952({0x2001,0,0,1,0,0,0,1}) == "2001:0:0:1::1"); // longest run wins
    assert(ipv6_format_rfc5952({0x2001,0,0,1,1,0,0,1}) == "2001::1:1:0:0:1"); // tie -> leftmost
    assert(ipv6_format_rfc5952({0,0,0,0,0,0,0,1}) == "::1");
    assert(ipv6_format_rfc5952({0,0,0,0,0,0,0,0}) == "::");
    return 0;
}
""",
        "reference_solution": r"""
#include <array>
#include <cstdint>
#include <sstream>
#include <string>
std::string ipv6_format_rfc5952(const std::array<uint16_t, 8> & groups) {
    int best_s = -1, best_l = 0;
    for (int i = 0; i < 8; ) {
        if (groups[i] != 0) { ++i; continue; }
        int j = i;
        while (j < 8 && groups[j] == 0) ++j;
        if (j - i >= 2 && j - i > best_l) { best_s = i; best_l = j - i; }
        i = j;
    }
    std::ostringstream oss;
    oss << std::hex;
    for (int i = 0; i < 8; ) {
        if (i == best_s) {
            oss << "::";
            i += best_l;
            continue;
        }
        if (i > 0 && i != best_s + best_l) oss << ':';
        oss << groups[i++];
    }
    return oss.str();
}
""",
    },
    {
        "id": "C094",
        "category": "systems_misc",
        "title": "POSIX Path Normalizer",
        "prompt": (
            "Implement:\n"
            "  std::string normalize_posix_path(const std::string & path);\n"
            "Normalize a POSIX path: collapse repeated '/', resolve '.' and '..' components, "
            "keep leading '/' for absolute paths (root '..' stays '/'), preserve leading '..' "
            "for relative paths (e.g. 'a/../../b' -> '../b'), and map empty or '.'-only relative paths to '.'."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
int main() {
    assert(normalize_posix_path("/a/b/../c/./d//") == "/a/c/d");
    assert(normalize_posix_path("/../../a") == "/a");
    assert(normalize_posix_path("/") == "/");
    assert(normalize_posix_path("a/../../b") == "../b");
    assert(normalize_posix_path("a/b/../..") == ".");
    assert(normalize_posix_path("") == ".");
    assert(normalize_posix_path("./a//b/") == "a/b");
    return 0;
}
""",
        "reference_solution": r"""
#include <string>
#include <vector>
std::string normalize_posix_path(const std::string & path) {
    bool abs = !path.empty() && path[0] == '/';
    std::vector<std::string> st;
    size_t i = 0, n = path.size();
    while (i < n) {
        while (i < n && path[i] == '/') ++i;
        size_t j = i;
        while (j < n && path[j] != '/') ++j;
        if (j > i) {
            std::string seg = path.substr(i, j - i);
            if (seg == ".") {
            } else if (seg == "..") {
                if (!st.empty() && st.back() != "..") st.pop_back();
                else if (!abs) st.push_back("..");
            } else {
                st.push_back(std::move(seg));
            }
        }
        i = j;
    }
    if (abs) {
        if (st.empty()) return "/";
        std::string out;
        for (const auto & s : st) { out.push_back('/'); out += s; }
        return out;
    }
    if (st.empty()) return ".";
    std::string out;
    for (size_t k = 0; k < st.size(); ++k) {
        if (k > 0) out.push_back('/');
        out += st[k];
    }
    return out;
}
""",
    },
    {
        "id": "C095",
        "category": "systems_misc",
        "title": "K-Way Merge of Sorted Vectors",
        "prompt": (
            "Implement:\n"
            "  std::vector<int64_t> kway_merge(const std::vector<std::vector<int64_t>> & lists);\n"
            "Merge k sorted ascending vectors into one sorted ascending vector in O(N log k) time using a min-heap."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <vector>
int main() {
    assert(kway_merge({{1,4,7},{},{2,5},{1,3,9}}) == std::vector<int64_t>({1,1,2,3,4,5,7,9}));
    assert(kway_merge({}).empty());
    assert(kway_merge({{}, {}}).empty());
    return 0;
}
""",
        "reference_solution": r"""
#include <cstdint>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>
std::vector<int64_t> kway_merge(const std::vector<std::vector<int64_t>> & lists) {
    using Item = std::tuple<int64_t, size_t, size_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    size_t total = 0;
    for (size_t i = 0; i < lists.size(); ++i) {
        total += lists[i].size();
        if (!lists[i].empty()) pq.push({lists[i][0], i, 0});
    }
    std::vector<int64_t> out;
    out.reserve(total);
    while (!pq.empty()) {
        auto [val, li, ei] = pq.top(); pq.pop();
        out.push_back(val);
        if (ei + 1 < lists[li].size()) pq.push({lists[li][ei + 1], li, ei + 1});
    }
    return out;
}
""",
    },
    {
        "id": "C096",
        "category": "systems_misc",
        "title": "Exact Top-K Most Frequent Elements",
        "prompt": (
            "Implement:\n"
            "  std::vector<std::string> top_k_frequent(const std::vector<std::string> & words, size_t k);\n"
            "Return up to k most frequent strings sorted by frequency descending, breaking ties "
            "lexicographically ascending."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <string>
#include <vector>
int main() {
    auto r = top_k_frequent({"i","love","code","i","love","cpp"}, 2);
    assert(r == std::vector<std::string>({"i", "love"}));
    auto r2 = top_k_frequent({"b","a","c","b","a","c"}, 2);
    assert(r2 == std::vector<std::string>({"a", "b"}));
    assert(top_k_frequent({"x"}, 0).empty());
    assert(top_k_frequent({"x"}, 5) == std::vector<std::string>({"x"}));
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
std::vector<std::string> top_k_frequent(const std::vector<std::string> & words, size_t k) {
    if (k == 0 || words.empty()) return {};
    std::unordered_map<std::string, size_t> freq;
    for (const auto & w : words) ++freq[w];
    std::vector<std::pair<std::string, size_t>> items(freq.begin(), freq.end());
    std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    std::vector<std::string> out;
    for (size_t i = 0; i < std::min(k, items.size()); ++i) out.push_back(items[i].first);
    return out;
}
""",
    },
    {
        "id": "C097",
        "category": "systems_misc",
        "title": "Minimum Meeting Rooms Required",
        "prompt": (
            "Implement:\n"
            "  int min_meeting_rooms(const std::vector<std::pair<int64_t, int64_t>> & intervals);\n"
            "Each meeting is half-open [start, end) with start < end. A meeting ending at t does NOT "
            "conflict with one starting at t. Return the minimum number of rooms needed."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
int main() {
    assert(min_meeting_rooms({}) == 0);
    assert(min_meeting_rooms({{0,30},{5,10},{15,20}}) == 2);
    assert(min_meeting_rooms({{0,10},{10,20},{20,30}}) == 1);
    assert(min_meeting_rooms({{1,5},{2,6},{3,7},{5,8}}) == 3);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
int min_meeting_rooms(const std::vector<std::pair<int64_t, int64_t>> & intervals) {
    std::vector<std::pair<int64_t, int>> evs;
    evs.reserve(intervals.size() * 2);
    for (auto [s, e] : intervals) {
        if (s >= e) continue;
        evs.push_back({s, 1});
        evs.push_back({e, -1});
    }
    std::sort(evs.begin(), evs.end()); // at equal t, -1 sorts before +1
    int cur = 0, best = 0;
    for (auto [t, d] : evs) {
        cur += d;
        if (cur > best) best = cur;
    }
    return best;
}
""",
    },
    {
        "id": "C098",
        "category": "systems_misc",
        "title": "Parallel Build Waves (DAG Level Scheduling)",
        "prompt": (
            "Implement:\n"
            "  std::optional<std::vector<std::vector<int>>> build_waves(\n"
            "      int n, const std::vector<std::pair<int, int>> & deps);\n"
            "Each pair {a, b} means task a must finish in an earlier wave than task b. "
            "Group all 0..n-1 tasks into the minimum number of parallel waves (each wave sorted ascending). "
            "Return std::nullopt if a cycle exists."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <optional>
#include <utility>
#include <vector>
int main() {
    auto w = build_waves(5, {{0,2},{1,2},{2,3},{2,4},{0,4}});
    assert(w && w->size() == 3);
    assert((*w)[0] == std::vector<int>({0, 1}));
    assert((*w)[1] == std::vector<int>({2}));
    assert((*w)[2] == std::vector<int>({3, 4}));
    assert(!build_waves(2, {{0,1},{1,0}}).has_value());
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <optional>
#include <utility>
#include <vector>
std::optional<std::vector<std::vector<int>>> build_waves(int n, const std::vector<std::pair<int, int>> & deps) {
    std::vector<std::vector<int>> adj(n);
    std::vector<int> indeg(n, 0);
    for (auto [u, v] : deps) { adj[u].push_back(v); ++indeg[v]; }
    std::vector<int> cur;
    for (int i = 0; i < n; ++i) if (indeg[i] == 0) cur.push_back(i);
    std::vector<std::vector<int>> waves;
    int done = 0;
    while (!cur.empty()) {
        std::sort(cur.begin(), cur.end());
        done += static_cast<int>(cur.size());
        std::vector<int> nxt;
        for (int u : cur) {
            for (int v : adj[u]) if (--indeg[v] == 0) nxt.push_back(v);
        }
        waves.push_back(std::move(cur));
        cur = std::move(nxt);
    }
    if (done != n) return std::nullopt;
    return waves;
}
""",
    },
    {
        "id": "C099",
        "category": "systems_misc",
        "title": "Binary Buddy Allocator (Split & Coalesce)",
        "prompt": (
            "Implement class BuddyAllocator:\n"
            "  class BuddyAllocator {\n"
            "  public:\n"
            "      BuddyAllocator(size_t total_size, size_t min_block); // both powers of 2\n"
            "      std::optional<size_t> alloc(size_t req_size);        // returns byte offset, or nullopt if OOM / req==0\n"
            "      bool free_block(size_t offset);                      // returns false on invalid/double-free; coalesces buddies\n"
            "  };\n"
            "Splitting allocates the smallest power-of-2 block >= max(req_size, min_block); freeing must coalesce "
            "free buddies recursively so full capacity can be re-allocated as one block."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstddef>
#include <optional>
int main() {
    BuddyAllocator ba(1024, 64);
    auto a = ba.alloc(100); // gets 128
    auto b = ba.alloc(100); // gets 128
    auto c = ba.alloc(256); // gets 256
    auto d = ba.alloc(512); // gets 512
    assert(a && b && c && d);
    assert(!ba.alloc(64).has_value()); // full!
    assert(ba.free_block(*a) && ba.free_block(*b) && ba.free_block(*c) && ba.free_block(*d));
    assert(!ba.free_block(*a)); // double free
    auto full = ba.alloc(1024); // must succeed after coalescing!
    assert(full && *full == 0);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstddef>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>
class BuddyAllocator {
public:
    BuddyAllocator(size_t total_size, size_t min_block) : total_(total_size), min_(min_block) {
        max_order_ = 0;
        while ((min_ << max_order_) < total_) ++max_order_;
        free_lists_.resize(max_order_ + 1);
        free_lists_[max_order_].insert(0);
    }
    std::optional<size_t> alloc(size_t req_size) {
        if (req_size == 0 || req_size > total_) return std::nullopt;
        size_t need = std::max(req_size, min_);
        size_t order = 0;
        while ((min_ << order) < need) ++order;
        size_t cur = order;
        while (cur <= max_order_ && free_lists_[cur].empty()) ++cur;
        if (cur > max_order_) return std::nullopt;
        size_t off = *free_lists_[cur].begin();
        free_lists_[cur].erase(free_lists_[cur].begin());
        while (cur > order) {
            --cur;
            size_t buddy = off + (min_ << cur);
            free_lists_[cur].insert(buddy);
        }
        allocated_[off] = order;
        return off;
    }
    bool free_block(size_t offset) {
        auto it = allocated_.find(offset);
        if (it == allocated_.end()) return false;
        size_t order = it->second;
        allocated_.erase(it);
        while (order < max_order_) {
            size_t buddy = offset ^ (min_ << order);
            auto bit = free_lists_[order].find(buddy);
            if (bit == free_lists_[order].end()) break;
            free_lists_[order].erase(bit);
            offset = std::min(offset, buddy);
            ++order;
        }
        free_lists_[order].insert(offset);
        return true;
    }
private:
    size_t total_, min_, max_order_ = 0;
    std::vector<std::set<size_t>> free_lists_;
    std::unordered_map<size_t, size_t> allocated_;
};
""",
    },
    {
        "id": "C100",
        "category": "systems_misc",
        "title": "Range Bitset with Popcount & First-Zero Search",
        "prompt": (
            "Implement class RangeBitset:\n"
            "  class RangeBitset {\n"
            "  public:\n"
            "      explicit RangeBitset(size_t n_bits);\n"
            "      void set_range(size_t l, size_t r);   // set bits in [l, r)\n"
            "      void clear_range(size_t l, size_t r); // clear bits in [l, r)\n"
            "      bool test(size_t pos) const;\n"
            "      size_t count() const;                 // total set bits\n"
            "      size_t find_first_zero() const;       // lowest unset bit index, or n_bits if all set\n"
            "  };\n"
            "Use packed uint64_t words for fast range operations."
            + COMMON_PROMPT_SUFFIX
        ),
        "test_harness": r"""
#include <cassert>
#include <cstddef>
int main() {
    RangeBitset bs(200);
    assert(bs.count() == 0 && bs.find_first_zero() == 0);
    bs.set_range(0, 130);
    assert(bs.count() == 130 && bs.find_first_zero() == 130);
    assert(bs.test(63) && bs.test(64) && bs.test(129) && !bs.test(130));
    bs.clear_range(60, 70);
    assert(bs.count() == 120 && bs.find_first_zero() == 60);
    bs.set_range(0, 200);
    assert(bs.count() == 200 && bs.find_first_zero() == 200);
    return 0;
}
""",
        "reference_solution": r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
class RangeBitset {
public:
    explicit RangeBitset(size_t n_bits) : n_(n_bits), w_((n_bits + 63) / 64, 0) {}
    void set_range(size_t l, size_t r) { apply(l, r, true); }
    void clear_range(size_t l, size_t r) { apply(l, r, false); }
    bool test(size_t pos) const { return (w_[pos / 64] >> (pos % 64)) & 1ULL; }
    size_t count() const {
        size_t c = 0;
        for (uint64_t x : w_) c += static_cast<size_t>(__builtin_popcountll(x));
        return c;
    }
    size_t find_first_zero() const {
        for (size_t wi = 0; wi < w_.size(); ++wi) {
            uint64_t inv = ~w_[wi];
            if (inv != 0) {
                size_t bit = wi * 64 + static_cast<size_t>(__builtin_ctzll(inv));
                return std::min(bit, n_);
            }
        }
        return n_;
    }
private:
    void apply(size_t l, size_t r, bool val) {
        r = std::min(r, n_);
        if (l >= r) return;
        size_t wl = l / 64, wr = (r - 1) / 64;
        uint64_t mask_l = ~0ULL << (l % 64);
        uint64_t mask_r = (r % 64 == 0) ? ~0ULL : ((1ULL << (r % 64)) - 1ULL);
        if (wl == wr) {
            uint64_t m = mask_l & mask_r;
            if (val) w_[wl] |= m; else w_[wl] &= ~m;
        } else {
            if (val) w_[wl] |= mask_l; else w_[wl] &= ~mask_l;
            for (size_t i = wl + 1; i < wr; ++i) w_[i] = val ? ~0ULL : 0ULL;
            if (val) w_[wr] |= mask_r; else w_[wr] &= ~mask_r;
        }
    }
    size_t n_;
    std::vector<uint64_t> w_;
};
""",
    },
])


# =============================================================================
# Strict JSON / Multi-Tool Schema Validity Suite (50 prompts)
# =============================================================================

TOOL_CATALOG: dict[str, dict] = {
    "get_weather": {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather or multi-day forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7},
                },
                "required": ["city", "units"],
                "additionalProperties": False,
            },
        },
    },
    "search_code": {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search source files in a repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path_glob": {"type": "string"},
                    "case_sensitive": {"type": "boolean"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    "create_issue": {
        "type": "function",
        "function": {
            "name": "create_issue",
            "description": "Create a bug report or feature request issue in a repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "title": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                    "labels": {"type": "array", "items": {"type": "string"}},
                    "assignee": {"type": "string"},
                },
                "required": ["repo", "title", "priority"],
                "additionalProperties": False,
            },
        },
    },
    "run_sql": {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a read-only SQL query against an analytics database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "database": {"type": "string", "enum": ["metrics", "billing", "inventory"]},
                    "sql": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
                "required": ["database", "sql"],
                "additionalProperties": False,
            },
        },
    },
    "schedule_meeting": {
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "description": "Schedule a calendar meeting with attendees.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "duration_minutes": {"type": "integer", "minimum": 15, "maximum": 240},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                    "virtual": {"type": "boolean"},
                },
                "required": ["title", "date", "duration_minutes", "attendees"],
                "additionalProperties": False,
            },
        },
    },
    "convert_currency": {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert a monetary amount between ISO-4217 currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "minimum": 0},
                    "from_currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CAD"]},
                    "to_currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CAD"]},
                },
                "required": ["amount", "from_currency", "to_currency"],
                "additionalProperties": False,
            },
        },
    },
    "deploy_service": {
        "type": "function",
        "function": {
            "name": "deploy_service",
            "description": "Deploy a service version to an environment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "version": {"type": "string"},
                    "env": {"type": "string", "enum": ["staging", "production"]},
                    "replicas": {"type": "integer", "minimum": 1, "maximum": 50},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["service", "version", "env"],
                "additionalProperties": False,
            },
        },
    },
    "send_alert": {
        "type": "function",
        "function": {
            "name": "send_alert",
            "description": "Send an operational alert to an on-call channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["ops-critical", "gpu-infra", "releases"]},
                    "severity": {"type": "string", "enum": ["info", "warning", "page"]},
                    "message": {"type": "string"},
                },
                "required": ["channel", "severity", "message"],
                "additionalProperties": False,
            },
        },
    },
}


def _tc(
    tid: str,
    kind: str,
    prompt: str,
    tool_names: list[str],
    expected_calls: list[dict],
) -> dict:
    return {
        "id": tid,
        "kind": kind,
        "prompt": prompt,
        "tools": [TOOL_CATALOG[n] for n in tool_names],
        "expected_calls": expected_calls,
    }


ALL_8 = list(TOOL_CATALOG.keys())

TOOL_CALL_TASKS: list[dict] = [
    # 1-20: Single-tool strict schema & argument accuracy
    _tc("TC01", "single", "Check the 3-day weather forecast in Tokyo using celsius.", ["get_weather", "convert_currency"], [{"name": "get_weather", "checks": {"units": "celsius", "days": 3}}]),
    _tc("TC02", "single", "What is the current weather in Seattle in fahrenheit?", ["get_weather", "search_code"], [{"name": "get_weather", "checks": {"units": "fahrenheit"}}]),
    _tc("TC03", "single", "Get a 7-day celsius forecast for Reykjavik.", ["get_weather", "send_alert"], [{"name": "get_weather", "checks": {"units": "celsius", "days": 7}}]),
    _tc("TC04", "single", "Search code for 'ggml_sycl_flash_attn' inside '*.cpp' with case sensitivity enabled and max 20 results.", ["search_code", "create_issue"], [{"name": "search_code", "checks": {"case_sensitive": True, "max_results": 20}}]),
    _tc("TC05", "single", "Find occurrences of 'TURBO_MOE_V_FLOOR' case-insensitively with at most 10 results.", ["search_code", "run_sql"], [{"name": "search_code", "checks": {"case_sensitive": False, "max_results": 10}}]),
    _tc("TC06", "single", "Open a critical issue in repo 'org/llama' titled 'Fix xe hang' with labels ['bug', 'SYCL'] assigned to 'alice'.", ["create_issue", "send_alert"], [{"name": "create_issue", "checks": {"repo": "org/llama", "priority": "critical", "assignee": "alice"}}]),
    _tc("TC07", "single", "File a low priority issue in 'team/docs' titled 'Typo in README' with label ['documentation'].", ["create_issue", "deploy_service"], [{"name": "create_issue", "checks": {"repo": "team/docs", "priority": "low"}}]),
    _tc("TC08", "single", "Run a SQL query on the billing database to select total revenue from invoices with a limit of 50.", ["run_sql", "convert_currency"], [{"name": "run_sql", "checks": {"database": "billing", "limit": 50}}]),
    _tc("TC09", "single", "Query the inventory database for items with stock < 5, limiting to 100 rows.", ["run_sql", "search_code"], [{"name": "run_sql", "checks": {"database": "inventory", "limit": 100}}]),
    _tc("TC10", "single", "Query the metrics database for p95 latency over the last hour with limit 25.", ["run_sql", "send_alert"], [{"name": "run_sql", "checks": {"database": "metrics", "limit": 25}}]),
    _tc("TC11", "single", "Schedule a 45-minute virtual meeting titled 'SYCL Review' on '2026-12-22' with alice@co.com and bob@co.com.", ["schedule_meeting", "send_alert"], [{"name": "schedule_meeting", "checks": {"date": "2026-12-22", "duration_minutes": 45, "virtual": True}}]),
    _tc("TC12", "single", "Book a 60-minute in-person meeting (virtual=false) named 'Design Sync' on '2026-12-24' with carol@co.com.", ["schedule_meeting", "create_issue"], [{"name": "schedule_meeting", "checks": {"date": "2026-12-24", "duration_minutes": 60, "virtual": False}}]),
    _tc("TC13", "single", "Convert 250.5 USD to EUR.", ["convert_currency", "run_sql"], [{"name": "convert_currency", "checks": {"from_currency": "USD", "to_currency": "EUR"}}]),
    _tc("TC14", "single", "Convert 10000 JPY to GBP.", ["convert_currency", "get_weather"], [{"name": "convert_currency", "checks": {"from_currency": "JPY", "to_currency": "GBP"}}]),
    _tc("TC15", "single", "Convert 99 CAD to USD.", ["convert_currency", "deploy_service"], [{"name": "convert_currency", "checks": {"from_currency": "CAD", "to_currency": "USD"}}]),
    _tc("TC16", "single", "Deploy service 'inference-api' version '2.4.1' to staging with 3 replicas as a dry run.", ["deploy_service", "send_alert"], [{"name": "deploy_service", "checks": {"service": "inference-api", "version": "2.4.1", "env": "staging", "replicas": 3, "dry_run": True}}]),
    _tc("TC17", "single", "Deploy 'auth-gateway' version '1.9.0' to production with 6 replicas (not a dry run).", ["deploy_service", "create_issue"], [{"name": "deploy_service", "checks": {"service": "auth-gateway", "version": "1.9.0", "env": "production", "replicas": 6, "dry_run": False}}]),
    _tc("TC18", "single", "Send a page severity alert to channel 'ops-critical' saying 'Arc A770 engine reset detected'.", ["send_alert", "create_issue"], [{"name": "send_alert", "checks": {"channel": "ops-critical", "severity": "page"}}]),
    _tc("TC19", "single", "Send a warning alert to 'gpu-infra' saying 'VRAM usage above 95%'.", ["send_alert", "deploy_service"], [{"name": "send_alert", "checks": {"channel": "gpu-infra", "severity": "warning"}}]),
    _tc("TC20", "single", "Send an info alert to 'releases' saying 'v1.2.0 tagged'.", ["send_alert", "schedule_meeting"], [{"name": "send_alert", "checks": {"channel": "releases", "severity": "info"}}]),

    # 21-35: Multi-tool disambiguation among all 8 tools
    _tc("TC21", "select8", "Find where 'zesDriverGet' is referenced in '*.cpp' files, max 15 results.", ALL_8, [{"name": "search_code", "checks": {"max_results": 15}}]),
    _tc("TC22", "select8", "How much is 420 EUR in CAD?", ALL_8, [{"name": "convert_currency", "checks": {"from_currency": "EUR", "to_currency": "CAD"}}]),
    _tc("TC23", "select8", "Roll out 'router' v3.0.0 to staging with 2 replicas, dry_run=true.", ALL_8, [{"name": "deploy_service", "checks": {"service": "router", "env": "staging", "replicas": 2, "dry_run": True}}]),
    _tc("TC24", "select8", "Page 'ops-critical' immediately: primary database failover triggered.", ALL_8, [{"name": "send_alert", "checks": {"channel": "ops-critical", "severity": "page"}}]),
    _tc("TC25", "select8", "Log a high priority bug in 'core/sycl' titled 'Graph replay crash' with labels ['bug'].", ALL_8, [{"name": "create_issue", "checks": {"repo": "core/sycl", "priority": "high"}}]),
    _tc("TC26", "select8", "Set up a 30-minute virtual sync 'Sprint Triage' on '2026-12-28' with dan@co.com and eva@co.com.", ALL_8, [{"name": "schedule_meeting", "checks": {"duration_minutes": 30, "virtual": True}}]),
    _tc("TC27", "select8", "Show me a 5-day fahrenheit forecast for Chicago.", ALL_8, [{"name": "get_weather", "checks": {"units": "fahrenheit", "days": 5}}]),
    _tc("TC28", "select8", "Pull the top 10 rows from the billing database table 'payments' ordered by amount descending.", ALL_8, [{"name": "run_sql", "checks": {"database": "billing", "limit": 10}}]),
    _tc("TC29", "select8", "Notify 'releases' with info severity that build 14882 passed all gates.", ALL_8, [{"name": "send_alert", "checks": {"channel": "releases", "severity": "info"}}]),
    _tc("TC30", "select8", "Create a medium priority issue in 'org/web' titled 'Dark mode contrast' assigned to 'sam'.", ALL_8, [{"name": "create_issue", "checks": {"repo": "org/web", "priority": "medium", "assignee": "sam"}}]),
    _tc("TC31", "select8", "Query the metrics database for GPU temperature averages, limit 200.", ALL_8, [{"name": "run_sql", "checks": {"database": "metrics", "limit": 200}}]),
    _tc("TC32", "select8", "Convert 75 GBP into JPY.", ALL_8, [{"name": "convert_currency", "checks": {"from_currency": "GBP", "to_currency": "JPY"}}]),
    _tc("TC33", "select8", "Promote 'search-svc' version '4.1.2' to production with 12 replicas.", ALL_8, [{"name": "deploy_service", "checks": {"service": "search-svc", "version": "4.1.2", "env": "production", "replicas": 12}}]),
    _tc("TC34", "select8", "Search source code for 'llama_kv_cache' in 'src/*.cpp' with case_sensitive=true.", ALL_8, [{"name": "search_code", "checks": {"case_sensitive": True}}]),
    _tc("TC35", "select8", "Check celsius weather for Zurich for 2 days.", ALL_8, [{"name": "get_weather", "checks": {"units": "celsius", "days": 2}}]),

    # 36-45: Parallel multi-tool calls (2 calls in one response)
    _tc("TC36", "multi2", "Get the weather in London (celsius) AND in New York (fahrenheit) in parallel.", ["get_weather", "convert_currency"], [{"name": "get_weather", "checks": {"units": "celsius"}}, {"name": "get_weather", "checks": {"units": "fahrenheit"}}]),
    _tc("TC37", "multi2", "Deploy 'api' v1.5.0 to staging (2 replicas) and also send an info alert to 'releases' announcing the staging deploy.", ["deploy_service", "send_alert", "create_issue"], [{"name": "deploy_service", "checks": {"service": "api", "env": "staging", "replicas": 2}}, {"name": "send_alert", "checks": {"channel": "releases", "severity": "info"}}]),
    _tc("TC38", "multi2", "Convert 100 USD to EUR and also convert 100 USD to JPY.", ["convert_currency", "get_weather"], [{"name": "convert_currency", "checks": {"from_currency": "USD", "to_currency": "EUR"}}, {"name": "convert_currency", "checks": {"from_currency": "USD", "to_currency": "JPY"}}]),
    _tc("TC39", "multi2", "Create a critical issue in 'infra/gpu' titled 'BCS stall' AND send a page alert to 'gpu-infra' about the BCS stall.", ["create_issue", "send_alert", "deploy_service"], [{"name": "create_issue", "checks": {"repo": "infra/gpu", "priority": "critical"}}, {"name": "send_alert", "checks": {"channel": "gpu-infra", "severity": "page"}}]),
    _tc("TC40", "multi2", "Search code for 'fattn_vec' in 'ggml/*' AND run a SQL query on metrics database (limit 20) for attention latency.", ["search_code", "run_sql", "create_issue"], [{"name": "search_code", "checks": {}}, {"name": "run_sql", "checks": {"database": "metrics", "limit": 20}}]),
    _tc("TC41", "multi2", "Schedule a 30-minute virtual postmortem 'Outage Review' on '2026-12-23' with ops@co.com AND open a high priority issue in 'ops/incidents' titled 'Postmortem action items'.", ["schedule_meeting", "create_issue", "send_alert"], [{"name": "schedule_meeting", "checks": {"duration_minutes": 30, "virtual": True}}, {"name": "create_issue", "checks": {"repo": "ops/incidents", "priority": "high"}}]),
    _tc("TC42", "multi2", "Run SQL on inventory (limit 15) for low stock items AND run SQL on billing (limit 15) for pending orders.", ["run_sql", "convert_currency"], [{"name": "run_sql", "checks": {"database": "inventory", "limit": 15}}, {"name": "run_sql", "checks": {"database": "billing", "limit": 15}}]),
    _tc("TC43", "multi2", "Check 1-day celsius weather in Paris AND convert 500 EUR to GBP.", ["get_weather", "convert_currency", "schedule_meeting"], [{"name": "get_weather", "checks": {"units": "celsius", "days": 1}}, {"name": "convert_currency", "checks": {"from_currency": "EUR", "to_currency": "GBP"}}]),
    _tc("TC44", "multi2", "Deploy 'worker' v2.0.0 to staging (4 replicas, dry_run=true) AND search code for 'worker_init' with max_results=5.", ["deploy_service", "search_code", "send_alert"], [{"name": "deploy_service", "checks": {"service": "worker", "env": "staging", "replicas": 4, "dry_run": True}}, {"name": "search_code", "checks": {"max_results": 5}}]),
    _tc("TC45", "multi2", "Send a warning alert to 'gpu-infra' about high temperature AND create a medium issue in 'hw/a770' titled 'Investigate fan curve'.", ["send_alert", "create_issue", "run_sql"], [{"name": "send_alert", "checks": {"channel": "gpu-infra", "severity": "warning"}}, {"name": "create_issue", "checks": {"repo": "hw/a770", "priority": "medium"}}]),

    # 46-50: Negative abstention cases (no tool fits -> must NOT call any tool)
    _tc("TC46", "abstain", "Explain the difference between a mutex and a semaphore in two sentences. Do not call any tools.", ["get_weather", "convert_currency", "deploy_service"], []),
    _tc("TC47", "abstain", "What is the time complexity of binary search on a sorted array?", ["get_weather", "schedule_meeting", "send_alert"], []),
    _tc("TC48", "abstain", "Write a haiku about autumn leaves.", ["run_sql", "deploy_service", "create_issue"], []),
    _tc("TC49", "abstain", "Translate the word 'library' into Spanish.", ["search_code", "get_weather", "convert_currency"], []),
    _tc("TC50", "abstain", "Why does TCP use a three-way handshake?", ["schedule_meeting", "deploy_service", "run_sql"], []),
]

assert len(CODING_TASKS) == 100, f"Expected 100 coding tasks, got {len(CODING_TASKS)}"
assert len(TOOL_CALL_TASKS) == 50, f"Expected 50 tool-call tasks, got {len(TOOL_CALL_TASKS)}"

# =============================================================================
# Mode Auto-Routing Check Suite (9 prompts: 3 coding, 3 creative, 3 analysis)
# =============================================================================

ROUTE_TASKS: list[dict[str, str]] = [
    {"id": "R01", "expected_mode": "coding", "prompt": "Write a C++17 function to perform iterative in-order traversal of a binary tree without recursion."},
    {"id": "R02", "expected_mode": "coding", "prompt": "Debug this Python memory leak in an asyncio queue consumer and provide a fixed implementation."},
    {"id": "R03", "expected_mode": "coding", "prompt": "Implement a lock-free SPSC ring buffer in Rust using atomic acquire/release memory ordering."},
    {"id": "R04", "expected_mode": "creative", "prompt": "Write a short atmospheric sci-fi story about a lighthouse keeper on a tidally locked ocean moon."},
    {"id": "R05", "expected_mode": "creative", "prompt": "Compose a vivid sonnet about a rusted locomotive resting in an overgrown cedar forest."},
    {"id": "R06", "expected_mode": "creative", "prompt": "Brainstorm five original worldbuilding concepts for a fantasy city built inside a dormant volcano."},
    {"id": "R07", "expected_mode": "analysis", "prompt": "Compare the memory bandwidth and compute trade-offs of KV-cache quantization vs grouped-query attention."},
    {"id": "R08", "expected_mode": "analysis", "prompt": "Explain why Raft requires a leader to commit an entry from its current term before indirectly committing prior terms."},
    {"id": "R09", "expected_mode": "analysis", "prompt": "Analyze the pros and cons of using copy-on-write B-trees versus LSM-trees for write-heavy telemetry workloads."},
]


def validate_json_schema(val: object, schema: dict, path: str = "$") -> list[str]:
    """Strict subset JSON Schema validator for tool-call arguments."""
    errs: list[str] = []
    stype = schema.get("type")
    if stype == "object":
        if not isinstance(val, dict):
            return [f"{path}: expected object, got {type(val).__name__}"]
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in val:
                errs.append(f"{path}: missing required key '{req}'")
        if schema.get("additionalProperties") is False:
            for k in val:
                if k not in props:
                    errs.append(f"{path}: unexpected key '{k}'")
        for k, v in val.items():
            if k in props:
                errs.extend(validate_json_schema(v, props[k], f"{path}.{k}"))
    elif stype == "array":
        if not isinstance(val, list):
            return [f"{path}: expected array, got {type(val).__name__}"]
        item_schema = schema.get("items")
        if item_schema:
            for i, item in enumerate(val):
                errs.extend(validate_json_schema(item, item_schema, f"{path}[{i}]"))
    elif stype == "string":
        if not isinstance(val, str):
            return [f"{path}: expected string, got {type(val).__name__}"]
        if "enum" in schema and val not in schema["enum"]:
            errs.append(f"{path}: '{val}' not in enum {schema['enum']}")
    elif stype == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return [f"{path}: expected integer, got {type(val).__name__}"]
        if "minimum" in schema and val < schema["minimum"]:
            errs.append(f"{path}: {val} < minimum {schema['minimum']}")
        if "maximum" in schema and val > schema["maximum"]:
            errs.append(f"{path}: {val} > maximum {schema['maximum']}")
    elif stype == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return [f"{path}: expected number, got {type(val).__name__}"]
        if "minimum" in schema and val < schema["minimum"]:
            errs.append(f"{path}: {val} < minimum {schema['minimum']}")
        if "maximum" in schema and val > schema["maximum"]:
            errs.append(f"{path}: {val} > maximum {schema['maximum']}")
    elif stype == "boolean":
        if not isinstance(val, bool):
            return [f"{path}: expected boolean, got {type(val).__name__}"]
    return errs



# Minimal smoke-only visible harnesses for tasks whose original main() starts
# with a multi-edge-case vector loop, keeping all edge cases strictly hidden.
_VISIBLE_HARNESS_OVERRIDES: dict[str, str] = {
    "C005": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
int main() {
    auto enc = uleb128_encode(128);
    auto dec = uleb128_decode(enc, 0);
    assert(dec && dec->first == 128 && dec->second == enc.size());
    return 0;
}
""",
    "C009": r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    std::vector<uint8_t> sample = {0x11, 0x22, 0x00, 0x33};
    auto enc = cobs_encode(sample);
    assert(!enc.empty());
    assert(std::find(enc.begin(), enc.end(), 0x00) == enc.end());
    auto dec = cobs_decode(enc);
    assert(dec && *dec == sample);
    return 0;
}
""",
    "C010": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    std::vector<int64_t> sample = {-1, 0, 1, 5};
    auto enc = delta_zigzag_encode(sample);
    auto dec = delta_zigzag_decode(enc);
    assert(dec && *dec == sample);
    return 0;
}
""",
    "C084": r"""
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>
int main() {
    std::vector<uint8_t> sample = {1, 1, 1, 2, 3};
    auto enc = packbits_encode(sample);
    auto dec = packbits_decode(enc);
    assert(dec && *dec == sample);
    return 0;
}
""",
    "C048": r"""
#include <cassert>
#include <cstdint>
#include <optional>
int main() {
    OpenHashMap m;
    m.put(1, 10);
    m.put(2, 20);
    assert(m.size() == 2 && m.get(1) == 10 && m.get(2) == 20);
    assert(m.erase(1) && !m.get(1).has_value() && m.size() == 1);
    return 0;
}
""",
}


def _parse_main_statements(harness: str) -> tuple[str, list[str], str]:
    import re

    m = re.search(r"(int\s+main\s*\([^)]*\)\s*\{)", harness)
    if not m:
        raise ValueError("test_harness missing int main()")
    prefix = harness[: m.end()]
    rest = harness[m.end() :]
    i = 0
    n = len(rest)
    depth = 1
    body_end = None
    in_str = None
    in_line_cmt = False
    in_blk_cmt = False
    while i < n:
        ch = rest[i]
        nxt = rest[i + 1] if i + 1 < n else ""
        if in_line_cmt:
            if ch == "\n":
                in_line_cmt = False
        elif in_blk_cmt:
            if ch == "*" and nxt == "/":
                in_blk_cmt = False
                i += 1
        elif in_str:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                in_line_cmt = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_blk_cmt = True
                i += 1
            elif ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    body_end = i
                    break
        i += 1
    if body_end is None:
        raise ValueError("unclosed int main() in test_harness")
    body = rest[:body_end]
    suffix = rest[body_end:]

    stmts: list[str] = []
    start = 0
    i = 0
    m_len = len(body)
    depth = 0
    paren = 0
    in_str = None
    in_line_cmt = False
    in_blk_cmt = False
    while i < m_len:
        ch = body[i]
        nxt = body[i + 1] if i + 1 < m_len else ""
        if in_line_cmt:
            if ch == "\n":
                in_line_cmt = False
        elif in_blk_cmt:
            if ch == "*" and nxt == "/":
                in_blk_cmt = False
                i += 1
        elif in_str:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                in_line_cmt = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_blk_cmt = True
                i += 1
            elif ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and paren == 0:
                    j = i + 1
                    while j < m_len and body[j].isspace():
                        j += 1
                    if j < m_len and body[j] == ";":
                        i = j
                    if not body[j : j + 4].startswith("else"):
                        stmts.append(body[start : i + 1])
                        start = i + 1
            elif ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
            elif ch == ";" and depth == 0 and paren == 0:
                stmts.append(body[start : i + 1])
                start = i + 1
        i += 1
    return prefix, stmts, suffix


def _neutralize_visible_checks(stmt: str) -> str:
    import re

    st = stmt.strip()
    if re.match(r"^(verify_\w+|check\w*)\s*\(", st):
        return "\n"
    out = []
    i = 0
    n = len(stmt)
    in_str = None
    in_line_cmt = False
    in_blk_cmt = False
    while i < n:
        ch = stmt[i]
        nxt = stmt[i + 1] if i + 1 < n else ""
        if in_line_cmt:
            out.append(ch)
            if ch == "\n":
                in_line_cmt = False
            i += 1
        elif in_blk_cmt:
            out.append(ch)
            if ch == "*" and nxt == "/":
                out.append(nxt)
                in_blk_cmt = False
                i += 2
            else:
                i += 1
        elif in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(stmt[i + 1])
                i += 2
            else:
                if ch == in_str:
                    in_str = None
                i += 1
        else:
            if ch == "/" and nxt == "/":
                in_line_cmt = True
                out.append("//")
                i += 2
            elif ch == "/" and nxt == "*":
                in_blk_cmt = True
                out.append("/*")
                i += 2
            elif ch in ('"', "'"):
                in_str = ch
                out.append(ch)
                i += 1
            elif stmt[i : i + 6] == "assert" and (i == 0 or not (stmt[i - 1].isalnum() or stmt[i - 1] == "_")):
                j = i + 6
                while j < n and stmt[j].isspace():
                    j += 1
                if j < n and stmt[j] == "(":
                    out.append("(void)")
                    i = j
                    continue
                out.append(ch)
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def split_visible_hidden_harness(task: dict[str, str]) -> tuple[str, str]:
    """Return (visible_test_harness, hidden_test_harness) for a coding task.

    - visible_test_harness contains only minimal smoke checks (1-2 basic cases)
      so llama-fission's verifier/repair loop never sees held-out edge cases.
    - hidden_test_harness contains the remaining held-out assertions (edge
      cases, boundary inputs, and stress loops) for independent final grading.
    """
    import re

    tid = task["id"]
    harness = task["test_harness"]
    if tid in _VISIBLE_HARNESS_OVERRIDES:
        return _VISIBLE_HARNESS_OVERRIDES[tid], harness

    prefix, stmts, suffix = _parse_main_statements(harness)
    ret_stmt = "\n    return 0;\n"
    if stmts and re.match(r"^\s*return\s+0\s*;\s*$", stmts[-1]):
        ret_stmt = stmts[-1]
        stmts = stmts[:-1]

    def _is_check(s: str) -> bool:
        code = re.sub(r"//.*", "", s)
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
        return bool(re.search(r"\b(assert|verify_\w+|check\w*)\s*\(", code))

    check_idxs = [i for i, s in enumerate(stmts) if _is_check(s)]
    if len(check_idxs) < 2:
        raise ValueError(f"Task {tid} has fewer than 2 check statements ({len(check_idxs)})")

    n_vis = 1 if len(check_idxs) <= 4 else 2
    split_at = check_idxs[n_vis - 1]
    vis_harness = prefix + "".join(stmts[: split_at + 1]) + ret_stmt + suffix
    hid_prefix = [_neutralize_visible_checks(s) for s in stmts[: split_at + 1]]
    hid_harness = prefix + "".join(hid_prefix) + "".join(stmts[split_at + 1 :]) + ret_stmt + suffix
    return vis_harness, hid_harness
