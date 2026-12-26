// InviolusOCR ILX1 Zero-Alloc C++17 Decoder for ESP32-P4 / ESP32-S3 (XIP Flash mmap)
// Implements:
//   1. O(log N) binary search over sorted UTF-8 word pool in Flash (ILX1 format)
//   2. Turkish-aware UTF-8 lowercasing, case-consistency check, and suffix stripping
//   3. Quantized Char-4gram FNV-1a hash lookup in Flash
//   4. Fixed-memory CTC Prefix Beam Search (zero heap allocation) + ILX1 rescoring
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <algorithm>

namespace inviolus_ocr {

static constexpr int kMaxBeam   = 16;
static constexpr int kMaxTopK   = 5;
static constexpr int kMaxLen    = 32;   // max decoded characters per line
static constexpr int kTimeSteps = 64;
static constexpr int kNumClass  = 90;   // 0=pad, 1..88=alphabet, 89=blank
static constexpr int kBlankId   = 89;

// UTF-8 strings for IDs 1..88 (matching ocr/scripts/train.py ALPHABET)
static const char* const kIdToUtf8[kNumClass] = {
    "", // 0 pad
    "0","1","2","3","4","5","6","7","8","9",
    "a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z",
    "A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    " ","\xC3\xA7","\xC4\x9F","\xC4\xB1","\xC4\xB0","\xC3\xB6","\xC5\x9F","\xC3\xBC",
    "\xC3\x87","\xC4\x9E","\xC3\x96","\xC5\x9E","\xC3\x9C",
    ".",",",":",";","!","?","-","_","/","(",")","'","%",
    "" // 89 blank
};

static inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint32_t fnv1a_32(const uint8_t* data, size_t len) {
    uint32_t h = 0x811C9DC5u;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 0x01000193u;
    }
    return h;
}

static inline float log_add(float a, float b) {
    if (a <= -1e29f) return b;
    if (b <= -1e29f) return a;
    if (a > b) return a + log1pf(expf(b - a));
    return b + log1pf(expf(a - b));
}

static inline size_t utf8_char_len(const uint8_t* p, size_t byte_len) {
    size_t chars = 0;
    for (size_t i = 0; i < byte_len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) ++chars;
    }
    return chars;
}

// ILX1 binary Flash lexicon view (0 RAM)
struct Ilx1Lexicon {
    const uint8_t* idx_ptr  = nullptr;
    const uint8_t* pool_ptr = nullptr;
    const uint8_t* ng_ptr   = nullptr;
    uint32_t n_words  = 0;
    uint32_t n_ngrams = 0;

    bool init(const uint8_t* blob, size_t blob_len) {
        if (!blob || blob_len < 16) return false;
        if (blob[0] != 'I' || blob[1] != 'L' || blob[2] != 'X' || blob[3] != '1') return false;
        n_words  = read_u32_le(blob + 4);
        n_ngrams = read_u32_le(blob + 8);
        uint32_t pool_bytes = read_u32_le(blob + 12);
        size_t need = 16u + (size_t)n_words * 4u + (size_t)pool_bytes + (size_t)n_ngrams * 5u;
        if (need != blob_len) return false;
        idx_ptr  = blob + 16;
        pool_ptr = idx_ptr + (size_t)n_words * 4u;
        ng_ptr   = pool_ptr + (size_t)pool_bytes;
        return true;
    }

    // Returns log10(freq) >= 0.0f if found, or -1.0f if OOV
    float lookup_word(const uint8_t* utf8, size_t len) const {
        if (!n_words || len == 0 || len > 255) return -1.0f;
        int32_t lo = 0, hi = (int32_t)n_words - 1;
        while (lo <= hi) {
            int32_t mid = (lo + hi) >> 1;
            uint32_t entry = read_u32_le(idx_ptr + (size_t)mid * 4u);
            uint32_t off = entry >> 8;
            uint8_t  fq  = (uint8_t)(entry & 0xFFu);
            uint8_t wlen = pool_ptr[off];
            const uint8_t* cur = pool_ptr + off + 1;
            size_t min_l = len < wlen ? len : wlen;
            int cmp = memcmp(cur, utf8, min_l);
            if (cmp == 0) {
                if (wlen == len) return (float)fq / 32.0f;
                cmp = (wlen < len) ? -1 : 1;
            }
            if (cmp < 0) lo = mid + 1;
            else         hi = mid - 1;
        }
        return -1.0f;
    }

    // Lookup with Turkish inflectional suffix fallback (matches Python rescore_v2 exactly)
    float lookup_with_suffix(const uint8_t* utf8, size_t len, bool& is_exact) const {
        float fq = lookup_word(utf8, len);
        if (fq >= 0.0f) { is_exact = true; return fq; }
        is_exact = false;
        size_t wchars = utf8_char_len(utf8, len);
        if (wchars < 5) return -1.0f;
        static const char* const kSuf[] = {
            "lar\xC4\xB1ndan","lerinden","lar\xC4\xB1nda","lerinde","lar\xC4\xB1m\xC4\xB1z","lerimiz",
            "lardan","lerden","lar\xC4\xB1na","lerine","lar\xC4\xB1n\xC4\xB1","lerini",
            "daki","deki","taki","teki","ndan","nden","n\xC4\xB1n","nin","nun","n\xC3\xBCn",
            "lar","ler","dan","den","tan","ten","d\xC4\xB1r","dir","dur","d\xC3\xBCr",
            "t\xC4\xB1r","tir","tur","t\xC3\xBCr","l\xC4\xB1k","lik","luk","l\xC3\xBCk",
            "m\xC4\xB1\xC5\x9F","mi\xC5\x9F","mu\xC5\x9F","m\xC3\xBC\xC5\x9F",
            "yor","cak","cek","maz","mez","s\xC4\xB1z","siz","suz","s\xC3\xBCz",
            "da","de","ta","te","\xC4\xB1n","in","un","\xC3\xBCn","ya","ye","s\xC4\xB1","si","su","s\xC3\xBC",
            "la","le","na","ne","ca","ce","\xC3\xA7" "a","\xC3\xA7" "e","l\xC4\xB1","li","lu","l\xC3\xBC"
        };
        for (const char* s : kSuf) {
            size_t sl = strlen(s);
            size_t schars = utf8_char_len((const uint8_t*)s, sl);
            if (len > sl && wchars >= schars + 3 && memcmp(utf8 + (len - sl), s, sl) == 0) {
                float sf = lookup_word(utf8, len - sl);
                if (sf >= 0.0f) return sf * 0.7f;
            }
        }
        return -1.0f;
    }

    // Returns quantized logp of a 4-gram (or oov_lp = -6.9f)
    float lookup_ngram(uint32_t h, float oov_lp = -6.9f) const {
        if (!n_ngrams) return oov_lp;
        int32_t lo = 0, hi = (int32_t)n_ngrams - 1;
        while (lo <= hi) {
            int32_t mid = (lo + hi) >> 1;
            const uint8_t* p = ng_ptr + (size_t)mid * 5u;
            uint32_t cur_h = read_u32_le(p);
            if (cur_h == h) return (float)((int8_t)p[4]) / 16.0f;
            if (cur_h < h) lo = mid + 1;
            else           hi = mid - 1;
        }
        return oov_lp;
    }
};

// Turkish-aware lowercase for a single token ID (returns UTF-8 lowercase bytes and letter/upper flags)
static inline bool id_is_letter(uint8_t id, bool& is_upper, const char*& lower_utf8, size_t& lower_len) {
    if (id >= 11 && id <= 36) { // a..z
        is_upper = false;
        lower_utf8 = kIdToUtf8[id];
        lower_len = 1;
        return true;
    }
    if (id >= 37 && id <= 62) { // A..Z
        is_upper = true;
        if (id == 45) { // 'I' -> 'ı' (C4 B1)
            lower_utf8 = "\xC4\xB1";
            lower_len = 2;
        } else {
            lower_utf8 = kIdToUtf8[id - 26];
            lower_len = 1;
        }
        return true;
    }
    switch (id) {
        case 64: is_upper = false; lower_utf8 = "\xC3\xA7"; lower_len = 2; return true; // ç
        case 65: is_upper = false; lower_utf8 = "\xC4\x9F"; lower_len = 2; return true; // ğ
        case 66: is_upper = false; lower_utf8 = "\xC4\xB1"; lower_len = 2; return true; // ı
        case 67: is_upper = true;  lower_utf8 = "i";        lower_len = 1; return true; // İ -> i
        case 68: is_upper = false; lower_utf8 = "\xC3\xB6"; lower_len = 2; return true; // ö
        case 69: is_upper = false; lower_utf8 = "\xC5\x9F"; lower_len = 2; return true; // ş
        case 70: is_upper = false; lower_utf8 = "\xC3\xBC"; lower_len = 2; return true; // ü
        case 71: is_upper = true;  lower_utf8 = "\xC3\xA7"; lower_len = 2; return true; // Ç -> ç
        case 72: is_upper = true;  lower_utf8 = "\xC4\x9F"; lower_len = 2; return true; // Ğ -> ğ
        case 73: is_upper = true;  lower_utf8 = "\xC3\xB6"; lower_len = 2; return true; // Ö -> ö
        case 74: is_upper = true;  lower_utf8 = "\xC5\x9F"; lower_len = 2; return true; // Ş -> ş
        case 75: is_upper = true;  lower_utf8 = "\xC3\xBC"; lower_len = 2; return true; // Ü -> ü
        default: break;
    }
    return false;
}

// Helper: verify exact 1-based char map from ALPHABET string at runtime/compile-time
struct BeamEntry {
    uint8_t ids[kMaxLen];
    uint8_t len;
    float   pb;
    float   pnb;
    float   total() const { return log_add(pb, pnb); }
    bool same_prefix(const uint8_t* other, uint8_t olen) const {
        return len == olen && (len == 0 || memcmp(ids, other, len) == 0);
    }
};

struct BeamWorkspace {
    BeamEntry cur[kMaxBeam];
    BeamEntry nxt[kMaxBeam * (kMaxTopK + 2)];
    int cur_n = 0;

    static int find_or_add(BeamEntry* arr, int& count, int cap, const uint8_t* ids, uint8_t len) {
        for (int i = 0; i < count; ++i) {
            if (arr[i].same_prefix(ids, len)) return i;
        }
        if (count >= cap) return -1;
        arr[count].len = len;
        if (len) memcpy(arr[count].ids, ids, len);
        arr[count].pb  = -1e30f;
        arr[count].pnb = -1e30f;
        return count++;
    }

    // Run CTC prefix beam search directly on dequantized probabilities [T, C]
    int run_beam(const float* probs, int T, int C, int beam_w = 16, int top_k = 5) {
        if (beam_w > kMaxBeam) beam_w = kMaxBeam;
        if (top_k > kMaxTopK)  top_k  = kMaxTopK;

        cur_n = 1;
        cur[0].len = 0;
        cur[0].pb  = 0.0f;
        cur[0].pnb = -1e30f;

        const int nxt_cap = kMaxBeam * (kMaxTopK + 2);
        int top_ids[kMaxTopK];
        float top_vals[kMaxTopK];

        for (int t = 0; t < T; ++t) {
            const float* row = probs + t * C;
            float p_blank_raw = row[kBlankId];
            if (p_blank_raw < 1e-7f) p_blank_raw = 1e-7f;
            float lp_blank = logf(p_blank_raw);

            // Fast-path: blank > 0.995 skips expansion completely
            if (p_blank_raw > 0.995f) {
                for (int b = 0; b < cur_n; ++b) {
                    float pt = cur[b].total();
                    cur[b].pb  = pt + lp_blank;
                    cur[b].pnb = -1e30f;
                }
                continue;
            }

            // Find top_k non-blank, non-pad symbols
            for (int k = 0; k < top_k; ++k) { top_ids[k] = -1; top_vals[k] = -1.0f; }
            for (int c = 1; c < C; ++c) {
                if (c == kBlankId) continue;
                float v = row[c];
                if (v > top_vals[top_k - 1]) {
                    int pos = top_k - 1;
                    while (pos > 0 && v > top_vals[pos - 1]) {
                        top_vals[pos] = top_vals[pos - 1];
                        top_ids[pos]  = top_ids[pos - 1];
                        --pos;
                    }
                    top_vals[pos] = v;
                    top_ids[pos]  = c;
                }
            }

            int nxt_n = 0;
            uint8_t tmp_ids[kMaxLen];

            for (int b = 0; b < cur_n; ++b) {
                const BeamEntry& be = cur[b];
                float pt = be.total();

                // Blank transition
                int idx = find_or_add(nxt, nxt_n, nxt_cap, be.ids, be.len);
                if (idx >= 0) nxt[idx].pb = log_add(nxt[idx].pb, pt + lp_blank);

                uint8_t last_id = be.len ? be.ids[be.len - 1] : 0;
                for (int k = 0; k < top_k; ++k) {
                    int cid = top_ids[k];
                    if (cid <= 0 || top_vals[k] < 1e-5f) continue;
                    float lp = logf(top_vals[k]);
                    if (cid == last_id) {
                        int sidx = find_or_add(nxt, nxt_n, nxt_cap, be.ids, be.len);
                        if (sidx >= 0) nxt[sidx].pnb = log_add(nxt[sidx].pnb, be.pnb + lp);
                        if (be.pb > -1e29f && be.len < kMaxLen) {
                            memcpy(tmp_ids, be.ids, be.len);
                            tmp_ids[be.len] = (uint8_t)cid;
                            int eidx = find_or_add(nxt, nxt_n, nxt_cap, tmp_ids, (uint8_t)(be.len + 1));
                            if (eidx >= 0) nxt[eidx].pnb = log_add(nxt[eidx].pnb, be.pb + lp);
                        }
                    } else if (be.len < kMaxLen) {
                        memcpy(tmp_ids, be.ids, be.len);
                        tmp_ids[be.len] = (uint8_t)cid;
                        int eidx = find_or_add(nxt, nxt_n, nxt_cap, tmp_ids, (uint8_t)(be.len + 1));
                        if (eidx >= 0) nxt[eidx].pnb = log_add(nxt[eidx].pnb, pt + lp);
                    }
                }
            }

            // Partial sort top beam_w
            std::sort(nxt, nxt + nxt_n, [](const BeamEntry& a, const BeamEntry& b) {
                return a.total() > b.total();
            });
            cur_n = nxt_n < beam_w ? nxt_n : beam_w;
            for (int i = 0; i < cur_n; ++i) cur[i] = nxt[i];
        }
        return cur_n;
    }

    // Rescore beams with ILX1 Flash lexicon + Char-4gram LM + Case Consistency; returns winning beam index
    int rescore_ilx1(const Ilx1Lexicon& lex, float word_bonus = 2.0f, float freq_w = 0.35f,
                     float case_pen = 1.6f, float char_lm_w = 0.6f, float max_gap = 5.5f) const {
        if (cur_n == 0) return -1;
        float top_lp = cur[0].total();
        int best_i = 0;
        float best_sc = -1e30f;

        uint8_t wbuf[68];
        uint8_t ngbuf[56];
        size_t  cp_off[56];

        for (int i = 0; i < cur_n; ++i) {
            float lp = cur[i].total();
            if ((top_lp - lp) > max_gap) continue;
            float bonus = 0.0f;

            // Scan alphabetic word runs inside cur[i].ids
            int pos = 0;
            while (pos < cur[i].len) {
                int wlen_chars = 0;
                size_t wlen_bytes = 0;
                int upper_cnt = 0;
                bool first_upper = false;
                while (pos < cur[i].len) {
                    bool is_up = false;
                    const char* lu = nullptr;
                    size_t ll = 0;
                    if (!id_is_letter(cur[i].ids[pos], is_up, lu, ll)) break;
                    if (wlen_chars == 0) first_upper = is_up;
                    if (is_up) ++upper_cnt;
                    if (wlen_bytes + ll < sizeof(wbuf)) {
                        memcpy(wbuf + wlen_bytes, lu, ll);
                        wlen_bytes += ll;
                    }
                    ++wlen_chars;
                    ++pos;
                }
                if (wlen_chars >= 2) {
                    // Case consistency penalty for mixed-case words
                    if (wlen_chars >= 3) {
                        bool clean = (upper_cnt == 0) || (upper_cnt == wlen_chars) || (upper_cnt == 1 && first_upper);
                        if (!clean) bonus -= case_pen;
                    }
                    bool is_exact = false;
                    float fq = lex.lookup_with_suffix(wbuf, wlen_bytes, is_exact);
                    if (fq >= 0.0f) {
                        float scale = (wlen_chars == 2) ? 0.6f : 1.0f;
                        float base_b = is_exact ? word_bonus : (word_bonus * 0.5f);
                        bonus += scale * (base_b + freq_w * fq);
                    }
                    // Char 4-gram LM over UTF-8 codepoints (matches Python "^^^" + word + "$" exactly)
                    if (wlen_chars >= 3 && lex.n_ngrams > 0) {
                        ngbuf[0] = '^'; ngbuf[1] = '^'; ngbuf[2] = '^';
                        // Cap at 48 UTF-8 bytes without splitting a multi-byte codepoint
                        size_t copy_n = 0;
                        while (copy_n < wlen_bytes && copy_n < 48) {
                            size_t next_b = copy_n + 1;
                            while (next_b < wlen_bytes && (wbuf[next_b] & 0xC0u) == 0x80u) ++next_b;
                            if (next_b > 48) break;
                            copy_n = next_b;
                        }
                        memcpy(ngbuf + 3, wbuf, copy_n);
                        ngbuf[3 + copy_n] = '$';
                        size_t total_n = 4 + copy_n;
                        size_t n_cp = 0;
                        for (size_t b = 0; b < total_n; ++b) {
                            if ((ngbuf[b] & 0xC0u) != 0x80u && n_cp + 1 < 56) {
                                cp_off[n_cp++] = b;
                            }
                        }
                        cp_off[n_cp] = total_n;
                        float lm_sum = 0.0f;
                        int cnt = 0;
                        for (size_t k = 0; k + 4 <= n_cp; ++k) {
                            size_t s_off = cp_off[k];
                            size_t e_off = cp_off[k + 4];
                            lm_sum += lex.lookup_ngram(fnv1a_32(ngbuf + s_off, e_off - s_off));
                            ++cnt;
                        }
                        if (cnt > 0) bonus += char_lm_w * (lm_sum / (float)cnt);
                    }
                }
                ++pos;
            }
            float sc = lp + bonus;
            if (sc > best_sc) { best_sc = sc; best_i = i; }
        }
        return best_i;
    }
};

} // namespace inviolus_ocr
