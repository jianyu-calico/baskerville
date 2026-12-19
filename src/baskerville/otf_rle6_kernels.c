/*
 * Fast C kernels for Position-Major 1 bp Sparse/RLE6 Tile Store (true --snap 1).
 *
 * Compile:
 *   gcc -O3 -march=native -shared -fPIC otf_rle6_kernels.c -lm -o libotf_rle6_kernels.so
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float FP16_TO_FP32[65536];
static int FP16_LUT_READY = 0;

static inline float fp16_bits_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

/* IEEE 754 round-to-nearest-even float32 -> float16 bits */
static inline uint16_t fp32_to_fp16_bits(float val) {
    uint32_t f;
    memcpy(&f, &val, sizeof(uint32_t));
    uint32_t sign = (f >> 16) & 0x8000u;
    uint32_t exp  = (f >> 23) & 0xFFu;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp == 255) {
        if (mant != 0) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t)sign;
        }
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half = 1u << (shift - 1);
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = mant & rem_mask;
        uint32_t res = mant >> shift;
        if (rem > half || (rem == half && (res & 1u))) {
            res++;
        }
        return (uint16_t)(sign | res);
    }
    uint32_t rem = mant & 0x1FFFu;
    uint32_t res = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res++;
        if (res == 0x0400u) {
            res = 0;
            new_exp++;
            if (new_exp >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | res);
}

void init_fp16_lut(void) {
    if (FP16_LUT_READY) return;
    for (int i = 0; i < 65536; i++) {
        FP16_TO_FP32[i] = fp16_bits_to_fp32((uint16_t)i);
    }
    FP16_LUT_READY = 1;
}

/*
 * Encode 1 bp float16 tile (viewed as uint16_t) into packed RLE6 triples:
 *   out_runs[3*r + 0] = rel_start   (0..tile_len-1)
 *   out_runs[3*r + 1] = run_len - 1 (0..65535 -> length 1..65536)
 *   out_runs[3*r + 2] = val_fp16
 * Returns number of non-zero runs.
 */
int32_t encode_rle6_tile(
    const uint16_t *arr,
    int32_t tile_len,
    uint16_t *out_runs
) {
    int32_t n_runs = 0;
    int32_t i = 0;
    while (i < tile_len) {
        uint16_t v = arr[i];
        if ((v & 0x7FFFu) == 0) {
            i++;
            continue;
        }
        int32_t start = i;
        i++;
        while (i < tile_len && arr[i] == v) {
            i++;
        }
        int32_t rlen = i - start;
        out_runs[3 * n_runs + 0] = (uint16_t)start;
        out_runs[3 * n_runs + 1] = (uint16_t)(rlen - 1);
        out_runs[3 * n_runs + 2] = v;
        n_runs++;
    }
    return n_runs;
}

/*
 * Direct-to-32bp pooling from a contiguous buffer of position-major RLE6 tiles.
 * Exact for arbitrary --snap 1 window start win_start_bp (a % 32 in {0..31}).
 */
void pool_rle6_tiles_to_32bp(
    const uint8_t *tile_buf,
    const uint64_t *rel_tile_offs,
    int32_t n_tiles,
    int32_t tile_bp,
    int64_t tile_start_bp,
    int64_t win_start_bp,
    int32_t win_len_bp,
    int32_t pool_width,
    int32_t n_tracks,
    float *out_sums
) {
    if (!FP16_LUT_READY) init_fp16_lut();
    const int32_t n_bins = win_len_bp / pool_width;
    const int64_t win_end_bp = win_start_bp + win_len_bp;
    const int32_t shift = 5;
    const int is_pw32 = (pool_width == 32);

    memset(out_sums, 0, (size_t)n_tracks * (size_t)n_bins * sizeof(float));

    for (int32_t m = 0; m < n_tiles; m++) {
        const uint8_t *tptr = tile_buf + rel_tile_offs[m];
        const uint32_t *run_offs = (const uint32_t *)tptr;
        const uint16_t *runs = (const uint16_t *)(tptr + (size_t)(n_tracks + 1) * sizeof(uint32_t));
        const int64_t t_origin = tile_start_bp + (int64_t)m * (int64_t)tile_bp;

        int64_t clip_lo = win_start_bp > t_origin ? win_start_bp : t_origin;
        int64_t clip_hi = win_end_bp < (t_origin + tile_bp) ? win_end_bp : (t_origin + tile_bp);
        if (clip_lo >= clip_hi) continue;

        for (int32_t t = 0; t < n_tracks; t++) {
            uint32_t r0 = run_offs[t];
            uint32_t r1 = run_offs[t + 1];
            if (r0 == r1) continue;
            float *y_t = out_sums + (size_t)t * (size_t)n_bins;

            for (uint32_t r = r0; r < r1; r++) {
                int64_t p = t_origin + (int64_t)runs[3 * r + 0];
                int64_t q = p + (int64_t)runs[3 * r + 1] + 1;
                if (q <= clip_lo) continue;
                if (p >= clip_hi) break;
                if (p < clip_lo) p = clip_lo;
                if (q > clip_hi) q = clip_hi;

                float v = FP16_TO_FP32[runs[3 * r + 2]];
                int32_t rp = (int32_t)(p - win_start_bp);
                int32_t rq = (int32_t)(q - win_start_bp);

                if (is_pw32) {
                    int32_t k0 = rp >> shift;
                    int32_t k1 = (rq - 1) >> shift;
                    if (k0 == k1) {
                        y_t[k0] += (float)(rq - rp) * v;
                    } else {
                        int32_t b0_end = (k0 + 1) << shift;
                        y_t[k0] += (float)(b0_end - rp) * v;
                        float v32 = 32.0f * v;
                        for (int32_t k = k0 + 1; k < k1; k++) {
                            y_t[k] += v32;
                        }
                        int32_t b1_start = k1 << shift;
                        y_t[k1] += (float)(rq - b1_start) * v;
                    }
                } else {
                    int32_t k0 = rp / pool_width;
                    int32_t k1 = (rq - 1) / pool_width;
                    if (k0 == k1) {
                        y_t[k0] += (float)(rq - rp) * v;
                    } else {
                        int32_t b0_end = (k0 + 1) * pool_width;
                        y_t[k0] += (float)(b0_end - rp) * v;
                        float vpw = (float)pool_width * v;
                        for (int32_t k = k0 + 1; k < k1; k++) {
                            y_t[k] += vpw;
                        }
                        int32_t b1_start = k1 * pool_width;
                        y_t[k1] += (float)(rq - b1_start) * v;
                    }
                }
            }
        }
    }
}

/* Fast in-place quickselect for float array (exact per-window umap median) */
static float quickselect_f32(float *arr, int32_t n, int32_t k) {
    int32_t left = 0, right = n - 1;
    while (left < right) {
        int32_t mid = left + ((right - left) >> 1);
        if (arr[mid] < arr[left]) { float tmp = arr[left]; arr[left] = arr[mid]; arr[mid] = tmp; }
        if (arr[right] < arr[left]) { float tmp = arr[left]; arr[left] = arr[right]; arr[right] = tmp; }
        if (arr[mid] < arr[right]) { float tmp = arr[mid]; arr[mid] = arr[right]; arr[right] = tmp; }
        float pivot = arr[right];
        int32_t i = left;
        for (int32_t j = left; j < right; j++) {
            if (arr[j] <= pivot) {
                float tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
                i++;
            }
        }
        float tmp = arr[i]; arr[i] = arr[right]; arr[right] = tmp;
        if (i == k) return arr[k];
        if (i < k) left = i + 1;
        else right = i - 1;
    }
    return arr[left];
}

/*
 * Exact E022 post-pooling transform + fp16 + optional exact per-window umap_clip
 * + optional around(3) + optional RC/strand_pair, outputting directly in
 * Baskerville's native (T, N_bins) fp16 layout (ZERO transpose!).
 *
 * If do_rc == 0: writes directly to out_fp16_tn (tmp_fp16_tn unused).
 * If do_rc == 1: writes forward rows to tmp_fp16_tn, then remaps via strand_pair
 *                and reverses bins into out_fp16_tn.
 */
void transform_32bp_tn(
    float *sums_tn,              /* (T, N_bins) float32; read-only */
    int32_t n_tracks,
    int32_t n_bins,
    int32_t pool_width,
    const float *scales,
    const int8_t *sum_stat_codes,
    const float *clip_softs,     /* < 0 means None */
    const float *clips,          /* < 0 means None */
    const float *extreme_clips,  /* < 0 means None */
    const uint8_t *umap_mask,    /* NULL or uint8_t[n_bins] */
    int32_t has_umap,
    int32_t do_round3,
    int32_t do_rc,
    const int32_t *strand_pair,
    uint16_t *tmp_fp16_tn,       /* scratch (T, N_bins) uint16_t (used when do_rc=1) */
    float *tmp_med_buf,          /* scratch (N_bins) float32 for quickselect */
    uint16_t *out_fp16_tn        /* output (T, N_bins) uint16_t */
) {
    if (!FP16_LUT_READY) init_fp16_lut();
    const float inv_pw = 1.0f / (float)pool_width;
    const float fp16_max = 65504.0f;
    const float fp16_min = -65504.0f;
    uint16_t *dst_fwd = do_rc ? tmp_fp16_tn : out_fp16_tn;

    for (int32_t t = 0; t < n_tracks; t++) {
        const float *row = sums_tn + (size_t)t * (size_t)n_bins;
        uint16_t *row_h = dst_fwd + (size_t)t * (size_t)n_bins;
        const float sc = scales[t];
        const int8_t st = sum_stat_codes[t];
        const float cs = clip_softs[t];
        const float cl = clips[t];
        const float ec = extreme_clips[t];
        const int use_cs = (cs >= 0.0f);
        const int use_cl = (cl >= 0.0f);
        const int use_ec = (ec >= 0.0f);

        int32_t n_zero_or_neg = 0;
        int32_t n_zero = 0;

        for (int32_t k = 0; k < n_bins; k++) {
            float y = row[k] * sc;
            if (st == 0) {
                y = -1.0f + sqrtf(1.0f + y);
            } else if (st == 1) {
                y = y * inv_pw;
            }
            if (use_cs && y > cs) {
                y = cs - 1.0f + sqrtf(y - cs + 1.0f);
            }
            if (use_cl) {
                if (y > cl) y = cl;
                else if (y < -cl) y = -cl;
            }
            if (use_ec) {
                if (y > ec) y = ec;
                else if (y < -ec) y = -ec;
            }
            if (y > fp16_max) y = fp16_max;
            else if (y < fp16_min) y = fp16_min;

            uint16_t h = fp32_to_fp16_bits(y);
            row_h[k] = h;
            if ((h & 0x7FFFu) == 0) {
                n_zero++;
                n_zero_or_neg++;
            } else if (h & 0x8000u) {
                n_zero_or_neg++;
            }
        }

        if (has_umap && umap_mask != NULL) {
            float med;
            if (n_zero > (n_bins >> 1) && n_zero_or_neg == n_zero) {
                med = 0.0f;
            } else {
                for (int32_t k = 0; k < n_bins; k++) {
                    tmp_med_buf[k] = FP16_TO_FP32[row_h[k]];
                }
                if (n_bins & 1) {
                    med = quickselect_f32(tmp_med_buf, n_bins, n_bins >> 1);
                } else {
                    float hi = quickselect_f32(tmp_med_buf, n_bins, n_bins >> 1);
                    float lo = tmp_med_buf[0];
                    int32_t half = n_bins >> 1;
                    for (int32_t k = 1; k < half; k++) {
                        if (tmp_med_buf[k] > lo) lo = tmp_med_buf[k];
                    }
                    med = 0.5f * (lo + hi);
                }
            }
            uint16_t med_h = fp32_to_fp16_bits(med);
            for (int32_t k = 0; k < n_bins; k++) {
                if (umap_mask[k]) {
                    float v = FP16_TO_FP32[row_h[k]];
                    if (v > med) {
                        row_h[k] = med_h;
                    }
                }
            }
        }

        if (do_round3) {
            for (int32_t k = 0; k < n_bins; k++) {
                float v = FP16_TO_FP32[row_h[k]];
                float vr = nearbyintf(v * 1000.0f) * 0.001f;
                row_h[k] = fp32_to_fp16_bits(vr);
            }
        }
    }

    if (do_rc) {
        for (int32_t t = 0; t < n_tracks; t++) {
            int32_t src_t = strand_pair[t];
            const uint16_t *src = tmp_fp16_tn + (size_t)src_t * (size_t)n_bins;
            uint16_t *dst = out_fp16_tn + (size_t)t * (size_t)n_bins;
            for (int32_t k = 0; k < n_bins; k++) {
                dst[k] = src[n_bins - 1 - k];
            }
        }
    }
}

/*
 * Fast uint8 DNA index (0=A, 1=C, 2=G, 3=T, >=4=N) -> (4, L) float16 one-hot.
 * Matches SeqDataset's channels-first (4, L) half tensor bit-for-bit.
 */
void seqi_to_1hot_fp16(
    const uint8_t *seqi,
    int32_t seq_len,
    uint16_t *out_4L
) {
    memset(out_4L, 0, (size_t)4 * (size_t)seq_len * sizeof(uint16_t));
    uint16_t *c0 = out_4L;
    uint16_t *c1 = out_4L + (size_t)seq_len;
    uint16_t *c2 = out_4L + (size_t)2 * (size_t)seq_len;
    uint16_t *c3 = out_4L + (size_t)3 * (size_t)seq_len;
    const uint16_t ONE_FP16 = 0x3C00u; /* 1.0 in IEEE 754 float16 */
    for (int32_t i = 0; i < seq_len; i++) {
        uint8_t b = seqi[i];
        if (b == 0) c0[i] = ONE_FP16;
        else if (b == 1) c1[i] = ONE_FP16;
        else if (b == 2) c2[i] = ONE_FP16;
        else if (b == 3) c3[i] = ONE_FP16;
    }
}
