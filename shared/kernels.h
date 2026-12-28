#pragma once
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Dot products for the Cortex-A72, which has no dot product instruction.
// They compute the same integers as llama.cpp but add several products in
// 16 bits before widening to 32 bits. Inputs are in the range -127 to 127.
namespace kernels {
constexpr int inputBytes = 292;  // scale, 256 values and 16 sums of 16 values each

struct Input {
    float scale;
    int8_t values[256];
    int16_t sums[16];
};

static inline float half(const void *data) {
    __fp16 number;
    memcpy(&number, data, sizeof number);
    return number;
}

// Fetches weights before they are needed.
static inline void prefetch(const uint8_t *data, int bytes) {
    for (int i = 0; i < bytes; i += 64) __builtin_prefetch(data + 768 + i, 0, 3);
}

// Adds a * b for 16 values. Each of the 8 results holds two products.
static inline int16x8_t products(uint8x16_t a, int8x16_t b) {
    const int8x16_t s = vreinterpretq_s8_u8(a);
    return vmlal_high_s8(vmull_s8(vget_low_s8(s), vget_low_s8(b)), s, b);
}
static inline int16x8_t addProducts(int16x8_t sum, uint8x16_t a, int8x16_t b) {
    const int8x16_t s = vreinterpretq_s8_u8(a);
    return vmlal_high_s8(vmlal_s8(sum, vget_low_s8(s), vget_low_s8(b)), s, b);
}

static inline int32x4_t multiplyAdd(int32x4_t total, int16x8_t a, int16x8_t b) {
    return vmlal_high_s16(vmlal_s16(total, vget_low_s16(a), vget_low_s16(b)), a, b);
}

// Q4_K and Q5_K pack eight 6-bit scales and eight 6-bit minimums into 12 bytes.
static inline void unpackScales(const uint8_t *data, uint8x8_t &scales, uint8x8_t &minimums) {
    uint32_t in[3];
    memcpy(in, data, sizeof in);
    const uint32_t s[2] = {in[0] & 0x3f3f3f3f, (in[2] & 0x0f0f0f0f) | ((in[0] >> 6) & 0x03030303) << 4};
    const uint32_t m[2] = {in[1] & 0x3f3f3f3f, ((in[2] >> 4) & 0x0f0f0f0f) | ((in[1] >> 6) & 0x03030303) << 4};
    scales = vreinterpret_u8_u32(vld1_u32(s));
    minimums = vreinterpret_u8_u32(vld1_u32(m));
}

static inline int32_t minimumSum(const Input &x, uint8x8_t minimums) {
    const int16x8_t sums = vpaddq_s16(vld1q_s16(x.sums), vld1q_s16(x.sums + 8));
    return vaddvq_s32(multiplyAdd(vdupq_n_s32(0), sums, vreinterpretq_s16_u16(vmovl_u8(minimums))));
}

static float dotQ4(int n, const uint8_t *w, const Input *x) {
    const uint8x16_t low = vdupq_n_u8(15);
    float result = 0;
    for (int block = 0; block < n / 256; ++block, w += 144) {
        prefetch(w, 144);
        uint8x8_t scales, minimums;
        unpackScales(w + 4, scales, minimums);
        const int8_t *v = x[block].values;
        int16x8_t part[8];
        for (int j = 0; j < 4; ++j, v += 64) {
            const uint8x16_t a = vld1q_u8(w + 16 + j * 32), b = vld1q_u8(w + 32 + j * 32);
            part[2 * j] = addProducts(products(vandq_u8(a, low), vld1q_s8(v)), vandq_u8(b, low), vld1q_s8(v + 16));
            part[2 * j + 1] = addProducts(products(vshrq_n_u8(a, 4), vld1q_s8(v + 32)), vshrq_n_u8(b, 4), vld1q_s8(v + 48));
        }
        // Two results per group of 32 values stay below 15 * 127 * 16 = 30480.
        const int16x8_t first = vpaddq_s16(vpaddq_s16(part[0], part[1]), vpaddq_s16(part[2], part[3]));
        const int16x8_t second = vpaddq_s16(vpaddq_s16(part[4], part[5]), vpaddq_s16(part[6], part[7]));
        const uint8x8x2_t twice = vzip_u8(scales, scales);
        int32x4_t total = multiplyAdd(vdupq_n_s32(0), first, vreinterpretq_s16_u16(vmovl_u8(twice.val[0])));
        total = multiplyAdd(total, second, vreinterpretq_s16_u16(vmovl_u8(twice.val[1])));
        result += x[block].scale * (half(w) * vaddvq_s32(total) - half(w + 2) * minimumSum(x[block], minimums));
    }
    return result;
}

static float dotQ5(int n, const uint8_t *w, const Input *x) {
    const uint8x16_t low = vdupq_n_u8(15), high = vdupq_n_u8(16);
    float result = 0;
    for (int block = 0; block < n / 256; ++block, w += 176) {
        prefetch(w, 176);
        uint8x8_t scales, minimums;
        unpackScales(w + 4, scales, minimums);
        const int16x8_t wide = vreinterpretq_s16_u16(vmovl_u8(scales));
        const int8_t *v = x[block].values;
        // The fifth bits of all 256 values, eight groups of 32.
        uint8x16_t h0 = vld1q_u8(w + 16), h1 = vld1q_u8(w + 32);
        int32x4_t total = vdupq_n_s32(0);
        int16_t scale[8];
        vst1q_s16(scale, wide);
        for (int j = 0; j < 4; ++j, v += 64) {
            const uint8x16_t a = vld1q_u8(w + 48 + j * 32), b = vld1q_u8(w + 64 + j * 32);
            const uint8x16_t a0 = vorrq_u8(vandq_u8(a, low), vandq_u8(vshlq_n_u8(h0, 4), high));
            const uint8x16_t b0 = vorrq_u8(vandq_u8(b, low), vandq_u8(vshlq_n_u8(h1, 4), high));
            const uint8x16_t a1 = vorrq_u8(vshrq_n_u8(a, 4), vandq_u8(vshlq_n_u8(h0, 3), high));
            const uint8x16_t b1 = vorrq_u8(vshrq_n_u8(b, 4), vandq_u8(vshlq_n_u8(h1, 3), high));
            h0 = vshrq_n_u8(h0, 2);
            h1 = vshrq_n_u8(h1, 2);
            const int16x8_t p0 = addProducts(products(a0, vld1q_s8(v)), b0, vld1q_s8(v + 16));
            const int16x8_t p1 = addProducts(products(a1, vld1q_s8(v + 32)), b1, vld1q_s8(v + 48));
            // Four results per group of 32 values stay below 31 * 127 * 8 = 31496.
            const int16x8_t both = vpaddq_s16(p0, p1);
            total = vmlal_n_s16(total, vget_low_s16(both), scale[2 * j]);
            total = vmlal_high_n_s16(total, both, scale[2 * j + 1]);
        }
        result += x[block].scale * (half(w) * vaddvq_s32(total) - half(w + 2) * minimumSum(x[block], minimums));
    }
    return result;
}

static float dotQ6(int n, const uint8_t *w, const Input *x) {
    const uint8x16_t low = vdupq_n_u8(15), high = vdupq_n_u8(48);
    float result = 0;
    for (int block = 0; block < n / 256; ++block, w += 210) {
        prefetch(w, 210);
        const int8_t *v = x[block].values;
        const int8x16_t scales = vld1q_s8(reinterpret_cast<const int8_t *>(w + 192));
        const int16x8_t scales0 = vmovl_s8(vget_low_s8(scales)), scales1 = vmovl_high_s8(scales);
        int16_t scale[16];
        vst1q_s16(scale, scales0);
        vst1q_s16(scale + 8, scales1);
        int32x4_t total = vdupq_n_s32(0);
        for (int j = 0; j < 2; ++j, v += 128) {
            const uint8_t *l = w + j * 64;
            const uint8x16_t h0 = vld1q_u8(w + 128 + j * 32), h1 = vld1q_u8(w + 144 + j * 32);
            const uint8x16_t l0 = vld1q_u8(l), l1 = vld1q_u8(l + 16), l2 = vld1q_u8(l + 32), l3 = vld1q_u8(l + 48);
            const uint8x16_t q[8] = {
                vorrq_u8(vandq_u8(l0, low), vandq_u8(vshlq_n_u8(h0, 4), high)),
                vorrq_u8(vandq_u8(l1, low), vandq_u8(vshlq_n_u8(h1, 4), high)),
                vorrq_u8(vandq_u8(l2, low), vandq_u8(vshlq_n_u8(h0, 2), high)),
                vorrq_u8(vandq_u8(l3, low), vandq_u8(vshlq_n_u8(h1, 2), high)),
                vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(h0, high)),
                vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(h1, high)),
                vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(h0, 2), high)),
                vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(h1, 2), high))};
            for (int k = 0; k < 8; k += 2) {
                // Four results per group of 16 values stay below 63 * 127 * 4 = 32004.
                const int16x8_t both = vpaddq_s16(products(q[k], vld1q_s8(v + k * 16)), products(q[k + 1], vld1q_s8(v + k * 16 + 16)));
                total = vmlal_n_s16(total, vget_low_s16(both), scale[j * 8 + k]);
                total = vmlal_high_n_s16(total, both, scale[j * 8 + k + 1]);
            }
        }
        // Weights are stored with 32 added.
        int32x4_t offset = multiplyAdd(vdupq_n_s32(0), vld1q_s16(x[block].sums), scales0);
        offset = multiplyAdd(offset, vld1q_s16(x[block].sums + 8), scales1);
        result += x[block].scale * half(w + 208) * (vaddvq_s32(total) - 32 * vaddvq_s32(offset));
    }
    return result;
}

static float dotQ2(int n, const uint8_t *w, const Input *x) {
    const uint8x16_t two = vdupq_n_u8(3);
    float result = 0;
    for (int block = 0; block < n / 256; ++block, w += 84) {
        prefetch(w, 84);
        const uint8x16_t packed = vld1q_u8(w);
        const uint8x16_t scales = vandq_u8(packed, vdupq_n_u8(15)), minimums = vshrq_n_u8(packed, 4);
        const int8_t *v = x[block].values;
        int16x8_t part[8];
        for (int j = 0; j < 2; ++j, v += 128) {
            const uint8x16_t a = vld1q_u8(w + 16 + j * 32), b = vld1q_u8(w + 32 + j * 32);
            part[4 * j] = vpaddq_s16(products(vandq_u8(a, two), vld1q_s8(v)), products(vandq_u8(b, two), vld1q_s8(v + 16)));
            part[4 * j + 1] = vpaddq_s16(products(vandq_u8(vshrq_n_u8(a, 2), two), vld1q_s8(v + 32)),
                                         products(vandq_u8(vshrq_n_u8(b, 2), two), vld1q_s8(v + 48)));
            part[4 * j + 2] = vpaddq_s16(products(vandq_u8(vshrq_n_u8(a, 4), two), vld1q_s8(v + 64)),
                                         products(vandq_u8(vshrq_n_u8(b, 4), two), vld1q_s8(v + 80)));
            part[4 * j + 3] = vpaddq_s16(products(vshrq_n_u8(a, 6), vld1q_s8(v + 96)), products(vshrq_n_u8(b, 6), vld1q_s8(v + 112)));
        }
        const int16x8_t first = vpaddq_s16(vpaddq_s16(part[0], part[1]), vpaddq_s16(part[2], part[3]));
        const int16x8_t second = vpaddq_s16(vpaddq_s16(part[4], part[5]), vpaddq_s16(part[6], part[7]));
        int32x4_t total = multiplyAdd(vdupq_n_s32(0), first, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(scales))));
        total = multiplyAdd(total, second, vreinterpretq_s16_u16(vmovl_high_u8(scales)));
        int32x4_t offset = multiplyAdd(vdupq_n_s32(0), vld1q_s16(x[block].sums), vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(minimums))));
        offset = multiplyAdd(offset, vld1q_s16(x[block].sums + 8), vreinterpretq_s16_u16(vmovl_high_u8(minimums)));
        result += x[block].scale * (half(w + 80) * vaddvq_s32(total) - half(w + 82) * vaddvq_s32(offset));
    }
    return result;
}
}
