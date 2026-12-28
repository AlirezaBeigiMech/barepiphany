#pragma once
#if NCNN_SIMPLEMATH
#include <simplemath.h>
inline float fminf(float a, float b) { return a < b ? a : b; }
#else
#include <math.h>
#endif

namespace nanodet {
constexpr int rows = 2125; // 40x40, 20x20, 10x10 and 5x5
constexpr int columns = 112;
struct Box {
    int label;
    float score, left, top, right, bottom;
};

// Each edge is a probability distribution over eight distances.
inline float distance(const float *logits) {
    float peak = logits[0];
    for (int i = 1; i < 8; ++i) peak = fmaxf(peak, logits[i]);
    float sum = 0;
    float weighted = 0;
    for (int i = 0; i < 8; ++i) {
        const float weight = expf(logits[i] - peak);
        sum += weight;
        weighted += i * weight;
    }
    return weighted / sum;
}

inline bool duplicate(const Box &a, const Box &b) {
    if (a.label != b.label) return false;
    const float w = fminf(a.right, b.right) - fmaxf(a.left, b.left);
    const float h = fminf(a.bottom, b.bottom) - fmaxf(a.top, b.top);
    if (w <= 0 || h <= 0) return false;
    const float areaA = (a.right - a.left) * (a.bottom - a.top);
    const float areaB = (b.right - b.left) * (b.bottom - b.top);
    return w * h > 0.5f * (areaA + areaB - w * h);
}

// Undo the 40-row padding and 2:1 resize for a 640 x 480 replay.
// The caller supplies space for one candidate per row.
inline int decode(const float *output, Box *boxes) {
    int count = 0;
    for (int stride = 8; stride <= 64; stride *= 2) {
        for (int y = 0; y < 320; y += stride) {
            for (int x = 0; x < 320; x += stride) {
                const float *row = output;
                output += columns;
                int label = 0;
                for (int i = 1; i < 80; ++i) {
                    if (row[i] > row[label]) label = i;
                }
                if (row[label] < 0.4f) continue;
                Box box{label, row[label],
                    fmaxf(0, 2 * (x - stride * distance(row + 80))),
                    fmaxf(0, 2 * (y - 40 - stride * distance(row + 88))),
                    fminf(640, 2 * (x + stride * distance(row + 96))),
                    fminf(480, 2 * (y - 40 + stride * distance(row + 104)))};
                if (box.right <= box.left || box.bottom <= box.top) continue;

                // Keep equal scores in the original grid order.
                int pos = count++;
                while (pos > 0 && boxes[pos - 1].score < box.score) {
                    boxes[pos] = boxes[pos - 1];
                    --pos;
                }
                boxes[pos] = box;
            }
        }
    }
    int kept = 0;
    for (int i = 0; i < count; ++i) {
        int j = 0;
        while (j < kept && !duplicate(boxes[i], boxes[j])) ++j;
        if (j == kept) boxes[kept++] = boxes[i];
    }
    return kept;
}
}
