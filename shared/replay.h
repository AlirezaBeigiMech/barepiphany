#pragma once

// Packed RGB8. Fit the frame into 320 x 320 using nearest pixel centers.
inline bool prepare_frame(const unsigned char *rgb, unsigned width, unsigned height,
                          unsigned char *output) {
    if (!rgb || !output) return false;
    if (!(width == 640 && height == 480) && !(width == 1280 && height == 960)
        && !(width == 1536 && height == 864)) {
        return false;
    }

    const unsigned rows = height * 320 / width;
    const unsigned top = (320 - rows) / 2;
    for (unsigned y = 0; y < 320; ++y) {
        for (unsigned x = 0; x < 320; ++x) {
            if (y < top || y >= top + rows) {
                for (unsigned c = 0; c < 3; ++c) *output++ = 114;
                continue;
            }
            const unsigned source_x = (2 * x + 1) * width / 640;
            const unsigned source_y = (2 * (y - top) + 1) * height / (2 * rows);
            const unsigned index = (source_y * width + source_x) * 3;
            for (unsigned c = 0; c < 3; ++c) *output++ = rgb[index + c];
        }
    }
    return true;
}

inline unsigned frame_checksum(const unsigned char *rgb, unsigned width, unsigned height) {
    static unsigned char output[320 * 320 * 3];
    if (!prepare_frame(rgb, width, height, output)) return 0;
    unsigned hash = 2166136261u;
    for (unsigned char value : output) {
        hash = (hash ^ value) * 16777619u;
    }
    return hash;
}

// A deterministic test pattern exposes channel swaps, incorrect stride and padding.
inline unsigned replay_checksum() {
    static unsigned char frame[480 * 640 * 3];
    for (unsigned y = 0; y < 480; ++y) {
        for (unsigned x = 0; x < 640; ++x) {
            const unsigned index = (y * 640 + x) * 3;
            frame[index] = x & 255;
            frame[index + 1] = y & 255;
            frame[index + 2] = (x ^ y) & 255;
        }
    }
    return frame_checksum(frame, 640, 480);
}
