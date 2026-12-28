#include "replay.h"
#include "detection.h"
#include <cstdio>

bool test_detection() {
    static float output[nanodet::rows * nanodet::columns];
    static nanodet::Box boxes[nanodet::rows];
    if (nanodet::decode(output, boxes) != 0) return false;
    // Uniform logits give distances of 3.5 cells on all four sides.
    const int cell = 10 * 40 + 10;
    output[cell * nanodet::columns + 16] = 0.8f;
    output[(cell + 1) * nanodet::columns + 16] = 0.9f;
    output[(cell + 2) * nanodet::columns + 1] = 0.9f;
    output[(cell + 8) * nanodet::columns + 7] = 0.39f;
    output[(nanodet::rows - 1) * nanodet::columns + 7] = 0.6f;
    if (nanodet::decode(output, boxes) != 3) return false;
    if (boxes[0].label != 16 || boxes[1].label != 1 || boxes[2].label != 7) return false;
    if (boxes[0].left != 120 || boxes[0].top != 24 || boxes[0].right != 232) return false;
    return boxes[2].right == 640 && boxes[2].bottom == 480;
}

int main(int argc, char **argv) {
    if (argc == 2) {
        static unsigned char recorded[640 * 480 * 3];
        FILE *file = std::fopen(argv[1], "rb");
        if (!file) return 1;
        const size_t bytes = std::fread(recorded, 1, sizeof recorded, file);
        const bool complete = bytes == sizeof recorded && std::fgetc(file) == EOF && !std::ferror(file);
        std::fclose(file);
        if (!complete) return 1;
        std::printf("Recorded RGB checksum %08x\n", frame_checksum(recorded, 640, 480));
        return 0;
    }
    if (argc != 1) return 1;
    if (!test_detection()) return 1;
    std::puts("NanoDet decoding and suppression PASS");
    const unsigned checksum = replay_checksum();
    std::printf("RGB replay checksum %08x\n", checksum);
    if (checksum != 0x8a9f0fc5u) return 1;

    static unsigned char frame[1536 * 864 * 3];
    static unsigned char output[320 * 320 * 3];
    frame[(2 * 1280 + 2) * 3] = 200;
    if (!prepare_frame(frame, 1280, 960, output)) return 1;
    if (output[0] != 114 || output[40 * 320 * 3] != 200) return 1;
    if (prepare_frame(frame, 640, 360, output)) return 1;
    if (prepare_frame(nullptr, 640, 480, output)) return 1;
    frame[(2 * 1536 + 2) * 3] = 17;
    frame[(861 * 1536 + 1533) * 3 + 2] = 93;
    if (!prepare_frame(frame, 1536, 864, output)) return 1;
    if (output[70 * 320 * 3 - 1] != 114 || output[70 * 320 * 3] != 17) return 1;
    if (output[250 * 320 * 3 - 1] != 93 || output[250 * 320 * 3] != 114) return 1;
    return 0;
}
