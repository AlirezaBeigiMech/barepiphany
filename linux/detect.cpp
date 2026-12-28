#include "detector.h"
#include <cstdio>
#include <fstream>

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "Usage: build/detect frame.rgb [new-output.f32]\n");
        return 1;
    }
    static unsigned char frame[640 * 480 * 3];
    std::ifstream file(argv[1], std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(frame), sizeof frame) || file.peek() != EOF || file.bad()) {
        std::fprintf(stderr, "Expected one packed 640 x 480 RGB8 frame.\n");
        return 1;
    }
    ncnn::Net net;
    ncnn::Mat output;
    if (!nanodet::load(net) || !nanodet::infer(net, frame, output)) {
        std::fprintf(stderr, "NanoDet inference failed.\n");
        return 1;
    }
    if (argc == 3) {
        FILE *dump = std::fopen(argv[2], "wbx");
        if (!dump) {
            std::perror(argv[2]);
            return 1;
        }
        const size_t written = std::fwrite(output.data, sizeof(float), output.total(), dump);
        if (std::fclose(dump) || written != output.total()) return 1;
    }
    static nanodet::Box boxes[nanodet::rows];
    const int count = nanodet::decode(output, boxes);
    std::puts("label,confidence,left,top,right,bottom");
    for (int i = 0; i < count; ++i) {
        const auto &box = boxes[i];
        std::printf("%s,%.5f,%.1f,%.1f,%.1f,%.1f\n", nanodet::labels[box.label], box.score,
                    box.left, box.top, box.right, box.bottom);
    }
}
