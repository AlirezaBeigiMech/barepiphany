#include <cstdio>

int detect_scene();

extern "C" void report(const char *label, int percent, int left, int top, int right, int bottom) {
    std::printf("%s %d%% (%d,%d)-(%d,%d)\n", label, percent, left, top, right, bottom);
}

int main() {
    const int count = detect_scene();
    std::printf("Detections %d\n", count);
    return count < 0;
}
