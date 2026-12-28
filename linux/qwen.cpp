#include "qwen.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

// Runs the shared engine on Linux. scripts/qwen.py talks to it over stdin and stdout.
namespace qwen {
void *allocate(size_t bytes) { return aligned_alloc(64, (bytes + 63) / 64 * 64); }
bool receive(void *data, size_t bytes) { return fread(data, 1, bytes, stdin) == bytes; }
bool send(const void *data, size_t bytes) { return fwrite(data, 1, bytes, stdout) == bytes && fflush(stdout) == 0; }

uint64_t microseconds() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

// Linux chooses the clock itself. These files exist on the Raspberry Pi only.
static uint32_t readNumber(const char *path) {
    uint32_t number = 0;
    std::ifstream(path) >> number;
    return number;
}
void setFastClock(bool) {}
void background() {}
uint32_t clockRate() { return readNumber("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") * 1000; }
uint32_t temperature() { return readNumber("/sys/class/thermal/thermal_zone0/temp") / 1000; }
}

#ifdef __x86_64__
// llama.cpp's x86 kernels look up half-precision numbers in this table.
extern "C" { float ggml_table_f32_f16[65536]; }

static void fillTable() {
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint16_t bits = i;
        _Float16 number;
        memcpy(&number, &bits, sizeof number);
        ggml_table_f32_f16[i] = number;
    }
}
#else
static void fillTable() {}
#endif

int main() {
    fillTable();
    for (int i = 1; i < qwen::maxWorkers; ++i) std::thread(qwen::workerLoop, i).detach();
    qwen::serve();
    fflush(stdout);
    _Exit(0);
}
