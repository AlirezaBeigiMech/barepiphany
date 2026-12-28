#include "qwen.h"
#include <circle/cputhrottle.h>
#include <circle/interrupt.h>
#include <circle/machineinfo.h>
#include <circle/memory.h>
#include <circle/multicore.h>
#include <circle/net/socket.h>
#include <circle/sched/scheduler.h>
#include <circle/timer.h>
#include <circle/util.h>

static CSocket *pc;
static CCPUThrottle *throttle;

class Cores : public CMultiCoreSupport {
public:
    Cores() : CMultiCoreSupport(CMemorySystem::Get()) {}
    void Run(unsigned core) override { qwen::workerLoop(core); }
};

namespace qwen {
// The weights do not fit in one of Circle's two memory regions, so use both.
void *allocate(size_t bytes) {
    void *memory = CMemorySystem::HeapAllocate(bytes, HEAP_HIGH);
    return memory ? memory : CMemorySystem::HeapAllocate(bytes, HEAP_LOW);
}

// Circle drops the rest of a packet that is larger than the buffer, so keep it here.
bool receive(void *data, size_t bytes) {
    static u8 packet[FRAME_BUFFER_SIZE];
    static size_t used, available;
    u8 *out = static_cast<u8 *>(data);
    while (bytes > 0) {
        if (used == available) {
            const int size = pc->Receive(packet, sizeof packet, 0);
            if (size <= 0) return false;
            used = 0;
            available = size;
        }
        const size_t left = available - used;
        const size_t part = bytes < left ? bytes : left;
        memcpy(out, packet + used, part);
        used += part;
        out += part;
        bytes -= part;
    }
    return true;
}

bool send(const void *data, size_t bytes) { return pc->Send(data, bytes, 0) == int(bytes); }
uint64_t microseconds() { return CTimer::GetClockTicks64(); }
void setFastClock(bool fast) { throttle->SetSpeed(fast ? CPUSpeedMaximum : CPUSpeedLow); }
uint32_t clockRate() { return throttle->GetClockRate(); }
uint32_t temperature() { return throttle->GetTemperature(); }
void background() { CScheduler::Get()->Yield(); }
}

bool preview(CSocket &client, CInterruptSystem &) {
    pc = &client;
    // Questions can arrive minutes apart.
    client.SetOptionReceiveTimeout(600 * 1000000U);
    client.SetOptionSendTimeout(60 * 1000000U);
    throttle = new CCPUThrottle(CPUSpeedMaximum);
    static Cores cores;
    if (cores.Initialize()) qwen::serve();
    return true;
}
