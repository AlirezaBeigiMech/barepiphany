#pragma once
#include <stddef.h>
#include <stdint.h>

// Text-only Qwen3.5-2B engine shared by Linux and Circle.
namespace qwen {
constexpr int maxWorkers = 4;

// Each platform supplies these functions.
void *allocate(size_t bytes);
bool receive(void *data, size_t bytes);
bool send(const void *data, size_t bytes);
uint64_t microseconds();
void setFastClock(bool fast);
uint32_t clockRate();
uint32_t temperature();
// Called between layers so that long calculations do not block the network.
void background();

// Every core except the first one runs this loop forever.
void workerLoop(int worker);

// Receives the weights, then answers requests until the connection closes.
void serve();
}
