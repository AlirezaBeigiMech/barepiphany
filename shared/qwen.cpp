#include "qwen.h"
#include <string.h>
#if defined(__ARM_NEON) && !defined(__ARM_FEATURE_DOTPROD)
#include "kernels.h"
#define CORTEX_A72
#endif

// Quantized kernels from llama.cpp.
extern "C" {
typedef void DotProduct(int n, float *result, size_t, const void *weights, size_t,
                        const void *input, size_t, int);
DotProduct ggml_vec_dot_q2_K_q8_K, ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q5_K_q8_K, ggml_vec_dot_q6_K_q8_K, ggml_vec_dot_q8_0_q8_0;
void quantize_row_q8_K(const float *input, void *output, int64_t n);
void quantize_row_q8_0(const float *input, void *output, int64_t n);
void dequantize_row_q6_K(const void *input, float *output, int64_t n);
}

namespace qwen {
constexpr int layers = 24;
constexpr int width = 2048;
constexpr int hidden = 6144;
constexpr int vocabulary = 248320;
constexpr int contextSize = 2048;
constexpr int batchSize = 32;
constexpr int maxCandidates = 256;
constexpr int endOfReply = 248046;
constexpr float epsilon = 1e-6f;

// Recurrent layers have 16 heads of 128 values. Every fourth layer uses attention
// with 8 query heads and 2 key/value heads of 256 values.
constexpr int stateHeads = 16;
constexpr int stateSize = 128;
constexpr int heads = 8;
constexpr int cacheHeads = 2;
constexpr int headSize = 256;
constexpr int rotated = 64;

// Tensor type numbers from the GGUF format.
enum Type : uint32_t { F32 = 0, Q8_0 = 8, Q2_K = 10, Q4_K = 12, Q5_K = 13, Q6_K = 14 };

struct Tensor {
    uint32_t type, columns, rows;
    char *data;
};

// The PC sends the tensors of each layer in this order.
enum { Norm, FfnNorm, FfnGate, FfnUp, FfnDown, Common };
enum { Qkv = Common, Gate, DecayScale, Alpha, Beta, Conv, DecayBias, StateNorm, StateOut, RecurrentCount };
enum { Query = Common, Key, Value, AttentionOut, QueryNorm, KeyNorm, AttentionCount };

static Tensor embedding, screen, outputNorm, weights[layers][RecurrentCount];

// Working memory for one batch of tokens.
static float *current, *normalized, *mixed, *gate, *result, *up, *query, *key, *value, *alpha, *beta, *logits;
static char *quantized;
// Memory of the conversation.
static float *states, *convolutionHistory, *keyCache, *valueCache, *cosines, *sines;
static int position;
// A copy of the memory after the fixed opening text that every question shares.
static float *savedStates, *savedHistory;
static uint32_t savedTokens[contextSize], savedCount;
constexpr size_t statesCount = size_t(18) * stateHeads * stateSize * stateSize;
constexpr size_t historyCount = size_t(18) * 3 * hidden;

// ---------- Work sharing between cores ----------

typedef void Work(void *context, int worker);
static Work *work;
static void *workContext;
static int workers = maxWorkers;
static unsigned generation, finished;

void workerLoop(int worker) {
    unsigned seen = 0;
    while (true) {
        while (__atomic_load_n(&generation, __ATOMIC_ACQUIRE) == seen) {
#ifdef __aarch64__
            asm volatile("yield");
#endif
        }
        ++seen;
        if (worker < workers) work(workContext, worker);
        __atomic_fetch_add(&finished, 1, __ATOMIC_RELEASE);
    }
}

// Calls function(worker) on every active core and waits for all of them.
template <class Function> static void parallel(Function function) {
    work = [](void *context, int worker) { (*static_cast<Function *>(context))(worker); };
    workContext = &function;
    __atomic_store_n(&finished, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&generation, 1, __ATOMIC_RELEASE);
    function(0);
    while (__atomic_load_n(&finished, __ATOMIC_ACQUIRE) != maxWorkers - 1) {}
}

// ---------- Math ----------

static float squareRoot(float x) { return __builtin_sqrtf(x); }

// Written without library calls so the compiler can vectorize it.
static inline float exponential(float x) {
    x = x < -87 ? -87 : x > 87 ? 87 : x;
    float n = __builtin_floorf(x * 1.44269504f + 0.5f);
    float r = x - n * 0.693145752f - n * 1.42860677e-6f;
    float p = 1 + r * (1 + r * (0.5f + r * (0.166666667f + r * (0.0416666667f + r * (0.00833333333f + r * 0.00138888889f)))));
    union { int32_t bits; float number; } power;
    power.bits = (int32_t(n) + 127) << 23;
    return p * power.number;
}

static inline float sigmoid(float x) { return 1 / (1 + exponential(-x)); }
static inline float silu(float x) { return x * sigmoid(x); }

static float logarithm(float x) {
    union { float number; int32_t bits; } u = {x};
    int exponent = ((u.bits >> 23) & 255) - 127;
    u.bits = (u.bits & 0x7fffff) | 0x3f800000;
    double t = (u.number - 1.0) / (u.number + 1.0), square = t * t, sum = 0;
    for (int i = 27; i > 0; i -= 2) sum = sum * square + 1.0 / i;
    return 2 * t * sum + exponent * 0.69314718055994531;
}

static float softplus(float x) { return x > 20 ? x : logarithm(1 + exponential(x)); }

static void sineCosine(double angle, float &sine, float &cosine) {
    const double pi = 3.14159265358979324;
    angle -= 2 * pi * int64_t(angle / (2 * pi));
    if (angle > pi) angle -= 2 * pi;
    // Taylor series, evaluated from the smallest term.
    double s = 1, c = 1;
    for (int i = 13; i > 0; --i) {
        s = 1 - s * angle * angle / (2.0 * i * (2 * i + 1));
        c = 1 - c * angle * angle / (2.0 * i * (2 * i - 1));
    }
    sine = s * angle;
    cosine = c;
}

static float dot(const float *a, const float *b, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// Root mean square normalization with learned weights.
static void normalize(const float *in, const Tensor &scale, float *out, int n) {
    const float factor = 1 / squareRoot(dot(in, in, n) / n + epsilon);
    const float *w = reinterpret_cast<const float *>(scale.data);
    for (int i = 0; i < n; ++i) out[i] = in[i] * factor * w[i];
}

static void unitLength(float *x, int n) {
    float length = squareRoot(dot(x, x, n));
    const float factor = 1 / (length > epsilon ? length : epsilon);
    for (int i = 0; i < n; ++i) x[i] *= factor;
}

static size_t rowBytes(uint32_t type, size_t columns) {
    switch (type) {
        case F32: return columns * 4;
        case Q8_0: return columns / 32 * 34;
        case Q2_K: return columns / 256 * 84;
        case Q4_K: return columns / 256 * 144;
        case Q5_K: return columns / 256 * 176;
        case Q6_K: return columns / 256 * 210;
    }
    return 0;
}

// Multiplies one row of weights by one quantized input.
static float dotRow(uint32_t type, int columns, const char *row, const char *input) {
#ifdef CORTEX_A72
    const uint8_t *w = reinterpret_cast<const uint8_t *>(row);
    const kernels::Input *x = reinterpret_cast<const kernels::Input *>(input);
    if (type == Q2_K) return kernels::dotQ2(columns, w, x);
    if (type == Q4_K) return kernels::dotQ4(columns, w, x);
    if (type == Q5_K) return kernels::dotQ5(columns, w, x);
    if (type == Q6_K) return kernels::dotQ6(columns, w, x);
#endif
    DotProduct *product = type == Q8_0 ? ggml_vec_dot_q8_0_q8_0
                        : type == Q2_K ? ggml_vec_dot_q2_K_q8_K
                        : type == Q4_K ? ggml_vec_dot_q4_K_q8_K
                        : type == Q5_K ? ggml_vec_dot_q5_K_q8_K : ggml_vec_dot_q6_K_q8_K;
    float result;
    product(columns, &result, 0, row, 0, input, 0, 1);
    return result;
}

// Multiplies each input token by a quantized matrix. Nearly all time is spent here.
static void multiply(const Tensor &matrix, const float *in, float *out, int tokens) {
    const bool blocks32 = matrix.type == Q8_0;
    const size_t inputBytes = blocks32 ? matrix.columns / 32 * 34 : matrix.columns / 256 * 292;
    const size_t bytes = rowBytes(matrix.type, matrix.columns);
    parallel([&](int worker) {
        for (int t = worker; t < tokens; t += workers) {
            const float *row = in + size_t(t) * matrix.columns;
            if (blocks32) quantize_row_q8_0(row, quantized + t * inputBytes, matrix.columns);
            else quantize_row_q8_K(row, quantized + t * inputBytes, matrix.columns);
        }
    });
    // Long runs of rows let each core read memory in order.
    const uint32_t chunk = (matrix.rows / (workers * 4) + 15) / 16 * 16;
    uint32_t next = 0;
    parallel([&](int) {
        while (true) {
            const uint32_t first = __atomic_fetch_add(&next, chunk, __ATOMIC_RELAXED);
            if (first >= matrix.rows) break;
            const uint32_t last = first + chunk < matrix.rows ? first + chunk : matrix.rows;
            for (uint32_t r = first; r < last; ++r) {
                for (int t = 0; t < tokens; ++t) {
                    out[size_t(t) * matrix.rows + r] =
                        dotRow(matrix.type, matrix.columns, matrix.data + r * bytes, quantized + t * inputBytes);
                }
            }
        }
    });
}

// ---------- Model ----------

static void recurrentLayer(int layer, int tokens) {
    const Tensor *w = weights[layer];
    const int index = layer - layer / 4;
    multiply(w[Gate], normalized, gate, tokens);
    multiply(w[Alpha], normalized, alpha, tokens);
    multiply(w[Beta], normalized, beta, tokens);

    // A short convolution looks at the current token and the previous three.
    float *history = convolutionHistory + size_t(index) * 3 * hidden;
    memcpy(mixed, history, 3 * hidden * sizeof(float));
    multiply(w[Qkv], normalized, mixed + 3 * hidden, tokens);
    const float *kernel = reinterpret_cast<const float *>(w[Conv].data);
    parallel([&](int worker) {
        for (int t = worker; t < tokens; t += workers) {
            const float *in = mixed + size_t(t) * hidden;
            float *out = query + size_t(t) * hidden;
            for (int i = 0; i < hidden; ++i) {
                float sum = in[i] * kernel[i] + in[i + hidden] * kernel[i + hidden] +
                            in[i + 2 * hidden] * kernel[i + 2 * hidden] + in[i + 3 * hidden] * kernel[i + 3 * hidden];
                out[i] = silu(sum);
            }
        }
    });
    memcpy(history, mixed + size_t(tokens) * hidden, 3 * hidden * sizeof(float));

    const float *decayScale = reinterpret_cast<const float *>(w[DecayScale].data);
    const float *decayBias = reinterpret_cast<const float *>(w[DecayBias].data);
    parallel([&](int worker) {
        for (int h = worker; h < stateHeads; h += workers) {
            float *state = states + (size_t(index) * stateHeads + h) * stateSize * stateSize;
            for (int t = 0; t < tokens; ++t) {
                float *q = query + size_t(t) * hidden + h * stateSize;
                float *k = q + width;
                const float *v = k + width;
                unitLength(q, stateSize);
                unitLength(k, stateSize);
                const float decay = exponential(decayScale[h] * softplus(alpha[t * stateHeads + h] + decayBias[h]));
                const float rate = sigmoid(beta[t * stateHeads + h]);
                float out[stateSize];
                for (int row = 0; row < stateSize; ++row) {
                    float *s = state + row * stateSize;
                    const float change = (v[row] - decay * dot(s, k, stateSize)) * rate;
                    float sum = 0;
                    for (int i = 0; i < stateSize; ++i) {
                        s[i] = s[i] * decay + change * k[i];
                        sum += s[i] * q[i];
                    }
                    out[row] = sum * 0.0883883476f;  // 1 / sqrt(128)
                }
                float *y = up + size_t(t) * width + h * stateSize;
                const float *z = gate + size_t(t) * width + h * stateSize;
                normalize(out, w[StateNorm], y, stateSize);
                for (int i = 0; i < stateSize; ++i) y[i] *= silu(z[i]);
            }
        }
    });
    multiply(w[StateOut], up, result, tokens);
}

static void rotate(float *x, int place) {
    const float *c = cosines + size_t(place) * rotated / 2;
    const float *s = sines + size_t(place) * rotated / 2;
    for (int i = 0; i < rotated / 2; ++i) {
        const float a = x[i], b = x[i + rotated / 2];
        x[i] = a * c[i] - b * s[i];
        x[i + rotated / 2] = a * s[i] + b * c[i];
    }
}

static void attentionLayer(int layer, int tokens) {
    const Tensor *w = weights[layer];
    multiply(w[Query], normalized, query, tokens);
    multiply(w[Key], normalized, key, tokens);
    multiply(w[Value], normalized, value, tokens);
    const size_t offset = size_t(layer / 4) * cacheHeads * contextSize * headSize;
    for (int h = 0; h < cacheHeads; ++h) {
        for (int t = 0; t < tokens; ++t) {
            const size_t slot = offset + (size_t(h) * contextSize + position + t) * headSize;
            normalize(key + (t * cacheHeads + h) * headSize, w[KeyNorm], keyCache + slot, headSize);
            rotate(keyCache + slot, position + t);
            memcpy(valueCache + slot, value + (t * cacheHeads + h) * headSize, headSize * sizeof(float));
        }
    }
    parallel([&](int worker) {
        float scores[contextSize];
        for (int h = worker; h < heads; h += workers) {
            const size_t cache = offset + size_t(h / (heads / cacheHeads)) * contextSize * headSize;
            for (int t = 0; t < tokens; ++t) {
                float *q = query + size_t(t) * width * 2 + h * headSize * 2;
                const float *open = q + headSize;
                const int visible = position + t + 1;
                normalize(q, w[QueryNorm], q, headSize);
                rotate(q, position + t);
                float highest = -1e30f, sum = 0;
                for (int i = 0; i < visible; ++i) {
                    scores[i] = dot(q, keyCache + cache + size_t(i) * headSize, headSize) * 0.0625f;  // 1 / sqrt(256)
                    if (scores[i] > highest) highest = scores[i];
                }
                for (int i = 0; i < visible; ++i) sum += scores[i] = exponential(scores[i] - highest);
                float *out = up + size_t(t) * width + h * headSize;
                memset(out, 0, headSize * sizeof(float));
                for (int i = 0; i < visible; ++i) {
                    const float *v = valueCache + cache + size_t(i) * headSize;
                    const float share = scores[i] / sum;
                    for (int j = 0; j < headSize; ++j) out[j] += share * v[j];
                }
                for (int j = 0; j < headSize; ++j) out[j] *= sigmoid(open[j]);
            }
        }
    });
    multiply(w[AttentionOut], up, result, tokens);
}

static void normalizeAll(const Tensor &scale, int tokens) {
    parallel([&](int worker) {
        for (int t = worker; t < tokens; t += workers) {
            normalize(current + size_t(t) * width, scale, normalized + size_t(t) * width, width);
        }
    });
}

static void addResult(int tokens) {
    for (size_t i = 0; i < size_t(tokens) * width; ++i) current[i] += result[i];
}

// Adds up to batchSize tokens to the conversation.
static void evaluateBatch(const uint32_t *tokens, int count) {
    for (int t = 0; t < count; ++t) {
        dequantize_row_q6_K(embedding.data + tokens[t] * rowBytes(embedding.type, width), current + size_t(t) * width, width);
    }
    for (int layer = 0; layer < layers; ++layer) {
        const Tensor *w = weights[layer];
        normalizeAll(w[Norm], count);
        if (layer % 4 == 3) attentionLayer(layer, count);
        else recurrentLayer(layer, count);
        addResult(count);

        normalizeAll(w[FfnNorm], count);
        multiply(w[FfnGate], normalized, query, count);
        multiply(w[FfnUp], normalized, up, count);
        parallel([&](int worker) {
            for (int t = worker; t < count; t += workers) {
                float *a = query + size_t(t) * hidden;
                const float *b = up + size_t(t) * hidden;
                for (int i = 0; i < hidden; ++i) a[i] = silu(a[i]) * b[i];
            }
        });
        multiply(w[FfnDown], query, result, count);
        background();
        addResult(count);
    }
    position += count;
}

// Scores every token with a small 2-bit matrix, then the best candidates with the real one.
static uint32_t screenedToken(uint32_t candidates) {
    multiply(screen, normalized, logits, 1);
    uint32_t best[maxCandidates];
    uint32_t count = 0;
    for (uint32_t i = 0; i < vocabulary; ++i) {
        if (count == candidates && logits[i] <= logits[best[count - 1]]) continue;
        uint32_t place = count < candidates ? count++ : count - 1;
        while (place > 0 && logits[best[place - 1]] < logits[i]) {
            best[place] = best[place - 1];
            --place;
        }
        best[place] = i;
    }
    uint32_t winner = 0;
    float highest = -1e30f;
    for (uint32_t i = 0; i < count; ++i) {
        const float score = dotRow(Q6_K, width, embedding.data + best[i] * rowBytes(Q6_K, width), quantized);
        if (score > highest) {
            highest = score;
            winner = best[i];
        }
    }
    return winner;
}

// Returns the most likely token after the last evaluated one.
static uint32_t nextToken(int lastBatch, uint32_t candidates) {
    normalize(current + size_t(lastBatch - 1) * width, outputNorm, normalized, width);
    if (candidates > 0) return screenedToken(candidates);
    multiply(embedding, normalized, logits, 1);
    uint32_t best = 0;
    for (uint32_t i = 1; i < vocabulary; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

// ---------- Loading and requests ----------

static bool allocateBuffer(float *&buffer, size_t count) {
    buffer = static_cast<float *>(allocate(count * sizeof(float)));
    return buffer != nullptr;
}

static bool receiveTensor(Tensor &tensor, uint32_t columns, uint32_t rows) {
    uint32_t header[3];
    if (!receive(header, sizeof header)) return false;
    tensor.type = header[0];
    tensor.columns = header[1];
    tensor.rows = header[2];
    const size_t bytes = rowBytes(tensor.type, columns) * rows;
    if (tensor.columns != columns || tensor.rows != rows || bytes == 0) return false;
    tensor.data = static_cast<char *>(allocate(bytes));
    return tensor.data && receive(tensor.data, bytes);
}

static bool load() {
    struct Shape { uint32_t columns, rows; };
    const Shape recurrent[RecurrentCount] = {
        {width, 1}, {width, 1}, {width, hidden}, {width, hidden}, {hidden, width},
        {width, hidden}, {width, width}, {stateHeads, 1}, {width, stateHeads}, {width, stateHeads},
        {hidden, 4}, {stateHeads, 1}, {stateSize, 1}, {width, width}};
    const Shape attention[AttentionCount] = {
        {width, 1}, {width, 1}, {width, hidden}, {width, hidden}, {hidden, width},
        {width, 2 * width}, {width, 512}, {width, 512}, {width, width}, {headSize, 1}, {headSize, 1}};
    if (!receiveTensor(embedding, width, vocabulary) || !receiveTensor(outputNorm, width, 1)) return false;
    for (int layer = 0; layer < layers; ++layer) {
        const bool full = layer % 4 == 3;
        const int count = full ? int(AttentionCount) : int(RecurrentCount);
        for (int i = 0; i < count; ++i) {
            const Shape shape = full ? attention[i] : recurrent[i];
            if (!receiveTensor(weights[layer][i], shape.columns, shape.rows)) return false;
        }
    }

    if (!receiveTensor(screen, width, vocabulary)) return false;

    const size_t wide = size_t(batchSize) * hidden, narrow = size_t(batchSize) * width;
    const size_t cache = size_t(layers / 4) * cacheHeads * contextSize * headSize;
    float *input;
    if (!allocateBuffer(current, narrow) || !allocateBuffer(normalized, narrow) || !allocateBuffer(result, narrow) ||
        !allocateBuffer(gate, narrow) || !allocateBuffer(mixed, wide + 3 * hidden) || !allocateBuffer(up, wide) ||
        !allocateBuffer(query, wide) || !allocateBuffer(key, narrow) || !allocateBuffer(value, narrow) ||
        !allocateBuffer(alpha, narrow) || !allocateBuffer(beta, narrow) || !allocateBuffer(logits, vocabulary) ||
        !allocateBuffer(input, wide) || !allocateBuffer(states, statesCount) ||
        !allocateBuffer(savedStates, statesCount) || !allocateBuffer(savedHistory, historyCount) ||
        !allocateBuffer(convolutionHistory, historyCount) || !allocateBuffer(keyCache, cache) ||
        !allocateBuffer(valueCache, cache) || !allocateBuffer(cosines, size_t(contextSize) * rotated / 2) ||
        !allocateBuffer(sines, size_t(contextSize) * rotated / 2)) {
        return false;
    }
    quantized = reinterpret_cast<char *>(input);

    // Rotation speeds are 10000000^(-i/32).
    for (int place = 0; place < contextSize; ++place) {
        double angle = place;
        for (int i = 0; i < rotated / 2; ++i) {
            sineCosine(angle, sines[place * rotated / 2 + i], cosines[place * rotated / 2 + i]);
            angle *= 0.60429639023813286;
        }
    }
    return true;
}

static void startConversation() {
    position = 0;
    memset(states, 0, statesCount * sizeof(float));
    memset(convolutionHistory, 0, historyCount * sizeof(float));
}

// Evaluates all given tokens and returns the size of the last batch.
static int evaluate(const uint32_t *tokens, uint32_t count) {
    int batch = 0;
    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t left = count - done;
        batch = left < batchSize ? left : batchSize;
        evaluateBatch(tokens + done, batch);
    }
    return batch;
}

// Starts after the opening text. Reuses the saved copy when the text is the same.
static void startAfterOpening(const uint32_t *tokens, uint32_t count) {
    if (count > 0 && count == savedCount && !memcmp(tokens, savedTokens, count * sizeof(uint32_t))) {
        // The attention cache still holds the opening because replies are stored after it.
        memcpy(states, savedStates, statesCount * sizeof(float));
        memcpy(convolutionHistory, savedHistory, historyCount * sizeof(float));
        position = count;
        return;
    }
    startConversation();
    savedCount = 0;
    if (count == 0) return;
    evaluate(tokens, count);
    memcpy(savedStates, states, statesCount * sizeof(float));
    memcpy(savedHistory, convolutionHistory, historyCount * sizeof(float));
    memcpy(savedTokens, tokens, count * sizeof(uint32_t));
    savedCount = count;
}

struct Request { uint32_t prompt, reply, cores, fastClock, stopAtEnd, candidates, opening; };
struct Record { uint32_t token, microseconds; };

static bool answer(const Request &request) {
    static uint32_t prompt[contextSize];
    if (request.prompt == 0 || request.prompt + request.reply > contextSize) return false;
    if (request.candidates > maxCandidates || request.opening >= request.prompt) return false;
    if (request.cores == 0 || request.cores > maxWorkers) return false;
    if (!receive(prompt, request.prompt * sizeof(uint32_t))) return false;
    for (uint32_t i = 0; i < request.prompt; ++i) {
        if (prompt[i] >= vocabulary) return false;
    }
    workers = request.cores;
    setFastClock(request.fastClock);

    const uint64_t start = microseconds();
    startAfterOpening(prompt, request.opening);
    int batch = evaluate(prompt + request.opening, request.prompt - request.opening);
    for (uint32_t i = 0; i < request.reply; ++i) {
        const uint32_t token = nextToken(batch, request.candidates);
        const Record record = {token, uint32_t(microseconds() - start)};
        if (!send(&record, sizeof record)) return false;
        if (request.stopAtEnd && token == endOfReply) break;
        batch = 1;
        if (i + 1 < request.reply) evaluateBatch(&token, 1);
    }
    const Record end[2] = {{0xffffffff, uint32_t(microseconds() - start)}, {clockRate(), temperature()}};
    return send(end, sizeof end);
}

void serve() {
    if (!load()) {
        send("NOTREADY", 8);
        return;
    }
    if (!send("LOADED01", 8)) return;
    Request request;
    while (receive(&request, sizeof request) && answer(request)) {}
}
}
