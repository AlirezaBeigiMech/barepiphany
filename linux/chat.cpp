#include "llama-cpp.h"
#include "mtmd-helper.h"
#include "../shared/replay.h"
#ifdef WITH_DETECTOR
#include "detector.h"
#endif
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int threads = 4;
constexpr int max_reply = 256;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool queue_rgb(mtmd::bitmaps &images, const std::string &command) {
    const bool live = command == "/camera";
    std::vector<unsigned char> rgb(640 * 480 * 3);
    // Only the fixed camera command runs in a shell. File paths stay literal.
    FILE *input = live
        ? popen("timeout -k 2s 15s rpicam-still -n -t 1500 --autofocus-on-capture "
                "--width 640 --height 480 --encoding rgb -o -", "r")
        : std::fopen(command.substr(5).c_str(), "rb");
    if (!input) return false;
    const size_t bytes = std::fread(rgb.data(), 1, rgb.size(), input);
    const bool complete = bytes == rgb.size() && std::fgetc(input) == EOF && !std::ferror(input);
    const int status = live ? pclose(input) : std::fclose(input);
    if (!complete || status != 0) return false;

    std::fprintf(stderr, "RGB replay checksum %08x\n", frame_checksum(rgb.data(), 640, 480));
    images.entries.emplace_back(640, 480, rgb.data());
    return true;
}

#ifdef WITH_DETECTOR
bool add_detections(ncnn::Net &net, const mtmd::bitmaps &images, std::string &prompt) {
    // Independent per-frame detections do not establish tracks across images.
    if (images.entries.size() != 1) return true;
    const auto &image = images.entries.front();
    if (image.nx() != 640 || image.ny() != 480) return true;
    ncnn::Mat output;
    if (!nanodet::infer(net, image.data(), output)) return false;
    static nanodet::Box boxes[nanodet::rows];
    const int count = nanodet::decode(output, boxes);
    prompt += "\nDetector estimates may be wrong. Check them against the images.\n";
    prompt += "Image 1 has " + std::to_string(count);
    prompt += count == 1 ? " candidate object.\n" : " candidate objects.\n";
    for (int i = 0; i < count; ++i) {
        const auto &box = boxes[i];
        const float center = (box.left + box.right) / 2;
        const char *position = "center";
        if (center < 640.0f / 3) position = "left";
        if (center >= 1280.0f / 3) position = "right";
        prompt += nanodet::labels[box.label];
        prompt += " " + std::string(position) + " " + std::to_string(int(box.score * 100)) + "%\n";
    }
    return true;
}
#endif

int chat(llama_model *model, llama_context *context, mtmd_context *vision, std::ostream &log) {
#ifdef WITH_DETECTOR
    ncnn::Net net;
    if (!nanodet::load(net)) {
        std::cerr << "Cannot load NanoDet. Run pixi run detector first.\n";
        return 1;
    }
#endif
    auto vocab = llama_model_get_vocab(model);
    llama_sampler_ptr sampler(llama_sampler_init_greedy());
    llama_pos position = 0;
    size_t used = 0;
    int turn = 0;
    mtmd::bitmaps images;
    log << "turn,images,prompt_tokens,reply_tokens,first_token_ms,total_ms,limited\n";
    std::cerr << "Ready. Type a question, /camera, /rgb PATH, /image PATH, /clear or /quit.\n";

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "/quit") break;
        if (line == "/clear") {
            llama_memory_clear(llama_get_memory(context), true);
            images.entries.clear();
            position = 0;
            used = 0;
            continue;
        }
        if (line == "/camera" || line.rfind("/rgb ", 0) == 0) {
            if (!queue_rgb(images, line)) {
                std::cerr << "Failed to load one complete 640 x 480 RGB frame from " << line << '\n';
                return 1;
            }
            continue;
        }
        if (line.rfind("/image ", 0) == 0) {
            mtmd::bitmap image(mtmd_helper_bitmap_init_from_file(vision, line.substr(7).c_str()));
            if (!image.ptr || mtmd_bitmap_is_audio(image.ptr.get())) {
                std::cerr << "Could not read image: " << line.substr(7) << '\n';
                return 1;
            }
            images.entries.push_back(std::move(image));
            continue;
        }

        auto start = Clock::now();
        // Qwen ChatML. Keep earlier turns and their image embeddings in the context.
        std::string prompt;
        if (used == 0) {
            prompt = "<|im_start|>system\nAnswer in English. Be concise. If visual evidence "
                     "is missing or unclear, say so. Images are in chronological order.<|im_end|>\n";
        } else {
            prompt = "<|im_end|>\n";
        }
        prompt += "<|im_start|>user\n";
        auto frames = images.c_ptr();
        for (size_t i = 0; i < frames.size(); ++i) prompt += mtmd_default_marker();
#ifdef WITH_DETECTOR
        if (!add_detections(net, images, prompt)) {
            std::cerr << "Detector inference failed.\n";
            return 1;
        }
#endif
        prompt += line + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        mtmd_input_text text{prompt.c_str(), used == 0, true};
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (mtmd_tokenize(vision, chunks.ptr.get(), &text, frames.data(), frames.size())) {
            std::cerr << "Failed to tokenize prompt and images.\n";
            return 1;
        }
        images.entries.clear();
        const auto tokens = mtmd_helper_get_n_tokens(chunks.ptr.get());
        if (used + tokens + max_reply > llama_n_ctx(context)) {
            std::cerr << "Context full. Use /clear and reattach any images.\n";
            continue;
        }
        if (mtmd_helper_eval_chunks(vision, context, chunks.ptr.get(), position, 0,
                                    llama_n_batch(context), true, &position)) {
            std::cerr << "Prompt evaluation failed.\n";
            return 1;
        }
        used += tokens;
        double first_ms = 0;
        int count = 0;
        while (count < max_reply) {
            auto token = llama_sampler_sample(sampler.get(), context, -1);
            if (llama_vocab_is_eog(vocab, token)) break;
            char piece[512];
            int size = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
            if (size < 0) return 1;
            if (count == 0) first_ms = elapsed_ms(start);
            std::cout.write(piece, size).flush();
            auto batch = llama_batch_get_one(&token, 1);
            batch.pos = &position;
            if (llama_decode(context, batch)) {
                std::cerr << "Token decoding failed.\n";
                return 1;
            }
            ++position;
            ++count;
        }
        used += count;
        std::cout << std::endl;
        log << ++turn << ',' << frames.size() << ',' << tokens << ',' << count << ','
            << first_ms << ',' << elapsed_ms(start) << ',' << (count == max_reply) << std::endl;
        if (!log || count == 0) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "Usage: build/chat output.csv\n";
        return 1;
    }
    if (std::ifstream(argv[1]).good()) {
        std::cerr << "Choose a new CSV path to preserve earlier runs.\n";
        return 1;
    }
    ggml_backend_load_all_from_path(RUNTIME_DIR);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file("models/Qwen3.5-2B-Q4_K_M.gguf", model_params));
    if (!model) return 1;

    auto params = llama_context_default_params();
    params.n_ctx = 4096;
    params.n_batch = 256;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    llama_context_ptr context(llama_init_from_model(model.get(), params));
    if (!context) return 1;
    auto options = mtmd_context_params_default();
    options.use_gpu = false;
    options.n_threads = threads;
    options.warmup = false;
    mtmd::context_ptr vision(mtmd_init_from_file("models/mmproj-F16.gguf", model.get(), options));
    if (!vision) return 1;
    std::ofstream log(argv[1]);
    if (!log) {
        std::cerr << "Cannot open output file.\n";
        return 1;
    }
    return chat(model.get(), context.get(), vision.get(), log);
}
