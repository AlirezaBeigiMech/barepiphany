#pragma once
#include <net.h>
#include "detection.h"
#include "replay.h"

namespace nanodet {
static const char *const labels[] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
    "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush"
};

inline void configure(ncnn::Net &net) {
    net.opt.num_threads = 1;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_fp16_packed = false;
}

#if NCNN_STDIO
inline bool load(ncnn::Net &net) {
    configure(net);
    return net.load_param("models/nanodet_plus_m_320.ncnn.param") == 0 &&
           net.load_model("models/nanodet_plus_m_320.ncnn.bin") == 0;
}
#endif

inline bool infer(ncnn::Net &net, const unsigned char *frame, ncnn::Mat &output) {
    if (net.input_indexes().size() != 1 || net.output_indexes().size() != 1) return false;
    static unsigned char resized[320 * 320 * 3];
    if (!prepare_frame(frame, 640, 480, resized)) return false;
    auto input = ncnn::Mat::from_pixels(resized, ncnn::Mat::PIXEL_RGB2BGR, 320, 320);
    if (input.empty()) return false;
    const float mean[] = {103.53f, 116.28f, 123.675f};
    const float scale[] = {0.017429f, 0.017507f, 0.017125f};
    input.substract_mean_normalize(mean, scale);
    auto extractor = net.create_extractor();
    if (extractor.input(net.input_indexes()[0], input)) return false;
    if (extractor.extract(net.output_indexes()[0], output)) return false;
    return output.dims == 2 && output.w == columns && output.h == rows &&
           output.elempack == 1 && output.elemsize == sizeof(float);
}
}
