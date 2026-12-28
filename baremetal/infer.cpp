#include "detector.h"
#include <datareader.h>
#include <expression.h>

// The pinned network has static shapes. Reject dynamic models without linking scanf.
int ncnn::count_expression_blobs(const std::string &) { return 0; }
int ncnn::eval_list_expression(const std::string &, const std::vector<Mat> &, std::vector<int> &) {
    return -1;
}

extern "C" int abs(int value) { return value < 0 ? -value : value; }

extern "C" {
extern const unsigned char graph[], weights[], scene[];
void report(const char *label, int percent, int left, int top, int right, int bottom);
}

// Keep the linked buffers alive while ncnn references their contents.
int detect_scene() {
    ncnn::Net net;
    nanodet::configure(net);
    const unsigned char *params = graph;
    const unsigned char *model = weights;
    ncnn::DataReaderFromMemory param_reader(params);
    ncnn::DataReaderFromMemory model_reader(model);
    if (net.load_param_bin(param_reader)) return -1;
    if (net.load_model(model_reader)) return -2;
    ncnn::Mat output;
    if (!nanodet::infer(net, scene, output)) return -3;
    static nanodet::Box boxes[nanodet::rows];
    const int count = nanodet::decode(output, boxes);
    for (int i = 0; i < count; ++i) {
        const auto &b = boxes[i];
        report(nanodet::labels[b.label], int(b.score * 100), b.left, b.top, b.right, b.bottom);
    }
    return count;
}
