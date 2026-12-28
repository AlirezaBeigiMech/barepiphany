#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=third_party/ncnn
if [ ! -d "$src" ]; then
    git clone --depth 1 --branch 20250503 https://github.com/Tencent/ncnn.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 305837fd4a722ebc47c5d72e72d8ec9ae970e932

out=build/ncnn
if [ "${1:-}" = circle ]; then
    out=build/ncnn-circle
    shift
    set -- "$@" -DCMAKE_SYSTEM_NAME=Generic -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
        -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
        -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
        "-DCMAKE_CXX_FLAGS=-U__linux__ -U__unix__ -U_FORTIFY_SOURCE -D_POSIX_C_SOURCE=200809L -include stdio.h -include time.h -nostdinc++ -ffreestanding -mno-outline-atomics -fno-stack-protector -fno-use-cxa-atexit -ffunction-sections -fdata-sections" \
        -DNCNN_SIMPLESTL=ON -DNCNN_SIMPLEMATH=ON -DNCNN_STDIO=OFF -DNCNN_STRING=OFF \
        -DNCNN_PLATFORM_API=OFF -DNCNN_C_API=OFF
fi
# The Pi 4 Cortex-A72 supports ARMv8.0. Runtime CPU dispatch is disabled.
if [ "$out" = build/ncnn-circle ] || [ "$(uname -m)" = aarch64 ]; then
    set -- "$@" -DNCNN_ARM82=OFF -DNCNN_ARM82DOT=OFF -DNCNN_ARM82FP16FML=OFF \
        -DNCNN_ARM84BF16=OFF -DNCNN_ARM84I8MM=OFF -DNCNN_ARM86SVE=OFF
fi

# Keep the graph operators and the auxiliary layers used by ncnn's CPU kernels.
for layer in $(sed -n 's/^ncnn_add_layer(\([a-zA-Z0-9_]*\).*/\1/p' "$src/src/CMakeLists.txt" | tr A-Z a-z); do
    case "$layer" in
        binaryop|concat|convolution|convolutiondepthwise|input|interp|permute|pooling|reshape|shufflechannel|sigmoid|slice|split) ;;
        padding|crop|packing|flatten|relu|clip|mish|hardswish|innerproduct|gemm|cast|bias) ;;
        scale) set -- "$@" -DWITH_LAYER_scale=ON ;;
        *) set -- "$@" "-DWITH_LAYER_$layer=OFF" ;;
    esac
done
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF \
    -DNCNN_OPENMP=OFF -DNCNN_THREADS=OFF -DNCNN_RUNTIME_CPU=OFF -DNCNN_AVX=OFF \
    -DNCNN_INT8=OFF -DNCNN_BF16=OFF -DNCNN_VULKAN=OFF "$@"
cmake --build "$out" -j4
