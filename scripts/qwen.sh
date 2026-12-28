#!/bin/sh
# Builds the shared Qwen engine for this Linux machine and for Circle.
set -eu
cd "$(dirname "$0")/.."
ggml=third_party/llama.cpp/ggml

case "$(uname -m)" in
    aarch64) arch=arm ;;
    *) arch=x86 ;;
esac
mkdir -p build/qwen
includes="-Ishared -I$ggml/include -I$ggml/src -I$ggml/src/ggml-cpu"
flags="-O3 -march=native -DNDEBUG -fno-math-errno -ffunction-sections -fdata-sections"
gcc $flags $includes -c "$ggml/src/ggml-cpu/arch/$arch/quants.c" -o build/qwen/kernels.o
gcc $flags $includes -c "$ggml/src/ggml-quants.c" -o build/qwen/base.o
g++ $flags $includes -std=c++17 -ffast-math -c shared/qwen.cpp -o build/qwen/engine.o
g++ $flags $includes -std=c++17 linux/qwen.cpp build/qwen/engine.o build/qwen/kernels.o build/qwen/base.o \
    -Wl,--gc-sections -pthread -o build/qwen/qwen

# Make a 2-bit copy of the word table to find likely words quickly.
if [ ! -f build/qwen/screen.gguf ]; then
    LD_LIBRARY_PATH=build/host-libs build/host-libs/llama-quantize --allow-requantize --token-embedding-type q2_K \
        models/Qwen3.5-2B-Q4_K_M.gguf build/qwen/screen.tmp Q2_K 8
    mv build/qwen/screen.tmp build/qwen/screen.gguf
fi

# Use a separate Circle core with all four CPU cores enabled.
command -v aarch64-linux-gnu-g++ >/dev/null || exit 0
out=build/qwen-circle
mkdir -p "$out/core"
if [ ! -f "$out/core/Config.mk" ]; then
    git -C third_party/circle archive 7a81e1b480fe7d19fc1fc695b89bff0a0848f44b \
        include lib Rules.mk circle.ld | tar xf - -C "$out/core"
    echo 'DEFINE += -DARM_ALLOW_MULTI_CORE -mno-outline-atomics' > "$out/core/Config.mk"
fi
# Let the PC send 64 KB before it waits for an answer instead of 15 KB. This speeds up loading.
sed -i 's/(TCP_CONFIG_MSS \* 10)/(TCP_CONFIG_MSS * 44)/' "$out/core/lib/net/tcpconnection.cpp"
for folder in lib lib/sched lib/net; do
    make -j4 -C "$out/core/$folder" AARCH=64 RASPPI=4 PREFIX64=aarch64-linux-gnu-
done
make -C "$out" -f ../../baremetal/qwen.mk AARCH=64 RASPPI=4 PREFIX64=aarch64-linux-gnu- \
    SYSROOT_FLAG="${sysroot:-}" GC_SECTIONS=1 EXTRALIBS="$(aarch64-linux-gnu-gcc -print-libgcc-file-name)"
