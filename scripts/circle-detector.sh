#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
frame=${1:-build/scene.rgb}
if [ ! -f "$frame" ] || [ "$(wc -c < "$frame")" -ne 921600 ]; then
    echo "Expected a 640 x 480 RGB8 file (921600 bytes)." >&2
    exit 1
fi
sh scripts/detector-model.sh
if [ -n "${sysroot:-}" ]; then
    sh scripts/ncnn.sh circle "-DCMAKE_SYSROOT=${sysroot#--sysroot=}"
else
    sh scripts/ncnn.sh circle
fi

# Use a separate core because the weights exceed Circle's default 2 MiB region.
out=build/detect-circle
mkdir -p "$out/core"
if [ ! -f "$out/core/Config.mk" ]; then
    git -C third_party/circle archive 7a81e1b480fe7d19fc1fc695b89bff0a0848f44b \
        include lib Rules.mk circle.ld | tar xf - -C "$out/core"
    echo 'DEFINE += -DKERNEL_MAX_SIZE=12582912 -mno-outline-atomics' > "$out/core/Config.mk"
fi
make -j4 -C "$out/core/lib" AARCH=64 RASPPI=4 PREFIX64=aarch64-linux-gnu-

# ncnn2mem generates a binary graph. The assembler includes the original weights.
${CXX:-g++} -Ithird_party/ncnn/src -Ibuild/ncnn/src third_party/ncnn/tools/ncnn2mem.cpp \
    build/ncnn/src/libncnn.a -o "$out/ncnn2mem"
cp "$frame" "$out/frame.rgb"
cp models/nanodet_plus_m_320.ncnn.param "$out/net.param"
cd "$out"
: > empty.bin
./ncnn2mem net.param empty.bin ids.h graph.h
make -f ../../baremetal/detect.mk AARCH=64 RASPPI=4 PREFIX64=aarch64-linux-gnu- \
    SYSROOT_FLAG="${sysroot:-}" GC_SECTIONS=1 EXTRALIBS="$(aarch64-linux-gnu-gcc -print-libgcc-file-name)"
end=$(aarch64-linux-gnu-nm kernel8-rpi4.elf | awk '$3 == "_end" {print $1}')
test -n "$end" && test "$((0x$end))" -le "$((0x80000 + 12582912))" || exit 1

if command -v qemu-aarch64-static >/dev/null; then
    aarch64-linux-gnu-g++ ${sysroot:+"$sysroot"} -static -O2 -Wl,--gc-sections \
        ../../tests/arm_detector.cpp infer.o scene.o ../ncnn-circle/src/libncnn.a -o detector-arm64
    qemu-aarch64-static -cpu cortex-a72 ./detector-arm64
fi
