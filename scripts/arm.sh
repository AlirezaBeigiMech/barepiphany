#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# The optional Ubuntu toolchain was unpacked locally without a system install.
tools="$PWD/build/arm-tools"
if [ -x "$tools/usr/bin/aarch64-linux-gnu-g++" ]; then
    export PATH="$tools/usr/bin:$PATH"
    export LD_LIBRARY_PATH="$tools/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    sysroot="--sysroot=$tools"
fi

case "$1" in
    circle-detector)
        shift
        export sysroot
        exec sh scripts/circle-detector.sh "$@"
        ;;
    qwen)
        export sysroot
        exec sh scripts/qwen.sh
        ;;
    baremetal|camera|ethernet|scene)
        if command -v aarch64-none-elf-g++ >/dev/null; then
            exec make "$1"
        fi
        exec make "$1" PREFIX64=aarch64-linux-gnu-
        ;;
    test)
        shift
        mkdir -p build
        aarch64-linux-gnu-g++ ${sysroot:+"$sysroot"} -std=c++17 -O2 -static -Ishared tests/replay.cpp -o build/replay-arm64
        exec qemu-aarch64-static build/replay-arm64
        ;;
esac
