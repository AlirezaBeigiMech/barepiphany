LLAMA = third_party/llama.cpp
LIBDIR ?= build/llama/bin
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
.DEFAULT_GOAL := test

.PHONY: test runtime linux chat baremetal circle camera circle-core scene detector
detector: build/detect

NCNN_FLAGS = -Ishared -Ithird_party/ncnn/src -Ibuild/ncnn/src
NCNN_LIB = build/ncnn/src/libncnn.a
build/detect: linux/detect.cpp shared/detection.h shared/detector.h shared/replay.h $(NCNN_LIB)
	$(CXX) $(CXXFLAGS) $(NCNN_FLAGS) $< $(NCNN_LIB) -o $@

test: build/replay
	./build/replay

build/replay: tests/replay.cpp shared/replay.h shared/detection.h Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Ishared $< -o $@

runtime:
	cmake -S $(LLAMA) -B build/llama -DCMAKE_BUILD_TYPE=Release \
		-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
	cmake --build build/llama --target mtmd -j2

linux chat: build/chat

build/vision-chat: CXXFLAGS += -DWITH_DETECTOR $(NCNN_FLAGS)
build/vision-chat: CHAT_LIBS = $(NCNN_LIB)
build/vision-chat: shared/detector.h shared/detection.h $(NCNN_LIB)

build/chat build/vision-chat: linux/chat.cpp shared/replay.h Makefile $(LIBDIR)/libmtmd.so
	mkdir -p build
	$(CXX) $(CXXFLAGS) -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd \
		-DRUNTIME_DIR='"$(LIBDIR)"' $< -L$(LIBDIR) -Wl,-rpath,'$$ORIGIN/../$(LIBDIR)' \
		-lmtmd -lllama -lggml $(CHAT_LIBS) -o $@

PREFIX64 ?= aarch64-none-elf-
ARM_FLAGS = AARCH=64 RASPPI=4 PREFIX64=$(PREFIX64) OPTIMIZE="-O2 -mno-outline-atomics"
circle-core:
	$(MAKE) -C third_party/circle/lib $(ARM_FLAGS)

baremetal circle: circle-core
	mkdir -p build/circle
	$(MAKE) -C build/circle -f ../../baremetal/Makefile $(ARM_FLAGS) \
		EXTRALIBS="$$($(PREFIX64)gcc -print-libgcc-file-name)"

scene: build/scene.rgb build/replay circle-core
	./build/replay build/scene.rgb
	mkdir -p build/scene
	cd build && $(PREFIX64)objcopy -I binary -O elf64-littleaarch64 -B aarch64 scene.rgb scene/scene.o
	$(MAKE) -C build/scene -f ../../baremetal/Makefile $(ARM_FLAGS) RECORDED_FRAME=1 \
		EXTRALIBS="$$($(PREFIX64)gcc -print-libgcc-file-name)"

IMX708_DIR = third_party/camera-references/Direct2Metal/df19770c3d4f223b10861488a571265f8a1edcbe
.PHONY: ethernet network
network: circle-core
	$(MAKE) -C third_party/circle/lib/sched $(ARM_FLAGS)
	$(MAKE) -C third_party/circle/lib/net $(ARM_FLAGS)

ethernet: camera
	mkdir -p build/ethernet build/pattern
	$(MAKE) -C build/pattern -f ../../baremetal/Makefile PATTERN=1 GC_SECTIONS=1 $(ARM_FLAGS) \
		IMX708_DIR=../../$(IMX708_DIR) EXTRALIBS="$$($(PREFIX64)gcc -print-libgcc-file-name)"
	$(MAKE) -C build/ethernet -f ../../baremetal/Makefile LOADER=1 GC_SECTIONS=1 $(ARM_FLAGS) \
		IMX708_DIR=../../$(IMX708_DIR) EXTRALIBS="$$($(PREFIX64)gcc -print-libgcc-file-name)"

camera: network
	echo "b017c1b9cb2b18b2069e2fe321a9a2526809731e1dac7e01cfeb44cf8f1f316e  $(IMX708_DIR)/imx708_regs.h" | sha256sum -c -
	# Discard unused camera routines that require a hosted math library.
	$(MAKE) -C third_party/libcamera/lib CIRCLEHOME=../../circle GC_SECTIONS=1 $(ARM_FLAGS)
	mkdir -p build/camera
	$(MAKE) -C build/camera -f ../../baremetal/Makefile GC_SECTIONS=1 $(ARM_FLAGS) \
		IMX708_DIR=../../$(IMX708_DIR) EXTRALIBS="$$($(PREFIX64)gcc -print-libgcc-file-name)"
