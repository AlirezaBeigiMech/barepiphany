CIRCLEHOME = core
VPATH = ../../baremetal
OBJS = detect.o infer.o scene.o
LIBS = core/lib/libcircle.a ../ncnn-circle/src/libncnn.a
include core/Rules.mk

infer.o: ../../baremetal/infer.cpp ../../shared/detector.h ../../shared/detection.h ../../shared/replay.h
	$(PREFIX64)g++ $(SYSROOT_FLAG) -std=c++17 -O2 -ffreestanding -nostdinc++ -fno-exceptions -fno-rtti \
		-U__linux__ -U__unix__ -U_FORTIFY_SOURCE -mno-outline-atomics -fno-stack-protector -fno-use-cxa-atexit \
		-I../../shared -I../../third_party/ncnn/src -I../ncnn-circle/src -c $< -o $@

scene.o: net.param.bin frame.rgb ../../models/nanodet_plus_m_320.ncnn.bin
