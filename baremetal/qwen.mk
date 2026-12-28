CIRCLEHOME = core
VPATH = ../../baremetal
OBJS = ethernet.o qwen.o engine.o kernels.o base.o
LIBS = core/lib/net/libnet.a core/lib/sched/libsched.a core/lib/libcircle.a
INCLUDE = -I ../../shared
include core/Rules.mk

GGML = ../../third_party/llama.cpp/ggml
ENGINE_FLAGS = $(SYSROOT_FLAG) -O3 -mcpu=cortex-a72 -ffreestanding -fbuiltin -fno-stack-protector -U_FORTIFY_SOURCE \
	-mno-outline-atomics -ffunction-sections -fdata-sections -DNDEBUG -fno-math-errno \
	-I../../shared -I$(GGML)/include -I$(GGML)/src -I$(GGML)/src/ggml-cpu

engine.o: ../../shared/qwen.cpp ../../shared/qwen.h ../../shared/kernels.h ../../baremetal/qwen.mk
	$(PREFIX64)g++ $(ENGINE_FLAGS) -std=c++17 -ffast-math -fno-exceptions -fno-rtti -nostdinc++ -c $< -o $@

# llama.cpp's ARM kernels. The linker keeps only the functions the engine calls.
kernels.o: $(GGML)/src/ggml-cpu/arch/arm/quants.c ../../baremetal/qwen.mk
	$(PREFIX64)gcc $(ENGINE_FLAGS) -std=gnu11 -c $< -o $@

base.o: $(GGML)/src/ggml-quants.c ../../baremetal/qwen.mk
	$(PREFIX64)gcc $(ENGINE_FLAGS) -std=gnu11 -c $< -o $@
