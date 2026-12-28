CIRCLEHOME = ../../third_party/circle
VPATH = ../../baremetal
ifdef IMX708_DIR
OBJS = ethernet.o camera.o
ifdef PATTERN
OBJS = ethernet.o pattern.o
endif
ifdef LOADER
OBJS += loader.o
DEFINE += -DLOADER
endif
INCLUDE = -I ../../third_party/libcamera/include -I $(IMX708_DIR)
LIBS = ../../third_party/libcamera/lib/libcamera.a
LIBS += $(CIRCLEHOME)/lib/net/libnet.a $(CIRCLEHOME)/lib/sched/libsched.a $(CIRCLEHOME)/lib/libcircle.a
else
OBJS = main.o
LIBS = $(CIRCLEHOME)/lib/libcircle.a
ifdef RECORDED_FRAME
DEFINE += -DRECORDED_FRAME
LIBS += scene.o
endif
endif

include $(CIRCLEHOME)/Rules.mk

-include $(DEPS)
