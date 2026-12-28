#include <camera/camerabuffer.h>
#include <camera/camerainfo.h>
#include <camera/csi2cameradevice.h>
#include <circle/bcmpropertytags.h>
#include <circle/i2cmaster.h>
#include <circle/logger.h>
#include <circle/net/socket.h>
#include <circle/timer.h>

// Pinned Direct2Metal register tables for the two-lane 1536 x 864 RAW10 mode.
struct RegVal { u16 address; u8 value; };
#include "imx708_regs.h"

LOGMODULE("imx708");
constexpr unsigned width = 1536;
constexpr unsigned height = 864;
constexpr u8 sensor = 0x1a;

class IMX708 : public CCSI2CameraDevice {
    CCameraInfo info;
    CI2CMaster bus;
    bool powered = false;

    bool power(bool on) {
        CBcmPropertyTags tags;
        TPropertyTagGPIOState gpio{};
        gpio.nGPIO = info.GetPowerPin();
        gpio.nState = on;
        return tags.GetTag(PROPTAG_SET_SET_GPIO_STATE, &gpio, sizeof gpio, 8);
    }

    bool writeRegister(u16 address, u8 value) {
        const u8 data[] = {u8(address >> 8), u8(address), value};
        if (bus.Write(sensor, data, sizeof data) == sizeof data) return true;
        LOGERR("I2C write failed at 0x%04x", unsigned(address));
        return false;
    }

    bool writeTable(const RegVal *table, int count) {
        for (int i = 0; i < count; ++i) {
            if (!writeRegister(table[i].address, table[i].value)) return false;
        }
        return true;
    }

public:
    IMX708(CInterruptSystem *interrupts)
        : CCSI2CameraDevice(interrupts), info(MachineModel4B),
          bus(info.GetI2CDevice(), true, info.GetI2CConfig()) {}

    ~IMX708() override {
        if (powered && !power(false)) LOGERR("Camera power off failed");
    }

    bool Probe() override {
        if (!Initialize() || !bus.Initialize()) return false;
        if (!power(false)) return false;
        CTimer::SimpleMsDelay(30);
        powered = power(true);
        if (!powered) return false;
        CTimer::SimpleMsDelay(80);

        const u8 idRegister[] = {0x00, 0x16};
        u8 id[2];
        // Circle's WriteReadRepeatedStart() never returns when no camera answers.
        if (bus.Write(sensor, idRegister, 2) != 2 || bus.Read(sensor, id, 2) != 2) {
            LOGERR("Cannot read chip ID at I2C address 0x1a");
            return false;
        }
        const unsigned chip = (id[0] << 8) | id[1];
        LOGNOTE("Chip ID 0x%04x, expected 0x0708", chip);
        return chip == 0x0708;
    }

    bool Start(bool) override {
        if (!writeTable(k_imx708_common, k_imx708_common_len)) return false;
        if (!writeTable(k_imx708_lsc, k_imx708_lsc_len)) return false;
        if (!writeTable(k_imx708_init, k_imx708_init_len)) return false;
        // Match Circle's non-continuous CSI-2 clock lane and start the receiver first.
        if (!writeRegister(0x3220, 1) || !EnableRX()) return false;
        if (writeRegister(0x0100, 1)) return true;
        DisableRX();
        return false;
    }

    void Stop() override {
        writeRegister(0x0100, 0);
        DisableRX();
    }

    bool SetMode(unsigned *w, unsigned *h, unsigned depth) override {
        return *w == width && *h == height && depth == 10;
    }

    // The selected sensor table flips both axes, producing BGGR.
    TFormatCode GetPhysicalFormat() const override { return FormatSBGGR10P; }
    TFormatCode GetLogicalFormat() const override { return FormatSBGGR10; }
    const TRect GetCropInfo() const override { return {768, 432, 3072, 1728}; }

    // This fixed-mode test exposes no adjustable camera controls.
    bool IsControlSupported(TControl) const override { return false; }
    int GetControlValue(TControl) const override { return 0; }
    bool SetControlValue(TControl, int) override { return false; }
    bool SetControlValuePercent(TControl, unsigned) override { return false; }
    CCameraControl::TControlInfo GetControlInfo(TControl) const override { return {}; }
};

bool preview(CSocket &client, CInterruptSystem &interrupts) {
    if (CMachineInfo::Get()->GetMachineModel() != MachineModel4B) {
        client.Send("ERR This camera test requires a Pi 4B\n", sizeof("ERR This camera test requires a Pi 4B\n") - 1, 0);
        return true;
    }
    IMX708 camera(&interrupts);
    if (!camera.Probe()) {
        client.Send("ERR IMX708 probe failed\n", sizeof("ERR IMX708 probe failed\n") - 1, 0);
        return true;
    }
    if (!camera.SetFormat(width, height) || !camera.AllocateBuffers() || !camera.Start(false)) {
        client.Send("ERR Camera setup failed\n", sizeof("ERR Camera setup failed\n") - 1, 0);
        return true;
    }

    const unsigned stride = camera.GetFormatInfo().BytesPerLine / sizeof(u16);
    const unsigned pitch = width / 2;
    static u16 pixels[pitch * (height / 2)];
    const char format[] = "RGB565 768 432\n";
    client.Send(format, sizeof format - 1, 0);
    unsigned warmup = 5;
    while (true) {
        CCameraBuffer *frame = camera.WaitForNextBuffer(2000);
        if (!frame) {
            // Closing the stream signals a capture failure.
            break;
        }
        if (warmup) {
            --warmup;
            camera.BufferProcessed();
            continue;
        }

        // Each 2x2 BGGR block supplies one RGB565 preview pixel.
        const auto raw = static_cast<const u16 *>(frame->GetPtr());
        for (unsigned y = 0; y < height / 2; ++y) {
            const u16 *top = raw + 2 * y * stride;
            const u16 *bottom = top + stride;
            u16 *row = pixels + y * pitch;
            for (unsigned x = 0; x < width; x += 2) {
                const unsigned blue = top[x] >> 5;
                const unsigned green = (top[x + 1] + bottom[x]) >> 5;
                const unsigned red = bottom[x + 1] >> 5;
                row[x / 2] = (red << 11) | (green << 5) | blue;
            }
        }
        camera.BufferProcessed();
        if (client.Send(pixels, sizeof pixels, 0) != sizeof pixels) break;
    }
    camera.Stop();
    return true;
}
