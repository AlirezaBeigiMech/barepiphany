#include <circle/koptions.h>
#include <circle/devicenameservice.h>
#include <circle/screen.h>
#include <circle/serial.h>
#include <circle/startup.h>
#include <circle/string.h>
#include "../shared/replay.h"

#ifdef RECORDED_FRAME
extern "C" const unsigned char _binary_scene_rgb_start[];
#endif

int main() {
    CKernelOptions options;
    CDeviceNameService devices;
    CScreenDevice screen(options.GetWidth(), options.GetHeight());
    CSerialDevice serial;
    const bool hdmi = screen.Initialize();
    const bool uart = serial.Initialize(115200);

    CString message;
#ifdef RECORDED_FRAME
    const unsigned checksum = frame_checksum(_binary_scene_rgb_start, 640, 480);
    message.Format("Recorded RGB checksum %08x\r\n", checksum);
#else
    const unsigned checksum = replay_checksum();
    message.Format("RGB replay checksum %08x %s\r\n", checksum,
                   checksum == 0x8a9f0fc5u ? "PASS" : "FAIL");
#endif
    if (uart) serial.Write(message, message.GetLength());
    if (hdmi) screen.Write(message, message.GetLength());
    halt();
    return EXIT_HALT;
}
