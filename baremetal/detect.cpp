#include <circle/koptions.h>
#include <circle/devicenameservice.h>
#include <circle/screen.h>
#include <circle/serial.h>
#include <circle/startup.h>
#include <circle/string.h>

int detect_scene();
static CSerialDevice *uart;
static CScreenDevice *display;

static void print(const CString &message) {
    if (uart) uart->Write(message, message.GetLength());
    if (display) display->Write(message, message.GetLength());
}

extern "C" void report(const char *label, int percent, int left, int top, int right, int bottom) {
    CString line;
    line.Format("%s %d%% (%d,%d)-(%d,%d)\r\n", label, percent, left, top, right, bottom);
    print(line);
}

int main() {
    CKernelOptions options;
    CDeviceNameService devices;
    CSerialDevice serial;
    CScreenDevice screen(options.GetWidth(), options.GetHeight());
    if (serial.Initialize(115200)) uart = &serial;
    if (screen.Initialize()) display = &screen;
    print("NanoDet 640x480 replay\r\n");
    const int count = detect_scene();
    CString line;
    if (count < 0) line.Format("NanoDet failed at stage %d\r\n", -count);
    else line.Format("Detections %d\r\n", count);
    print(line);
    halt();
    return EXIT_HALT;
}
