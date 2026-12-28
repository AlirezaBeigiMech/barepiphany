#include <circle/interrupt.h>
#include <circle/net/socket.h>

// Streams moving color bands to test chain boot and TCP without the camera.
bool preview(CSocket &client, CInterruptSystem &) {
    constexpr unsigned width = 768;
    constexpr unsigned height = 432;
    static u16 pixels[width * height];
    const char format[] = "RGB565 768 432\n";
    client.Send(format, sizeof format - 1, 0);
    for (unsigned frame = 0; true; ++frame) {
        for (unsigned y = 0; y < height; ++y) {
            for (unsigned x = 0; x < width; ++x) {
                pixels[y * width + x] = (x + y + frame) * 64;
            }
        }
        if (client.Send(pixels, sizeof pixels, 0) != sizeof pixels) return true;
    }
}
