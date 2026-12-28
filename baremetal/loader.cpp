#include <circle/chainboot.h>
#include <circle/interrupt.h>
#include <circle/net/socket.h>
#include <circle/util.h>

bool preview(CSocket &client, CInterruptSystem &interrupts);
constexpr unsigned limit = 8 * 1024 * 1024;

bool serve(CSocket &client, CInterruptSystem &interrupts) {
    // Circle discards any bytes beyond the supplied receive buffer.
    // The host waits for READY before sending the image.
    u32 header[2];
    unsigned used = 0;
    while (used < sizeof header) {
        int n = client.Receive(reinterpret_cast<u8 *>(header) + used, sizeof header - used, 0);
        if (n <= 0) return false;
        used += n;
    }
    if (!memcmp(header, "CAMERA01", 8)) return preview(client, interrupts);
    unsigned size = header[1];
    // ECHO returns the data instead of booting it, to test the connection.
    bool echo = !memcmp(header, "ECHO", 4);
    if (!echo && memcmp(header, "PI4B", 4)) return false;
    if (size < 4 || size > limit) return false;

    // Keep the source above the destination even for large detector images.
    static u8 *image = new u8[limit];
    if (!image || reinterpret_cast<uintptr>(image) < 0x80000 + size) return false;
    if (client.Send("READY", 5, 0) != 5) return false;
    used = 0;
    while (used < size) {
        int n = client.Receive(image + used, size - used, 0);
        if (n <= 0) return false;
        used += n;
    }
    if (echo) {
        client.Send(image, size, 0);
        return false;
    }
    if (client.Send("BOOT", 4, 0) != 4) return false;
    EnableChainBoot(image, size);
    return true;
}
