#include <circle/actled.h>
#include <circle/bcmwatchdog.h>
#include <circle/devicenameservice.h>
#include <circle/exceptionhandler.h>
#include <circle/interrupt.h>
#include <circle/koptions.h>
#include <circle/logger.h>
#include <circle/net/in.h>
#include <circle/net/netsubsystem.h>
#include <circle/net/socket.h>
#include <circle/sched/scheduler.h>
#include <circle/sched/task.h>
#include <circle/serial.h>
#include <circle/startup.h>
#include <circle/timer.h>

#ifdef LOADER
bool serve(CSocket &client, CInterruptSystem &interrupts);
constexpr u16 port = 8040;
constexpr unsigned blinkMs = 500;
#else
bool preview(CSocket &client, CInterruptSystem &interrupts);
constexpr u16 port = 8041;
constexpr unsigned blinkMs = 100;
#endif

// The green activity LED shows the state without HDMI or UART.
// Each setup step blinks its number once, so the last count shows where it stopped:
//   1 main() started, 2 log ready, 3 timer interrupts work, 4 Ethernet driver ready
// Then the LED keeps blinking:
//   slow blink  loader is running
//   fast blink  uploaded kernel is running
// Errors repeat with a pause:
//   6 blinks    setup failed, the Pi reboots and tries again
//   7 blinks    Circle crashed and reboots, the reason is on UART at 115200 baud
//   8 blinks    no timer interrupts, check the armstub on the SD card
class Heartbeat : public CTask {
    CActLED &led;

public:
    Heartbeat(CActLED &activityLed) : led(activityLed) {}

    void Run() override {
        while (true) {
#ifndef LOADER
            // An uploaded kernel that freezes for 15 seconds returns to the loader.
            CBcmWatchdog().Start();
#endif
            led.On();
            CScheduler::Get()->MsSleep(blinkMs);
            led.Off();
            CScheduler::Get()->MsSleep(blinkMs);
        }
    }
};

void showStep(CActLED &led, unsigned step) {
    led.Blink(step, 200, 300);
    CTimer::SimpleMsDelay(1000);
}

void showPanic() {
    CBcmWatchdog().Stop();
    for (unsigned i = 0; i < 2; ++i) showStep(*CActLED::Get(), 7);
    reboot();
}

int setupFailed(CActLED &led) {
    for (unsigned i = 0; i < 3; ++i) showStep(led, 6);
    return EXIT_REBOOT;
}

int main() {
    CActLED led;
    showStep(led, 1);
    CKernelOptions options;
    CDeviceNameService devices;
    CSerialDevice serial;
    // Circle needs this object to report a crash.
    CExceptionHandler exceptions;
    CInterruptSystem interrupts;
    CTimer timer(&interrupts);
    CLogger logger(LogNotice, &timer);
    logger.RegisterPanicHandler(showPanic);
    CScheduler scheduler;
    const u8 address[] = {169, 254, 4, 4};
    const u8 mask[] = {255, 255, 0, 0};
    CNetSubSystem network(address, mask);
    if (!serial.Initialize(115200) || !logger.Initialize(&serial)) return setupFailed(led);
    showStep(led, 2);

    if (!interrupts.Initialize() || !timer.Initialize()) return setupFailed(led);
    const unsigned ticks = timer.GetTicks();
    CTimer::SimpleMsDelay(100);
    if (timer.GetTicks() == ticks) error_halt(8);
    showStep(led, 3);

    // Do not wait for the link here. The network task picks it up later.
    if (!network.Initialize(false)) return setupFailed(led);
    showStep(led, 4);

    CSocket server(&network, IPPROTO_TCP);
    if (server.Bind(port) < 0 || server.Listen(1) < 0) {
        return setupFailed(led);
    }
    new Heartbeat(led);
    while (true) {
        CIPAddress peer;
        u16 peerPort;
        CSocket *client = server.Accept(&peer, &peerPort);
        if (!client) continue;
        client->SetOptionReceiveTimeout(5000000);
        client->SetOptionSendTimeout(5000000);
#ifdef LOADER
        bool reboot = serve(*client, interrupts);
#else
        // The PC may have given up on this connection while the kernel was starting.
        // Only stream and reboot for a viewer that sends its CAMERA01 request.
        u8 request[8];
        bool reboot = false;
        if (client->Receive(request, sizeof request, 0) == sizeof request) {
            reboot = preview(*client, interrupts);
        }
#endif
        delete client;
        if (reboot) {
            scheduler.MsSleep(500);
            return EXIT_REBOOT;
        }
    }
}
