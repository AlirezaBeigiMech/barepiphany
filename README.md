# BarePiphany

**A Raspberry Pi 4B that chats and sees, with no operating system.**

BarePiphany runs a 2-billion-parameter language model, an object detector and a live camera directly on the Pi's hardware. There is no Linux underneath, only small kernels built on the [Circle](https://github.com/rsta2/circle) bare-metal framework. The same chat and detection workloads also run on Linux for comparison.

![Qwen3.5-2B answering three questions on a bare-metal Raspberry Pi 4B](docs/llm.gif)

*Replay of answers and timings from the Pi benchmark, at 2× speed. The current version is faster.*

![Raw camera frames becoming a color preview on the PC](docs/camera.gif)

*Illustration of the camera path from the sensor to the PC.*

## What works

| Feature | Bare metal | Linux |
| --- | --- | --- |
| Text chat with Qwen3.5-2B | Yes, on all four cores | Yes |
| Live Camera Module 3 (IMX708) preview | Yes, streamed to a PC over Ethernet | Snapshots with `rpicam-still` |
| NanoDet-Plus object detection | Yes, on a recorded frame | Yes |
| Questions about images | Not yet | Yes |
| Detection on live camera frames | Not yet | On snapshots |

Each bare-metal feature is a separate kernel. A small loader on the SD card receives most of them over Ethernet, so you do not need to rewrite the card for every change.

## Qwen on bare metal: measured results

Measured on a physical Pi 4B with Qwen3.5-2B (Q4_K_M) at 1500 MHz, unless noted. The reply is 32 tokens or fewer, except in the long reply test.

| Test | First token | Reply speed |
| --- | ---: | ---: |
| 32-token prompt, 4 cores | 5.3 s | 2.7 tokens/s |
| 32-token prompt, 1 core | 19.8 s | 1.2 tokens/s |
| 32-token prompt, 4 cores at 600 MHz | 13.0 s | 1.7 tokens/s |
| 512-token prompt, 4 cores | 84.2 s | 2.6 tokens/s |
| 256-token reply, 4 cores | 5.5 s | 2.6 tokens/s |

See the [full results](results/pi4-circle-qwen.csv). Two later changes made short chats faster:

- **Shared opening text:** the engine reads the fixed start of every prompt once and reuses it. Short questions now get their first word after about 2.5 to 4 seconds.
- **Two-stage word search:** a 2-bit table picks the best 64 words, then the original table scores them. A short reply went from 2.7 to 3.2 tokens per second. All six replies in a PC test matched the full search.

## How it works

```text
PC                                   Raspberry Pi 4B (no OS)
--------------------                 ----------------------------------
scripts/ethernet-boot.py  -- TCP --> SD card loader --> camera kernel
scripts/qwen.py           -- TCP --> SD card loader --> Qwen kernel
  tokenizer and weights                                 inference, 4 cores
```

- **Qwen:** the [engine](shared/qwen.cpp) runs the text part of the model on a Pi with 2 GB of RAM. It combines llama.cpp's quantized ARM kernels with [custom ones for the Cortex-A72](shared/kernels.h). The PC handles the text-to-token conversion and sends the weights, which takes about two minutes after each start.
- **Camera:** the [camera kernel](baremetal/camera.cpp) starts the IMX708 sensor over I2C, receives raw 1536 × 864 frames over CSI-2 and streams 768 × 432 color frames to the PC. Exposure and focus are fixed.
- **Detector:** [NanoDet-Plus](shared/detector.h) runs through ncnn on one core, with the same code on both platforms.

## Project layout

| Folder | Contents |
| --- | --- |
| [baremetal](baremetal/) | Loader, Qwen, camera, detector and test kernels |
| [linux](linux/) | Chat, detection and Raspberry Pi checks |
| [shared](shared/) | Qwen engine, detector and image code used by both platforms |
| [scripts](scripts/) | Downloads, builds and PC tools |
| [tests](tests/) | Test programs, images and prompts |

Downloads and build output go to `third_party/`, `models/` and `build/`, which Git ignores.

## Getting started

You need:

- A Raspberry Pi 4B with a 64-bit [Circle](https://github.com/rsta2/circle) SD card, including its firmware, config and armstub
- A direct Ethernet cable between the Pi and the PC
- [Pixi](https://pixi.sh). On Windows, also WSL with a distribution named `Ubuntu` that has GCC, Make, CMake, Git and curl
- The GNU ARM64 compiler (`g++-aarch64-linux-gnu` on Ubuntu)
- Python 3 on the PC
- For the camera: a Camera Module 3 and [Pillow](https://pypi.org/project/pillow/)

Run all commands from the project root.

```sh
pixi install --locked
pixi run deps        # download the pinned Circle, libcamera and llama.cpp sources
pixi run test        # check the shared image and detection code
```

### 1. Install the Ethernet loader

```sh
pixi run ethernet
```

Back up `kernel8-rpi4.img` from the SD card. Then copy `build/ethernet/kernel8-rpi4.img` to the boot partition under the same name and start the Pi.

The Pi uses the address 169.254.4.4/16. Windows can use its automatic 169.254.x.x address. Test the connection first:

```sh
ping 169.254.4.4
python scripts/ethernet-boot.py --echo
python scripts/ethernet-boot.py --pattern   # start a kernel that streams test frames
```

> [!WARNING]
> Anyone who can reach the loader can run code on the Pi. Use a direct cable, not a shared network.

### 2. Start the camera

```sh
python -m pip install Pillow
python scripts/ethernet-boot.py --camera
```

The new kernel needs about 11 seconds to answer. Press Escape or close the window to stop the stream and restart the loader. `ERR IMX708 probe failed` usually means a loose or reversed camera cable.

Two other options are available: `--resident` uses the camera built into the loader, and `--view` connects to a camera kernel that is already running.

### 3. Chat with Qwen

The build needs the `llama-quantize` tool from the llama.cpp b9500 release. On x86-64 Linux or in WSL, fetch it once:

```sh
mkdir -p build/host-libs
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b9500/llama-b9500-bin-ubuntu-x64.tar.gz |
    tar xz -C build/host-libs --strip-components=1
```

Then build the kernel and start chatting:

```sh
pixi run models      # download and verify 1.95 GB of model files
pixi run qwen
python scripts/qwen.py
```

Each question starts a new conversation. Add `--benchmark results/new.csv` to repeat the measurements, or `--linux` to run the same engine on a Linux machine.

### 4. Detect objects

The detector reads one packed 640 × 480 RGB8 file. This example converts any image:

```sh
python -c "from PIL import Image; open('build/scene.rgb', 'wb').write(Image.open('photo.jpg').convert('RGB').resize((640, 480)).tobytes())"
pixi run detector
pixi run detect build/scene.rgb             # on Linux
pixi run circle-detector build/scene.rgb    # build the bare-metal kernel
python scripts/ethernet-boot.py --detector  # run it on the Pi
```

The bare-metal kernel contains the image and the model. It prints the results on HDMI and UART, then halts. Power cycle the Pi afterward.

## Chat about images on Linux

The Linux chatbot uses the full vision model and can also pass NanoDet results to Qwen.

```sh
pixi run runtime
pixi run linux
pixi run chat results/session.csv
pixi run vision-chat results/vision-session.csv   # with NanoDet, after "pixi run detector"
```

Use a new CSV filename each time. The file records the timing of every answer.

| Command | Action |
| --- | --- |
| `/image PATH` | Add a JPEG or PNG image to the next question |
| `/rgb PATH` | Add a packed 640 × 480 RGB8 image |
| `/camera` | Take a snapshot on a Pi with `rpicam-still` |
| `/clear` | Forget the conversation and waiting images |
| `/quit` | Exit |

## Status light

The green LED shows the state of the loader and of the camera and test frame kernels.

| LED | Meaning |
| --- | --- |
| Never blinks | The kernel did not start. Check the card, firmware and config |
| 1, 2, 3, 4 blinks, once each | Setup steps. If it stops early, the next step hangs |
| Slow blink, once per second | The loader is ready |
| Fast blink, five per second | An uploaded kernel is running |
| Groups of 6 | Setup failed, for example Ethernet. The Pi restarts and retries |
| Groups of 7 | The kernel crashed. UART shows the reason at 115200 baud |
| Groups of 8 | No timer interrupts. Check the armstub on the card |

## Tests

```sh
pixi run test
pixi run test-arm64   # needs the ARM64 compiler and qemu-user-static
```

Both should print `PASS` and the checksum `8a9f0fc5`. They cover image preparation and detection decoding. Test the kernels themselves on a real Pi.

## Known limits

- Qwen on bare metal handles text only, with a 2048-token context.
- Long prompts are slow: about 6 tokens per second.
- The Pi reached 81 °C during the benchmark, so cooling is a good idea.
- The camera uses fixed settings and does not feed the detector yet.

## Built on

- [Circle](https://github.com/rsta2/circle) and [libcamera for Circle](https://github.com/rsta2/libcamera) by Rene Stange
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ncnn](https://github.com/Tencent/ncnn)
- [Qwen3.5-2B GGUF files](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) from Unsloth and [NanoDet-Plus](https://github.com/RangiLyu/nanodet)
- [Direct2Metal](https://github.com/jralbino/Direct2Metal) for the IMX708 register table, downloaded during setup

## License

[GPL-3.0](LICENSE). Downloaded sources and models keep their own licenses.
