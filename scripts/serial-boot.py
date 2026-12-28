"""Send a Pi 4 Circle image to the Circle IHEX-F bootloader."""
import argparse
from pathlib import Path
import sys

build = Path(__file__).resolve().parents[1] / "build"
sys.path.insert(0, str(build / "serial-python"))
import serial


def record(kind, address, data):
    body = bytes([len(data)]) + address.to_bytes(2, "big") + bytes([kind]) + data
    return b"=" + body + bytes([-sum(body) & 255])


def upload(port, image):
    if not image or 0x80000 + len(image) > 0x800000:
        sys.exit("Invalid image size or overlap with the serial loader.")
    port.reset_input_buffer()
    port.write(b"R")
    if b"IHEX-F" not in port.readline():
        sys.exit("No Circle loader reply. Check wiring, power and boot media.")
    for offset in range(0, len(image), 128):
        address = 0x80000 + offset
        if address % 65536 == 0:
            print(f"Uploading {offset * 100 // len(image)}%", end="\r", flush=True)
            port.write(record(4, 0, (address >> 16).to_bytes(2, "big")))
        port.write(record(0, address & 65535, image[offset:offset + 128]))
    port.write(record(1, 0, b""))
    port.flush()
    reply = port.readline().strip()
    if reply != b"#EOF:ok":
        sys.exit(f"Upload failed: {reply!r}. Restart the Pi before retrying.")
    print("Upload complete. Starting Circle.")
    port.timeout = 60
    port.write(b"g")
    while True:
        line = port.readline()
        if not line:
            sys.exit("No further UART output. Check the Pi display.")
        line = line.strip()
        print(line.decode(errors="replace"))
        if line.startswith((b"RGB replay", b"Detections ", b"NanoDet failed")):
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Windows serial port, e.g. COM3")
    parser.add_argument("--detector", action="store_true")
    args = parser.parse_args()
    folder = "detect-circle" if args.detector else "circle"
    image = (build / folder / "kernel8-rpi4.img").read_bytes()
    try:
        with serial.Serial(args.port, 115200, timeout=5, write_timeout=5) as port:
            upload(port, image)
    except serial.SerialException as error:
        sys.exit(str(error))
