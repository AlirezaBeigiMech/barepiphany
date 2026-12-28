"""Upload a Circle kernel over a private Ethernet cable."""
import argparse
import os
from pathlib import Path
import socket
import struct
import sys
import time

PI = "169.254.4.4"
BUILD = Path(__file__).resolve().parents[1] / "build"


def connect(port):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            sock = socket.create_connection((PI, port), timeout=2)
            sock.settimeout(10)
            return sock
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"No response from {PI}:{port}. Check Pi power, SD card and Ethernet.")


def upload(image):
    if not 4 <= len(image) <= 8 * 1024 * 1024:
        raise ValueError("Kernel must be between 4 bytes and 8 MiB.")
    print("Waiting for Ethernet loader...", flush=True)
    with connect(8040) as sock, sock.makefile("rb") as reply:
        sock.sendall(struct.pack("<4sI", b"PI4B", len(image)))
        if reply.read(5) != b"READY":
            raise OSError("Loader rejected the image header.")
        sock.sendall(image)
        if reply.read(4) != b"BOOT":
            raise OSError("Kernel transfer was not acknowledged.")
    print(f"Loader accepted {len(image)} bytes.", flush=True)


def echo():
    data = os.urandom(1024 * 1024)
    print("Waiting for Ethernet loader...", flush=True)
    with connect(8040) as sock, sock.makefile("rb") as reply:
        sock.sendall(struct.pack("<4sI", b"ECHO", len(data)))
        if reply.read(5) != b"READY":
            raise OSError("Loader does not support the echo test.")
        sock.sendall(data)
        if reply.read(len(data)) != data:
            raise OSError("Echoed data does not match.")
    print(f"Echo of {len(data)} bytes matches.")


def frames(stream):
    from PIL import Image
    header = stream.readline(128)
    if header != b"RGB565 768 432\n":
        raise OSError(header.decode(errors="replace").strip() or "No camera header.")
    size = 768 * 432 * 2
    while True:
        data = stream.read(size)
        if len(data) != size:
            raise OSError("Camera stream ended before a complete frame arrived.")
        yield Image.frombytes("RGB", (768, 432), data, "raw", "BGR;16")


def preview(resident=False):
    import tkinter as tk
    from PIL import ImageTk
    print("Waiting for camera...", flush=True)
    with connect(8040 if resident else 8041) as sock, sock.makefile("rb") as stream:
        sock.sendall(b"CAMERA01")
        images = frames(stream)
        first = next(images)
        print("Received first camera frame.", flush=True)
        window = tk.Tk()
        window.title("Pi 4B • IMX708")
        photo = ImageTk.PhotoImage(first)
        tk.Label(window, image=photo).pack()
        window.protocol("WM_DELETE_WINDOW", window.quit)
        window.bind("<Escape>", lambda event: window.quit())

        def refresh():
            try:
                photo.paste(next(images))
            except OSError as error:
                print(error, file=sys.stderr)
                window.quit()
                return
            window.after(1, refresh)

        window.after(1, refresh)
        window.mainloop()
        window.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--echo", action="store_true", help="Test the connection to the loader")
    mode.add_argument("--pattern", action="store_true", help="Upload the synthetic frame test")
    mode.add_argument("--camera", action="store_true")
    mode.add_argument("--resident", action="store_true", help="Use the camera built into the SD loader")
    mode.add_argument("--view", action="store_true", help="Connect to a running camera kernel")
    mode.add_argument("--detector", action="store_true")
    mode.add_argument("--image", type=Path)
    args = parser.parse_args()
    folder = "detect-circle" if args.detector else "circle"
    if args.camera:
        folder = "camera"
    if args.pattern:
        folder = "pattern"
    path = args.image or BUILD / folder / "kernel8-rpi4.img"
    try:
        if args.echo:
            echo()
        elif not args.view and not args.resident:
            upload(path.read_bytes())
        if args.camera or args.pattern or args.view or args.resident:
            preview(args.resident)
    except (OSError, ValueError, ImportError) as error:
        sys.exit(str(error))
