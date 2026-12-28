#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Only the IMX708 register table is used by the camera kernel.
direct=df19770c3d4f223b10861488a571265f8a1edcbe
linux=0ee8ea6879f3fb11df93ec906ccc37a7ef93fc1f
root=third_party/camera-references

fetch() {
    if [ ! -f "$2" ]; then
        curl -fsSL --retry 2 "https://raw.githubusercontent.com/$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}

mkdir -p "$root/Direct2Metal/$direct" "$root/linux/$linux"
for file in camera.h camera.cpp camera_bsc.cpp camera_imx708.cpp imx708_regs.h camera_unicam.cpp camera_debayer.cpp; do
    fetch "jralbino/Direct2Metal/$direct/bsp/$file" "$root/Direct2Metal/$direct/$file"
done
fetch "raspberrypi/linux/$linux/drivers/media/i2c/imx708.c" "$root/linux/$linux/imx708.c"
fetch "raspberrypi/linux/$linux/arch/arm/boot/dts/overlays/imx708-overlay.dts" "$root/linux/$linux/imx708-overlay.dts"
fetch "raspberrypi/linux/$linux/arch/arm/boot/dts/overlays/imx708.dtsi" "$root/linux/$linux/imx708.dtsi"
