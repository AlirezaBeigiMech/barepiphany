#!/bin/sh
# Collect hardware details without changing the Pi's boot or camera settings.
set -eu
if [ ! -r /proc/device-tree/model ]; then
    echo "Run on the Raspberry Pi under Linux." >&2
    exit 1
fi
tr -d '\000' < /proc/device-tree/model
echo
uname -rm
grep '^Revision' /proc/cpuinfo || echo "Revision unavailable"
grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
df -h .
if command -v vcgencmd >/dev/null; then
    vcgencmd measure_temp
    vcgencmd get_throttled
else
    echo "Firmware diagnostics unavailable"
fi
if command -v rpicam-hello >/dev/null; then
    rpicam-hello --list-cameras
else
    echo "Camera enumeration unavailable"
fi
