#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models build
model=nanodet-plus-m_320.onnx
if [ ! -f "models/$model" ]; then
    curl -fsSL --retry 2 "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/$model" -o "models/$model.part"
    mv "models/$model.part" "models/$model"
fi
echo "4f12723cce3d48e47ca92cb925ba74d97a965c069208edca660bbb9f7ce2c610  models/$model" | sha256sum -c -

if [ ! -f models/nanodet_plus_m_320.ncnn.bin ] || [ ! -f models/nanodet_plus_m_320.ncnn.param ]; then
    case "$(uname -m)" in
        x86_64)
            wheel=5c/b7/9665ea73f6503fea4f30abbd3eebcea1c8500095496167761a15482354bc/pnnx-20261020-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
            hash=d50d921e5897293d616444191c1a2dc5366423c81bdb4bd22a985fe8071cf17c ;;
        aarch64)
            wheel=0a/85/ba5d0b9b632822b63354fa03d6f84e1948528068897bb2cef64398c99ba9/pnnx-20261020-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl
            hash=13727adb291bf8061a4cc95c8b911ff2459b406144ad3c86e755b6e3f8953427 ;;
        *) exit 1 ;;
    esac
    curl -fsSL --retry 2 "https://files.pythonhosted.org/packages/$wheel" -o build/pnnx.whl
    echo "$hash  build/pnnx.whl" | sha256sum -c -
    python3 -m zipfile -e build/pnnx.whl build/pnnx
    chmod +x build/pnnx/pnnx/pnnx
    (cd models && ../build/pnnx/pnnx/pnnx "$model" 'inputshape=[1,3,320,320]' fp16=0)
fi
echo "ebfb33a95ace98d67b96f3ea004d35e53209b5179ff39806023eb2da5348a227  models/nanodet_plus_m_320.ncnn.param" | sha256sum -c -
echo "4a5c68c058a6a70f94e66e2483c98a1ae16568dc628e4258e8be12b45082b2eb  models/nanodet_plus_m_320.ncnn.bin" | sha256sum -c -
