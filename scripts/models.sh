#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
cd models
url=https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae

download() {
    file=$1
    hash=$2
    if [ ! -f "$file" ]; then
        curl -fsSL --retry 2 -C - -o "$file.part" "$url/$file"
        echo "$hash  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    else
        echo "$hash  $file" | sha256sum -c -
    fi
}

download Qwen3.5-2B-Q4_K_M.gguf aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
download mmproj-F16.gguf 7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7
