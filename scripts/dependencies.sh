#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p third_party

checkout() {
    if [ ! -d "third_party/$1" ]; then
        git init -q "third_party/$1"
        git -C "third_party/$1" remote add origin "https://github.com/$2.git"
        git -C "third_party/$1" fetch --depth 1 origin "$3"
        git -C "third_party/$1" checkout -q --detach FETCH_HEAD
    fi
    if [ "$(git -C "third_party/$1" rev-parse HEAD)" != "$3" ]; then
        echo "Unexpected $1 revision. Expected $3." >&2
        exit 1
    fi
}

checkout llama.cpp ggml-org/llama.cpp 3d1998634e62b3a9920ea549c920bfc356ac599e
checkout circle rsta2/circle 7a81e1b480fe7d19fc1fc695b89bff0a0848f44b
checkout libcamera rsta2/libcamera b8c1f2c040625438d1a0dbdcecb1b271a4cfbb92
sh scripts/camera-references.sh
