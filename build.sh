#!/bin/sh
# rocFuzz build script
# Builds AFL++ and the coverage runtime. Later steps add the sanitizer wrappers.

set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

if ! command -v hipcc >/dev/null 2>&1; then
    echo "ERROR: hipcc not on PATH (activate the rocm conda env)" >&2
    exit 1
fi

# AFL++ is a host-side tool, built with the system LLVM. ROCm's clang 23
# ships no LLVM headers, so AFL++'s compiler plugins can't be built against it.
LLVM_CONFIG=${LLVM_CONFIG:-/usr/lib/llvm-20/bin/llvm-config}

echo "=== Building rocFuzz ==="

echo "=== Step 1: Building AFL++ ==="
cd "$ROOT/Tools/AFLplusplus"
if grep -q "CUFUZZ: Force the map size" src/afl-forkserver.c; then
    echo "AFL++ already has the cuFuzz patch"
else
    echo "Applying Tools/AFLplusplus.patch"
    patch -p1 < "$ROOT/Tools/AFLplusplus.patch"
fi
make clean
LLVM_CONFIG="$LLVM_CONFIG" make -j"$(nproc)"

echo "=== Step 2: Building rocFuzz coverage runtime ==="
# Replaces cuFuzz's NVBit tool. Built without coverage, so it adds no edges
# of its own to the target's map.
cd "$ROOT/src/rocfuzz_cov"
hipcc -O2 -I"$ROOT/Tools/AFLplusplus/include" -c rocfuzz_host_rt.cpp -o rocfuzz_host_rt.o

echo "=== Build Complete ==="
