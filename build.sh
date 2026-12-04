#!/bin/sh
# rocFuzz build script
# Builds AFL++. Later steps add the coverage runtimes and sanitizer wrappers.

set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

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

echo "=== Build Complete ==="
