#!/bin/sh
# rocFuzz build script
# Builds AFL++, the coverage runtime, the memory oracles and the SAND wrappers.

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

echo "=== Step 2: Building rocFuzz coverage runtime and compiler wrapper ==="
# librocfuzz_rt.so replaces cuFuzz's NVBit tool. Built without coverage, so
# it adds no edges of its own to the target's map.
cd "$ROOT/src/rocfuzz_cov"
hipcc -O2 -fPIC -shared -I"$ROOT/Tools/AFLplusplus/include" rocfuzz_host_rt.cpp -ldl \
    -o librocfuzz_rt.so
# rocfuzz-cc: the afl-cc counterpart, called as rocfuzz-hipcc, rocfuzz-clang++
# or rocfuzz-clang. The checkout path is compiled in (ROCFUZZ_PATH overrides).
cd "$ROOT/src/rocfuzz_cc"
cc -O2 -Wall -DROCFUZZ_ROOT="\"$ROOT\"" rocfuzz-cc.c -o rocfuzz-cc
for name in rocfuzz-hipcc rocfuzz-clang++ rocfuzz-clang; do
    ln -sf rocfuzz-cc "$name"
done

echo "=== Step 3: Building memory oracles ==="
# librocfuzz_guard.so: guard-page allocator, LD_PRELOADed into the vanilla app
# in place of compute-sanitizer memcheck. hsa_asan_shim.o: linked into
# host-ASan builds so ROCm's ASan runtime doesn't touch VRAM from the CPU.
cd "$ROOT/src/rocfuzz_san"
hipcc -O2 -fPIC -shared rocfuzz_guard.cpp -ldl -o librocfuzz_guard.so
hipcc -O2 -x c -c hsa_asan_shim.c -o hsa_asan_shim.o

echo "=== Step 4: Building sanitizer wrappers ==="
# Same build as cuFuzz's src/cufuzz_sand. initcheck and racecheck have no
# ROCm equivalent, so only the guard (memcheck) and ASan wrappers exist.
cd "$ROOT/src/rocfuzz_sand"
AFL_CC="$ROOT/Tools/AFLplusplus/afl-clang-fast"
SAN_PATHS="-DROCFUZZ_GUARD_LIB_DEFAULT=\"$ROOT/src/rocfuzz_san/librocfuzz_guard.so\" -DROCFUZZ_LSAN_SUPP_DEFAULT=\"$ROOT/src/rocfuzz_san/lsan.supp\""
AFL_LLVM_ONLY_FSRV=1 "$AFL_CC" -O2 $SAN_PATHS wrapper_san.c -o wrapper_memcheck.out
AFL_LLVM_ONLY_FSRV=1 "$AFL_CC" -DSAN_MODE_ASAN -O2 $SAN_PATHS wrapper_san.c -o wrapper_asan.out
AFL_LLVM_ONLY_FSRV=1 "$AFL_CC" -O2 $SAN_PATHS wrapper_persistent_san.c -o wrapper_persistent_memcheck.out
AFL_LLVM_ONLY_FSRV=1 "$AFL_CC" -DSAN_MODE_ASAN -O2 $SAN_PATHS wrapper_persistent_san.c -o wrapper_persistent_asan.out

echo "=== Build Complete ==="
