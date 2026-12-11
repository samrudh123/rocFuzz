#!/bin/sh
# rocFuzz build verification (fail-closed). Mirrors cuFuzz/verify_build.sh;
# each porting step adds its own section.

set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

GPU_ARCH=${GPU_ARCH:-gfx1200}

echo "=== rocFuzz Build Verification ==="
echo "GPU Architecture: $GPU_ARCH"

if ! command -v hipcc >/dev/null 2>&1; then
    echo "ERROR: hipcc not on PATH (activate the rocm conda env)" >&2
    exit 1
fi

AFL_DIR="$ROOT/Tools/AFLplusplus"
AFL_FUZZ="$AFL_DIR/afl-fuzz"
AFL_SHOWMAP="$AFL_DIR/afl-showmap"
AFL_COMPILER_RT="$AFL_DIR/afl-compiler-rt.o"
ROCFUZZ_RT="$ROOT/src/rocfuzz_cov/librocfuzz_rt.so"
ROCFUZZ_HIPCC="$ROOT/src/rocfuzz_cc/rocfuzz-hipcc"
ROCFUZZ_CXX="$ROOT/src/rocfuzz_cc/rocfuzz-clang++"
GUARD_LIB="$ROOT/src/rocfuzz_san/librocfuzz_guard.so"
ASAN_SHIM="$ROOT/src/rocfuzz_san/hsa_asan_shim.o"
LSAN_SUPP="$ROOT/src/rocfuzz_san/lsan.supp"
SAND_DIR="$ROOT/src/rocfuzz_sand"

for p in "$AFL_FUZZ" "$AFL_SHOWMAP" "$AFL_COMPILER_RT" "$ROCFUZZ_RT" "$ROCFUZZ_HIPCC" \
         "$ROCFUZZ_CXX" "$GUARD_LIB" \
         "$ASAN_SHIM" "$SAND_DIR/wrapper_memcheck.out" "$SAND_DIR/wrapper_asan.out" \
         "$SAND_DIR/wrapper_persistent_memcheck.out" "$SAND_DIR/wrapper_persistent_asan.out"; do
    if [ ! -e "$p" ]; then
        echo "ERROR: missing $p (run ./build.sh first)" >&2
        exit 1
    fi
done

# Reads one field from an afl-fuzz output directory's fuzzer_stats.
afl_stat() {
    stats="$1/default/fuzzer_stats"
    [ -f "$stats" ] || stats="$1/fuzzer_stats"
    [ -f "$stats" ] || return 0
    awk -F: -v key="$2" '$1 ~ "^" key "[ \t]*$" { gsub(/[ \t]/, "", $2); print $2 }' "$stats"
}

cd "$ROOT/targets/sampleApp"
rm -rf out oracle_out
mkdir -p oracle_out

echo "=== Building sample application ==="
hipcc sampleApp.hip -O2 -Rpass-analysis=kernel-resource-usage \
    --offload-arch="$GPU_ARCH" -o sampleApp-vanilla.out

echo "=== Baseline oracle (vanilla binary, every select value) ==="
# select=6 reads out of bounds but does not fault on the GPU; it is expected
# to pass here. The guard-allocator oracle below catches it.
for s in 0 1 2 3 4 5 6 7 8; do
    printf '%s\n' "$s" > oracle_out/sel.txt
    if ! ./sampleApp-vanilla.out oracle_out/sel.txt > "oracle_out/vanilla_$s.log" 2>&1; then
        echo "ERROR: select=$s exited non-zero; see targets/sampleApp/oracle_out/vanilla_$s.log" >&2
        exit 1
    fi
    if ! grep -q "Test PASSED" "oracle_out/vanilla_$s.log"; then
        echo "ERROR: select=$s did not print Test PASSED" >&2
        exit 1
    fi
done

echo "BASELINE_OK selects=0..8"

echo "=== Building host-ASan sample application ==="
# cuFuzz's ASAN_APP. Device code can't take ASan on gfx1200 (no XNACK), so
# only host code is checked; hsa_asan_shim.o keeps ROCm's ASan runtime from
# writing allocation headers into VRAM.
ASAN_RT_DIR=$(dirname "$(hipcc -fsanitize=address -shared-libsan -print-file-name=libclang_rt.asan-x86_64.so)")
hipcc sampleApp.hip -O1 -g -fno-omit-frame-pointer -fsanitize=address -shared-libsan \
    --offload-arch="$GPU_ARCH" -Wno-option-ignored -c -o oracle_out/sampleApp-asan.o
hipcc oracle_out/sampleApp-asan.o "$ASAN_SHIM" -fsanitize=address -shared-libsan \
    --offload-arch="$GPU_ARCH" -ldl -Wl,-rpath,"$ASAN_RT_DIR" -o sampleApp-asan.out

echo "=== Memory oracles (guard allocator and host ASan, every select value) ==="
# Guard allocator (src/rocfuzz_san/rocfuzz_guard.cpp), the stand-in for
# compute-sanitizer memcheck: select=6 must exit 99 with a fault report, every
# other select must pass unchanged.
for s in 0 1 2 3 4 5 6 7 8; do
    printf '%s\n' "$s" > oracle_out/sel.txt
    code=0
    LD_PRELOAD="$GUARD_LIB" ./sampleApp-vanilla.out oracle_out/sel.txt \
        > "oracle_out/guard_$s.log" 2>&1 || code=$?
    if [ "$s" = 6 ]; then
        if [ "$code" != 99 ] || ! grep -q "ROCFUZZ_SAN: device memory fault after kernel" "oracle_out/guard_6.log"; then
            echo "ERROR: guard allocator missed the select=6 out-of-bounds read (exit $code); see targets/sampleApp/oracle_out/guard_6.log" >&2
            exit 1
        fi
    elif [ "$code" != 0 ] || ! grep -q "Test PASSED" "oracle_out/guard_$s.log"; then
        echo "ERROR: select=$s fails under the guard allocator (exit $code); see targets/sampleApp/oracle_out/guard_$s.log" >&2
        exit 1
    fi
done
echo "GUARD_OK select=6 caught, selects 0-5,7,8 clean"

# Host ASan has nothing to find in sampleApp (its bug is on the device); this
# checks that an ASan build runs clean on HIP at all.
for s in 3 6; do
    printf '%s\n' "$s" > oracle_out/sel.txt
    if ! ASAN_OPTIONS=protect_shadow_gap=0:exitcode=98 LSAN_OPTIONS=suppressions="$LSAN_SUPP" \
            ./sampleApp-asan.out oracle_out/sel.txt > "oracle_out/asan_$s.log" 2>&1; then
        echo "ERROR: sampleApp-asan.out fails on select=$s; see targets/sampleApp/oracle_out/asan_$s.log" >&2
        tail -n 20 "oracle_out/asan_$s.log" >&2
        exit 1
    fi
done
echo "ASAN_OK selects=3,6"

echo "=== Building host-instrumented sample application ==="
# cuFuzz uses `nvcc --compiler-bindir afl-clang-fast++`. hipcc is clang 23 and
# cannot load AFL++'s LLVM 20 plugins, so rocfuzz-hipcc (src/rocfuzz_cc) adds
# clang's own trace-pc-guard (AFL++'s "LLVM native" mode) and the __AFL_*
# macros, and links AFL++'s runtime the way afl-clang-fast++ would.
# Compile and link separately: hipcc puts `-x hip` before every input, so an
# .o given alongside the .hip would be parsed as HIP source.
# sampleApp-hostcov (host coverage only) is the control for the device oracle.
ROCFUZZ_CC_HOST_ONLY=1 "$ROCFUZZ_HIPCC" sampleApp.hip -O2 --offload-arch="$GPU_ARCH" \
    -c -o oracle_out/sampleApp-hostcov.o
ROCFUZZ_CC_HOST_ONLY=1 "$ROCFUZZ_HIPCC" oracle_out/sampleApp-hostcov.o -O2 \
    --offload-arch="$GPU_ARCH" -o sampleApp-hostcov.out

echo "=== Building device-instrumented sample applications ==="
# cuFuzz gets device coverage by AFL_PRELOAD-ing its NVBit tool; rocFuzz
# compiles it in. rocfuzz-hipcc passes trace-pc-guard to the host and device
# compiles alike (-Xclang), force-includes rocfuzz_dev_rt.h (device callbacks:
# edge hash, one map update per wavefront) with a per-file salt, and keeps the
# kernel inputs the callback reads (-amdgpu-attributor-enable=0). At link it
# puts librocfuzz_rt.so ahead of libamdhip64: its hipLaunchKernel and
# __hipUnregisterFatBinary bind the device map, merge it into AFL's at exit or
# at each persistent iteration's end notification, and serialize launches
# (cuFuzz SERIALIZE_GRIDS).
for app in sampleApp sampleApp_persistent; do
    "$ROCFUZZ_HIPCC" "$app.hip" -O2 --offload-arch="$GPU_ARCH" -c -o "oracle_out/$app.o"
    "$ROCFUZZ_HIPCC" "oracle_out/$app.o" -O2 --offload-arch="$GPU_ARCH" -o "$app.out"
done

export AFL_SKIP_CPUFREQ=1 AFL_NO_AFFINITY=1 CUFUZZ_MAP_SIZE=65536
# Same timeout as cuFuzz; HIP start-up takes about 0.1 s here.
SHOWMAP_T=1000000

echo "=== Host-coverage oracle (afl-showmap) ==="
for run in "host3 in/test3.txt" "host7 in/test7.txt" "nofile oracle_out/does_not_exist"; do
    set -- $run
    if ! "$AFL_SHOWMAP" -q -t "$SHOWMAP_T" -o "oracle_out/map.$1" -- ./sampleApp-hostcov.out "$2"; then
        echo "ERROR: afl-showmap failed on sampleApp-hostcov.out $2" >&2
        exit 1
    fi
done

if [ ! -s oracle_out/map.host3 ]; then
    echo "ERROR: afl-showmap produced an empty host coverage map" >&2
    exit 1
fi

if cmp -s oracle_out/map.host3 oracle_out/map.nofile; then
    echo "ERROR: valid and missing input give the same map (host instrumentation not active)" >&2
    exit 1
fi

# Host code never branches on select; only the kernel does. Seeing that
# difference needs device coverage, which the device oracle below checks.
if ! cmp -s oracle_out/map.host3 oracle_out/map.host7; then
    echo "ERROR: host maps differ for select=3 and select=7; host code is not expected to branch on select" >&2
    exit 1
fi

HOST_TUPLES=$(grep -c ':' oracle_out/map.host3 || true)
echo "HOST_COV_OK host_tuples=$HOST_TUPLES"

echo "=== Device-coverage oracle (afl-showmap) ==="
for run in "dev3 in/test3.txt" "dev3b in/test3.txt" "dev7 in/test7.txt"; do
    set -- $run
    if ! TOOL_VERBOSE=1 "$AFL_SHOWMAP" -t "$SHOWMAP_T" -o "oracle_out/map.$1" -- ./sampleApp.out "$2" \
            > "oracle_out/device_$1.log" 2>&1; then
        echo "ERROR: afl-showmap failed on sampleApp.out $2; see targets/sampleApp/oracle_out/device_$1.log" >&2
        tail -n 30 "oracle_out/device_$1.log" >&2
        exit 1
    fi
done

# Device-side bytes written into the quantized coverage map (cuFuzz checks
# the same line from its NVBit tool).
DEV_BYTES=$(sed -n 's/.*device_cov_quan: bytes_set_in_map: \([0-9][0-9]*\).*/\1/p' oracle_out/device_dev3.log | tail -n 1)
if [ -z "$DEV_BYTES" ] || [ "$DEV_BYTES" -lt 1 ]; then
    echo "ERROR: device coverage map is empty (bytes_set_in_map=${DEV_BYTES:-unset})" >&2
    tail -n 30 oracle_out/device_dev3.log >&2
    exit 1
fi

# Only the first active lane of each wavefront updates the map (cuFuzz's
# leader election). sampleApp runs 1024 threads, so counting lanes would give
# 1024 on the entry edge; counting wavefronts gives 32 (wave32) or 16 (wave64).
MAX_COUNT=$(sed -n 's/.*ROCFUZZ_COV: slot [0-9]* count \([0-9][0-9]*\).*/\1/p' oracle_out/device_dev3.log | sort -n | tail -n 1)
if [ -z "$MAX_COUNT" ] || [ "$MAX_COUNT" -gt 64 ]; then
    echo "ERROR: largest device slot count is ${MAX_COUNT:-unset}; lanes are being counted, not wavefronts" >&2
    exit 1
fi

if cmp -s oracle_out/map.host3 oracle_out/map.dev3; then
    echo "ERROR: device-instrumented map is identical to the host-only control (device coverage did not land)" >&2
    exit 1
fi

if cmp -s oracle_out/map.dev3 oracle_out/map.dev7; then
    echo "ERROR: select=3 and select=7 give the same device coverage" >&2
    exit 1
fi

if ! cmp -s oracle_out/map.dev3 oracle_out/map.dev3b; then
    echo "ERROR: the same input gave two different maps (unstable device coverage)" >&2
    exit 1
fi

DEV_TUPLES=$(grep -c ':' oracle_out/map.dev3 || true)
echo "DEVICE_COV_OK device_bytes=$DEV_BYTES max_wave_count=$MAX_COUNT host_tuples=$HOST_TUPLES total_tuples=$DEV_TUPLES"

export AFL_NO_UI=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1

echo "=== Running AFL++ for 200 executions (host + device coverage) ==="
if ! "$AFL_FUZZ" -x sample.dict -i in/ -o out/ \
        -t 1000000 -E 200 ./sampleApp.out @@ > oracle_out/afl.log 2>&1; then
    echo "ERROR: afl-fuzz failed; see targets/sampleApp/oracle_out/afl.log" >&2
    tail -n 30 oracle_out/afl.log >&2
    exit 1
fi

EXECS=$(afl_stat out execs_done)
if [ -z "$EXECS" ] || [ "$EXECS" -lt 1 ]; then
    echo "ERROR: execs_done=${EXECS:-unset} in targets/sampleApp/out/" >&2
    exit 1
fi

echo "=== Persistent-mode oracle (one iteration outside AFL) ==="
# Outside AFL, __AFL_LOOP runs once and the input comes from stdin. The
# notification kernels must reset and then merge the device map.
if ! printf '3' | COV_PERSISTENT=1 TOOL_VERBOSE=1 ./sampleApp_persistent.out \
        > oracle_out/persistent_dev3.log 2>&1; then
    echo "ERROR: sampleApp_persistent.out failed; see targets/sampleApp/oracle_out/persistent_dev3.log" >&2
    exit 1
fi
for msg in "notification(1234)" "notification(5678)"; do
    if ! grep -qF "ROCFUZZ_COV: $msg" oracle_out/persistent_dev3.log; then
        echo "ERROR: no '$msg' in persistent_dev3.log (launch hook not active?)" >&2
        exit 1
    fi
done
P_DEV_BYTES=$(sed -n 's/.*device_cov_quan: bytes_set_in_map: \([0-9][0-9]*\).*/\1/p' oracle_out/persistent_dev3.log | tail -n 1)
if [ -z "$P_DEV_BYTES" ] || [ "$P_DEV_BYTES" -lt 1 ]; then
    echo "ERROR: no device coverage merged at the end of the persistent iteration" >&2
    exit 1
fi
echo "PERSISTENT_DEV_OK device_bytes=$P_DEV_BYTES"

echo "=== Running AFL++ for 200 executions (persistent mode, host + device coverage) ==="
if ! COV_PERSISTENT=1 "$AFL_FUZZ" -x sample.dict -i in/ -o oracle_out/persistent_out \
        -t 1000000 -E 200 ./sampleApp_persistent.out @@ > oracle_out/afl_persistent.log 2>&1; then
    echo "ERROR: afl-fuzz failed; see targets/sampleApp/oracle_out/afl_persistent.log" >&2
    tail -n 30 oracle_out/afl_persistent.log >&2
    exit 1
fi

if ! grep -q "Persistent mode binary detected" oracle_out/afl_persistent.log; then
    echo "ERROR: afl-fuzz did not detect persistent mode (check src/rocfuzz_cc/afl_macros.h)" >&2
    exit 1
fi

P_EXECS=$(afl_stat oracle_out/persistent_out execs_done)
if [ -z "$P_EXECS" ] || [ "$P_EXECS" -lt 1 ]; then
    echo "ERROR: execs_done=${P_EXECS:-unset} in targets/sampleApp/oracle_out/persistent_out/" >&2
    exit 1
fi

# Host code alone gives HOST_TUPLES edges; more means device edges reached AFL.
P_EDGES=$(afl_stat oracle_out/persistent_out edges_found)
if [ -z "$P_EDGES" ] || [ "$P_EDGES" -le "$HOST_TUPLES" ]; then
    echo "ERROR: persistent run found ${P_EDGES:-no} edges, no more than host coverage ($HOST_TUPLES)" >&2
    exit 1
fi

# SAND: the -w wrappers run the memory oracles on inputs with a new trace
# (cuFuzz README "Basic Mode"). The guard wrapper must turn select=6 into a
# saved crash. Stops at the first crash, or after 300 s.
export ORIGINAL_APP=./sampleApp-vanilla.out ASAN_APP=./sampleApp-asan.out

# Campaign time (ms) at which the first crash was saved, from its file name.
first_crash_ms() {
    ls "$1/default/crashes" | sed -n 's/.*,time:\([0-9]*\),.*/\1/p' | sort -n | head -n 1
}

# Every saved crash must be an input that selects 6.
check_crashes() {
    n=0
    for f in "$1"/default/crashes/id*; do
        [ -e "$f" ] || continue
        ./sampleApp-vanilla.out "$f" > oracle_out/crash_replay.log 2>&1 || true
        if ! grep -q "VectorOp select: 6 *$" oracle_out/crash_replay.log; then
            echo "ERROR: saved crash $f is not select=6" >&2
            exit 1
        fi
        n=$((n + 1))
    done
    if [ "$n" -lt 1 ]; then
        echo "ERROR: no saved crashes in $1 (the SAND wrappers did not report select=6)" >&2
        exit 1
    fi
}

echo "=== Running AFL++ with SAND wrappers (guard allocator + host ASan) ==="
if ! AFL_BENCH_UNTIL_CRASH=1 "$AFL_FUZZ" -x sample.dict -i in/ -o oracle_out/sand_out \
        -w "$SAND_DIR/wrapper_memcheck.out" -w "$SAND_DIR/wrapper_asan.out" \
        -t 1000000 -V 300 ./sampleApp.out @@ > oracle_out/afl_sand.log 2>&1; then
    echo "ERROR: afl-fuzz failed; see targets/sampleApp/oracle_out/afl_sand.log" >&2
    tail -n 30 oracle_out/afl_sand.log >&2
    exit 1
fi
check_crashes oracle_out/sand_out

echo "=== Running AFL++ with SAND wrappers (persistent mode) ==="
# ORIGINAL_APP stays the vanilla, non-persistent build, as in cuFuzz.
if ! COV_PERSISTENT=1 AFL_BENCH_UNTIL_CRASH=1 "$AFL_FUZZ" -x sample.dict -i in/ -o oracle_out/persistent_sand_out \
        -w "$SAND_DIR/wrapper_persistent_memcheck.out" -w "$SAND_DIR/wrapper_persistent_asan.out" \
        -t 1000000 -V 300 ./sampleApp_persistent.out @@ > oracle_out/afl_persistent_sand.log 2>&1; then
    echo "ERROR: afl-fuzz failed; see targets/sampleApp/oracle_out/afl_persistent_sand.log" >&2
    tail -n 30 oracle_out/afl_persistent_sand.log >&2
    exit 1
fi
check_crashes oracle_out/persistent_sand_out

echo "=== Shared-library target (targets/shlib_test, CMake) ==="
# The kernel lives in libvecop.so and the harness has no HIP code, so device
# coverage reaches AFL only if librocfuzz_rt.so's hooks see the library's
# launches. Built by CMake with rocfuzz-clang++ as the C++ compiler.
SHLIB="$ROOT/targets/shlib_test"
if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake not on PATH (pip install cmake in the rocm env)" >&2
    exit 1
fi
rm -rf "$SHLIB/build"
if ! CXX="$ROCFUZZ_CXX" cmake -S "$SHLIB" -B "$SHLIB/build" -DGPU_ARCH="$GPU_ARCH" \
        > oracle_out/shlib_cmake.log 2>&1 ||
   ! cmake --build "$SHLIB/build" >> oracle_out/shlib_cmake.log 2>&1; then
    echo "ERROR: building targets/shlib_test failed; see targets/sampleApp/oracle_out/shlib_cmake.log" >&2
    tail -n 30 oracle_out/shlib_cmake.log >&2
    exit 1
fi
HARNESS="$SHLIB/build/harness"

for run in "lib3 test3" "lib3b test3" "lib7 test7"; do
    set -- $run
    if ! TOOL_VERBOSE=1 "$AFL_SHOWMAP" -t "$SHOWMAP_T" -o "oracle_out/map.$1" -- "$HARNESS" "$SHLIB/in/$2.txt" \
            > "oracle_out/shlib_$1.log" 2>&1; then
        echo "ERROR: afl-showmap failed on shlib_test/build/harness; see targets/sampleApp/oracle_out/shlib_$1.log" >&2
        tail -n 30 "oracle_out/shlib_$1.log" >&2
        exit 1
    fi
done
if grep -q "comes after libamdhip64" oracle_out/shlib_lib3.log; then
    echo "ERROR: librocfuzz_rt.so is not ahead of libamdhip64 in the harness" >&2
    exit 1
fi
LIB_DEV_BYTES=$(sed -n 's/.*device_cov_quan: bytes_set_in_map: \([0-9][0-9]*\).*/\1/p' oracle_out/shlib_lib3.log | tail -n 1)
if [ -z "$LIB_DEV_BYTES" ] || [ "$LIB_DEV_BYTES" -lt 1 ]; then
    echo "ERROR: no device coverage from libvecop.so (bytes_set_in_map=${LIB_DEV_BYTES:-unset})" >&2
    exit 1
fi
# Device slots sit in the upper half of the map.
LIB_DEV_TUPLES=$(awk -F: '$1 >= 32768' oracle_out/map.lib3 | wc -l)
if [ "$LIB_DEV_TUPLES" -lt 1 ]; then
    echo "ERROR: libvecop.so's device coverage did not reach AFL's map" >&2
    exit 1
fi
if cmp -s oracle_out/map.lib3 oracle_out/map.lib7; then
    echo "ERROR: select=3 and select=7 give the same map through libvecop.so" >&2
    exit 1
fi
if ! cmp -s oracle_out/map.lib3 oracle_out/map.lib3b; then
    echo "ERROR: the same input gave two different maps through libvecop.so" >&2
    exit 1
fi
LIB_HOST_TUPLES=$(awk -F: '$1 < 32768' oracle_out/map.lib3 | wc -l)

if ! "$AFL_FUZZ" -x sample.dict -i "$SHLIB/in" -o oracle_out/shlib_out \
        -t 1000000 -E 200 "$HARNESS" @@ > oracle_out/afl_shlib.log 2>&1; then
    echo "ERROR: afl-fuzz failed on shlib_test; see targets/sampleApp/oracle_out/afl_shlib.log" >&2
    tail -n 30 oracle_out/afl_shlib.log >&2
    exit 1
fi
LIB_EDGES=$(afl_stat oracle_out/shlib_out edges_found)
if [ -z "$LIB_EDGES" ] || [ "$LIB_EDGES" -le "$LIB_HOST_TUPLES" ]; then
    echo "ERROR: shlib_test run found ${LIB_EDGES:-no} edges, no more than host coverage ($LIB_HOST_TUPLES)" >&2
    exit 1
fi

echo "=== CmpLog (targets/cmplog_test) ==="
# Device CmpLog, beyond cuFuzz (which has none). rocfuzz-hipcc with
# ROCFUZZ_CC_CMPLOG=1 adds trace-cmp; rocfuzz_dev_rt.h records both operands
# of each device comparison and librocfuzz_rt.so copies them into AFL's
# __afl_cmp_map, which afl-fuzz -c reads. magic.hip needs two magic values
# (4 and 8 bytes) that random mutation can't guess.
CMP="$ROOT/targets/cmplog_test"
rm -rf "$CMP/out"
mkdir -p "$CMP/out"
"$ROCFUZZ_HIPCC" "$CMP/magic.hip" -O2 --offload-arch="$GPU_ARCH" -c -o "$CMP/out/magic.o"
"$ROCFUZZ_HIPCC" "$CMP/out/magic.o" -O2 --offload-arch="$GPU_ARCH" -o "$CMP/out/magic.out"
ROCFUZZ_CC_CMPLOG=1 "$ROCFUZZ_HIPCC" "$CMP/magic.hip" -O2 --offload-arch="$GPU_ARCH" \
    -c -o "$CMP/out/magic-cmplog.o"
ROCFUZZ_CC_CMPLOG=1 "$ROCFUZZ_HIPCC" "$CMP/out/magic-cmplog.o" -O2 --offload-arch="$GPU_ARCH" \
    -o "$CMP/out/magic-cmplog.out"

# The device records must show the constant against the seed's bytes, and be
# the same on every run (entries come from fixed threads, not arrival order).
for r in 1 2; do
    if ! TOOL_VERBOSE=1 "$CMP/out/magic-cmplog.out" "$CMP/in/seed.bin" > "$CMP/out/cmp_$r.log" 2>&1; then
        echo "ERROR: magic-cmplog.out failed; see targets/cmplog_test/out/cmp_$r.log" >&2
        exit 1
    fi
    grep '^ROCFUZZ_CMP: site' "$CMP/out/cmp_$r.log" > "$CMP/out/cmp_$r.txt" || true
done
if ! grep -q "cmp shape 3 v0 0x5afec0de v1 0x41414141 " "$CMP/out/cmp_1.txt"; then
    echo "ERROR: no device record of 0x5afec0de against the seed; see targets/cmplog_test/out/cmp_1.log" >&2
    exit 1
fi
if ! cmp -s "$CMP/out/cmp_1.txt" "$CMP/out/cmp_2.txt"; then
    echo "ERROR: the same input gave different device comparison records" >&2
    exit 1
fi
if TOOL_VERBOSE=1 "$CMP/out/magic.out" "$CMP/in/seed.bin" 2>&1 | grep -q "ROCFUZZ_CMP"; then
    echo "ERROR: the build without ROCFUZZ_CC_CMPLOG records comparisons" >&2
    exit 1
fi
CMP_ENTRIES=$(wc -l < "$CMP/out/cmp_1.txt")

# Persistent mode merges at each iteration's end notification instead of at
# exit. sampleApp compares select with each case constant on the device.
ROCFUZZ_CC_CMPLOG=1 "$ROCFUZZ_HIPCC" sampleApp_persistent.hip -O2 --offload-arch="$GPU_ARCH" \
    -c -o oracle_out/sampleApp_persistent-cmplog.o
ROCFUZZ_CC_CMPLOG=1 "$ROCFUZZ_HIPCC" oracle_out/sampleApp_persistent-cmplog.o -O2 \
    --offload-arch="$GPU_ARCH" -o oracle_out/sampleApp_persistent-cmplog.out
if ! printf '3' | COV_PERSISTENT=1 TOOL_VERBOSE=1 oracle_out/sampleApp_persistent-cmplog.out \
        > oracle_out/persistent_cmp3.log 2>&1 ||
   ! grep -Eq "^ROCFUZZ_CMP: site .* (v0 0x3 v1 0x6|v0 0x6 v1 0x3) " oracle_out/persistent_cmp3.log; then
    echo "ERROR: no device record of select=3 against 6 in persistent mode; see targets/sampleApp/oracle_out/persistent_cmp3.log" >&2
    exit 1
fi
if ! COV_PERSISTENT=1 "$AFL_FUZZ" -x sample.dict -i in/ -o oracle_out/persistent_cmplog_out \
        -c oracle_out/sampleApp_persistent-cmplog.out \
        -t 1000000 -E 400 ./sampleApp_persistent.out @@ > oracle_out/afl_persistent_cmplog.log 2>&1 ||
   ! grep -q "CMPLOG forkserver successfully started" oracle_out/afl_persistent_cmplog.log; then
    echo "ERROR: afl-fuzz -c failed on sampleApp_persistent; see targets/sampleApp/oracle_out/afl_persistent_cmplog.log" >&2
    tail -n 30 oracle_out/afl_persistent_cmplog.log >&2
    exit 1
fi

# Control: without -c, 60 s must not find the crash.
if ! "$AFL_FUZZ" -i "$CMP/in" -o "$CMP/out/nocmplog_out" -t 1000000 -V 60 \
        "$CMP/out/magic.out" @@ > "$CMP/out/afl_nocmplog.log" 2>&1; then
    echo "ERROR: afl-fuzz failed on magic.out; see targets/cmplog_test/out/afl_nocmplog.log" >&2
    tail -n 30 "$CMP/out/afl_nocmplog.log" >&2
    exit 1
fi
NOCMP_CRASHES=$(afl_stat "$CMP/out/nocmplog_out" saved_crashes)
if [ "${NOCMP_CRASHES:-0}" -ne 0 ]; then
    echo "ERROR: magic.out crashed without CmpLog; the test no longer needs CmpLog" >&2
    exit 1
fi

# With -c: stops at the first crash, or after 300 s.
if ! AFL_BENCH_UNTIL_CRASH=1 "$AFL_FUZZ" -i "$CMP/in" -o "$CMP/out/cmplog_out" \
        -c "$CMP/out/magic-cmplog.out" -t 1000000 -V 300 \
        "$CMP/out/magic.out" @@ > "$CMP/out/afl_cmplog.log" 2>&1; then
    echo "ERROR: afl-fuzz -c failed on magic.out; see targets/cmplog_test/out/afl_cmplog.log" >&2
    tail -n 30 "$CMP/out/afl_cmplog.log" >&2
    exit 1
fi
CMP_CRASH=$(ls "$CMP/out/cmplog_out/default/crashes"/id* 2>/dev/null | head -n 1)
if [ -z "$CMP_CRASH" ]; then
    echo "ERROR: afl-fuzz -c did not solve magic.out in 300 s; see targets/cmplog_test/out/afl_cmplog.log" >&2
    exit 1
fi
if [ "$(head -c 12 "$CMP_CRASH" | od -An -tx1 | tr -d ' \n')" != "dec0fe5aefcdab8967452301" ]; then
    echo "ERROR: saved crash $CMP_CRASH does not start with the two magic values" >&2
    exit 1
fi

echo ""
echo "=== Verification Complete ==="
echo "FUZZ_OK execs=$EXECS execs_per_sec=$(afl_stat out execs_per_sec)" \
     "stability=$(afl_stat out stability) corpus=$(afl_stat out corpus_count)"
echo "PERSISTENT_OK execs=$P_EXECS execs_per_sec=$(afl_stat oracle_out/persistent_out execs_per_sec)" \
     "stability=$(afl_stat oracle_out/persistent_out stability) edges=$P_EDGES"
echo "SAND_OK execs=$(afl_stat oracle_out/sand_out execs_done)" \
     "saved_crashes=$(afl_stat oracle_out/sand_out saved_crashes)" \
     "first_crash_ms=$(first_crash_ms oracle_out/sand_out)"
echo "SHLIB_OK device_bytes=$LIB_DEV_BYTES host_tuples=$LIB_HOST_TUPLES" \
     "execs=$(afl_stat oracle_out/shlib_out execs_done) edges=$LIB_EDGES" \
     "stability=$(afl_stat oracle_out/shlib_out stability) corpus=$(afl_stat oracle_out/shlib_out corpus_count)"
echo "SAND_PERSISTENT_OK execs=$(afl_stat oracle_out/persistent_sand_out execs_done)" \
     "saved_crashes=$(afl_stat oracle_out/persistent_sand_out saved_crashes)" \
     "first_crash_ms=$(first_crash_ms oracle_out/persistent_sand_out)" \
     "stability=$(afl_stat oracle_out/persistent_sand_out stability)"
echo "CMPLOG_OK device_entries=$CMP_ENTRIES" \
     "execs=$(afl_stat "$CMP/out/cmplog_out" execs_done)" \
     "first_crash_ms=$(first_crash_ms "$CMP/out/cmplog_out")" \
     "without_cmplog: execs=$(afl_stat "$CMP/out/nocmplog_out" execs_done) crashes=$NOCMP_CRASHES" \
     "persistent_cmplog: execs=$(afl_stat oracle_out/persistent_cmplog_out execs_done)" \
     "stability=$(afl_stat oracle_out/persistent_cmplog_out stability)"
