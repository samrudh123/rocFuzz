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
ROCFUZZ_HOST_RT="$ROOT/src/rocfuzz_cov/rocfuzz_host_rt.o"

for p in "$AFL_FUZZ" "$AFL_SHOWMAP" "$AFL_COMPILER_RT" "$ROCFUZZ_HOST_RT"; do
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
# to pass here. Catching it is the job of the memory oracle (Step 6).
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

echo "=== Building host-instrumented sample applications ==="
# cuFuzz uses `nvcc --compiler-bindir afl-clang-fast++`. hipcc is clang 23 and
# cannot load AFL++'s LLVM 20 plugins, so instrument host code with clang's own
# trace-pc-guard (AFL++'s "LLVM native" mode), take the __AFL_* macros from a
# header, and link AFL++'s runtime the way afl-clang-fast++ would.
# Compile and link separately: hipcc puts `-x hip` before every input, so an
# .o given alongside the .hip would be parsed as HIP source.
HOST_COV="-Xarch_host -fsanitize-coverage=trace-pc-guard -include $ROOT/src/rocfuzz_cc/afl_macros.h"
AFL_RT="$AFL_COMPILER_RT -ldl -Wl,--dynamic-list=$AFL_DIR/dynamic_list.txt"

# sampleApp-hostcov is the control for the device-coverage oracle. The
# persistent binary stays host-only until Step 4 merges device coverage per
# loop iteration.
for app in sampleApp:sampleApp-hostcov sampleApp_persistent:sampleApp_persistent; do
    src=${app%%:*}
    out=${app#*:}
    hipcc "$src.hip" -O2 --offload-arch="$GPU_ARCH" $HOST_COV -c -o "oracle_out/$out.o"
    hipcc "oracle_out/$out.o" -O2 --offload-arch="$GPU_ARCH" $AFL_RT -o "$out.out"
done

echo "=== Building device-instrumented sample application ==="
# cuFuzz gets device coverage by AFL_PRELOAD-ing its NVBit tool; rocFuzz
# compiles it in. -Xclang passes trace-pc-guard to the host and device
# compiles alike, rocfuzz_dev_rt.h supplies the device callbacks (edge hash,
# one map update per wavefront), and
# rocfuzz_host_rt.o merges the device map into AFL's just before HIP unloads
# the code object (hence the --wrap).
DEV_COV="-Xclang -fsanitize-coverage-type=3 -Xclang -fsanitize-coverage-trace-pc-guard"
# The coverage calls are inserted after the AMDGPU attributor has dropped
# kernel inputs the kernel doesn't use (block/thread ids y and z, the implicit
# argument pointer). The callback reads them to build the thread id, so keep
# them all.
DEV_COV="$DEV_COV -mllvm -amdgpu-attributor-enable=0"
DEV_COV="$DEV_COV -include $ROOT/src/rocfuzz_cc/afl_macros.h -include $ROOT/src/rocfuzz_cov/rocfuzz_dev_rt.h"

# Per-file salt for the device block ids (see rocfuzz_dev_rt.h).
SALT=$(printf '%s' sampleApp.hip | cksum | cut -d' ' -f1)
hipcc sampleApp.hip -O2 --offload-arch="$GPU_ARCH" $DEV_COV -DROCFUZZ_TU_SALT="${SALT}u" \
    -c -o oracle_out/sampleApp.o
hipcc oracle_out/sampleApp.o -O2 --offload-arch="$GPU_ARCH" "$ROCFUZZ_HOST_RT" $AFL_RT \
    -Wl,--wrap=__hipUnregisterFatBinary -o sampleApp.out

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

echo "=== Running AFL++ for 200 executions (persistent mode, host coverage only) ==="
if ! "$AFL_FUZZ" -x sample.dict -i in/ -o oracle_out/persistent_out \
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

echo ""
echo "=== Verification Complete ==="
echo "FUZZ_OK execs=$EXECS execs_per_sec=$(afl_stat out execs_per_sec)" \
     "stability=$(afl_stat out stability) corpus=$(afl_stat out corpus_count)"
echo "PERSISTENT_OK execs=$P_EXECS execs_per_sec=$(afl_stat oracle_out/persistent_out execs_per_sec)" \
     "stability=$(afl_stat oracle_out/persistent_out stability)"
