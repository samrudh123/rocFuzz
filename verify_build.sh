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

for p in "$AFL_FUZZ" "$AFL_SHOWMAP" "$AFL_COMPILER_RT"; do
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

for app in sampleApp sampleApp_persistent; do
    hipcc "$app.hip" -O2 --offload-arch="$GPU_ARCH" $HOST_COV -c -o "oracle_out/$app.o"
    hipcc "oracle_out/$app.o" -O2 --offload-arch="$GPU_ARCH" $AFL_RT -o "$app.out"
done

export AFL_SKIP_CPUFREQ=1 AFL_NO_AFFINITY=1 CUFUZZ_MAP_SIZE=65536
# Same timeout as cuFuzz; HIP start-up takes about 0.1 s here.
SHOWMAP_T=1000000

echo "=== Host-coverage oracle (afl-showmap) ==="
for run in "host3 in/test3.txt" "host7 in/test7.txt" "nofile oracle_out/does_not_exist"; do
    set -- $run
    if ! "$AFL_SHOWMAP" -q -t "$SHOWMAP_T" -o "oracle_out/map.$1" -- ./sampleApp.out "$2"; then
        echo "ERROR: afl-showmap failed on sampleApp.out $2" >&2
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
# difference needs device coverage, which is what cuFuzz's NVBit run adds.
# Step 2 turns this into a check that the device maps differ.
if ! cmp -s oracle_out/map.host3 oracle_out/map.host7; then
    echo "ERROR: host maps differ for select=3 and select=7; host code is not expected to branch on select" >&2
    exit 1
fi

HOST_TUPLES=$(grep -c ':' oracle_out/map.host3 || true)
echo "HOST_COV_OK host_tuples=$HOST_TUPLES"

export AFL_NO_UI=1 AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1

echo "=== Running AFL++ for 200 executions (host coverage only) ==="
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
echo "HOST_FUZZ_OK execs=$EXECS execs_per_sec=$(afl_stat out execs_per_sec)" \
     "stability=$(afl_stat out stability)"
echo "PERSISTENT_OK execs=$P_EXECS execs_per_sec=$(afl_stat oracle_out/persistent_out execs_per_sec)" \
     "stability=$(afl_stat oracle_out/persistent_out stability)"
