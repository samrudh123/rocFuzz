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

AFL_FUZZ="$ROOT/Tools/AFLplusplus/afl-fuzz"
if [ ! -x "$AFL_FUZZ" ]; then
    echo "ERROR: missing $AFL_FUZZ (run ./build.sh first)" >&2
    exit 1
fi

cd "$ROOT/targets/sampleApp"
rm -rf oracle_out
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
