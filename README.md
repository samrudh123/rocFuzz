rocFuzz

## Building a project with coverage

`./build.sh` builds `src/rocfuzz_cc/rocfuzz-cc`, rocFuzz's counterpart of
AFL++'s `afl-cc`. Use it through one of its names in place of the compiler:

| Name | Runs |
|---|---|
| `rocfuzz-hipcc` | `hipcc` (or `$ROCFUZZ_HIPCC`) |
| `rocfuzz-clang++` | `amdclang++` (or `$ROCFUZZ_CXX`) |
| `rocfuzz-clang` | `amdclang` (or `$ROCFUZZ_CC`) |

Compiles get host and device coverage, the AFL macros and the device runtime
header (`src/rocfuzz_cov/rocfuzz_dev_rt.h`). Links get
`src/rocfuzz_cov/librocfuzz_rt.so`, placed ahead of `libamdhip64` so its
`hipLaunchKernel` and `__hipUnregisterFatBinary` see launches from every
module; executables also get AFL++'s runtime. For CMake:

```bash
CXX=/path/to/rocFuzz/src/rocfuzz_cc/rocfuzz-clang++ cmake -S . -B build
```

`targets/shlib_test` is a small example: the kernel is in a shared library
and the harness has no HIP code.

| Variable | Effect |
|---|---|
| `ROCFUZZ_CC_HOST_ONLY=1` | host coverage only |
| `ROCFUZZ_CC_DISABLE=1` | run the real compiler unchanged |
| `ROCFUZZ_CC_VERBOSE=1` | print the final command |
| `ROCFUZZ_PATH` | rocFuzz checkout, if it moved after `build.sh` |

Not supported yet: `-fgpu-rdc` (the device link fails with a duplicate
`__sanitizer_cov_trace_pc_guard`), and kernels that are not compiled from
source by this wrapper (Tensile `.hsaco`, hipRTC) or launched through
`hipModuleLaunchKernel`/`hipExtLaunchKernel`.

## Sanitizer mode (SAND)

As in cuFuzz, the fuzzed binary collects coverage, and AFL++ SAND runs memory
oracles (`-w` wrappers) on inputs with a new trace. ROCm has no
compute-sanitizer, and device ASan needs XNACK, so the oracles are:

| Wrapper | Replaces (cuFuzz) | Runs | Reports |
|---|---|---|---|
| `wrapper_memcheck.out` | `compute-sanitizer --tool=memcheck` | `ORIGINAL_APP` with `src/rocfuzz_san/librocfuzz_guard.so` preloaded | exit 99 → crash |
| `wrapper_asan.out` | `wrapper_asan.out` | `ASAN_APP` (host ASan build) | exit 98 → crash |
| `wrapper_persistent_*.out` | same, persistent mode | same, vanilla `ORIGINAL_APP`/`ASAN_APP` | same |

initcheck and racecheck have no ROCm equivalent.

The guard allocator places every `hipMalloc` buffer right before an unmapped
page and keeps freed memory unmapped for a while. It catches device reads and
writes past the end of a buffer (to `ROCFUZZ_GUARD_ALIGN`, default 256 bytes),
underflows that reach the page before it, and use after free. It does not see
LDS or stack memory, other allocators, or launches outside `hipLaunchKernel`.
See `src/rocfuzz_san/rocfuzz_guard.cpp`.

`./build.sh` builds the guard library, the ASan shim and the wrappers. Then:

```bash
cd targets/sampleApp

# Vanilla build (for the guard oracle)
hipcc sampleApp.hip -O2 --offload-arch=$GPU_ARCH -o sampleApp-vanilla.out

# Host-ASan build. hsa_asan_shim.o stops ROCm's ASan runtime from writing
# allocation headers into VRAM, which crashes on GPUs without XNACK.
ASAN_RT_DIR=$(dirname "$(hipcc -fsanitize=address -shared-libsan -print-file-name=libclang_rt.asan-x86_64.so)")
hipcc sampleApp.hip -O1 -g -fsanitize=address -shared-libsan --offload-arch=$GPU_ARCH \
    -Wno-option-ignored -c -o sampleApp-asan.o
hipcc sampleApp-asan.o ../../src/rocfuzz_san/hsa_asan_shim.o -fsanitize=address -shared-libsan \
    --offload-arch=$GPU_ARCH -ldl -Wl,-rpath,$ASAN_RT_DIR -o sampleApp-asan.out

# Coverage build (sampleApp.out): see verify_build.sh

ORIGINAL_APP=./sampleApp-vanilla.out \
ASAN_APP=./sampleApp-asan.out \
CUFUZZ_MAP_SIZE=65536 \
AFL_SKIP_CPUFREQ=1 \
../../Tools/AFLplusplus/afl-fuzz -x sample.dict -i in/ -o out/ \
    -w ../../src/rocfuzz_sand/wrapper_memcheck.out \
    -w ../../src/rocfuzz_sand/wrapper_asan.out \
    -t 1000000 ./sampleApp.out @@
```

For persistent mode, add `COV_PERSISTENT=1`, fuzz `./sampleApp_persistent.out`
and use `wrapper_persistent_memcheck.out` / `wrapper_persistent_asan.out`.
`ORIGINAL_APP` stays the vanilla, non-persistent build.

Wrapper settings (environment):

| Variable | Default |
|---|---|
| `ROCFUZZ_GUARD_LIB` | `src/rocfuzz_san/librocfuzz_guard.so` (path set at build time) |
| `ROCFUZZ_LSAN_SUPP` | `src/rocfuzz_san/lsan.supp` (HSA runtime leaks) |
| `ROCFUZZ_GUARD_ALIGN` | 256 (hipMalloc's alignment; 4 is exact for float buffers) |
| `ROCFUZZ_GUARD_QUARANTINE` | 256 MiB of freed address space kept unmapped |
