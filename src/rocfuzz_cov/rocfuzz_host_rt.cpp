/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * count_bytes, print_bytes, merge_coverage_byte_quant, counterToByte and
 * quantize_device_map are copied unchanged from cuFuzz
 * (src/cufuzz_cov_nvbit/cufuzz_cov.cu).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * rocFuzz host coverage runtime. Owns the process-wide device coverage map
 * and prev array, points every instrumented translation unit
 * (rocfuzz_dev_rt.h) at them, and merges the map into AFL's coverage map.
 * Replaces cuFuzz's nvbit_tool_init and nvbit_at_ctx_term.
 *
 * Built by build.sh as librocfuzz_rt.so, without coverage instrumentation.
 * It defines hipLaunchKernel and __hipUnregisterFatBinary itself and forwards
 * to HIP's, so calls from the executable and from every shared library pass
 * through it, the way cuFuzz's AFL_PRELOAD'ed NVBit tool sees every module.
 * That needs it ahead of libamdhip64 in symbol lookup: linked before it (the
 * rocfuzz-cc wrapper does this) or LD_PRELOAD'ed.
 */

#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XXH_INLINE_ALL
#include "xxhash.h" /* AFL++'s copy; cuFuzz links -lxxhash */

#include "rocfuzz_config.h"

#define MAP_SIZE ROCFUZZ_MAP_SIZE
#define HASH_CONST 0xa5b35705 /* cuFuzz's */
#define MAX_MAPS 1024         /* per-block profiles (rocfuzz_table.py) */

/* AFL's coverage map, already attached by afl-compiler-rt.o in the
   executable. cuFuzz attaches the same segment itself with
   shmat(__AFL_SHM_ID) (cufuzz_cov.cu:150-155). Weak, so binaries without
   AFL's runtime (CMake's test programs, say) still load; device coverage is
   then dropped. */
extern "C" __attribute__((weak)) uint8_t *__afl_area_ptr;

/* The process-wide device buffers (cuFuzz: exec_cov_bb, prev_cov_bb). */
static uint32_t *dev_map;
static uint16_t *dev_prev;

/* Each instrumented translation unit's two device pointer variables, in
   registration order; units before n_bound already point at the buffers.
   Grows, so libraries loaded later with dlopen register too. */
struct TuPointers {
  const void *map_ptr_symbol, *prev_ptr_symbol;
};
static TuPointers *tus;
static int n_tus, cap_tus, n_bound;

extern "C" void rocfuzz_register_tu(const void *map_ptr_symbol, const void *prev_ptr_symbol) {
  if (n_tus == cap_tus) {
    int cap = cap_tus ? 2 * cap_tus : 256;
    TuPointers *grown = (TuPointers *)realloc(tus, cap * sizeof(TuPointers));
    if (!grown) {
      fprintf(stderr, "ROCFUZZ_COV: out of memory registering a translation unit\n");
      return;
    }
    tus = grown;
    cap_tus = cap;
  }
  tus[n_tus++] = {map_ptr_symbol, prev_ptr_symbol};
}

/* Allocates the buffers on first use and points every newly registered unit
   at them. Runs before each launch; after the first, it costs one compare
   unless a library has been loaded since. */
static void bind_pending_tus(void) {
  if (n_bound == n_tus) return;
  if (!dev_map) {
    if (hipMalloc((void **)&dev_map, MAP_SIZE * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc((void **)&dev_prev, ROCFUZZ_MAX_THREADS * sizeof(uint16_t)) != hipSuccess) {
      fprintf(stderr, "ROCFUZZ_COV: cannot allocate the device coverage buffers\n");
      dev_map = NULL;
      n_bound = n_tus; /* don't retry on every launch */
      return;
    }
    (void)hipMemset(dev_map, 0, MAP_SIZE * sizeof(uint32_t));
    (void)hipMemset(dev_prev, 0, ROCFUZZ_MAX_THREADS * sizeof(uint16_t));
  }
  for (; n_bound < n_tus; n_bound++) {
    if (hipMemcpyToSymbol(tus[n_bound].map_ptr_symbol, &dev_map, sizeof(dev_map)) !=
            hipSuccess ||
        hipMemcpyToSymbol(tus[n_bound].prev_ptr_symbol, &dev_prev, sizeof(dev_prev)) !=
            hipSuccess)
      fprintf(stderr, "ROCFUZZ_COV: cannot bind translation unit %d; it records no coverage\n",
              n_bound);
  }
}

/* cuFuzz's tool options (cufuzz_cov.cu:136-140), read on first use. */
static int env_int(const char *name, int dflt) {
  const char *v = getenv(name);
  return v ? atoi(v) : dflt;
}
static int cov_persistent(void) {
  static int v = -1;
  if (v < 0) v = env_int("COV_PERSISTENT", 0);
  return v;
}

/* Per-block counters from translation units built with -DROCFUZZ_PROFILE_BB
   (rocfuzz_table.py only). */
static const void *bb_warps[MAX_MAPS], *bb_lanes[MAX_MAPS];
static int n_profiles;

extern "C" void rocfuzz_register_bb_profile(const void *warps_symbol,
                                            const void *lanes_symbol) {
  if (n_profiles < MAX_MAPS) {
    bb_warps[n_profiles] = warps_symbol;
    bb_lanes[n_profiles++] = lanes_symbol;
  }
}

/* Device coverage goes into the upper half of AFL's map. afl-fuzz sizes the
   map from the target's host edges and only reads that many bytes unless
   CUFUZZ_MAP_SIZE forces it larger, the same requirement as cuFuzz. Outside
   AFL, __afl_area_ptr points at afl-compiler-rt's own buffer, which is large
   enough. */
static int afl_map_big_enough(void) {
  const char *forced = getenv("CUFUZZ_MAP_SIZE");
  static int warned;
  if (&__afl_area_ptr == NULL || __afl_area_ptr == NULL) return 0; /* no AFL runtime */
  if (!getenv("__AFL_SHM_ID") || (forced && atoi(forced) >= MAP_SIZE)) return 1;
  if (!warned++)  /* called twice per iteration in persistent mode */
    fprintf(stderr, "ROCFUZZ_COV: running under AFL without CUFUZZ_MAP_SIZE>=%d; "
                    "device coverage dropped\n", MAP_SIZE);
  return 0;
}

// AFL function for counting the number of bytes in the coverage map
uint32_t count_bytes(void *coverage_array, uint32_t size) {

  uint32_t *ptr = (uint32_t *)coverage_array;
  uint32_t  i = ((size + 3) >> 2);
  uint32_t  ret = 0;

  while (i--) {

    uint32_t v = *(ptr++);

    if (!v) { continue; }
    if (v & 0x000000ffU) { ++ret; }
    if (v & 0x0000ff00U) { ++ret; }
    if (v & 0x00ff0000U) { ++ret; }
    if (v & 0xff000000U) { ++ret; }

  }
  return ret;

}

// AFL function for printing the set bytes in the coverage map
void print_bytes(void *coverage_array, uint32_t size) {
    uint8_t *ptr = (uint8_t *)coverage_array;
    for (uint32_t i = 0; i < size; i++) {
        if (ptr[i] != 0) {
            printf("CUFUZZ_COV: Byte[%d]: %02X\n", i, ptr[i]);
        }
    }
}

uint32_t merge_coverage_byte_quant(void *host_cov, void* device_cov, void* new_cov) {

  uint8_t *ptr_dev = (uint8_t *)device_cov; 
  uint8_t *ptr_host = (uint8_t *)host_cov;
  uint8_t *ptr_new = (uint8_t *)new_cov;

  for (int ix = 0; ix < MAP_SIZE; ix++) {
    uint8_t hctr = ptr_host[ix];
    uint32_t dctr = ptr_dev[ix] + hctr;
    uint8_t dctr8 = dctr & 0xff;
    // Small change of dctr being zero since this is a 32-bit value.
    uint8_t ctr8 = dctr == 0 ? 0 : 
                    dctr8 == 0 ? 1 : dctr8;
    ptr_new[ix] = ctr8;
  }

  return 1;

}

// Given a non-zero Counter returns a number in the range [0,7].
uint8_t counterToByte(uint32_t counter) {
    // Returns a feature number by placing Counters into buckets as illustrated
    // below.
    //
    // Counter bucket: [0] [1] [2] [3-511] [512-4095] [4096-16383] [16384-65535] [65536+]
    // Feature number:  0   1   2     3         4           5             6         7
    uint8_t out_byte = 0;
    if (counter >= 65536) out_byte = 7;
    else if (counter >= 16384) out_byte = 6;
    else if (counter >= 4096) out_byte = 5;
    else if (counter >= 512) out_byte = 4;
    else if (counter >= 3) out_byte = 3;
    else if (counter >= 2) out_byte = 2;
    else if (counter >= 1) out_byte = 1;

    return out_byte;
}

// This function takes a device coverage map (32-bit entries) and maps it into 1-byte entry map that can be merged with trace_bits on the host 
void quantize_device_map(void *out_quantized, void *in_dev){

  uint32_t *ptr_in = (uint32_t *)in_dev; 
  uint8_t *ptr_out = (uint8_t *)out_quantized;

  for (int ix = 0; ix < MAP_SIZE; ix++) {
    uint32_t dctr = ptr_in[ix];
    uint8_t ctr8 = 0;
    ctr8 = counterToByte(dctr);
    ptr_out[ix] = ctr8;
  }

}

static uint32_t exec_cov_bb[MAP_SIZE]; /* host copy of dev_map */
static uint8_t exec_cov_bb_quantized[MAP_SIZE];
static uint8_t merged_cov[MAP_SIZE];

/* cuFuzz: nvbit_at_ctx_term, non-persistent branch (cufuzz_cov.cu:503-521). */
static void merge_device_coverage(void) {
  const char *v = getenv("TOOL_VERBOSE");
  int verbose = v && atoi(v);

  memset(exec_cov_bb, 0, sizeof(exec_cov_bb));  /* runs once per iteration in persistent mode */
  if (dev_map) {  /* null if no kernel was launched */
    hipError_t err = hipMemcpy(exec_cov_bb, dev_map, sizeof(exec_cov_bb), hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      fprintf(stderr, "ROCFUZZ_COV: reading the device map failed: %s\n", hipGetErrorString(err));
      memset(exec_cov_bb, 0, sizeof(exec_cov_bb));
    }
  }

  quantize_device_map(exec_cov_bb_quantized, exec_cov_bb);
  if (verbose) {
    for (int ix = 0; ix < MAP_SIZE; ix++)
      if (exec_cov_bb[ix])
        fprintf(stdout, "ROCFUZZ_COV: slot %d count %u\n", ix, exec_cov_bb[ix]);
    fprintf(stdout, "ROCFUZZ_COV: device_cov_quan: bytes_set_in_map: %d and hash: 0x%lx\n",
            count_bytes((void *)exec_cov_bb_quantized, MAP_SIZE),
            (unsigned long)XXH64(exec_cov_bb_quantized, MAP_SIZE, HASH_CONST));
  }

  if (!afl_map_big_enough()) return;
  merge_coverage_byte_quant((void *)__afl_area_ptr, (void *)exec_cov_bb_quantized,
                            (void *)merged_cov);
  memcpy(__afl_area_ptr, merged_cov, MAP_SIZE);
}

/* Zero the device map and prev array. cuFuzz clears prev at the start of an
   iteration (reset_prev_cov_bb) and the map at the end; clearing both at the
   start also drops kernels that ran before the first iteration. */
static void clear_device_state(void) {
  if (!dev_map) return;
  (void)hipMemset(dev_map, 0, MAP_SIZE * sizeof(uint32_t));
  (void)hipMemset(dev_prev, 0, ROCFUZZ_MAX_THREADS * sizeof(uint16_t));
}

#define MAGIC_VALUE_START 1234 /* cuFuzz cufuzz_cov.cu:54-55 */
#define MAGIC_VALUE_END   5678

/* HIP's own definition of a function this library overrides. */
static void *real_hip(const char *name) {
  void *f = dlvsym(RTLD_NEXT, name, "hip_4.2");
  if (!f) f = dlsym(RTLD_NEXT, name);
  if (!f) {
    fprintf(stderr, "ROCFUZZ_COV: cannot find HIP's %s\n", name);
    abort();
  }
  return f;
}

/* Every <<<>>> and hipLaunchKernelGGL launch calls this, from any module.
   Launches through hipModuleLaunchKernel, hipExtLaunchKernel or the
   cooperative APIs bypass it. cuFuzz: nvbit_at_cuda_event
   (cufuzz_cov.cu:339-445). */
extern "C" __attribute__((visibility("hidden")))
hipError_t rocfuzz_launch_hook(const void *f, dim3 grid, dim3 block, void **args, size_t shmem,
                               hipStream_t stream) {
  typedef hipError_t (*launch_fn)(const void *, dim3, dim3, void **, size_t, hipStream_t);
  static launch_fn real_launch = (launch_fn)real_hip("hipLaunchKernel");
  bind_pending_tus();
  int start = 0;
  if (grid.x == 1 && grid.y == 1 && grid.z == 1 && block.x == 1 && block.y == 1 &&
      block.z == 1 && args) {
    const char *name = hipKernelNameRefByPtr(f, stream);
    if (name && strcmp(name, "_Z26cufuzz_notification_kerneli") == 0) {
      const uint32_t magic = *(const uint32_t *)args[0];
      const char *v = getenv("TOOL_VERBOSE");
      if (!cov_persistent()) {
        static int warned;
        if (!warned++)
          fprintf(stderr, "ROCFUZZ_COV: notification kernel launched without "
                          "COV_PERSISTENT=1; device coverage is merged only at exit\n");
      } else if (magic == MAGIC_VALUE_START) {
        if (v && atoi(v))
          printf("ROCFUZZ_COV: notification(1234) - starting persistent loop iteration\n");
        start = 1;
      } else if (magic == MAGIC_VALUE_END) {
        if (v && atoi(v))
          printf("ROCFUZZ_COV: notification(5678) - ending persistent loop iteration\n");
        (void)hipDeviceSynchronize();
        merge_device_coverage();
      }
    }
  }
  hipError_t err = real_launch(f, grid, block, args, shmem, stream);
  /* Reset only after the start kernel itself has run: it is instrumented
     like any other kernel (NVBit skips it), and its block would otherwise
     land in the map and in thread 0's prev. */
  if (start) {
    (void)hipDeviceSynchronize();
    /* AFL already clears the map in __AFL_LOOP, but this second clear (as in
       cuFuzz, cufuzz_cov.cu:367) is what keeps persistent mode stable. clang
       rotates `while (__AFL_LOOP(n))`: iteration 1 enters the body from the
       first __AFL_LOOP call, later ones from the second, through a block whose
       guard fires after AFL's clear. Without this, iteration 1's host map
       lacks that edge and afl-fuzz reports 87.5% stability on sampleApp. */
    if (afl_map_big_enough()) {
      memset(__afl_area_ptr, 0, MAP_SIZE);
      __afl_area_ptr[0] = 1;
    }
    clear_device_state();
  }
  /* cuFuzz SERIALIZE_GRIDS (default 1): one kernel at a time, so two kernels
     never race on the same thread's prev slot. */
  static int serialize = -1;
  if (serialize < 0) serialize = env_int("SERIALIZE_GRIDS", 1);
  if (serialize) (void)hipDeviceSynchronize();
  return err;
}
extern "C" hipError_t hipLaunchKernel(const void *f, dim3 grid, dim3 block, void **args,
                                      size_t shmem, hipStream_t stream)
    __attribute__((alias("rocfuzz_launch_hook")));

/* Prints the per-block counters, one line per block that ran:
   ROCFUZZ_BB: tu <n> block <guard number> warps <w> lanes <l>. */
static void dump_bb_profile(void) {
  static uint32_t warps[MAP_SIZE], lanes[MAP_SIZE];
  for (int t = 0; t < n_profiles; t++) {
    if (hipMemcpyFromSymbol(warps, bb_warps[t], sizeof(warps)) != hipSuccess ||
        hipMemcpyFromSymbol(lanes, bb_lanes[t], sizeof(lanes)) != hipSuccess) {
      fprintf(stderr, "ROCFUZZ_COV: reading block profile %d failed\n", t);
      continue;
    }
    for (int ix = 0; ix < MAP_SIZE; ix++)
      if (warps[ix])
        fprintf(stdout, "ROCFUZZ_BB: tu %d block %d warps %u lanes %u\n", t, ix,
                warps[ix], lanes[ix]);
  }
}

/* HIP's generated module destructors call this to unload each code object,
   at exit or on dlclose. An atexit() handler would run after them, when the
   per-unit profile arrays are gone. Merge before the first one is unloaded;
   kernels launched after a mid-run dlclose are therefore not counted. */
extern "C" void __hipUnregisterFatBinary(void **modules) {
  typedef void (*unregister_fn)(void **);
  static unregister_fn real_unregister = (unregister_fn)real_hip("__hipUnregisterFatBinary");
  static int done;
  if (!done) {
    done = 1;
    if (!cov_persistent()) merge_device_coverage();  /* cufuzz_cov.cu:507 */
    dump_bb_profile();
  }
  real_unregister(modules);
}

/* The hooks only work if symbol lookup finds them before libamdhip64. Say so
   once at start-up instead of silently recording no device coverage. */
__attribute__((constructor)) static void rocfuzz_check_hook_order(void) {
  /* &hipLaunchKernel would itself resolve through symbol lookup; compare
     with the hidden name of this library's definition. */
  if (dlsym(RTLD_DEFAULT, "hipLaunchKernel") != (void *)&rocfuzz_launch_hook)
    fprintf(stderr, "ROCFUZZ_COV: librocfuzz_rt.so comes after libamdhip64 in symbol "
                    "lookup; link it first or LD_PRELOAD it. No device coverage.\n");
}
