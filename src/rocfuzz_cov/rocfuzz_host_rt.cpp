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
 * rocFuzz host coverage runtime. Collects the device coverage maps that
 * rocfuzz_dev_rt.h places in each translation unit and merges them into AFL's
 * coverage map. Replaces cuFuzz's nvbit_tool_init and nvbit_at_ctx_term.
 * Built once by build.sh, without coverage instrumentation.
 */

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XXH_INLINE_ALL
#include "xxhash.h" /* AFL++'s copy; cuFuzz links -lxxhash */

#define MAP_SIZE 65536        /* must match ROCFUZZ_MAP_SIZE */
#define HASH_CONST 0xa5b35705 /* cuFuzz's */
#define MAX_MAPS 1024

/* AFL's coverage map, already attached by afl-compiler-rt.o. cuFuzz attaches
   the same segment itself with shmat(__AFL_SHM_ID) (cufuzz_cov.cu:150-155). */
extern "C" uint8_t *__afl_area_ptr;

/* One device map per instrumented translation unit. */
static const void *maps[MAX_MAPS];
static int n_maps;

extern "C" void rocfuzz_register_map(const void *map_symbol) {
  if (n_maps < MAX_MAPS) {
    maps[n_maps++] = map_symbol;
  } else {
    fprintf(stderr, "ROCFUZZ_COV: more than %d instrumented translation units; "
                    "ignoring the rest\n", MAX_MAPS);
  }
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
  if (!getenv("__AFL_SHM_ID") || (forced && atoi(forced) >= MAP_SIZE)) return 1;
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

static uint32_t exec_cov_bb[MAP_SIZE]; /* sum of every translation unit's map */
static uint32_t tu_map[MAP_SIZE];
static uint8_t exec_cov_bb_quantized[MAP_SIZE];
static uint8_t merged_cov[MAP_SIZE];

/* cuFuzz: nvbit_at_ctx_term, non-persistent branch (cufuzz_cov.cu:503-521). */
static void merge_device_coverage(void) {
  const char *v = getenv("TOOL_VERBOSE");
  int verbose = v && atoi(v);

  for (int m = 0; m < n_maps; m++) {
    hipError_t err = hipMemcpyFromSymbol(tu_map, maps[m], sizeof(tu_map));
    if (err != hipSuccess) {
      fprintf(stderr, "ROCFUZZ_COV: reading device map %d failed: %s\n", m,
              hipGetErrorString(err));
      continue;
    }
    for (int ix = 0; ix < MAP_SIZE; ix++) exec_cov_bb[ix] += tu_map[ix];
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

/* Linked with -Wl,--wrap=__hipUnregisterFatBinary. HIP's generated module
   destructor calls this to unload each code object; an atexit() handler
   would run after that and could no longer read the maps. Merge before the
   first one is unloaded. */
extern "C" void __real___hipUnregisterFatBinary(void **modules);
extern "C" void __wrap___hipUnregisterFatBinary(void **modules) {
  static int done;
  if (!done) {
    done = 1;
    merge_device_coverage();
    dump_bb_profile();
  }
  __real___hipUnregisterFatBinary(modules);
}
