/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-License-Identifier: Apache-2.0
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
 * rocFuzz device coverage runtime, force-included into every HIP translation
 * unit with -include. clang's SanitizerCoverage pass (trace-pc-guard, passed
 * with -Xclang so it also reaches the device compile) calls the two device
 * functions below. They replace what cuFuzz's NVBit tool injects
 * (cufuzz_cov.cu instrument_function_if_needed, inject_funcs.cu).
 *
 * Device compiles must also pass -mllvm -amdgpu-attributor-enable=0. The
 * coverage calls are added after the AMDGPU attributor has dropped the inputs
 * a kernel doesn't use (block and thread ids y/z, the implicit argument
 * pointer); the callback reads them to build the thread id and would get
 * garbage otherwise.
 */

#ifndef ROCFUZZ_DEV_RT_H
#define ROCFUZZ_DEV_RT_H

#include <hip/hip_runtime.h>
#include <stdint.h>

#define ROCFUZZ_MAP_SIZE 65536 /* cuFuzz MAP_SIZE */

/* Block counters. One copy per translation unit, since each is its own code
   object; rocfuzz_host_rt adds them up. cuFuzz: exec_cov_bb, one managed
   buffer whose pointer NVBit passes to every injected call. */
__device__ uint32_t __rocfuzz_cov_map[ROCFUZZ_MAP_SIZE];

/* Last block each thread ran, for the edge hash. cuFuzz: prev_cov_bb, a
   managed uint64_t[32000000] indexed by global thread id (cufuzz_cov.cu:61-62).
   Only prev % (MAP_SIZE/2) reaches the map and MAP_SIZE/2 is 2^15, so keeping
   the low 16 bits gives the same slots. Like cuFuzz, it is not cleared
   between kernels. Threads at or above the cap get prev = 0 (cuFuzz would
   index past its buffer). The array is loaded with the code object, so its
   size costs start-up time on every exec: 8 MB adds about 15 ms on gfx1200. */
#ifndef ROCFUZZ_MAX_THREADS
#define ROCFUZZ_MAX_THREADS (1u << 22)
#endif
__device__ uint16_t __rocfuzz_prev[ROCFUZZ_MAX_THREADS];

/* Per-block counters for scripts/rocfuzz_table.py, compiled in only with
   -DROCFUZZ_PROFILE_BB. The coverage map holds hashed edges, so it can't say
   how often each block ran; NVBit's tables get that from a separate tool
   (instr_count_bb). Indexed by guard number, no hashing. */
#ifdef ROCFUZZ_PROFILE_BB
__device__ uint32_t __rocfuzz_bb_warps[ROCFUZZ_MAP_SIZE];
__device__ uint32_t __rocfuzz_bb_lanes[ROCFUZZ_MAP_SIZE];
#endif

/* Salt that gives each translation unit's blocks different slots, passed by
   the build: -DROCFUZZ_TU_SALT=<hash of the source path>. cuFuzz salts with
   XXH64 of the function name. __BASE_FILE__ can't be used: in a header loaded
   with -include it expands to "<built-in>" in every translation unit. */
#ifndef ROCFUZZ_TU_SALT
#define ROCFUZZ_TU_SALT 0u
#endif

/* Runs once per code-object load, inside the amdgcn.device.init kernel.
   Gives each guard its block id: cuFuzz's bb_id_rand = hash(function)*33 +
   block index (cufuzz_cov.cu:220-221); here salt + guard index. */
extern "C" __device__ __attribute__((no_sanitize("coverage")))
void __sanitizer_cov_trace_pc_guard_init(uint32_t *start, uint32_t *stop) {
  const uint32_t salt = ROCFUZZ_TU_SALT;
  uint32_t n = 0;
  for (uint32_t *g = start; g < stop; g++)
    *g = salt + n++;
}

/* Runs at the start of every basic block, in every active lane. Port of
   cuFuzz's record_coverage_edge_count (inject_funcs.cu:33-66): hash the edge
   (previous block, this block) into the upper half of the map, the lower half
   being AFL's host coverage. Only the first active lane adds 1, so the map
   counts wavefront executions. As in cuFuzz, only the leader's edge is
   counted when lanes arrive from different blocks. __ballot is 64-bit and
   works for wave32 and wave64. */
extern "C" __device__ __attribute__((no_sanitize("coverage")))
void __sanitizer_cov_trace_pc_guard(uint32_t *guard) {
  const unsigned long long active = __ballot(1);
  const int first_lane = __ffsll(active) - 1;

  const uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x
      + threadIdx.y * blockDim.x * gridDim.x
      + blockIdx.y * blockDim.x * blockDim.y * gridDim.x
      + threadIdx.z * blockDim.x * blockDim.y * gridDim.x * gridDim.y
      + (uint64_t)blockIdx.z * blockDim.x * blockDim.y * blockDim.z * gridDim.x * gridDim.y;

  const uint32_t bb_id = *guard;
  uint32_t prev = 0;
  if (tid < ROCFUZZ_MAX_THREADS) {
    prev = __rocfuzz_prev[tid];
    __rocfuzz_prev[tid] = (uint16_t)(bb_id >> 1);
  }
  const uint32_t slot = ROCFUZZ_MAP_SIZE / 2 + ((prev ^ bb_id) % (ROCFUZZ_MAP_SIZE / 2));

  if (__lane_id() == first_lane) {
    atomicAdd(&__rocfuzz_cov_map[slot], 1u);
#ifdef ROCFUZZ_PROFILE_BB
    const uint32_t ix = (bb_id - ROCFUZZ_TU_SALT) % ROCFUZZ_MAP_SIZE;
    atomicAdd(&__rocfuzz_bb_warps[ix], 1u);
    atomicAdd(&__rocfuzz_bb_lanes[ix], (uint32_t)__popcll(active));
#endif
  }
}

#if !defined(__HIP_DEVICE_COMPILE__)
/* Host side: hand this translation unit's map to rocfuzz_host_rt. Only
   records a pointer. No HIP call may run here, because constructors run
   before AFL's forkserver forks. */
extern "C" void rocfuzz_register_map(const void *map_symbol, const void *prev_symbol,
                                     size_t prev_size);
extern "C" void rocfuzz_register_bb_profile(const void *warps_symbol,
                                            const void *lanes_symbol);
__attribute__((constructor, no_sanitize("coverage")))
static void rocfuzz_register_this_tu(void) {
  rocfuzz_register_map((const void *)&__rocfuzz_cov_map, (const void *)&__rocfuzz_prev,
                       sizeof(__rocfuzz_prev));
#ifdef ROCFUZZ_PROFILE_BB
  rocfuzz_register_bb_profile((const void *)&__rocfuzz_bb_warps,
                              (const void *)&__rocfuzz_bb_lanes);
#endif
}
#endif

#endif /* ROCFUZZ_DEV_RT_H */
