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

/* Salt that gives each translation unit's blocks different slots, passed by
   the build: -DROCFUZZ_TU_SALT=<hash of the source path>. cuFuzz salts with
   XXH64 of the function name. __BASE_FILE__ can't be used: in a header loaded
   with -include it expands to "<built-in>" in every translation unit. */
#ifndef ROCFUZZ_TU_SALT
#define ROCFUZZ_TU_SALT 0u
#endif

/* Runs once per code-object load, inside the amdgcn.device.init kernel.
   Turns each guard into a slot in the upper half of the map; the lower half
   is AFL's host coverage. Same layout as cuFuzz (MAP_SIZE/2 + id % MAP_SIZE/2). */
extern "C" __device__ __attribute__((no_sanitize("coverage")))
void __sanitizer_cov_trace_pc_guard_init(uint32_t *start, uint32_t *stop) {
  const uint32_t salt = ROCFUZZ_TU_SALT;
  uint32_t n = 0;
  for (uint32_t *g = start; g < stop; g++)
    *g = ROCFUZZ_MAP_SIZE / 2 + (salt + n++) % (ROCFUZZ_MAP_SIZE / 2);
}

/* Runs at the start of every basic block, in every active lane. Step 2 counts
   lanes; Step 3 switches to cuFuzz's edge hash with one atomic per wavefront. */
extern "C" __device__ __attribute__((no_sanitize("coverage")))
void __sanitizer_cov_trace_pc_guard(uint32_t *guard) {
  atomicAdd(&__rocfuzz_cov_map[*guard], 1u);
}

#if !defined(__HIP_DEVICE_COMPILE__)
/* Host side: hand this translation unit's map to rocfuzz_host_rt. Only
   records a pointer. No HIP call may run here, because constructors run
   before AFL's forkserver forks. */
extern "C" void rocfuzz_register_map(const void *map_symbol);
__attribute__((constructor, no_sanitize("coverage")))
static void rocfuzz_register_this_tu(void) {
  rocfuzz_register_map((const void *)&__rocfuzz_cov_map);
}
#endif

#endif /* ROCFUZZ_DEV_RT_H */
