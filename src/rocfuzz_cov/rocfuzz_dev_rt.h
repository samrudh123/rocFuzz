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

/* Force-included into every compile by the rocfuzz-cc wrapper; only HIP
   translation units get device coverage. */
#if defined(__HIP__)

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "rocfuzz_config.h"

/* The block counters and the last block each thread ran, one copy per
   process, allocated by rocfuzz_host_rt. cuFuzz: exec_cov_bb and prev_cov_bb,
   managed buffers whose pointers NVBit passes to every injected call
   (cufuzz_cov.cu:57-62, inject_funcs.cu:35). Each translation unit is its own
   code object, so each holds its own copy of the two pointers; the host
   runtime fills them in before the first launch after the unit registers.
   Until then they are null and the unit records nothing. static keeps the
   copies apart under -fgpu-rdc as well.

   prev: only prev % (MAP_SIZE/2) reaches the map and MAP_SIZE/2 is 2^15, so
   the low 16 bits give the same slots. Like cuFuzz, it is not cleared between
   kernels. Threads at or above ROCFUZZ_MAX_THREADS get prev = 0 (cuFuzz would
   index past its buffer). */
static __device__ uint32_t *__rocfuzz_map_p;
static __device__ uint16_t *__rocfuzz_prev_p;

/* Per-block counters for scripts/rocfuzz_table.py, compiled in only with
   -DROCFUZZ_PROFILE_BB. The coverage map holds hashed edges, so it can't say
   how often each block ran; NVBit's tables get that from a separate tool
   (instr_count_bb). Indexed by guard number, no hashing. */
#ifdef ROCFUZZ_PROFILE_BB
__device__ uint32_t __rocfuzz_bb_warps[ROCFUZZ_MAP_SIZE];
__device__ uint32_t __rocfuzz_bb_lanes[ROCFUZZ_MAP_SIZE];
#endif

/* Salt that gives each translation unit's blocks different slots, passed by
   the build: -DROCFUZZ_TU_SALT=<hash of the source path> (rocfuzz-cc does
   this). cuFuzz salts with XXH64 of the function name. __BASE_FILE__ can't be
   used: in a header loaded with -include it expands to "<built-in>". */
#ifndef ROCFUZZ_TU_SALT
#define ROCFUZZ_TU_SALT 0u
#endif

/* Global thread id, cuFuzz's formula (inject_funcs.cu). */
static __device__ __forceinline__ __attribute__((no_sanitize("coverage")))
uint64_t rocfuzz_global_tid(void) {
  return threadIdx.x + blockIdx.x * blockDim.x
      + threadIdx.y * blockDim.x * gridDim.x
      + blockIdx.y * blockDim.x * blockDim.y * gridDim.x
      + threadIdx.z * blockDim.x * blockDim.y * gridDim.x * gridDim.y
      + (uint64_t)blockIdx.z * blockDim.x * blockDim.y * blockDim.z * gridDim.x * gridDim.y;
}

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
  uint32_t *const map = __rocfuzz_map_p;
  uint16_t *const prevs = __rocfuzz_prev_p;
  if (!map) return; /* same for every lane: not registered yet */

  const unsigned long long active = __ballot(1);
  const int first_lane = __ffsll(active) - 1;

  const uint64_t tid = rocfuzz_global_tid();

  const uint32_t bb_id = *guard;
  uint32_t prev = 0;
  if (tid < ROCFUZZ_MAX_THREADS) {
    prev = prevs[tid];
    prevs[tid] = (uint16_t)(bb_id >> 1);
  }
  const uint32_t slot = ROCFUZZ_MAP_SIZE / 2 + ((prev ^ bb_id) % (ROCFUZZ_MAP_SIZE / 2));

  if (__lane_id() == first_lane) {
    atomicAdd(&map[slot], 1u);
#ifdef ROCFUZZ_PROFILE_BB
    const uint32_t ix = (bb_id - ROCFUZZ_TU_SALT) % ROCFUZZ_MAP_SIZE;
    atomicAdd(&__rocfuzz_bb_warps[ix], 1u);
    atomicAdd(&__rocfuzz_bb_lanes[ix], (uint32_t)__popcll(active));
#endif
  }
}

#ifdef ROCFUZZ_CMPLOG
/* CmpLog on the device, beyond cuFuzz (which has none). Built with
   -fsanitize-coverage-trace-cmp (rocfuzz-cc with ROCFUZZ_CC_CMPLOG=1), so
   clang calls the callbacks below with both operands of every integer
   comparison and switch. The host runtime copies the table into AFL's
   __afl_cmp_map after the run.

   AFL's host callbacks identify a site by __builtin_return_address(0)
   (afl-compiler-rt.o.c:4407). The same works on the GPU as long as the
   callbacks are not inlined; subtracting rocfuzz_cmp's own address removes
   where the code object was loaded, and the salt keeps units apart.

   afl-fuzz pairs a site's entries from two runs by their occurrence number
   (afl-fuzz-redqueen.c:2149-2153). Lanes run in no fixed order, so the order
   comes from (thread id, that thread's count of comparisons so far) instead
   of arrival: equal (site, v0, v1) share one entry, which keeps the earliest
   such pair. Only threads below ROCFUZZ_CMP_THREADS record, so what is
   recorded never depends on scheduling unless the table fills up. */
static __device__ struct rocfuzz_cmp_table *__rocfuzz_cmp_p;
static __device__ uint32_t *__rocfuzz_cmpseq_p;

static __device__ __attribute__((noinline, no_sanitize("coverage")))
void rocfuzz_cmp(uint64_t ra, uint32_t shape, uint32_t kind, uint64_t v0, uint64_t v1) {
  struct rocfuzz_cmp_table *const t = __rocfuzz_cmp_p;
  if (!t || v0 == v1) return; /* AFL skips equal operands too */
  const uint64_t tid = rocfuzz_global_tid();
  if (tid >= ROCFUZZ_CMP_THREADS) return;
  const uint32_t seq = __rocfuzz_cmpseq_p[tid]++; /* only this thread uses the slot */

  const uint64_t site = ((uint64_t)ROCFUZZ_TU_SALT << 32) ^ (ra - (uint64_t)(uintptr_t)&rocfuzz_cmp);
  uint64_t h = site * 0x9e3779b97f4a7c15ull ^ v0;
  h = (h ^ (h >> 31)) * 0xbf58476d1ce4e5b9ull ^ v1;
  h = (h ^ (h >> 29)) * 0x94d049bb133111ebull ^ shape ^ ((uint64_t)kind << 8);
  const unsigned long long tag = (h ^ (h >> 32)) | 1ull;
  const unsigned long long first = ~((tid << 32) | seq);

  for (uint32_t p = 0; p < ROCFUZZ_CMP_PROBES; p++) {
    struct rocfuzz_cmp_entry *e = &t->e[(tag + p) & (ROCFUZZ_CMP_ENTRIES - 1)];
    const unsigned long long old = atomicCAS(&e->tag, 0ull, tag);
    if (old == 0) { /* claimed: only this thread writes the operands */
      e->site = site;
      e->v0 = v0;
      e->v1 = v1;
      e->shape = shape;
      e->kind = kind;
      atomicAdd(&t->used, 1u);
    }
    if (old == 0 || old == tag) {
      atomicMax(&e->first, first);
      atomicAdd(&e->hits, 1u);
      return;
    }
  }
  t->overflow = 1;
}

#define ROCFUZZ_CMP_CB(N, T)                                                         \
  extern "C" __device__ __attribute__((noinline, no_sanitize("coverage")))           \
  void __sanitizer_cov_trace_cmp##N(T a, T b) {                                      \
    rocfuzz_cmp((uint64_t)(uintptr_t)__builtin_return_address(0), N - 1,             \
                ROCFUZZ_CMP_KIND_CMP, (uint64_t)a, (uint64_t)b);                     \
  }                                                                                  \
  extern "C" __device__ __attribute__((noinline, no_sanitize("coverage")))           \
  void __sanitizer_cov_trace_const_cmp##N(T a, T b) {                                \
    rocfuzz_cmp((uint64_t)(uintptr_t)__builtin_return_address(0), N - 1,             \
                ROCFUZZ_CMP_KIND_CMP, (uint64_t)a, (uint64_t)b);                     \
  }
ROCFUZZ_CMP_CB(1, uint8_t)
ROCFUZZ_CMP_CB(2, uint16_t)
ROCFUZZ_CMP_CB(4, uint32_t)
ROCFUZZ_CMP_CB(8, uint64_t)
/* 128-bit operands: only the low 64 bits are kept. */
ROCFUZZ_CMP_CB(16, unsigned __int128)
#undef ROCFUZZ_CMP_CB

/* cases[0] = number of cases, cases[1] = operand width in bits, then the
   case values. One entry per case at site + i, as AFL does
   (afl-compiler-rt.o.c:4482-4510). */
extern "C" __device__ __attribute__((noinline, no_sanitize("coverage")))
void __sanitizer_cov_trace_switch(uint64_t val, uint64_t *cases) {
  const uint64_t ra = (uint64_t)(uintptr_t)__builtin_return_address(0);
  const uint32_t shape = cases[1] == 8 ? 0 : cases[1] == 16 ? 1 : cases[1] == 32 ? 3 : 7;
  for (uint64_t i = 0; i < cases[0]; i++)
    rocfuzz_cmp(ra + i, shape, ROCFUZZ_CMP_KIND_SWITCH, val, cases[i + 2]);
}
#endif /* ROCFUZZ_CMPLOG */

/* Host side: hand this translation unit's pointer variables to
   rocfuzz_host_rt. Only records them. No HIP call may run here, because
   constructors run before AFL's forkserver forks. Not hidden from the device
   compile: clang gives a static __device__ variable an exported symbol only
   if that compile sees host code use it, and hipMemcpyToSymbol needs the
   symbol. */
extern "C" void rocfuzz_register_tu(const void *map_ptr_symbol, const void *prev_ptr_symbol);
extern "C" void rocfuzz_register_bb_profile(const void *warps_symbol,
                                            const void *lanes_symbol);
/* Attaches the CmpLog pointers to the unit registered just before. */
extern "C" void rocfuzz_register_cmp(const void *table_ptr_symbol, const void *seq_ptr_symbol);
__attribute__((constructor, no_sanitize("coverage")))
static void rocfuzz_register_this_tu(void) {
  rocfuzz_register_tu((const void *)&__rocfuzz_map_p, (const void *)&__rocfuzz_prev_p);
#ifdef ROCFUZZ_CMPLOG
  rocfuzz_register_cmp((const void *)&__rocfuzz_cmp_p, (const void *)&__rocfuzz_cmpseq_p);
#endif
#ifdef ROCFUZZ_PROFILE_BB
  rocfuzz_register_bb_profile((const void *)&__rocfuzz_bb_warps,
                              (const void *)&__rocfuzz_bb_lanes);
#endif
}

#endif /* __HIP__ */

#endif /* ROCFUZZ_DEV_RT_H */
