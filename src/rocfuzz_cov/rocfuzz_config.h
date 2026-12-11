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

/* Sizes shared by the device callbacks (rocfuzz_dev_rt.h) and the host
   runtime (rocfuzz_host_rt.cpp), which allocates the buffers. */

#ifndef ROCFUZZ_CONFIG_H
#define ROCFUZZ_CONFIG_H

#define ROCFUZZ_MAP_SIZE 65536 /* cuFuzz MAP_SIZE */

/* Threads with a prev slot; threads at or above the cap use prev = 0.
   cuFuzz: prev_cov_bb, uint64_t[32000000] (cufuzz_cov.cu:61-62). */
#define ROCFUZZ_MAX_THREADS (1u << 22)

/* CmpLog (ROCFUZZ_CMPLOG builds). Only the first ROCFUZZ_CMP_THREADS global
   threads record comparisons, so which entries exist never depends on
   scheduling. The table holds one entry per distinct (site, v0, v1) per
   execution; ROCFUZZ_CMP_ENTRIES must be a power of two. */
#define ROCFUZZ_CMP_THREADS 1024u
#define ROCFUZZ_CMP_ENTRIES (1u << 16)
#define ROCFUZZ_CMP_PROBES 16u

#define ROCFUZZ_CMP_KIND_CMP 0u    /* __sanitizer_cov_trace_[const_]cmpN */
#define ROCFUZZ_CMP_KIND_SWITCH 1u /* one case of __sanitizer_cov_trace_switch */

struct rocfuzz_cmp_entry {
  unsigned long long tag;    /* hash of (site, v0, v1), never 0; 0 = empty */
  unsigned long long site;   /* TU salt << 32 ^ offset of the call site */
  unsigned long long v0, v1;
  unsigned long long first;  /* ~((tid << 32) | seq) of the earliest thread */
  unsigned int shape;        /* operand size - 1, as in AFL's cmp_header */
  unsigned int kind;         /* ROCFUZZ_CMP_KIND_* */
  unsigned int hits;         /* thread executions */
  unsigned int pad;
};

struct rocfuzz_cmp_table {
  unsigned int used;     /* entries claimed */
  unsigned int overflow; /* an insert found no free slot */
  unsigned int pad[2];
  struct rocfuzz_cmp_entry e[ROCFUZZ_CMP_ENTRIES];
};

#endif /* ROCFUZZ_CONFIG_H */
