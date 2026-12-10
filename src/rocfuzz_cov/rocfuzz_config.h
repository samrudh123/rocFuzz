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

#endif /* ROCFUZZ_CONFIG_H */
