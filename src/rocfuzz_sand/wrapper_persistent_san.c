/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ported from cuFuzz src/cufuzz_sand/wrapper_persistent_san.c (Mohamed Tarek).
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
 * rocFuzz Persistent Mode Sanitizer Wrapper
 *
 * The -w wrapper for persistent-mode campaigns. The oracle still runs the
 * vanilla (non-persistent) ORIGINAL_APP / ASAN_APP once per input, as in
 * cuFuzz. Same modes and flags as wrapper_san.c, whose body this reuses; the
 * only addition is cuFuzz's AFL++ persistent prologue
 * (wrapper_persistent_san.c:58-75).
 *
 * Difference from cuFuzz: its persistent ASan mode runs ASAN_APP under
 * compute-sanitizer. rocFuzz does not preload the guard allocator into the
 * ASan app: with ROCm's ASan runtime loaded, a device fault is not reported
 * back to HIP (the app logs "Queue error - HSA_STATUS_ERROR_MEMORY_FAULT" and
 * hangs or exits 0). Device faults are left to the guard wrapper.
 */

#include <unistd.h>
#include <sys/types.h>

#ifndef __AFL_FUZZ_TESTCASE_LEN
  ssize_t fuzz_len;
  #define __AFL_FUZZ_TESTCASE_LEN fuzz_len
  unsigned char fuzz_buf[1024000];
  #define __AFL_FUZZ_TESTCASE_BUF fuzz_buf
  #define __AFL_FUZZ_INIT() void sync(void);
  #define __AFL_LOOP(x) ((fuzz_len = read(0, fuzz_buf, sizeof(fuzz_buf))) > 0 ? 1 : 0)
  #define __AFL_INIT() sync()
#endif

__AFL_FUZZ_INIT(); // https://github.com/AFLplusplus/AFLplusplus/blob/stable/instrumentation/README.persistent_mode.md

#define ROCFUZZ_PERSISTENT_WRAPPER 1
#include "wrapper_san.c"
