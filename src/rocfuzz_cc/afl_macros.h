/*
 * SPDX-FileCopyrightText: Copyright 2015, 2016 Google Inc. All rights reserved.
 * SPDX-FileCopyrightText: Copyright 2019-2026 AFLplusplus Project. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified for rocFuzz: the macro definitions afl-cc passes as -D flags
 * (AFL++ 5.03c, src/afl-cc.c:1530-1655), rewritten as a header. Linux only.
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
 * cuFuzz builds host code with `nvcc --compiler-bindir afl-clang-fast++`, and
 * afl-clang-fast++ defines these macros. hipcc is clang 23, which cannot load
 * AFL++'s LLVM 20 plugins, so rocFuzz passes this header with -include instead.
 *
 * Keep in sync with afl-cc.c when the AFL++ submodule is updated. afl-fuzz
 * looks for the ##SIG_AFL_PERSISTENT## and ##SIG_AFL_DEFER_FORKSRV## strings
 * in the binary to turn on persistent mode and the deferred forkserver.
 */

#ifndef ROCFUZZ_AFL_MACROS_H
#define ROCFUZZ_AFL_MACROS_H

#define __AFL_COMPILER 1
#define FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION 1
#define __AFL_HAVE_MANUAL_CONTROL 1

/* Shared-memory test cases: __afl_fuzz_ptr/__afl_fuzz_len point into the
   segment named by __AFL_SHM_FUZZ_ID, set up by afl-compiler-rt.o. */
#define __AFL_FUZZ_INIT()                                                      \
  int __afl_sharedmem_fuzzing = 1;                                             \
  extern __attribute__((visibility("default"))) unsigned int *__afl_fuzz_len;  \
  extern __attribute__((visibility("default"))) unsigned char *__afl_fuzz_ptr; \
  unsigned char __afl_fuzz_alt[1048576];                                       \
  unsigned char *__afl_fuzz_alt_ptr = __afl_fuzz_alt;

#define __AFL_FUZZ_TESTCASE_BUF \
  (__afl_fuzz_ptr ? __afl_fuzz_ptr : __afl_fuzz_alt_ptr)

#define __AFL_FUZZ_TESTCASE_LEN                                                \
  (__afl_fuzz_ptr ? *__afl_fuzz_len                                            \
   : (*__afl_fuzz_len = read(0, __afl_fuzz_alt_ptr, 1048576)) == 0xffffffff   \
       ? 0                                                                     \
       : *__afl_fuzz_len)

/* Persistent mode: run up to _A inputs in one process. */
#define __AFL_LOOP(_A)                                                         \
  ({                                                                           \
    static volatile const char *_B __attribute__((used, unused));             \
    _B = (const char *)"##SIG_AFL_PERSISTENT##";                               \
    extern __attribute__((visibility("default"))) int __afl_connected;        \
    __attribute__((visibility("default"))) int _L(unsigned int) __asm__(      \
        "__afl_persistent_loop");                                              \
    _L(__afl_connected ? _A : 1);                                              \
  })

/* Deferred forkserver: fork here instead of before main(). Must run before
   the first HIP call, since a GPU context does not survive fork(). */
#define __AFL_INIT()                                                           \
  do {                                                                         \
    static volatile const char *_A __attribute__((used, unused));             \
    _A = (const char *)"##SIG_AFL_DEFER_FORKSRV##";                            \
    __attribute__((visibility("default"))) void _I(void) __asm__(             \
        "__afl_manual_init");                                                  \
    _I();                                                                      \
  } while (0)

#endif /* ROCFUZZ_AFL_MACROS_H */
