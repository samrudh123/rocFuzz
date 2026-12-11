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
 * CmpLog test target. The kernel compares the first 4 input bytes with a
 * constant and, if they match, the next 8 with a kernel argument; only an
 * input passing both makes the host abort(). Random mutation practically
 * never gets there (1 in 2^32 for the first check alone); with device CmpLog
 * afl-fuzz reads both operands and writes the expected values into the
 * input.
 *
 * The crash is a plain abort() so the test doesn't depend on a memory oracle.
 */

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call)                                                               \
  do {                                                                            \
    hipError_t err_ = (call);                                                     \
    if (err_ != hipSuccess) {                                                     \
      fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err_));         \
      return 1;                                                                   \
    }                                                                             \
  } while (0)

#define INPUT_BYTES 12

__global__ void check(const uint8_t *in, unsigned long long want, int *hit) {
  uint32_t a;
  unsigned long long b;
  memcpy(&a, in, sizeof(a));
  memcpy(&b, in + 4, sizeof(b));
  /* Each check has its own side effect, so passing the first is new
     coverage and afl-fuzz keeps that input to work on the second. Joined
     with && the compiler makes one branch of both, and neither replacement
     alone would change coverage (AFL++ keeps only those that do,
     CMPLOG_COMBINE in afl-fuzz-redqueen.c). */
  if (a == 0x5AFEC0DEu) {  /* const_cmp4, the same in every thread */
    atomicOr(hit, 1);
    if (b == want)         /* cmp8 against a kernel argument */
      atomicOr(hit, 2);
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <input file>\n", argv[0]);
    return 1;
  }
  uint8_t buf[INPUT_BYTES] = {0};
  FILE *f = fopen(argv[1], "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", argv[1]);
    return 1;
  }
  size_t len = fread(buf, 1, sizeof(buf), f);
  fclose(f);
  printf("read %zu bytes\n", len);
  /* A separate path for short inputs, so afl-fuzz's trimming can't cut the
     8 bytes the second check reads before anything depends on them. */
  if (len < INPUT_BYTES) {
    printf("input too short\n");
    return 0;
  }

  uint8_t *d_in;
  int *d_hit, hit = 0;
  CHECK(hipMalloc(&d_in, sizeof(buf)));
  CHECK(hipMalloc(&d_hit, sizeof(int)));
  CHECK(hipMemcpy(d_in, buf, sizeof(buf), hipMemcpyHostToDevice));
  CHECK(hipMemset(d_hit, 0, sizeof(int)));
  check<<<4, 256>>>(d_in, 0x0123456789ABCDEFull, d_hit);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(&hit, d_hit, sizeof(int), hipMemcpyDeviceToHost));
  CHECK(hipFree(d_in));
  CHECK(hipFree(d_hit));

  if (hit & 1) printf("first value found\n");
  if (hit == 3) {
    printf("both values found\n");
    abort();
  }
  printf("no match\n");
  return 0;
}
