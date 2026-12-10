/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The kernel is sampleApp's (targets/sampleApp/sampleApp.hip), unchanged.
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

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include "vecop.h"

__global__ void vectorOp(const float *A, const float *B, float *C,
                         int numElements, int select) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i < numElements) {
    if (select == 1)
      C[i] = A[i] + B[i];     // Add
    else if (select == 2)
      C[i] = A[i] + 2*B[i];   // Double B and Add
    else if (select == 3)
      C[i] = 2*A[i] + B[i];   // Double A and Add
    else if (select == 4)
      C[i] = A[i] - B[i];     // Subtract
    else if (select == 5)
      C[i] = 2*A[i] - B[i];   // Double A and subtract
    else if (select == 6)
      C[i] = A[i] + B[i+1000];// Access OOB memory!
    else if (select == 7)
      C[i] = A[i] - 2*B[i];   // Double B and subtract
    else
      C[i] = A[i] + B[i];     // Add
  }
}

#define CHECK(call)                                                          \
  do {                                                                       \
    hipError_t e_ = (call);                                                  \
    if (e_ != hipSuccess) {                                                  \
      fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(e_));      \
      return 1;                                                              \
    }                                                                        \
  } while (0)

extern "C" int vecop_run(int numElements, int select) {
  size_t size = numElements * sizeof(float);
  float *h_A = (float *)malloc(size), *h_B = (float *)malloc(size), *h_C = (float *)malloc(size);
  if (!h_A || !h_B || !h_C) return 1;
  for (int i = 0; i < numElements; ++i) {
    h_A[i] = rand() / (float)RAND_MAX;
    h_B[i] = rand() / (float)RAND_MAX;
  }

  float *d_A = NULL, *d_B = NULL, *d_C = NULL;
  CHECK(hipMalloc((void **)&d_A, size));
  CHECK(hipMalloc((void **)&d_B, size));
  CHECK(hipMalloc((void **)&d_C, size));
  CHECK(hipMemcpy(d_A, h_A, size, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(d_B, h_B, size, hipMemcpyHostToDevice));

  int threadsPerBlock = 256;
  int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
  vectorOp<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements, select);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(h_C, d_C, size, hipMemcpyDeviceToHost));

  CHECK(hipFree(d_A));
  CHECK(hipFree(d_B));
  CHECK(hipFree(d_C));
  free(h_A);
  free(h_B);
  free(h_C);
  return 0;
}
