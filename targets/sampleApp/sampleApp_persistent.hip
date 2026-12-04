/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified for ROCm/HIP by rocFuzz: converted with hipify-perl; removed the
 * per-input sync() in write_input_to_file().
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
 * cuFuzz Sample Application (Persistent Mode)
 * Simple vector operation kernel with AFL++ persistent mode support.
 * Demonstrates cuFuzz persistent mode fuzzing with device-side coverage.
 *
 * Author: Mohamed Tarek (mtarek@nvidia.com)
 */

#include <stdio.h>

// For the CUDA runtime routines (prefixed with "cuda_")
#include <hip/hip_runtime.h>
#include <unistd.h> // For AFL persistent read

// Magic values for NVBit notification (must match cufuzz_cov.cu)
#define CUFUZZ_SIGNAL_START 1234
#define CUFUZZ_SIGNAL_END   5678

/**
 * Notification kernel for cuFuzz persistent mode.
 * This empty kernel signals NVBit to reset/merge coverage bitmaps.
 * See paper Section 5.4 (Persistent Mode) for details.
 */
__global__ void cufuzz_notification_kernel(int signal_id) {
    // Empty kernel - just for NVBit signaling
    // Signal ID: 1234 = start of iteration, 5678 = end of iteration
}

/**
 * CUDA Kernel Device code
 */
__global__ void vectorOp(const float *A, const float *B, float *C,
                          int numElements, int select) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i < numElements) {
	  if (select == 1)
      C[i] = A[i] + B[i];     // Add 
    else if (select == 2)
      C[i] = A[i] + 2*B[i];   // Double B and Add
      //C[i] = A[i] + B[1003] + 10.0f;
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


__AFL_FUZZ_INIT(); // https://github.com/AFLplusplus/AFLplusplus/blob/stable/instrumentation/README.persistent_mode.md

// Function to write current input to file for SAND
void write_input_to_file(const unsigned char *buf, size_t len) {
    // Get the .cur_input path from AFL
    const char *out_file = getenv("AFL_FUZZ_TESTCASE_FILE");
    if (!out_file) {
        out_file = "./.cur_input"; // Fallback
    }
    
    FILE *f = fopen(out_file, "wb");
    if (f) {
        fwrite(buf, 1, len, f);
        fclose(f);
        // rocFuzz: cuFuzz calls sync() here. It is not needed: once fclose()
        // returns, other processes (the SAND wrappers) read the data from the
        // page cache. Flushing every filesystem per input cut persistent
        // fuzzing from ~672 to ~12.7 execs/s on gfx1200.
        // sync();
    }
}

/**
 * Host main routine
 */
int main(int argc, char *argv[]) {
  // Error code to check return values for CUDA calls
  hipError_t err = hipSuccess;

  // Print the vector length to be used, and compute its size
  int numElements = 1000;

  // In persistent mode, inputs are read from shared memory directly 
/* 
  if (argc != 2) {
      printf("Usage: %s <input_file>\n", argv[0]);
      return 1;
  }

  int select = 0;
  FILE *file = fopen(argv[1], "r");
  if (file == NULL) {
      printf("Error opening file %s.\n", argv[1]);
      return 1;
  }
  fscanf(file, "%d", &select);
  fclose(file);
*/

#ifdef __AFL_HAVE_MANUAL_CONTROL
    __AFL_INIT();
#endif

  unsigned char *buf = __AFL_FUZZ_TESTCASE_BUF;  // must be after __AFL_INIT
                                                 // and before __AFL_LOOP!
  int id = 0;


  while (__AFL_LOOP(100)) {
    // Signal NVBit: start of persistent loop iteration (reset device coverage)
    cufuzz_notification_kernel<<<1, 1>>>(CUFUZZ_SIGNAL_START);
    hipDeviceSynchronize();

    printf("AFL_LOOP id: %d\n", id++);
    
    int len = __AFL_FUZZ_TESTCASE_LEN;  // don't use the macro directly in a
                                        // call!
    write_input_to_file(buf, len);
    
    printf("AFL_LOOP len: %d\n", len);

  int select = atoi((char*)buf);

  printf("\nVectorOp select: %d \n", select);

  size_t size = numElements * sizeof(float);
  printf("Num of elements: %d \n", numElements);

  // Allocate the host input vector A
  float *h_A = (float *)malloc(size);

  // Allocate the host input vector B
  float *h_B = (float *)malloc(size);

  // Allocate the host output vector C
  float *h_C = (float *)malloc(size);

  // Verify that allocations succeeded
  if (h_A == NULL || h_B == NULL || h_C == NULL) {
    fprintf(stderr, "Failed to allocate host vectors!\n");
    exit(EXIT_FAILURE);
  }

  // Initialize the host input vectors
  for (int i = 0; i < numElements; ++i) {
    h_A[i] = rand() / (float)RAND_MAX;
    h_B[i] = rand() / (float)RAND_MAX;
  }

  // Allocate the device input vector A
  float *d_A = NULL;
  err = hipMalloc((void **)&d_A, size);

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to allocate device vector A (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  // Allocate the device input vector B
  float *d_B = NULL;
  err = hipMalloc((void **)&d_B, size);

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to allocate device vector B (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  // Allocate the device output vector C
  float *d_C = NULL;
  err = hipMalloc((void **)&d_C, size);

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to allocate device vector C (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  // Copy the host input vectors A and B in host memory to the device input
  // vectors in
  // device memory
  printf("Copy input data from the host memory to the CUDA device\n");
  err = hipMemcpy(d_A, h_A, size, hipMemcpyHostToDevice);

  if (err != hipSuccess) {
    fprintf(stderr,
            "Failed to copy vector A from host to device (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  err = hipMemcpy(d_B, h_B, size, hipMemcpyHostToDevice);

  if (err != hipSuccess) {
    fprintf(stderr,
            "Failed to copy vector B from host to device (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  // Launch the Vector Add CUDA Kernel
  int threadsPerBlock = 256;
  int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
  printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid,
         threadsPerBlock);
  vectorOp<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements, select);
  err = hipGetLastError();

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to launch vectorOp kernel (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  // Copy the device result vector in device memory to the host result vector
  // in host memory.
  printf("Copy output data from the CUDA device to the host memory\n");
  err = hipMemcpy(h_C, d_C, size, hipMemcpyDeviceToHost);

  if (err != hipSuccess) {
    fprintf(stderr,
            "Failed to copy vector C from device to host (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  printf("Test PASSED\n");

  // Free device global memory
  err = hipFree(d_A);

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to free device vector A (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  err = hipFree(d_B);

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to free device vector B (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  err = hipFree(d_C);

  if (err != hipSuccess) {
    fprintf(stderr, "Failed to free device vector C (error code %s)!\n",
            hipGetErrorString(err));
    exit(EXIT_FAILURE);
  }

  // Free host memory
  free(h_A);
  free(h_B);
  free(h_C);

  printf("Done\n");

    // Signal NVBit: end of persistent loop iteration (merge coverage bitmaps)
    cufuzz_notification_kernel<<<1, 1>>>(CUFUZZ_SIGNAL_END);
    hipDeviceSynchronize();
  } // end of __AFL_LOOP

  return 0;
}
