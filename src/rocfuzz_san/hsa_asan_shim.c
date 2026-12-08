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
 * Link into host-ASan builds (cuFuzz's ASAN_APP, wrapper_san.c SAN_MODE_ASAN).
 *
 * ROCm's ASan runtime intercepts hsa_amd_memory_pool_allocate/free to put
 * redzones and a chunk header around GPU allocations. It writes that header
 * into VRAM from the CPU, which faults on a GPU without XNACK (gfx1200): every
 * hipMalloc crashes inside AddressSanitizer::Allocate. Defining the two symbols
 * in the executable takes precedence over the ASan interceptors, and these
 * forward straight to the HSA runtime. Host memory is still fully checked;
 * device memory gets no redzones, which it can't have without XNACK anyway.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Layout-compatible with hsa_amd_memory_pool_t; ROCm's HSA headers are not
   assumed to be installed. */
typedef struct { uint64_t handle; } rocfuzz_hsa_pool_t;

static void *hsa_symbol(const char *name) {
  static void *lib;
  if (!lib) lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW);
  void *f = lib ? dlsym(lib, name) : NULL;
  if (!f) {
    fprintf(stderr, "rocfuzz hsa_asan_shim: cannot find %s in libhsa-runtime64\n", name);
    abort();
  }
  return f;
}

int hsa_amd_memory_pool_allocate(rocfuzz_hsa_pool_t pool, size_t size, uint32_t flags,
                                 void **ptr) {
  static int (*real)(rocfuzz_hsa_pool_t, size_t, uint32_t, void **);
  if (!real) real = (int (*)(rocfuzz_hsa_pool_t, size_t, uint32_t, void **))hsa_symbol(
                 "hsa_amd_memory_pool_allocate");
  return real(pool, size, flags, ptr);
}

int hsa_amd_memory_pool_free(void *ptr) {
  static int (*real)(void *);
  if (!real) real = (int (*)(void *))hsa_symbol("hsa_amd_memory_pool_free");
  return real(ptr);
}
