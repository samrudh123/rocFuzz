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
 * rocFuzz guard allocator: the memory oracle the SAND wrappers run in place of
 * cuFuzz's `compute-sanitizer --tool=memcheck`. ROCm has no compute-sanitizer,
 * and device ASan needs XNACK, which gfx1200 lacks.
 *
 * LD_PRELOAD it into an unmodified binary (cuFuzz runs ORIGINAL_APP under the
 * sanitizer the same way, wrapper_san.c:94):
 *
 *   hipMalloc  reserves  [ guard page | mapped buffer | guard page ]
 *              with the HIP virtual memory API and returns a pointer placed so
 *              the buffer ends at the end of the mapping. Reading or writing
 *              past the end faults on the GPU.
 *   hipFree    unmaps the buffer but keeps the address range reserved for a
 *              while, so a use after free faults too.
 *   hipLaunchKernel  synchronizes after every launch; on a device memory fault
 *              it prints a report and exits with 99, the code cuFuzz's
 *              wrappers turn into a crash (wrapper_san.c:202).
 *
 * Catches: overflow past the end of a hipMalloc buffer (exact to
 * ROCFUZZ_GUARD_ALIGN), underflow that reaches the leading guard page, use
 * after free. Misses: LDS and private (stack) memory, overflow inside the
 * alignment slack, underflow within the first page, __device__ globals,
 * out-of-bounds hipMemcpy sizes (cuFuzz runs memcheck with
 * --report-api-errors=no), memory from other allocators (passed through with a
 * warning), and faults from launches that bypass hipLaunchKernel
 * (hipModuleLaunchKernel, hipExtLaunchKernel, cooperative launches).
 *
 * Environment:
 *   ROCFUZZ_GUARD_ALIGN       pointer alignment, power of two (default 256,
 *                             hipMalloc's guarantee; 4 makes float buffers
 *                             byte exact)
 *   ROCFUZZ_GUARD_QUARANTINE  bytes of freed address space kept reserved
 *                             (default 256 MiB)
 *   TOOL_VERBOSE=1            log every guarded allocation and free
 */

#include <hip/hip_runtime.h>

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <deque>
#include <mutex>
#include <unordered_map>

#define SAN_EXIT_CODE 99 /* cuFuzz: --error-exitcode 99 */

namespace {

struct Guarded {
  hipDeviceptr_t va;     /* start of the reservation (leading guard page) */
  size_t reserved;       /* guard + mapped + guard */
  hipDeviceptr_t mapped; /* start of the mapped part */
  size_t mapped_size;
  hipMemGenericAllocationHandle_t handle;
  size_t size; /* what the application asked for */
};

struct Freed {
  hipDeviceptr_t va;
  size_t reserved;
};

std::mutex lock;
std::unordered_map<uintptr_t, Guarded> live; /* keyed by the returned pointer */
std::deque<Freed> quarantine;
size_t quarantined;

size_t env_size(const char *name, size_t dflt) {
  const char *v = getenv(name);
  return v && *v ? strtoull(v, nullptr, 0) : dflt;
}

bool verbose() {
  static int v = -1;
  if (v < 0) {
    const char *s = getenv("TOOL_VERBOSE");
    v = s && atoi(s);
  }
  return v;
}

template <typename F> F real(const char *name) {
  F f = reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
  if (!f) {
    fprintf(stderr, "ROCFUZZ_SAN: cannot find the real %s\n", name);
    abort();
  }
  return f;
}

hipMemAllocationProp device_prop(int device) {
  hipMemAllocationProp prop = {};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  return prop;
}

/* Guard granularity of the current device, or 0 if it has no VMM support. */
size_t granularity(int device) {
  static int cached_device = -1;
  static size_t cached;
  if (device == cached_device) return cached;
  int vmm = 0;
  size_t g = 0;
  hipMemAllocationProp prop = device_prop(device);
  if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, device) !=
          hipSuccess ||
      !vmm ||
      hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess)
    g = 0;
  cached_device = device;
  cached = g;
  return g;
}

size_t round_up(size_t n, size_t a) { return (n + a - 1) / a * a; }

void warn_once(const char *api) {
  static std::mutex m;
  static std::unordered_map<const char *, bool> seen;
  std::lock_guard<std::mutex> g(m);
  if (!seen[api]) {
    seen[api] = true;
    fprintf(stderr, "ROCFUZZ_SAN: %s memory is not guarded\n", api);
  }
}

/* Called with `lock` held. */
void release_quarantine(size_t cap) {
  while (quarantined > cap && !quarantine.empty()) {
    Freed f = quarantine.front();
    quarantine.pop_front();
    quarantined -= f.reserved;
    (void)hipMemAddressFree(f.va, f.reserved);
  }
}

hipError_t guarded_malloc(void **ptr, size_t size) {
  int device = 0;
  hipError_t err = hipGetDevice(&device);
  if (err != hipSuccess) return err;
  const size_t g = granularity(device);
  if (!g) {
    warn_once("hipMalloc (no virtual memory management on this device)");
    return real<hipError_t (*)(void **, size_t)>("hipMalloc")(ptr, size);
  }

  size_t align = env_size("ROCFUZZ_GUARD_ALIGN", 256);
  if (align == 0 || (align & (align - 1)) || align > g) align = 256;

  Guarded a = {};
  a.size = size;
  const size_t user = round_up(size, align);
  a.mapped_size = round_up(user, g);
  a.reserved = g + a.mapped_size + g;
  hipMemAllocationProp prop = device_prop(device);

  if ((err = hipMemAddressReserve(&a.va, a.reserved, 0, nullptr, 0)) != hipSuccess) return err;
  a.mapped = (hipDeviceptr_t)((char *)a.va + g);
  if ((err = hipMemCreate(&a.handle, a.mapped_size, &prop, 0)) != hipSuccess) {
    (void)hipMemAddressFree(a.va, a.reserved);
    return err;
  }
  hipMemAccessDesc access = {};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  if ((err = hipMemMap(a.mapped, a.mapped_size, 0, a.handle, 0)) != hipSuccess ||
      (err = hipMemSetAccess(a.mapped, a.mapped_size, &access, 1)) != hipSuccess) {
    (void)hipMemUnmap(a.mapped, a.mapped_size);
    (void)hipMemRelease(a.handle);
    (void)hipMemAddressFree(a.va, a.reserved);
    return err;
  }

  /* The buffer ends at the end of the mapping, give or take the alignment. */
  char *p = (char *)a.mapped + a.mapped_size - user;
  {
    std::lock_guard<std::mutex> guard(lock);
    live[(uintptr_t)p] = a;
  }
  if (verbose())
    fprintf(stderr, "ROCFUZZ_SAN: hipMalloc(%zu) -> %p, guard at %p\n", size, (void *)p,
            (void *)((char *)a.mapped + a.mapped_size));
  *ptr = p;
  return hipSuccess;
}

} // namespace

extern "C" hipError_t hipMalloc(void **ptr, size_t size) {
  if (!ptr) return hipErrorInvalidValue;
  if (size == 0) return real<hipError_t (*)(void **, size_t)>("hipMalloc")(ptr, size);
  return guarded_malloc(ptr, size);
}

extern "C" hipError_t hipFree(void *ptr) {
  Guarded a;
  bool ours = false;
  {
    std::lock_guard<std::mutex> guard(lock);
    auto it = live.find((uintptr_t)ptr);
    if (it != live.end()) {
      a = it->second;
      live.erase(it);
      ours = true;
    }
  }
  if (!ours) return real<hipError_t (*)(void *)>("hipFree")(ptr);
  /* hipFree synchronizes the device; keep that behaviour. */
  hipError_t err = hipDeviceSynchronize();
  (void)hipMemUnmap(a.mapped, a.mapped_size);
  (void)hipMemRelease(a.handle);
  if (verbose()) fprintf(stderr, "ROCFUZZ_SAN: hipFree(%p), kept reserved\n", ptr);
  std::lock_guard<std::mutex> guard(lock);
  quarantine.push_back({a.va, a.reserved});
  quarantined += a.reserved;
  release_quarantine(env_size("ROCFUZZ_GUARD_QUARANTINE", 256u << 20));
  return err;
}

extern "C" hipError_t hipLaunchKernel(const void *f, dim3 grid, dim3 block, void **args,
                                      size_t shmem, hipStream_t stream) {
  static auto launch =
      real<hipError_t (*)(const void *, dim3, dim3, void **, size_t, hipStream_t)>(
          "hipLaunchKernel");
  hipError_t err = launch(f, grid, block, args, shmem, stream);
  if (err != hipSuccess) return err;
  err = hipDeviceSynchronize();
  if (err == hipErrorIllegalAddress) {
    const char *name = hipKernelNameRefByPtr(f, stream);
    fprintf(stderr,
            "ROCFUZZ_SAN: device memory fault after kernel %s "
            "(grid %u,%u,%u block %u,%u,%u): %s\n",
            name ? name : "<unknown>", grid.x, grid.y, grid.z, block.x, block.y, block.z,
            hipGetErrorString(err));
    fflush(stderr);
    _exit(SAN_EXIT_CODE);
  }
  return err;
}

/* Other allocators work as before, without guard pages. */
extern "C" hipError_t hipMallocPitch(void **ptr, size_t *pitch, size_t width, size_t height) {
  warn_once("hipMallocPitch");
  return real<hipError_t (*)(void **, size_t *, size_t, size_t)>("hipMallocPitch")(
      ptr, pitch, width, height);
}

extern "C" hipError_t hipMallocAsync(void **ptr, size_t size, hipStream_t stream) {
  warn_once("hipMallocAsync");
  return real<hipError_t (*)(void **, size_t, hipStream_t)>("hipMallocAsync")(ptr, size,
                                                                              stream);
}

extern "C" hipError_t hipMallocManaged(void **ptr, size_t size, unsigned int flags) {
  warn_once("hipMallocManaged");
  return real<hipError_t (*)(void **, size_t, unsigned int)>("hipMallocManaged")(ptr, size,
                                                                                 flags);
}

extern "C" hipError_t hipExtMallocWithFlags(void **ptr, size_t size, unsigned int flags) {
  warn_once("hipExtMallocWithFlags");
  return real<hipError_t (*)(void **, size_t, unsigned int)>("hipExtMallocWithFlags")(
      ptr, size, flags);
}
