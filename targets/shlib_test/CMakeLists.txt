# Shared-library test for rocFuzz's toolchain: configure with
#   CXX=.../src/rocfuzz_cc/rocfuzz-clang++ cmake -DGPU_ARCH=gfx1200 ...
# libvecop.so holds the kernel; the harness executable has no HIP code.
# Uses the CXX language with -x hip, since the ROCm wheel ships no HIP CMake
# package.
cmake_minimum_required(VERSION 3.21)
project(shlib_test LANGUAGES CXX)

set(GPU_ARCH "gfx1200" CACHE STRING "GPU architecture")

add_library(vecop SHARED vecop.hip)
set_source_files_properties(vecop.hip PROPERTIES LANGUAGE CXX)
target_compile_options(vecop PRIVATE -x hip --offload-arch=${GPU_ARCH} -O2)
target_link_options(vecop PRIVATE --hip-link --offload-arch=${GPU_ARCH})

add_executable(harness harness.cpp)
target_compile_options(harness PRIVATE -O2)
target_link_libraries(harness PRIVATE vecop)
