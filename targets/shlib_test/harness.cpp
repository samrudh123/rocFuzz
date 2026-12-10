/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Fuzzing harness with no HIP code: every kernel lives in libvecop.so, so
   device coverage only reaches AFL through librocfuzz_rt.so's hooks. Same
   input format as sampleApp: one integer, the select value. */

#include <stdio.h>

#include "vecop.h"

int main(int argc, char *argv[]) {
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
  if (fscanf(file, "%d", &select) != 1) select = 0;
  fclose(file);

  printf("VectorOp select: %d \n", select);
  if (vecop_run(1000, select) != 0) return 1;
  printf("Test PASSED\n");
  return 0;
}
