/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-License-Identifier: Apache-2.0
 */

/* libvecop: sampleApp's kernel behind a plain C interface, so the harness
   that calls it has no HIP code of its own. */

#ifndef VECOP_H
#define VECOP_H

#ifdef __cplusplus
extern "C" {
#endif

/* Runs vectorOp on numElements random floats; returns 0 on success. */
int vecop_run(int numElements, int select);

#ifdef __cplusplus
}
#endif

#endif
