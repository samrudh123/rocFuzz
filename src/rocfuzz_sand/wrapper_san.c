/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 The rocFuzz Authors.
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ported from cuFuzz src/cufuzz_sand/wrapper_san.c (Mohamed Tarek).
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
 * rocFuzz Sanitizer Wrapper
 *
 * Runs a fuzzing input through a memory oracle. Designed for AFL++ SAND
 * (Sanitizer AND coverage decoupling): pass it to afl-fuzz with -w.
 *
 * Compile-time flags:
 *   -DSAN_MODE_ASAN  : host-ASan build of the app (ASAN_APP, exit code 98)
 *   (default)        : guard allocator (ORIGINAL_APP with librocfuzz_guard.so
 *                      preloaded, exit code 99). Takes the place of cuFuzz's
 *                      compute-sanitizer memcheck.
 *   -DROCFUZZ_GUARD_LIB_DEFAULT="..." / -DROCFUZZ_LSAN_SUPP_DEFAULT="..."
 *                    : paths used when ROCFUZZ_GUARD_LIB / ROCFUZZ_LSAN_SUPP
 *                      are unset (build.sh sets them)
 *
 * cuFuzz's initcheck and racecheck modes have no ROCm counterpart.
 *
 * Debug mode: compile with -DDEBUG to enable verbose output
 */

#if defined(SAN_MODE_INIT) || defined(SAN_MODE_RACE)
#error "initcheck and racecheck have no ROCm equivalent; build the default (guard) or SAN_MODE_ASAN wrapper"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/types.h>

#ifdef DEBUG
#define DEBUG_PRINT(...) fprintf(stderr, __VA_ARGS__)
#else
#define DEBUG_PRINT(...) ((void)0)
#endif

#ifndef ROCFUZZ_GUARD_LIB_DEFAULT
#define ROCFUZZ_GUARD_LIB_DEFAULT NULL
#endif
#ifndef ROCFUZZ_LSAN_SUPP_DEFAULT
#define ROCFUZZ_LSAN_SUPP_DEFAULT NULL
#endif

/* AFL_PRELOAD is meant for the coverage binary only (cuFuzz preloads NVBit
 * there). Drop it before exec'ing the oracle so the oracle process stays clean. */
static void drop_coverage_preload(void) {
    unsetenv("LD_PRELOAD");
    unsetenv("AFL_PRELOAD");
#ifdef __APPLE__
    unsetenv("DYLD_INSERT_LIBRARIES");
#endif
}

static const char *env_or(const char *name, const char *dflt) {
    const char *v = getenv(name);
    return (v && *v) ? v : dflt;
}

int main(int argc, char *argv[]) {
#if defined(ROCFUZZ_PERSISTENT_WRAPPER) && defined(__AFL_HAVE_MANUAL_CONTROL)
    __AFL_INIT();
#endif

    // Oracle mode is selected at compile-time (see file header for options)

#if defined(SAN_MODE_ASAN)
    // ASAN mode: Get the path to the ASAN app
    char *app_path = getenv("ASAN_APP");
    if (app_path == NULL) {
        fprintf(stderr, "Error: ASAN_APP environment variable not set.\n");
        return 1;
    }

    // Set the ASAN_OPTIONS environment variable
    if (setenv("ASAN_OPTIONS", "protect_shadow_gap=0:exitcode=98", 1) != 0) {
        perror("Error setting ASAN_OPTIONS");
        return 1;
    }

    // Suppress the HSA runtime's own leaks (src/rocfuzz_san/lsan.supp)
    const char *supp = env_or("ROCFUZZ_LSAN_SUPP", ROCFUZZ_LSAN_SUPP_DEFAULT);
    if (supp != NULL) {
        char *lsan = malloc(strlen("suppressions=") + strlen(supp) + 1);
        if (lsan == NULL) {
            fprintf(stderr, "Error: Memory allocation failed.\n");
            return 1;
        }
        sprintf(lsan, "suppressions=%s", supp);
        if (setenv("LSAN_OPTIONS", lsan, 1) != 0) {
            perror("Error setting LSAN_OPTIONS");
            return 1;
        }
        free(lsan);
    }
    DEBUG_PRINT("rocFuzz wrapper: ASAN mode\n");
    const char *preload = NULL;
#else
    // Guard mode: Get the original app and the guard allocator
    char *app_path = getenv("ORIGINAL_APP");
    if (app_path == NULL) {
        fprintf(stderr, "Error: ORIGINAL_APP environment variable not set.\n");
        return 1;
    }

    const char *preload = env_or("ROCFUZZ_GUARD_LIB", ROCFUZZ_GUARD_LIB_DEFAULT);
    if (preload == NULL || access(preload, R_OK) != 0) {
        fprintf(stderr, "Error: ROCFUZZ_GUARD_LIB not set or not readable (%s).\n",
                preload ? preload : "unset");
        return 1;
    }
    DEBUG_PRINT("rocFuzz wrapper: guard (memcheck) mode\n");
#endif

    // Prepare the arguments for execv (the app runs directly; no sanitizer binary)
    char **new_argv = malloc((argc + 1) * sizeof(char *));
    if (new_argv == NULL) {
        fprintf(stderr, "Error: Memory allocation failed.\n");
        return 1;
    }

    new_argv[0] = app_path; // Set the app as the first argument
    for (int i = 1; i < argc; i++) {
        new_argv[i] = argv[i]; // Copy the remaining default arguments
    }
    new_argv[argc] = NULL; // Null-terminate the argument list

#ifdef DEBUG
    DEBUG_PRINT("rocFuzz wrapper: Launching %s\n", app_path);
    DEBUG_PRINT("Arguments:\n");
    for (int i = 0; new_argv[i] != NULL; i++) {
        DEBUG_PRINT("  argv[%d]: %s\n", i, new_argv[i]);
    }
#endif

    drop_coverage_preload();
    if (preload != NULL && setenv("LD_PRELOAD", preload, 1) != 0) {
        perror("Error setting LD_PRELOAD");
        free(new_argv);
        return 1;
    }

    // Fork a child process
    pid_t pid = fork();
    if (pid == -1) {
        perror("Error forking process");
        free(new_argv);
        return 1;
    }

    if (pid == 0) {
        // Child process: execute the program
        execv(app_path, new_argv);
        // If execv returns, there was an error
        perror("Error executing program");
        free(new_argv);
        exit(1);
    } else {
        // Parent process: wait for the child process to finish
        int status;
        waitpid(pid, &status, 0);

#if defined(SAN_MODE_ASAN)
        // Unset the ASAN_OPTIONS environment variable
        unsetenv("ASAN_OPTIONS");
#endif

        if (WIFEXITED(status)) {
            int exit_code = WEXITSTATUS(status);
            DEBUG_PRINT("rocFuzz wrapper: Program exited with code: %d\n", exit_code);
#if defined(SAN_MODE_ASAN)
            if (exit_code == 98) {
                // AddressSanitizer detected an error
                abort();
            }
#else
            if (exit_code == 99) {
                // Guard allocator detected a device memory fault
                abort();
            }
#endif
        } else {
            fprintf(stderr, "rocFuzz wrapper: Program did not exit normally\n");
        }
    }

    // Cleanup
    free(new_argv);
    return 0;
}
