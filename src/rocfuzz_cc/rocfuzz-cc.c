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
 * rocfuzz-cc: compiler wrapper for building projects with rocFuzz coverage.
 * The counterpart of AFL++'s afl-cc (src/afl-cc.c), which cuFuzz uses as
 * nvcc's host compiler. Called through a symlink whose name picks the real
 * compiler:
 *
 *   rocfuzz-hipcc    -> $ROCFUZZ_HIPCC or hipcc
 *   rocfuzz-clang++  -> $ROCFUZZ_CXX   or amdclang++
 *   rocfuzz-clang    -> $ROCFUZZ_CC    or amdclang
 *
 * Compiling (-c, -S, -E, or compile and link in one go) adds trace-pc-guard
 * coverage for host and device code, -mllvm -amdgpu-attributor-enable=0, the
 * AFL macros, the device runtime header and a per-file salt
 * (-DROCFUZZ_TU_SALT, a hash of the source's absolute path). A compile-only
 * command with several sources is run once per source, so each gets its own
 * salt.
 *
 * Linking an executable adds librocfuzz_rt.so (first, so it precedes
 * libamdhip64 in symbol lookup), AFL's runtime and its dynamic list, and
 * exports __afl_cmp_map for librocfuzz_rt.so's CmpLog merge. Linking
 * a shared library adds only librocfuzz_rt.so; AFL's callbacks resolve from
 * the executable at load time, as with afl-cc (afl-cc.c:2509-2540). Partial
 * links (-r) get nothing.
 *
 * Environment:
 *   ROCFUZZ_PATH          rocFuzz checkout (default: compiled in by build.sh)
 *   ROCFUZZ_CC_DISABLE=1  run the real compiler unchanged
 *   ROCFUZZ_CC_HOST_ONLY=1  host coverage only (AFL's map, no device runtime)
 *   ROCFUZZ_CC_CMPLOG=1   build the CmpLog binary for afl-fuzz -c: adds
 *                         trace-cmp (host and device; host only with
 *                         ROCFUZZ_CC_HOST_ONLY) and -DROCFUZZ_CMPLOG=1
 *   ROCFUZZ_CC_VERBOSE=1  print the final command line
 */

#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef ROCFUZZ_ROOT
#define ROCFUZZ_ROOT NULL
#endif

/* ------------------------------------------------------------ helpers */

static char *xasprintf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static char *xasprintf(const char *fmt, ...) {
  va_list ap;
  char *s = NULL;
  va_start(ap, fmt);
  if (vasprintf(&s, fmt, ap) < 0) s = NULL;
  va_end(ap);
  if (!s) {
    fprintf(stderr, "rocfuzz-cc: out of memory\n");
    exit(1);
  }
  return s;
}

static int env_on(const char *name) {
  const char *v = getenv(name);
  return v && *v && strcmp(v, "0") != 0;
}

static int ends_with(const char *s, const char *suffix) {
  size_t a = strlen(s), b = strlen(suffix);
  return a >= b && strcmp(s + a - b, suffix) == 0;
}

/* Growable argument vector. */
typedef struct {
  char **v;
  int n, cap;
} Args;

static void push(Args *a, char *s) {
  if (a->n + 2 > a->cap) {
    a->cap = a->cap ? 2 * a->cap : 64;
    char **grown = realloc(a->v, a->cap * sizeof(char *));
    if (!grown) {
      fprintf(stderr, "rocfuzz-cc: out of memory\n");
      exit(1);
    }
    a->v = grown;
  }
  a->v[a->n++] = s;
  a->v[a->n] = NULL;
}

/* 32-bit FNV-1a, for the per-file salt. */
static uint32_t fnv1a(const char *s, uint32_t h) {
  for (; *s; s++) h = (h ^ (uint8_t)*s) * 16777619u;
  return h;
}

/* ------------------------------------------------------- what the command does */

typedef struct {
  int compile_only; /* -c, -S, -E, -M, -MM */
  int shared;       /* -shared */
  int partial;      /* -r */
  int info_only;    /* --version and friends: pass through */
  int hip;          /* HIP compile: hipcc, -x hip, .hip/.cu, --offload-arch */
  int n_sources;
  int sources_in_rsp;
} Mode;

static int is_source(const char *a) {
  static const char *ext[] = {".hip", ".cu", ".cpp", ".cc", ".cxx", ".c++", ".C", ".c", NULL};
  if (a[0] == '-') return 0;
  for (int i = 0; ext[i]; i++)
    if (ends_with(a, ext[i])) return 1;
  return 0;
}

static int takes_value(const char *a) {
  /* Options whose next argument is a value, not an input file. */
  static const char *opts[] = {"-o", "-x", "-I", "-L", "-D", "-U", "-include", "-isystem",
                               "-iquote", "-idirafter", "-MF", "-MT", "-MQ", "-Xlinker",
                               "-Xclang", "-Xarch_host", "-Xarch_device", "-mllvm", "-target",
                               "-arch", "--offload-arch", "-imacros", "-isysroot", NULL};
  for (int i = 0; opts[i]; i++)
    if (strcmp(a, opts[i]) == 0) return 1;
  return 0;
}

static void scan_arg(Mode *m, const char *a, const char *prev, int from_rsp) {
  if (prev && takes_value(prev)) {
    if (strcmp(prev, "-x") == 0 && (strcmp(a, "hip") == 0 || strcmp(a, "cuda") == 0)) m->hip = 1;
    return;
  }
  if (!strcmp(a, "-c") || !strcmp(a, "-S") || !strcmp(a, "-E") || !strcmp(a, "-M") ||
      !strcmp(a, "-MM") || !strcmp(a, "-fsyntax-only"))
    m->compile_only = 1;
  else if (!strcmp(a, "-shared"))
    m->shared = 1;
  else if (!strcmp(a, "-r") || !strcmp(a, "-Wl,-r") || !strcmp(a, "-relocatable"))
    m->partial = 1;
  else if (!strcmp(a, "--version") || !strcmp(a, "-dumpversion") || !strcmp(a, "-dumpmachine") ||
           !strcmp(a, "--help") || !strncmp(a, "-print-", 7) || !strncmp(a, "--print-", 8))
    m->info_only = 1;
  else if (!strcmp(a, "-xhip") || !strncmp(a, "--offload-arch=", 15) ||
           !strncmp(a, "--cuda-gpu-arch=", 16))
    m->hip = 1;
  else if (is_source(a)) {
    m->n_sources++;
    if (from_rsp) m->sources_in_rsp = 1;
    if (ends_with(a, ".hip") || ends_with(a, ".cu")) m->hip = 1;
  }
}

/* Reads an @response file well enough to see flags and sources: whitespace
   separated, surrounding quotes stripped. The file itself is passed on
   unchanged. */
static void scan_rsp(Mode *m, const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return;
  char tok[PATH_MAX + 64], prev[PATH_MAX + 64] = "";
  int c, n = 0;
  do {
    c = fgetc(f);
    if (c == EOF || c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      if (n) {
        tok[n] = 0;
        char *t = tok;
        size_t len = strlen(t);
        if (len >= 2 && (t[0] == '"' || t[0] == '\'') && t[len - 1] == t[0]) {
          t[len - 1] = 0;
          t++;
        }
        scan_arg(m, t, prev[0] ? prev : NULL, 1);
        snprintf(prev, sizeof(prev), "%s", t);
        n = 0;
      }
    } else if (n < (int)sizeof(tok) - 1) {
      tok[n++] = (char)c;
    }
  } while (c != EOF);
  fclose(f);
}

/* ----------------------------------------------------------------- main */

static char *root_path(void) {
  const char *r = getenv("ROCFUZZ_PATH");
  if (!r || !*r) r = ROCFUZZ_ROOT;
  if (!r) {
    fprintf(stderr, "rocfuzz-cc: set ROCFUZZ_PATH to the rocFuzz checkout\n");
    exit(1);
  }
  return (char *)r;
}

static char *salt_for(const char *src) {
  char real[PATH_MAX];
  const char *p = realpath(src, real) ? real : src;
  return xasprintf("-DROCFUZZ_TU_SALT=%uu", fnv1a(p, 2166136261u));
}

static int run(char **argv, int verbose) {
  if (verbose) {
    fprintf(stderr, "rocfuzz-cc:");
    for (int i = 0; argv[i]; i++) fprintf(stderr, " %s", argv[i]);
    fprintf(stderr, "\n");
  }
  pid_t pid = fork();
  if (pid < 0) {
    perror("rocfuzz-cc: fork");
    return 1;
  }
  if (pid == 0) {
    execvp(argv[0], argv);
    fprintf(stderr, "rocfuzz-cc: cannot run %s: %s\n", argv[0], strerror(errno));
    _exit(127);
  }
  int status;
  if (waitpid(pid, &status, 0) < 0) return 1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

static void exec_or_die(char **argv, int verbose) {
  if (verbose) {
    fprintf(stderr, "rocfuzz-cc:");
    for (int i = 0; argv[i]; i++) fprintf(stderr, " %s", argv[i]);
    fprintf(stderr, "\n");
  }
  execvp(argv[0], argv);
  fprintf(stderr, "rocfuzz-cc: cannot run %s: %s\n", argv[0], strerror(errno));
  exit(127);
}

int main(int argc, char **argv) {
  const char *name = strrchr(argv[0], '/');
  name = name ? name + 1 : argv[0];

  char *real;
  int hipcc = 0;
  if (strstr(name, "hipcc")) {
    real = getenv("ROCFUZZ_HIPCC");
    if (!real || !*real) real = "hipcc";
    hipcc = 1;
  } else if (ends_with(name, "clang++") || ends_with(name, "c++")) {
    real = getenv("ROCFUZZ_CXX");
    if (!real || !*real) real = "amdclang++";
  } else if (ends_with(name, "clang") || ends_with(name, "cc")) {
    real = getenv("ROCFUZZ_CC");
    if (!real || !*real) real = "amdclang";
  } else {
    fprintf(stderr, "rocfuzz-cc: call me as rocfuzz-hipcc, rocfuzz-clang++ or rocfuzz-clang\n");
    return 1;
  }

  const int verbose = env_on("ROCFUZZ_CC_VERBOSE");
  Args out = {0};
  push(&out, real);

  if (env_on("ROCFUZZ_CC_DISABLE") || argc == 1) {
    for (int i = 1; i < argc; i++) push(&out, argv[i]);
    exec_or_die(out.v, verbose);
  }

  Mode m = {0};
  m.hip = hipcc;
  for (int i = 1; i < argc; i++) {
    if (argv[i][0] == '@')
      scan_rsp(&m, argv[i] + 1);
    else
      scan_arg(&m, argv[i], i > 1 ? argv[i - 1] : NULL, 0);
  }
  if (m.info_only) {
    for (int i = 1; i < argc; i++) push(&out, argv[i]);
    exec_or_die(out.v, verbose);
  }

  const char *root = root_path();
  const int host_only = env_on("ROCFUZZ_CC_HOST_ONLY");
  const int cmplog = env_on("ROCFUZZ_CC_CMPLOG");
  const int linking = !m.compile_only;
  const int link_exe = linking && !m.shared && !m.partial;
  const int link_shared = linking && m.shared && !m.partial;
  const int compiling = m.n_sources > 0 || m.compile_only;
  char *rt_dir = xasprintf("%s/src/rocfuzz_cov", root);
  char *afl_dir = xasprintf("%s/Tools/AFLplusplus", root);

  /* librocfuzz_rt.so goes before every user argument, so it precedes
     libamdhip64 however the project names it. */
  if ((link_exe || link_shared) && !host_only) {
    push(&out, xasprintf("-L%s", rt_dir));
    push(&out, "-Wl,--push-state,--no-as-needed");
    push(&out, "-lrocfuzz_rt");
    push(&out, "-Wl,--pop-state");
    push(&out, xasprintf("-Wl,-rpath,%s", rt_dir));
  }

  if (compiling) {
    if (host_only) {
      if (m.hip) push(&out, "-Xarch_host");
      push(&out, "-fsanitize-coverage=trace-pc-guard");
      if (cmplog) {
        if (m.hip) push(&out, "-Xarch_host");
        push(&out, "-fsanitize-coverage=trace-cmp");
      }
    } else {
      push(&out, "-Xclang");
      push(&out, "-fsanitize-coverage-type=3");
      push(&out, "-Xclang");
      push(&out, "-fsanitize-coverage-trace-pc-guard");
      if (cmplog) {
        /* Host comparisons go to afl-compiler-rt's callbacks, device ones
           to rocfuzz_dev_rt.h's. */
        push(&out, "-Xclang");
        push(&out, "-fsanitize-coverage-trace-cmp");
        push(&out, "-DROCFUZZ_CMPLOG=1");
      }
      /* See rocfuzz_dev_rt.h: keep the kernel inputs the callback reads. */
      push(&out, "-mllvm");
      push(&out, "-amdgpu-attributor-enable=0");
    }
    push(&out, "-include");
    push(&out, xasprintf("%s/src/rocfuzz_cc/afl_macros.h", root));
    if (!host_only) {
      push(&out, "-include");
      push(&out, xasprintf("%s/src/rocfuzz_cov/rocfuzz_dev_rt.h", root));
    }
  }

  const int base_n = out.n; /* wrapper flags end here */
  for (int i = 1; i < argc; i++) push(&out, argv[i]);

  if (link_exe) {
    push(&out, xasprintf("%s/afl-compiler-rt.o", afl_dir));
    push(&out, "-ldl");
    push(&out, xasprintf("-Wl,--dynamic-list=%s/dynamic_list.txt", afl_dir));
    push(&out, "-Wl,--export-dynamic-symbol=__afl_cmp_map");
  }

  if (!compiling || host_only) exec_or_die(out.v, verbose);

  /* One source (or sources hidden in a response file, or compile and link
     with several sources): one salt for the command. */
  if (m.n_sources <= 1 || m.sources_in_rsp || linking) {
    const char *salt_src = NULL;
    for (int i = 1; i < argc && !salt_src; i++)
      if (is_source(argv[i]) && !(i > 1 && takes_value(argv[i - 1]))) salt_src = argv[i];
    if (salt_src) {
      push(&out, salt_for(salt_src));
    } else {
      /* Source in a response file: hash the whole command line instead. */
      uint32_t h = 2166136261u;
      for (int i = 1; i < argc; i++) h = fnv1a(argv[i], h);
      push(&out, xasprintf("-DROCFUZZ_TU_SALT=%uu", h));
    }
    exec_or_die(out.v, verbose);
  }

  /* Compile-only with several sources: one compile per source. */
  for (int s = 1; s < argc; s++) {
    if (!is_source(argv[s]) || (s > 1 && takes_value(argv[s - 1]))) continue;
    Args one = {0};
    for (int i = 0; i < base_n; i++) push(&one, out.v[i]);
    for (int i = 1; i < argc; i++) {
      if (i != s && is_source(argv[i]) && !(i > 1 && takes_value(argv[i - 1]))) continue;
      push(&one, argv[i]);
    }
    push(&one, salt_for(argv[s]));
    int rc = run(one.v, verbose);
    free(one.v);
    if (rc) return rc;
  }
  return 0;
}
