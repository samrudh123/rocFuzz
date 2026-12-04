#!/usr/bin/env python3
"""Build a HIP program with rocFuzz's coverage instrumentation, run it, and
tabulate what the instrumentation records, in the same CSV layout as
nvbit_fuzz_table.py.

    conda activate rocm
    scripts/rocfuzz_table.py targets/sampleApp/sampleApp.hip -- in.txt   # source file plus its args

Needs this rocFuzz checkout (or the one in ROCFUZZ_ROOT) built with build.sh.
Writes one CSV per table to <out>/.

What differs from the NVBit tables, by design:
- Blocks are compiler (LLVM IR) blocks, not machine-code blocks, so their number
  and order differ from NVBit's. Each row carries the source line instead of a
  SASS offset; pair rows with NVBit's by source line.
- Counts are per thread (lane). Warp counts arrive with rocFuzz Step 3; on a
  wave32 GPU such as gfx1200 they are directly comparable with NVIDIA warps.
- Instruction and opcode counts are IR operations, not machine instructions.
- Counts are summed over all launches in the run; NVBit's basic-block table
  does the same, its kernel table does not.
- comparisons.csv and memory.csv come with rocFuzz Steps 7 and 6.
"""

import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict

ROCFUZZ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP_SIZE = 65536  # rocfuzz_dev_rt.h ROCFUZZ_MAP_SIZE
NOT_YET = "(Step 3)"


# ---------------------------------------------------------------- building

def gpu_arch():
    out = subprocess.run(["rocminfo"], capture_output=True, text=True).stdout
    m = re.search(r"\b(gfx\d+[a-z]*)\b", out)
    if not m:
        sys.exit("could not determine GPU arch from rocminfo; is the rocm env active?")
    return m.group(1)


def tu_salt(src):
    """The per-file salt verify_build.sh passes: cksum of the file name."""
    name = os.path.basename(src)
    out = subprocess.run(["cksum"], input=name, capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0])


def coverage_flags(root, salt):
    return ["-Xclang", "-fsanitize-coverage-type=3",
            "-Xclang", "-fsanitize-coverage-trace-pc-guard",
            "-include", os.path.join(root, "src/rocfuzz_cc/afl_macros.h"),
            "-include", os.path.join(root, "src/rocfuzz_cov/rocfuzz_dev_rt.h"),
            f"-DROCFUZZ_TU_SALT={salt}u"]


def build(src, build_dir, arch, root, salt):
    """-> (binary, device IR path). Both builds use -g so lines can be mapped."""
    afl = os.path.join(root, "Tools/AFLplusplus")
    host_rt = os.path.join(root, "src/rocfuzz_cov/rocfuzz_host_rt.o")
    for p in (host_rt, os.path.join(afl, "afl-compiler-rt.o")):
        if not os.path.exists(p):
            sys.exit(f"{p} not found; run build.sh in {root}")
    base = os.path.join(build_dir, os.path.splitext(os.path.basename(src))[0])
    common = ["-O2", "-g", f"--offload-arch={arch}"] + coverage_flags(root, salt)
    print(f"compiling {src} for {arch} with rocFuzz coverage")
    # hipcc puts -x hip before every input, so compile and link separately
    subprocess.run(["hipcc", src, *common, "-c", "-o", base + ".o"], check=True,
                   stderr=subprocess.DEVNULL)
    subprocess.run(["hipcc", base + ".o", "-O2", f"--offload-arch={arch}", host_rt,
                    os.path.join(afl, "afl-compiler-rt.o"), "-ldl",
                    f"-Wl,--dynamic-list={afl}/dynamic_list.txt",
                    "-Wl,--wrap=__hipUnregisterFatBinary", "-o", base], check=True)
    ir = base + ".dev.ll"
    subprocess.run(["hipcc", src, *common, "--offload-device-only", "-S", "-emit-llvm",
                    "-o", ir], check=True, stderr=subprocess.DEVNULL)
    return base, ir


# ---------------------------------------------------------------- running

def run_coverage(cmd):
    """-> {map slot: thread count}, from TOOL_VERBOSE output of rocfuzz_host_rt."""
    print("running with TOOL_VERBOSE=1")
    env = dict(os.environ, TOOL_VERBOSE="1")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    if res.returncode != 0:
        print(f"  warning: target exited with {res.returncode}")
    counts = {int(s): int(c) for s, c in
              re.findall(r"ROCFUZZ_COV: slot (\d+) count (\d+)", res.stdout + res.stderr)}
    if "device_cov_quan" not in res.stdout:
        print("  warning: no device coverage summary in the output; was the map merged?")
    return counts


def run_kernel_trace(cmd, work):
    """-> [dict(name, grid, block, ctas)] in launch order, from rocprofv3."""
    if not shutil.which("rocprofv3"):
        print("  note: rocprofv3 not found; launch columns will read '?'")
        return []
    print("running rocprofv3 --kernel-trace for launch dimensions")
    out = os.path.join(work, "trace")
    subprocess.run(["rocprofv3", "--kernel-trace", "-f", "csv", "-d", out, "--", *cmd],
                   capture_output=True, text=True, errors="replace")
    hits = glob.glob(os.path.join(out, "**", "*kernel_trace.csv"), recursive=True)
    if not hits:
        print("  note: rocprofv3 produced no kernel trace; launch columns will read '?'")
        return []
    with open(hits[0], newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["Dispatch_Id"]))
    launches = []
    for r in rows:
        wg = [int(r[f"Workgroup_Size_{a}"]) for a in "XYZ"]
        # rocprof reports the grid in work-items; CUDA and NVBit in blocks
        grid = [int(r[f"Grid_Size_{a}"]) // max(w, 1) for a, w in zip("XYZ", wg)]
        launches.append({"name": r["Kernel_Name"], "grid": ",".join(map(str, grid)),
                         "block": ",".join(map(str, wg)),
                         "ctas": grid[0] * grid[1] * grid[2]})
    return launches


# ---------------------------------------------------------------- IR parsing

GUARD_ARRAY = re.compile(r"^(@__sancov_gen_[\w.]*) = .*\[(\d+) x i32\].*\"__sancov_guards\"")
GUARD_CALL = re.compile(r"call void @__sanitizer_cov_trace_pc_guard\(.*?(@__sancov_gen_[\w.]*)"
                        r"(?:[^,)]*, i64 0, i64 (\d+))?")
DILOC = re.compile(r"^(![0-9]+) = !DILocation\(line: (\d+), column: (\d+)"
                   r"(?:.*?inlinedAt: (![0-9]+))?")
DEFINE = re.compile(r"^define .*?@([\w.$]+)\(")
LABEL = re.compile(r"^([\w.$-]+):")
DBG = re.compile(r", !dbg (![0-9]+)")
SKIP = ("call void @llvm.dbg.", "#dbg_", "call void @__sanitizer_cov_trace_pc_guard(")


def ir_opcode(text):
    words = text.split("=", 1)[1].split() if re.match(r"%[\w.]+ = ", text) else text.split()
    while words and words[0] in ("tail", "musttail", "notail"):
        words = words[1:]
    return words[0] if words else "?"


def parse_ir(path):
    """-> [guard dict] in guard-id order: function, IR block, line, instrs, opcodes."""
    lines = open(path).read().splitlines()
    raw = {m[1]: (int(m[2]), m[4]) for m in map(DILOC.match, lines) if m}

    def outer_line(loc):
        # code inlined from HIP headers (blockIdx, ...) points into the header;
        # follow inlinedAt out to the line in the kernel's own source
        seen = set()
        while loc in raw and raw[loc][1] and loc not in seen:
            seen.add(loc)
            loc = raw[loc][1]
        return raw[loc][0] if loc in raw else 0

    locs = {loc: outer_line(loc) for loc in raw}
    # guard ids are positions in the __sancov_guards section, arrays in module order
    offset, array_base = 0, {}
    for m in map(GUARD_ARRAY.match, lines):
        if m:
            array_base[m[1]] = offset
            offset += int(m[2])

    guards, func, block, cur = {}, None, None, None
    for line in lines:
        m = DEFINE.match(line)
        if m:
            func, block, cur = m[1], "entry", None
            continue
        if func is None:
            continue
        if line.startswith("}"):
            func = None
            continue
        m = LABEL.match(line)
        if m:
            block, cur = m[1], None
            continue
        text = line.strip()
        if not text:
            continue
        m = GUARD_CALL.search(text)
        if m:
            gid = array_base.get(m[1], 0) + int(m[2] or 0)
            d = DBG.search(text)
            cur = guards[gid] = {"function": func, "block": block, "instrs": [],
                                 "line": locs.get(d[1], 0) if d else 0}
            continue
        if cur is not None and not text.startswith(SKIP):
            # the guard call itself may carry no location; use the block's
            # first instruction that does
            d = DBG.search(text)
            if not cur["line"] and d:
                cur["line"] = locs.get(d[1], 0)
            cur["instrs"].append(DBG.sub("", text).split(", !")[0])
    return [guards[g] for g in sorted(guards)], len(guards) == offset


def demangle(names):
    if not names or not shutil.which("c++filt"):
        return {n: n for n in names}
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True,
                         text=True).stdout.splitlines()
    return dict(zip(names, out)) if len(out) == len(names) else {n: n for n in names}


# ---------------------------------------------------------------- tables

def build_tables(guards, counts, salt, launches, src_lines):
    base = MAP_SIZE // 2 + salt % (MAP_SIZE // 2)
    slot_of = lambda gid: MAP_SIZE // 2 + (base - MAP_SIZE // 2 + gid) % (MAP_SIZE // 2)
    names = demangle(sorted({g["function"] for g in guards}))
    tables = {}

    # --- basic blocks
    rows, per_func = [], defaultdict(lambda: [0, 0, 0])  # blocks, covered, IR instrs run
    bb_index = Counter()
    for gid, g in enumerate(guards):
        func = names[g["function"]]
        hits = counts.get(slot_of(gid), 0)
        bb = bb_index[func]
        bb_index[func] += 1
        line = g["line"]
        source = src_lines[line - 1].strip() if 0 < line <= len(src_lines) else ""
        per_func[func][0] += 1
        per_func[func][1] += bool(hits)
        per_func[func][2] += hits * len(g["instrs"])
        rows.append([func, "no", bb, line or "?", source, g["block"], len(g["instrs"]),
                     g["instrs"][0] if g["instrs"] else "-", hits, NOT_YET,
                     "yes" if hits else "NO", slot_of(gid)])
    tables["basic_blocks"] = (
        ["function", "degenerate CFG", "bb", "line", "source", "IR block", "IR instrs",
         "identified by", "thread hits", "warp hits", "covered", "map slot"], rows)

    # --- kernel launches. Only kernels from the instrumented source: HIP also
    # launches its own (__amd_rocclr_copyBuffer for hipMemcpy, ...), and the
    # coverage pass adds amdgcn.device.init. NVIDIA does copies without a kernel.
    rows, skipped = [], Counter()
    lid = 0
    for l in launches:
        name = l["name"]
        key = name if name in per_func else next(
            (f for f in per_func if f.split("(")[0] == name.split("(")[0]), None)
        if key is None:
            skipped[name] += 1
            continue
        blocks, covered, ir_instrs = per_func[key]
        rows.append([lid, name, l["grid"], l["block"], l["ctas"], NOT_YET,
                     ir_instrs, f"{covered}/{blocks}"])
        lid += 1
    if skipped:
        print("  skipped launches not in the source: " +
              ", ".join(f"{n} x{c}" for n, c in sorted(skipped.items())))
    if not launches:
        for func, (blocks, covered, ir_instrs) in per_func.items():
            rows.append(["?", func, "?", "?", "?", NOT_YET, ir_instrs, f"{covered}/{blocks}"])
    tables["kernels"] = (
        ["launch", "kernel", "grid", "block", "CTAs", "warp instrs",
         "IR instrs (thread, all launches)", "BBs covered"], rows)

    # --- IR opcode histogram
    hist, static = Counter(), Counter()
    for gid, g in enumerate(guards):
        hits = counts.get(slot_of(gid), 0)
        for ins in g["instrs"]:
            key = (names[g["function"]], ir_opcode(ins))
            static[key] += 1
            hist[key] += hits
    rows = [["all", f, op, static[(f, op)], NOT_YET, hist[(f, op)]]
            for (f, op) in sorted(hist, key=lambda k: (k[0], -hist[k], k[1]))]
    tables["opcodes"] = (
        ["launch", "kernel", "IR opcode", "static count", "warp count", "thread count"], rows)

    order = ["kernels", "basic_blocks", "opcodes"]
    return [(k,) + tables[k] for k in order]


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="HIP source file (.hip/.cpp) to build with rocFuzz coverage")
    ap.add_argument("args", nargs="*", help="arguments for the target (put them after --)")
    ap.add_argument("-o", "--out", help="output directory (default: rocfuzz_report_<target>)")
    opt = ap.parse_args()

    if not shutil.which("hipcc"):
        sys.exit("hipcc not in PATH; run `conda activate rocm` first")
    if not opt.target.endswith((".hip", ".cpp", ".cu")):
        sys.exit("rocFuzz instruments at compile time, so the target must be a source file")
    root = os.path.abspath(os.environ.get("ROCFUZZ_ROOT", ROCFUZZ_ROOT))

    name = os.path.splitext(os.path.basename(opt.target))[0]
    out = os.path.abspath(opt.out or f"rocfuzz_report_{name}")
    os.makedirs(out, exist_ok=True)
    src_lines = open(opt.target, errors="replace").read().splitlines()
    salt = tu_salt(opt.target)

    with tempfile.TemporaryDirectory() as build_dir:
        binary, ir = build(os.path.abspath(opt.target), build_dir, gpu_arch(), root, salt)
        guards, consistent = parse_ir(ir)
        if not consistent:
            print("  warning: guard calls and guard arrays disagree; block ids may be off")
        cmd = [binary] + opt.args
        counts = run_coverage(cmd)
        launches = run_kernel_trace(cmd, build_dir)

    for key, headers, rows in build_tables(guards, counts, salt, launches, src_lines):
        path = os.path.join(out, f"{key}.csv")
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([headers] + rows)
        print(f"wrote {path} ({len(rows)} rows)")
    print("not yet available: comparisons.csv (rocFuzz Step 7), memory.csv (Step 6)")


if __name__ == "__main__":
    main()
