#!/usr/bin/env python3
"""
Batch trace collection: run each benchmark with LD_PRELOAD interceptor
to capture cudaMalloc/cudaFree call sequences (sizes + order).

Trace files include metadata as # comment lines at the top:
    # suite=<cuda-samples|hecbench>
    # benchmark=<name>
    # binary_path=<absolute path>
    # source_dir=<absolute source directory>
    # binary_mtime=<ISO timestamp>
    # captured_at=<ISO timestamp>
    # hostname=<host>
    # cuda_runtime=<libcudart version>
    # run_args=<argv used>
    # cwd=<working directory>
    # exit_code=<process exit>
    # duration_s=<wall time>

Usage:
    python collect_traces.py --intercept-lib <path/to/.so> \
        --cuda-samples-dir <dir> \
        --hecbench-dir <dir> \
        --output-dir <dir>
"""

import argparse
import csv
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def iso_now():
    return datetime.now().isoformat(timespec="seconds")


def file_mtime_iso(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except Exception:
        return ""


def cuda_runtime_version() -> str:
    try:
        out = subprocess.run(
            ["bash", "-c", "ldconfig -p | grep libcudart.so | head -1"],
            capture_output=True, text=True, timeout=5
        )
        m = re.search(r"libcudart\.so\.([\d\.]+)", out.stdout)
        if m:
            return m.group(1)
    except Exception:
        pass
    return ""


def find_cuda_samples(base_dir: Path):
    """Returns list of (suite, name, binary_path, source_dir, run_args)."""
    build_samples = base_dir / "build" / "Samples"
    if not build_samples.exists():
        return []
    samples_root = base_dir / "Samples"

    out = []
    for f in build_samples.rglob("*"):
        if not f.is_file() or not os.access(f, os.X_OK):
            continue
        if f.suffix in (".so", ".a", ".cmake") or "CMake" in str(f):
            continue
        # Map build path to source path
        rel = f.relative_to(build_samples)
        source_dir = samples_root / rel.parent
        out.append(("cuda-samples", f.stem, f, source_dir, []))
    return sorted(out, key=lambda x: x[1])


def parse_makefile_run_args(makefile: Path) -> list:
    """Extract args from Makefile 'run' target line.

    Handles common forms:
        run: $(program)
            $(LAUNCHER) ./$(program) <args>
    Multi-line recipes (with `\` line continuation) are joined.
    Multiple recipe lines are scanned; the first one that invokes ./<prog>
    is used (subsequent lines like `diff` or `rm` are ignored).
    """
    if not makefile.is_file():
        return []
    try:
        content = makefile.read_text()
    except Exception:
        return []

    # Locate the run: recipe block. Recipe lines are tab-indented per Makefile
    # spec, but multi-line continuations (after `\`) are commonly indented with
    # spaces. Allow either.
    m = re.search(r"^run\s*:.*?\n((?:[\t ].*\n)+)", content, re.MULTILINE)
    if not m:
        return []
    recipe = m.group(1)

    # Join logical lines: a line ending with `\` continues onto the next
    logical_lines = []
    buf = ""
    for raw in recipe.splitlines():
        s = raw.strip()
        if s.endswith("\\"):
            buf += s[:-1].rstrip() + " "
        else:
            buf += s
            logical_lines.append(buf)
            buf = ""
    if buf:
        logical_lines.append(buf)

    for line in logical_lines:
        if "./" not in line:
            continue
        # Skip non-program-invocation recipe lines (diff, cp, mv, rm, echo)
        first_token = line.split(None, 1)[0]
        if first_token in ("diff", "cp", "mv", "rm", "echo", "ls", "cat", "test"):
            continue
        # Strip up to and including the program invocation
        after = re.sub(r"^.*?\./\S+\s*", "", line)
        try:
            tokens = shlex.split(after)
        except ValueError:
            tokens = after.split()
        # Filter out leftover make variables and lone backslashes
        tokens = [t for t in tokens if t and not t.startswith("$(") and t != "\\"]
        return tokens
    return []


def find_hecbench(base_dir: Path):
    """Returns list of (suite, name, binary_path, source_dir, run_args)."""
    out = []
    for d in sorted(base_dir.iterdir()):
        if not d.is_dir() or not d.name.endswith("-cuda"):
            continue
        main_bin = d / "main"
        if not main_bin.is_file() or not os.access(main_bin, os.X_OK):
            continue
        bench_name = d.name.replace("-cuda", "")
        run_args = parse_makefile_run_args(d / "Makefile")
        out.append(("hecbench", bench_name, main_bin, d, run_args))
    return out


def write_metadata_header(trace_path: Path, meta: dict):
    """Prepend metadata as # comments to existing trace file."""
    if not trace_path.exists():
        return
    try:
        body = trace_path.read_text()
    except Exception:
        return
    header_lines = [f"# {k}={v}" for k, v in meta.items()]
    new_content = "\n".join(header_lines) + "\n" + body
    trace_path.write_text(new_content)


def is_dynamically_linked(binary: Path) -> bool:
    try:
        out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, timeout=5)
        return "cudart.so" in out.stdout
    except Exception:
        return False


def run_with_intercept(intercept_lib: Path, binary: Path, source_dir: Path,
                       run_args: list, trace_file: Path, timeout: int) -> dict:
    """Run benchmark under LD_PRELOAD. Returns status dict."""
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(intercept_lib)
    env["CUDA_MALLOC_TRACE_FILE"] = str(trace_file)
    env["CUDA_MPS_PIPE_DIRECTORY"] = ""
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    cmd = [str(binary)] + list(run_args)
    t0 = time.time()
    exit_code = None
    err = ""
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            timeout=timeout,
            cwd=str(source_dir),
        )
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        exit_code = -1
        err = "timeout"
    except Exception as e:
        exit_code = -2
        err = str(e)
    duration = time.time() - t0
    return {"exit_code": exit_code, "duration_s": f"{duration:.3f}", "error": err}


def count_allocs(trace_file: Path) -> tuple:
    """Count entries by API category. Returns (alloc_count, total_bytes, vmm_count)."""
    num_allocs = 0
    total_bytes = 0
    vmm_count = 0
    alloc_apis = {"cudaMalloc", "cuMemAlloc_v2", "cudaMallocAsync", "cuMemAllocAsync"}
    vmm_apis = {"cuMemAddressReserve", "cuMemAddressFree", "cuMemCreate", "cuMemRelease",
                "cuMemMap", "cuMemUnmap", "cuMemSetAccess"}
    try:
        with open(trace_file) as f:
            for line in f:
                if line.startswith("#") or line.startswith("seq,"):
                    continue
                parts = line.strip().split(",")
                if len(parts) < 3:
                    continue
                api = parts[1]
                if api in alloc_apis:
                    num_allocs += 1
                    try:
                        total_bytes += int(parts[2])
                    except ValueError:
                        pass
                elif api in vmm_apis:
                    vmm_count += 1
    except Exception:
        pass
    return num_allocs, total_bytes, vmm_count


def main():
    parser = argparse.ArgumentParser(description="Batch malloc trace collection")
    parser.add_argument("--intercept-lib", required=True)
    parser.add_argument("--cuda-samples-dir")
    parser.add_argument("--hecbench-dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max", type=int)
    parser.add_argument("--skip-static", action="store_true",
                        help="Skip binaries not dynamically linked to libcudart.so")
    parser.add_argument("--retry-only", choices=["no_allocs", "failed", "all"],
                        help="Re-run a subset based on existing index.csv categories")
    args = parser.parse_args()

    intercept_lib = Path(args.intercept_lib).resolve()
    if not intercept_lib.exists():
        print(f"Interceptor not found: {intercept_lib}")
        return 1

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = []
    if args.cuda_samples_dir:
        benchmarks.extend(find_cuda_samples(Path(args.cuda_samples_dir).resolve()))
    if args.hecbench_dir:
        benchmarks.extend(find_hecbench(Path(args.hecbench_dir).resolve()))

    # Optionally restrict to a subset based on prior run's index.csv
    if args.retry_only:
        index_file = output_dir / "index.csv"
        if not index_file.exists():
            print(f"--retry-only requires existing {index_file}")
            return 1
        retry_set = set()
        with open(index_file) as f:
            for r in csv.DictReader(f):
                num = int(r.get("num_allocs", 0) or 0)
                vmm = int(r.get("vmm_count", 0) or 0)
                exit_code = r.get("exit_code", "0")
                no_allocs = (num == 0 and vmm == 0)
                if args.retry_only == "no_allocs" and no_allocs:
                    retry_set.add((r["suite"], r["benchmark"]))
                elif args.retry_only == "failed":
                    if no_allocs and exit_code not in ("0",):
                        retry_set.add((r["suite"], r["benchmark"]))
                elif args.retry_only == "all":
                    retry_set.add((r["suite"], r["benchmark"]))
        benchmarks = [b for b in benchmarks if (b[0], b[1]) in retry_set]
        print(f"--retry-only={args.retry_only}: limiting to {len(benchmarks)} benchmarks")

    if args.max:
        benchmarks = benchmarks[: args.max]

    print(f"Found {len(benchmarks)} benchmarks")
    print(f"Output: {output_dir}")
    print(f"Interceptor: {intercept_lib}")
    print()

    hostname = socket.gethostname()
    cudart_ver = cuda_runtime_version()

    index_rows = []
    counts = {"ok": 0, "no_allocs": 0, "static": 0, "failed": 0}

    for i, (suite, name, binary, source_dir, run_args) in enumerate(benchmarks, 1):
        suite_dir = output_dir / suite
        suite_dir.mkdir(parents=True, exist_ok=True)
        trace_file = suite_dir / f"{name}.csv"

        print(f"[{i}/{len(benchmarks)}] {suite}/{name}", end=" ... ", flush=True)

        if args.skip_static and not is_dynamically_linked(binary):
            print("SKIP (static cudart)")
            counts["static"] += 1
            continue

        # Remove stale trace
        if trace_file.exists():
            trace_file.unlink()

        status = run_with_intercept(intercept_lib, binary, source_dir, run_args,
                                    trace_file, args.timeout)

        if not trace_file.exists() or trace_file.stat().st_size == 0:
            print(f"FAILED (exit={status['exit_code']} {status['error']})")
            counts["failed"] += 1
            continue

        # Always write metadata, even for empty/no-alloc traces
        metadata = {
            "suite": suite,
            "benchmark": name,
            "binary_path": str(binary),
            "source_dir": str(source_dir),
            "binary_mtime": file_mtime_iso(binary),
            "captured_at": iso_now(),
            "hostname": hostname,
            "cuda_runtime": cudart_ver,
            "run_args": " ".join(run_args),
            "cwd": str(source_dir),
            "exit_code": status["exit_code"],
            "duration_s": status["duration_s"],
        }
        write_metadata_header(trace_file, metadata)

        num_allocs, total_bytes, vmm_count = count_allocs(trace_file)
        if num_allocs == 0 and vmm_count == 0:
            print(f"NO_ALLOCS (exit={status['exit_code']})")
            counts["no_allocs"] += 1
        else:
            print(f"OK (allocs={num_allocs}, bytes={total_bytes}, vmm={vmm_count})")
            counts["ok"] += 1

        index_rows.append({
            "suite": suite,
            "benchmark": name,
            "binary_path": str(binary),
            "source_dir": str(source_dir),
            "trace_file": str(trace_file),
            "num_allocs": num_allocs,
            "total_alloc_bytes": total_bytes,
            "vmm_count": vmm_count,
            "exit_code": status["exit_code"],
            "duration_s": status["duration_s"],
            "captured_at": metadata["captured_at"],
        })

    # Write index. In retry mode, merge with existing entries that we did NOT retry.
    index_file = output_dir / "index.csv"
    fieldnames = [
        "suite", "benchmark", "binary_path", "source_dir", "trace_file",
        "num_allocs", "total_alloc_bytes", "vmm_count",
        "exit_code", "duration_s", "captured_at"
    ]
    if args.retry_only and index_file.exists():
        retry_keys = {(r["suite"], r["benchmark"]) for r in index_rows}
        merged = []
        with open(index_file) as f:
            for r in csv.DictReader(f):
                if (r["suite"], r["benchmark"]) not in retry_keys:
                    merged.append({k: r.get(k, "") for k in fieldnames})
        merged.extend(index_rows)
        index_rows = merged

    with open(index_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(index_rows)

    print(f"\n=== Summary ===")
    print(f"  OK with allocs: {counts['ok']}")
    print(f"  No allocs:      {counts['no_allocs']}")
    print(f"  Static cudart:  {counts['static']}")
    print(f"  Failed:         {counts['failed']}")
    print(f"Index: {index_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
