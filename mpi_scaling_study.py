#!/usr/bin/env python3
"""
Scaling study: when does MPI parallelisation start to pay off, and where does
adding more processes / Pis stop helping?

Launch ONE mpirun that uses every core in the cluster:

    mpirun -np 12 --hostfile hosts --bind-to core python3 mpi_scaling_study.py sieve 1e9
    mpirun -np 12 --hostfile hosts --bind-to core python3 mpi_scaling_study.py integrate:gauss 2e9 --points 20
    mpirun -np 12 --hostfile hosts --bind-to core python3 mpi_scaling_study.py pi 1e9 --max-run-time 120

Positional arguments
    algorithm   sieve | pi | integrate | integrate:<pi|sin|gauss>
                (the same workloads as mpi_benchmark.py)
    max_n       the final, largest problem size (sieve: upper limit, pi:
                random samples, integrate: Simpson sub-intervals)

How it works
    N is increased geometrically from --min-n to max_n in --points steps.
    At every N the job is run with every process count in --counts (default:
    1, 2, 4, 8, ... plus every full node and the total), exactly like
    mpi_benchmark.py (sub-communicators, 1 warm-up run + timed repeats).

Safety / quality features
    --max-run-time   stop the sweep once the single-process run is predicted
                     to take longer than this (the 1-process run is the
                     slowest, so this keeps the whole study bounded).
    --time-limit     overall wall-clock cap for the whole study (seconds).
    --config-budget  repeats are reduced automatically for slow runs, so
                     small N gets many repeats and huge N only a few.
    Results are written after every configuration, so an interrupted study
    keeps everything measured so far.
    BLAS/OpenMP threads are pinned to 1 so processes never oversubscribe.
    Per configuration it also records the allreduce latency (network cost),
    Pi temperature and throttling flags (vcgencmd), and checks that all
    process counts give the same answer.

Output files (prefix chosen with --out)
    <prefix>_raw.csv      one row per run: N, procs, trial, time, result, ...
    <prefix>_summary.csv  one row per (N, procs): mean/std/median/min/max,
                          speedup, efficiency, Karp-Flatt, latency, ...
    <prefix>_meta.json    arguments, hosts, library versions
    <prefix>_report.txt   crossover N, saturation point, Amdahl fit
    <prefix>.png          plots (if matplotlib is installed)
"""
import os

# one thread per process: with MPI doing the parallelism, extra numpy/BLAS threads would only fight over the same 4 cores per Pi
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np
from mpi4py import MPI

import analyze_scaling
from mpi_benchmark import get_workload
from mpi_integrate import INTEGRANDS

RAW_FIELDS = ["N", "procs", "nodes", "trial", "warmup", "time_s",
              "result", "error", "result_ok"]
SUMMARY_FIELDS = ["N", "procs", "nodes", "n_per_proc", "repeats",
                  "mean_s", "std_s", "median_s", "min_s", "max_s",
                  "speedup", "speedup_best", "efficiency", "karp_flatt",
                  "throughput_per_s", "allreduce_latency_s", "latency_frac",
                  "max_temp_c", "throttle_flags",
                  "result", "error", "result_ok"]


# ---------------------------------------------------------------- helpers
def parse_args():
    p = argparse.ArgumentParser(
        description="MPI scaling study (see the file docstring).")
    p.add_argument("algorithm", help="sieve | pi | integrate[:pi|sin|gauss|crazy]")
    p.add_argument("max_n", type=lambda s: int(float(s)),
                   help="final (largest) problem size, e.g. 1e9")
    p.add_argument("--min-n", type=lambda s: int(float(s)), default=1000,
                   help="smallest problem size (default 1000)")
    p.add_argument("--points", type=int, default=15,
                   help="number of N values, geometrically spaced (default 15)")
    p.add_argument("--repeats", type=int, default=3,
                   help="max timed repeats per configuration (default 3)")
    p.add_argument("--min-repeats", type=int, default=2,
                   help="min timed repeats even for slow runs (default 2)")
    p.add_argument("--config-budget", type=float, default=30.0,
                   help="target seconds of timed runs per configuration; "
                        "limits the repeats for slow runs (default 30)")
    p.add_argument("--counts", default=None,
                   help="comma-separated process counts (default: powers of "
                        "two, every full node, and the total)")
    p.add_argument("--cores-per-node", type=int, default=4,
                   help="cores per Pi, used for the default counts (default 4)")
    p.add_argument("--max-run-time", type=float, default=300.0,
                   help="stop when the baseline run at the next N is predicted "
                        "to exceed this many seconds (default 300)")
    p.add_argument("--time-limit", type=float, default=0.0,
                   help="overall wall-clock limit in seconds (default: none)")
    p.add_argument("--out", default=None,
                   help="output prefix (default scaling_<algorithm>_<time>)")
    return p.parse_args()


def make_sizes(min_n, max_n, points):
    if points <= 1 or min_n >= max_n:
        return [max_n]
    sizes = np.unique(np.rint(np.geomspace(min_n, max_n, points)).astype(np.int64))
    return [int(s) for s in sizes]


def make_counts(arg, world, cores_per_node):
    if arg:
        counts = {int(c) for c in arg.split(",")}
    else:
        counts, k = {world}, 1
        while k < world:
            counts.add(k)
            k *= 2
        counts.update(range(cores_per_node, world + 1, cores_per_node))
    return sorted(k for k in counts if 1 <= k <= world)


def exact_value(algorithm):
    if algorithm == "pi":
        return math.pi
    if algorithm.split(":")[0] == "integrate":
        return INTEGRANDS[algorithm.partition(":")[2] or "pi"][3]
    return None  # sieve: compared against the baseline run instead


def result_ok(algorithm, result, reference):
    """1/0 for deterministic algorithms, None where runs legitimately differ."""
    if reference is None or result is None:
        return None
    if algorithm == "sieve":
        return int(result == reference)
    if algorithm.startswith("integrate"):
        return int(math.isclose(result, reference, rel_tol=1e-9))
    return None  # Monte Carlo pi: every process count draws different samples


def pi_health():
    """(temperature in C, throttle bit-flags) of this node; (nan, 0) if no vcgencmd."""
    temp, flags = float("nan"), 0
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True,
                             text=True, timeout=2).stdout
        temp = float(out.split("=")[1].split("'")[0])
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=2).stdout
        flags = int(out.split("=")[1], 16)
    except Exception:
        pass
    return temp, flags


def allreduce_latency(sub, reps=200):
    """Seconds per small allreduce on `sub`: the fixed communication cost."""
    sub.Barrier()
    t0 = MPI.Wtime()
    for _ in range(reps):
        sub.allreduce(1.0, op=MPI.SUM)
    return sub.allreduce((MPI.Wtime() - t0) / reps, op=MPI.MAX)


def timed_run(comm, sub, work, n, trial):
    """One timed run; the time is the slowest process (None outside `sub`)."""
    comm.Barrier()                      # everyone starts together
    if sub == MPI.COMM_NULL:
        return None, None
    t0 = MPI.Wtime()
    result = work(sub, n, trial)
    t = sub.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    return t, result


def blank(v):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else v


# ------------------------------------------------------------------- main
def main():
    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    args = parse_args()

    work = get_workload(args.algorithm)
    if work is None:
        if rank == 0:
            print("algorithm must be 'sieve', 'pi' or "
                  f"'integrate[:{'|'.join(INTEGRANDS)}]'")
        return

    counts = make_counts(args.counts, world, args.cores_per_node)
    if not counts:
        if rank == 0:
            print(f"no usable process counts (mpirun -np gave {world})")
        return
    # every process needs a non-empty block (the sieve breaks on empty ones)
    min_n = max(args.min_n, 4 * counts[-1])
    sizes = make_sizes(min_n, max(args.max_n, min_n), args.points)

    names = comm.allgather(MPI.Get_processor_name())
    stamp = comm.bcast(datetime.now().strftime("%Y%m%d_%H%M%S") if rank == 0 else None)
    prefix = args.out or f"scaling_{args.algorithm.replace(':', '-')}_{stamp}"
    exact = exact_value(args.algorithm)

    raw_f = summary_f = raw_w = summary_w = None
    summary_rows = []
    if rank == 0:
        raw_f = open(f"{prefix}_raw.csv", "w", newline="")
        summary_f = open(f"{prefix}_summary.csv", "w", newline="")
        raw_w = csv.DictWriter(raw_f, RAW_FIELDS)
        summary_w = csv.DictWriter(summary_f, SUMMARY_FIELDS)
        raw_w.writeheader()
        summary_w.writeheader()
        with open(f"{prefix}_meta.json", "w") as f:
            json.dump({
                "started": datetime.now().isoformat(timespec="seconds"),
                "args": vars(args), "sizes": sizes, "counts": counts,
                "world_size": world, "processes_per_host": Counter(names),
                "rank_to_host": names,
                "mpi_library": MPI.Get_library_version().strip().splitlines()[0],
                "python": platform.python_version(), "numpy": np.__version__,
                "machine": platform.machine(),
            }, f, indent=2)
        print(f"{args.algorithm}: {len(sizes)} sizes from {sizes[0]:,} to "
              f"{sizes[-1]:,}, process counts {counts}")
        print(f"hosts: {dict(Counter(names))}; writing {prefix}_*.csv", flush=True)

    latency_cache = {}
    prev_base = None                    # (N, baseline mean time) on rank 0
    t_start = time.time()
    stop_reason = None

    try:
        for n in sizes:
            # ---- stop decisions are made by rank 0 so everyone agrees
            stop = None
            if rank == 0:
                if args.time_limit and time.time() - t_start > args.time_limit:
                    stop = "overall --time-limit reached"
                elif prev_base:
                    pred = prev_base[1] * n / prev_base[0]
                    if pred > args.max_run_time:
                        stop = (f"baseline run at N={n:,} predicted to take "
                                f"{pred:.0f}s > --max-run-time")
            stop = comm.bcast(stop, root=0)
            if stop:
                stop_reason = stop
                break

            reference = base_mean = base_min = None
            base_k = counts[0]

            for k in counts:
                sub = comm.Split(0 if rank < k else MPI.UNDEFINED, rank)
                nodes = len(set(names[:k]))

                if k not in latency_cache:
                    lat = allreduce_latency(sub) if sub != MPI.COMM_NULL else None
                    latency_cache[k] = comm.bcast(lat, root=0)

                # trial 0 = warm-up (recorded, but excluded from statistics)
                t, res = timed_run(comm, sub, work, n, 0)
                t_warm = comm.bcast(t, root=0)
                reps = max(args.min_repeats,
                           min(args.repeats, int(args.config_budget // max(t_warm, 1e-9))))
                trials = [(0, t, res)]
                for trial in range(1, reps + 1):
                    t, res = timed_run(comm, sub, work, n, trial)
                    trials.append((trial, t, res))
                if sub != MPI.COMM_NULL:
                    sub.Free()

                health = comm.gather(pi_health(), root=0)

                if rank != 0:
                    continue

                # ---------------- bookkeeping on rank 0 only
                if reference is None:
                    reference = trials[1][2]
                timed = [x for x in trials if x[0] > 0]
                times = [x[1] for x in timed]
                for trial, t, res in trials:
                    raw_w.writerow({
                        "N": n, "procs": k, "nodes": nodes, "trial": trial,
                        "warmup": int(trial == 0), "time_s": t, "result": res,
                        "error": blank(None if exact is None else abs(res - exact)),
                        "result_ok": blank(result_ok(args.algorithm, res, reference)),
                    })
                mean = statistics.mean(times)
                if k == base_k:
                    base_mean, base_min = mean, min(times)
                speedup = base_k * base_mean / mean
                temps = [h[0] for h in health[:k] if not math.isnan(h[0])]
                flags = 0
                for h in health[:k]:
                    flags |= h[1]
                results = [x[2] for x in timed]
                avg_result = statistics.mean(results)
                oks = [result_ok(args.algorithm, r, reference) for r in results]
                row = {
                    "N": n, "procs": k, "nodes": nodes,
                    "n_per_proc": n / k, "repeats": len(times),
                    "mean_s": mean,
                    "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
                    "median_s": statistics.median(times),
                    "min_s": min(times), "max_s": max(times),
                    "speedup": speedup,
                    "speedup_best": base_k * base_min / min(times),
                    "efficiency": speedup / k,
                    "karp_flatt": ((1 / speedup - 1 / k) / (1 - 1 / k)
                                   if k > 1 and speedup > 0 else None),
                    "throughput_per_s": n / mean,
                    "allreduce_latency_s": latency_cache[k],
                    "latency_frac": latency_cache[k] / mean,
                    "max_temp_c": max(temps) if temps else None,
                    "throttle_flags": hex(flags) if temps else "",
                    "result": avg_result,
                    "error": None if exact is None else abs(avg_result - exact),
                    "result_ok": (None if None in oks else int(all(oks))),
                }
                summary_rows.append(row)
                summary_w.writerow({k_: blank(v) for k_, v in row.items()})
                raw_f.flush()
                summary_f.flush()

                warn = ""
                if row["result_ok"] == 0:
                    warn += "  !! RESULT MISMATCH"
                if flags & 0xF:
                    warn += "  !! Pi throttling NOW"
                print(f"  N={n:>15,} k={k:>3} nodes={nodes} reps={len(times):>2} "
                      f"mean={mean:9.4f}s speedup={speedup:6.2f}x "
                      f"eff={speedup / k:5.0%}{warn}", flush=True)

            if rank == 0:
                prev_base = (n, base_mean)
    finally:
        if rank == 0:
            raw_f.close()
            summary_f.close()

    # ---------------------------------------------------------- final report
    if rank == 0:
        if stop_reason:
            print(f"\nStopped early: {stop_reason}")
        if not summary_rows:
            return
        text = analyze_scaling.report(summary_rows)
        print("\n" + text)
        with open(f"{prefix}_report.txt", "w") as f:
            f.write(text + "\n")
        try:
            analyze_scaling.plot(summary_rows, f"{prefix}.png",
                                 title=f"{args.algorithm}  (hosts: {dict(Counter(names))})")
            print(f"\nSaved {prefix}.png")
        except ImportError:
            print("\nmatplotlib not installed: skipped the PNG "
                  f"(run analyze_scaling.py on {prefix}_summary.csv elsewhere)")
        print(f"Saved {prefix}_raw.csv, {prefix}_summary.csv, "
              f"{prefix}_meta.json, {prefix}_report.txt")


if __name__ == "__main__":
    main()