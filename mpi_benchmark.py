#!/usr/bin/env python3
"""
Benchmark: average completion time vs number of processes / Pis.

Launch ONE mpirun using every core in the cluster; the script then times
the same job on growing subsets of those processes (using sub-communicators):

    mpirun -np 16 --hostfile hosts --bind-to core python3 mpi_benchmark.py sieve 50000000 10
    mpirun -np 16 --hostfile hosts --bind-to core python3 mpi_benchmark.py integrate 100000000 10
    mpirun -np 16 --hostfile hosts --bind-to core python3 mpi_benchmark.py integrate:gauss 100000000 10
    mpirun -np 16 --hostfile hosts --bind-to core python3 mpi_benchmark.py integrate:crazy 100000000 1

Arguments (all optional):
    workload   "sieve" (default) or "integrate[:pi|sin|gauss|crazy]"
               (Simpson integration, mpi_integrate.py)
    size       sieve: N, the upper limit. integrate: number of Simpson sub-intervals.
    repeats    timed repetitions per process count (default 10)
    counts     comma-separated process counts, e.g. 1,2,4,8,12,16
               (default: powers of two, every full Pi, and -np itself)

With 4 slots per Pi and the head node listed first in the hostfile,
ranks 0-3 live on the head, 4-7 on node1, 8-11 on node2, 12-15 on node3, so
4 processes = 1 Pi, 8 = 2 Pis, 12 = 3 Pis, 16 = 4 Pis. The "nodes" column in
the output shows the real placement.

The total amount of work is the SAME for every process count (strong
scaling), so the time should fall as processes are added.

Per process count it reports, besides time/speedup/efficiency:
  Karp-Flatt e    serial fraction calculated back from the measured speedup:
                  e = (1/S - 1/k) / (1 - 1/k). Amdahl's f, measured at one k.
  Amdahl S        speedup Amdahl's law predicts with the f fitted over all
                  process counts: S = 1 / (f + (1 - f) / k)
  serial %        replicated serial work (sieve base primes) / wall time
  imbal %         load imbalance (slowest - mean work) / wall time
  MPI ovh         time MPI message passing added on top of the work
                  (see overhead_breakdown() in mpi_sieve.py), in ms and %
Results are also written to benchmark_results.csv for graphing.
"""
import os

# One thread per process. See mpi_scaling_study.py for why. This must run
# before numpy is imported (numpy reads these variables only once, at import).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import math
import statistics
import sys

from mpi4py import MPI

import analyze_scaling as an
from mpi_sieve import parallel_sieve, overhead_breakdown
from mpi_integrate import INTEGRANDS, parallel_integrate

# overhead_breakdown() fields that are averaged over the timed runs
BREAKDOWN_KEYS = ("serial_s", "compute_s", "imbalance_s", "comm_s",
                  "mpi_overhead_s")


# ----- workloads: work(comm, n, trial) -> (result on rank 0, timings) -----
def run_sieve(comm, N, trial):
    """Count primes up to N using the processes in `comm`."""
    count, _largest, _lo, _hi, _cnt, timings = parallel_sieve(comm, N)
    return count, timings


def make_integrate(name):
    """Build a workload function for integrand `name` (see mpi_integrate.py)."""
    def run_integrate(comm, n, trial):
        value, _, _, timings = parallel_integrate(comm, name, n)
        return value, timings        # value only meaningful on rank 0
    return run_integrate


def get_workload(name):
    """'sieve' or 'integrate[:<integrand>]' -> workload function (None if unknown)."""
    if name == "sieve":
        return run_sieve
    if name.split(":")[0] == "integrate":
        integrand = name.partition(":")[2] or "pi"
        return make_integrate(integrand) if integrand in INTEGRANDS else None
    return None


def timed_run(comm, sub, work, n, trial):
    """One run of `work` on the sub-communicator `sub`.

    Every rank of `comm` must call this (it starts with a barrier so all
    processes start together). Returns (wall, result, breakdown):
      wall       time of the slowest process in `sub` (None outside `sub`)
      result     the workload's answer (rank 0 only)
      breakdown  overhead_breakdown() dict (rank 0 only)
    The per-rank timings are collected AFTER the clock stops, so collecting
    them does not count as MPI overhead.
    """
    comm.Barrier()
    if sub == MPI.COMM_NULL:
        return None, None, None
    t0 = MPI.Wtime()
    result, timings = work(sub, n, trial)
    wall = sub.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    phases = sub.gather(timings, root=0)
    if sub.Get_rank() != 0:
        return wall, None, None
    return wall, result, overhead_breakdown(phases, wall)


# ----- main -----
def default_counts(world, cores_per_node=4):
    counts, k = {world}, 1
    while k < world:
        counts.add(k)
        k *= 2
    counts.update(range(cores_per_node, world + 1, cores_per_node))
    return sorted(counts)


def _f(v, fmt, none="-"):
    return none if v is None else format(v, fmt)


def main():
    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()

    # parse command line arguments
    workload = sys.argv[1] if len(sys.argv) > 1 else "sieve"
    size_arg = int(float(sys.argv[2])) if len(sys.argv) > 2 else 20_000_000
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    if len(sys.argv) > 4:
        counts = [int(c) for c in sys.argv[4].split(",")]
    else:
        counts = default_counts(world)
    counts = [k for k in counts if 1 <= k <= world]

    work = get_workload(workload)
    if work is None:
        if rank == 0:
            print("workload must be 'sieve' or "
                  f"'integrate[:{'|'.join(INTEGRANDS)}]'")
        return

    names = comm.allgather(MPI.Get_processor_name())
    results = []          # one dict per process count
    reference = None      # first answer, used to check later ones

    for k in counts:
        color = 0 if rank < k else MPI.UNDEFINED
        sub = comm.Split(color, rank)
        times, breakdowns = [], []

        # trial 0 is a warm-up and is thrown away
        for trial in range(reps + 1):
            t, result, bd = timed_run(comm, sub, work, size_arg, trial)
            if rank != 0:
                continue
            if trial > 0:
                times.append(t)
                breakdowns.append(bd)
            if reference is None:
                reference = result
            elif workload == "sieve" and result != reference:
                print(f"WARNING: wrong count with {k} processes: "
                      f"{result} != {reference}")
            # float sums differ slightly with the summation order
            elif (workload.startswith("integrate")
                  and not math.isclose(result, reference, rel_tol=1e-9)):
                print(f"WARNING: different integral with {k} "
                      f"processes: {result} != {reference}")

        if sub != MPI.COMM_NULL:
            sub.Free()

        if rank == 0:
            row = {"procs": k, "nodes": len(set(names[:k])),
                   "mean_s": statistics.mean(times),
                   "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
                   "best_s": min(times)}
            for key in BREAKDOWN_KEYS:
                row[key] = statistics.mean(b[key] for b in breakdowns)
            results.append(row)
            print(f"  finished {k} process(es): mean {row['mean_s']:.3f}s, "
                  f"MPI overhead {row['mpi_overhead_s'] * 1e3:.2f} ms", flush=True)

    if rank != 0:
        return

    # ----- derived metrics (rank 0) -----
    base = results[0]
    base_k, base_t = base["procs"], base["mean_s"]
    for r in results:
        k = r["procs"]
        r["speedup"] = base_k * base_t / r["mean_s"]
        r["efficiency"] = r["speedup"] / k
        r["karp_flatt"] = an.karp_flatt(r["speedup"], k)
        r["serial_frac"] = r["serial_s"] / r["mean_s"]
        r["imbalance_frac"] = r["imbalance_s"] / r["mean_s"]
        r["mpi_overhead_frac"] = r["mpi_overhead_s"] / r["mean_s"]

    # Amdahl: f fitted over every process count, and f measured directly
    # (the serial phase's share of the 1-process run)
    f_fit = an.amdahl_fit([(r["procs"], r["speedup"]) for r in results])
    f_meas = base["serial_frac"] if base_k == 1 else None
    for r in results:
        r["amdahl_f_fit"] = f_fit
        r["amdahl_speedup_fit"] = an.amdahl_speedup(f_fit, r["procs"])
        r["serial_frac_measured"] = f_meas
        r["amdahl_speedup_measured"] = an.amdahl_speedup(f_meas, r["procs"])

    print(f"\nWorkload: {workload}, size {size_arg}, "
          f"{reps} timed runs per row (+1 warm-up)")
    if workload == "sieve":
        print(f"Primes found (checked identical for every row): {reference}")
    if workload.startswith("integrate"):
        print(f"Integral (consistent for every row): {reference:.12f}")

    print(f"\n{'procs':>5} {'nodes':>5} {'mean(s)':>9} {'std(s)':>8} "
          f"{'speedup':>8} {'eff':>5} {'Amdahl S':>9} {'Karp-Flatt':>10} "
          f"{'serial%':>8} {'imbal%':>7} {'MPI ovh(ms)':>11} {'ovh%':>6}")
    for r in results:
        print(f"{r['procs']:>5} {r['nodes']:>5} {r['mean_s']:>9.3f} "
              f"{r['std_s']:>8.3f} {r['speedup']:>7.2f}x {r['efficiency']:>5.0%} "
              f"{_f(r['amdahl_speedup_fit'], '8.2f'):>8}x "
              f"{_f(r['karp_flatt'], '10.4f'):>10} "
              f"{r['serial_frac']:>8.2%} {r['imbalance_frac']:>7.2%} "
              f"{r['mpi_overhead_s'] * 1e3:>11.3f} {r['mpi_overhead_frac']:>6.2%}")

    print()
    if f_fit is not None:
        limit = "unbounded" if f_fit < 1e-6 else f"{1 / f_fit:.1f}x"
        print(f"Amdahl fit over all counts: f = {f_fit:.5f} "
              f"-> maximum speedup {limit}, however many processes you add")
    if f_meas is not None:
        limit = "unbounded" if f_meas < 1e-6 else f"{1 / f_meas:.1f}x"
        print(f"Measured serial fraction (serial phase / 1-process time): "
              f"f = {f_meas:.5f} -> limit {limit}")
        print("  If the fitted f is clearly larger than the measured f, the "
              "difference is MPI overhead + load imbalance, not serial code.")

    fields = ["procs", "nodes", "mean_s", "std_s", "best_s", "speedup",
              "efficiency", "karp_flatt", "amdahl_f_fit", "amdahl_speedup_fit",
              "serial_frac_measured", "amdahl_speedup_measured",
              "serial_s", "compute_s", "imbalance_s", "comm_s",
              "mpi_overhead_s", "serial_frac", "imbalance_frac",
              "mpi_overhead_frac"]
    with open("benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({k_: ("" if v is None else v) for k_, v in r.items()})
    print("\nSaved benchmark_results.csv")


if __name__ == "__main__":
    main()