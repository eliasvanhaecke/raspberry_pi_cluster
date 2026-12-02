#!/usr/bin/env python3
"""
Parallel Sieve of Eratosthenes using mpi4py (segmented sieve).

Usage:
    mpirun -np 16 --hostfile hosts python3 mpi_sieve.py 100000000

Approach:
  1. Every rank sieves [2,sqrt(N)] itself to get the "base primes".
     This is tiny (sqrt(N) numbers), so repeating it is cheaper than
     communicating it.
  2. The range [2,N] is split into contiguous blocks, one per rank.
  3. Each rank crosses off multiples of the base primes inside its own block.
  4. Results are combined with reduce (count, largest prime).

Timing: every rank measures how long it spends in three phases
  serial   step 1. Every rank repeats it, so it never gets faster with more
           processes: this is the serial part in Amdahl's law.
  compute  steps 2-3, sieving its own block. Shrinks as processes are added.
  comm     step 4, time inside the MPI reduce calls: the message passing
           itself plus waiting for slower ranks to arrive.
Rank 0 then splits the wall time into work, load imbalance and MPI overhead
(see overhead_breakdown()). mpi_integrate.py, mpi_benchmark.py and
mpi_scaling_study.py use the same breakdown.
"""
import math
import sys
import numpy as np
from mpi4py import MPI


def simple_sieve(limit: int):
    if limit < 2:
        return np.array([], dtype=np.int64)
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i::i] = False # Skip multiples k*i of i where k < i, because they are sieved in previous iterations
    return np.nonzero(sieve)[0].astype(np.int64)


def block_range(n_total: int, size: int, rank: int, offset: int):
    # Split n_total numbers evenly
    chunk, rem = divmod(n_total, size)
    low = offset + rank * chunk + min(rank, rem)
    high = low + chunk + (1 if rank < rem else 0) - 1
    return low, high


def block_sieve(low: int, high: int, base_primes: np.array):
    primes = np.array([], dtype=np.int64)   # empty block: nothing found
    local_count = 0
    local_max = 0
    if high >= low:
        segment = np.ones(high - low + 1, dtype=bool)
        for p in base_primes:
            p = int(p)
            if p * p > high:
                break
            # first multiple of p in the block, but never p itself
            start = max(p * p, ((low + p - 1) // p) * p) # any lower multiples of p were already covered
            segment[start - low::p] = False
        primes = np.nonzero(segment)[0] + low
        local_count = int(primes.size)
        if local_count:
            local_max = int(primes[-1])
    return primes, local_count, local_max


def parallel_sieve(comm, N: int):
    """Count the primes up to N with the processes in `comm`.

    Returns (count, largest, low, high, local_count, timings).
    count and largest are only meaningful on rank 0. timings holds this
    rank's seconds per phase: {"serial", "compute", "comm"}.
    Used by main() and by mpi_benchmark.py / mpi_scaling_study.py.
    """
    rank, size = comm.Get_rank(), comm.Get_size()

    t0 = MPI.Wtime()
    # Step 1: base primes, computed redundantly on every rank
    base_primes = simple_sieve(math.isqrt(N))
    t1 = MPI.Wtime()

    # Steps 2-3: this rank's block of [2, N], then sieve it
    low, high = block_range(N - 1, size, rank, 2)
    _, local_count, local_max = block_sieve(low, high, base_primes)
    t2 = MPI.Wtime()

    # Step 4: combine on rank 0 (the only MPI communication)
    count = comm.reduce(local_count, op=MPI.SUM, root=0)
    largest = comm.reduce(local_max, op=MPI.MAX, root=0)
    t3 = MPI.Wtime()

    timings = {"serial": t1 - t0, "compute": t2 - t1, "comm": t3 - t2}
    return count, largest, low, high, local_count, timings


# ------------------------------------------------- overhead bookkeeping
def overhead_breakdown(phases, wall):
    """Split the wall time of one parallel run into where it went.

    phases  list with every rank's timings dict {"serial", "compute", "comm"}
    wall    run time of the slowest rank (seconds)

    work = serial + compute of one rank, i.e. everything except MPI.
    The run cannot end before the rank with the most work ends, so

        mpi_overhead = wall - max(work)

    is the time that MPI message passing added on top: message latency of the
    reduce, mpi4py call overhead, and ranks not starting at exactly the same
    moment. Waiting for a slow rank is not counted in it; that is reported
    separately as load imbalance:

        imbalance = max(work) - mean(work)

    serial_s and compute_s come from the rank with the most work, so
    serial_s + compute_s + mpi_overhead_s = wall.
    comm_s is the longest time any rank spent inside the MPI calls (this one
    does include waiting for slower ranks).
    """
    work = [p["serial"] + p["compute"] for p in phases]
    slowest = max(range(len(work)), key=work.__getitem__)
    w_max = work[slowest]
    return {
        "serial_s": phases[slowest]["serial"],
        "compute_s": phases[slowest]["compute"],
        "work_s": w_max,
        "imbalance_s": w_max - sum(work) / len(work),
        "comm_s": max(p["comm"] for p in phases),
        "mpi_overhead_s": wall - w_max,
    }


def format_breakdown(bd, wall):
    """Text block for overhead_breakdown() output (used by the main()s)."""
    def pct(x):
        return f"{100 * x / wall:6.2f}%" if wall > 0 else ""
    return "\n".join([
        f"Wall time (slowest rank):        {wall:10.4f} s",
        f"  = serial work (every rank):    {bd['serial_s']:10.4f} s {pct(bd['serial_s'])}",
        f"  + parallel compute:            {bd['compute_s']:10.4f} s {pct(bd['compute_s'])}",
        f"  + MPI overhead:                {bd['mpi_overhead_s'] * 1e3:10.3f} ms {pct(bd['mpi_overhead_s'])}",
        f"Load imbalance (slowest - mean work): "
        f"{bd['imbalance_s'] * 1e3:.3f} ms {pct(bd['imbalance_s'])}",
    ])


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10_000_000
    if N < 2:
        if rank == 0:
            print("N must be at least 2")
        return

    comm.Barrier()
    t_start = MPI.Wtime()

    total_count, largest, low, high, local_count, timings = parallel_sieve(comm, N)

    t_local = MPI.Wtime() - t_start
    wall = comm.allreduce(t_local, op=MPI.MAX)

    # Send each rank's stats to rank 0 so all output is printed in one place,
    # in rank order (printing from every rank gives interleaved/late output)
    stats = (rank, MPI.Get_processor_name(), low, high, local_count, timings)
    all_stats = comm.gather(stats, root=0)

    if rank == 0:
        all_stats.sort(key=lambda s: s[0])
        print(f"\n{'rank':>4}  {'node':<16} {'block':<25} {'primes':>10}  "
              f"{'serial':>8} {'compute':>8} {'comm':>10}")
        for r, node, lo, hi, cnt, t in all_stats:
            block = f"[{lo}, {hi}]"
            print(f"{r:>4}  {node:<16} {block:<25} {cnt:>10}  "
                  f"{t['serial']:>7.3f}s {t['compute']:>7.3f}s "
                  f"{t['comm'] * 1e3:>8.2f}ms")
        print(f"\nPrimes up to {N}: {total_count}")
        print(f"Largest prime found: {largest}")
        print(f"Processes: {size}\n")
        print(format_breakdown(overhead_breakdown([s[5] for s in all_stats], wall), wall))


if __name__ == "__main__":
    main()
