#!/usr/bin/env python3
"""
Analyse and plot the summary CSV written by mpi_scaling_study.py.

    python3 analyze_scaling.py scaling_sieve_20261202_101500_summary.csv

Needs only the standard library for the text report; the PNGs need
matplotlib (run it on your laptop if the Pis don't have it).
Each graph is saved separately in the folder <prefix>_plots/ (see PLOT_NAMES).

Terms used in the report
  speedup     S(k) = T(baseline) / T(k)         (baseline = 1 process)
  efficiency  E(k) = S(k) / k                   (100% = perfect scaling)
  marginal    dS/dk between two consecutive process counts. 1.0 means every
              extra process still adds a full process worth of speed, 0 means
              extra processes add nothing, negative means it got slower.
  k_sat       the last process count before the marginal gain drops below 0.5,
              i.e. where adding more processes stops paying off.
  f (Amdahl)  "serial + overhead" fraction, fitted over all k at one N from
                  S(k) = 1 / (f + (1 - f) / k)
              S can never exceed 1/f however many processes you add. f includes
              communication and imbalance, not just code that is truly serial.
  f measured  the serial phase (work every rank repeats, e.g. the sieve's base
              primes) divided by the 1-process time. This is the "pure" Amdahl
              serial fraction, without any overhead.
  Karp-Flatt  e(k) = (1/S - 1/k) / (1 - 1/k): Amdahl's f solved from ONE
              measured speedup. Constant e = truly serial code; e growing with
              k = overhead that grows with the number of processes.
  MPI overhead  wall time minus the work of the busiest rank: the time the
              message passing added (see overhead_breakdown() in mpi_sieve.py).
  imbalance   work of the busiest rank minus the average work.
"""
import csv
import math
import os
import sys

MARGINAL_LIMIT = 0.5


# ------------------------------------------------------------------ loading
def _num(v):
    if v is None or v == "":
        return None
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


def load_summary(path):
    with open(path, newline="") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def group(rows):
    """{N: {procs: row}}"""
    by_n = {}
    for r in rows:
        by_n.setdefault(r["N"], {})[r["procs"]] = r
    return by_n


# ----------------------------------------------------------------- analysis
def karp_flatt(s, k):
    """Experimentally determined serial fraction from one speedup S at k procs."""
    if k <= 1 or not s or s <= 0:
        return None
    return (1 / s - 1 / k) / (1 - 1 / k)


def amdahl_speedup(f, k):
    """Speedup Amdahl's law predicts at k processes for serial fraction f."""
    if f is None:
        return None
    return 1 / (f + (1 - f) / k)


def amdahl_fit(points):
    """Least-squares serial fraction from [(k, speedup), ...] (k > 1 only)."""
    num = den = 0.0
    for k, s in points:
        if k > 1 and s and s > 0:
            x, y = 1 - 1 / k, 1 / s - 1 / k
            num += x * y
            den += x * x
    return None if den == 0 else min(1.0, max(0.0, num / den))


def marginal_gains(points):
    """[(k, dS/dk vs previous count)] for sorted [(k, speedup), ...]."""
    return [(k1, (s1 - s0) / (k1 - k0))
            for (k0, s0), (k1, s1) in zip(points, points[1:])]


def saturation_k(points):
    """Last count before the marginal gain falls below MARGINAL_LIMIT."""
    for (k0, _), (k1, g) in zip(points, marginal_gains(points)):
        if g < MARGINAL_LIMIT:
            return k0
    return None  # still scaling at the largest count tested


def threshold_n(by_n, ns, k, field, thr):
    """Smallest N from which row[field] >= thr holds for every larger N."""
    found = None
    for n in reversed(ns):
        r = by_n[n].get(k)
        if r is None:
            continue
        if r[field] is not None and r[field] >= thr:
            found = n
        else:
            break
    return found


def _fmt_n(n, never="never"):
    return never if n is None else f"{n:,}"


def _fmt(v, fmt, none="-"):
    return none if v is None else format(v, fmt)


def _limit(f):
    if f is None:
        return "-"
    return "unbounded" if f < 1e-6 else f"{1 / f:.1f}x"


def report(rows):
    by_n = group(rows)
    ns = sorted(by_n)
    ks = sorted({r["procs"] for r in rows})
    nodes = {r["procs"]: r["nodes"] for r in rows}
    has_ovh = any(r.get("mpi_overhead_s") is not None for r in rows)
    out = []
    add = out.append

    add(f"N from {ns[0]:,} to {ns[-1]:,} ({len(ns)} sizes), "
        f"process counts {ks}")

    # 1. where does parallelisation start to pay off?
    add("\n=== 1. When does MPI start to pay off? "
        "(smallest N from which the condition holds for all larger N) ===")
    add(f"{'procs':>5} {'nodes':>5} {'speedup > 1':>16} "
        f"{'efficiency >= 50%':>20} {'efficiency >= 80%':>20}")
    for k in ks:
        if k == ks[0]:
            continue
        add(f"{k:>5} {nodes[k]:>5} "
            f"{_fmt_n(threshold_n(by_n, ns, k, 'speedup', 1.0)):>16} "
            f"{_fmt_n(threshold_n(by_n, ns, k, 'efficiency', 0.5)):>20} "
            f"{_fmt_n(threshold_n(by_n, ns, k, 'efficiency', 0.8)):>20}")

    # 2. per N: best count, Amdahl fit, saturation
    add("\n=== 2. Per problem size (Amdahl) ===")
    add(f"{'N':>16} {'best k':>6} {'best t(s)':>10} {'speedup':>8} "
        f"{'eff':>5} {'f fitted':>9} {'max S':>10} {'f measured':>11} "
        f"{'max S':>10} {'k_sat':>6}")
    for n in ns:
        row = by_n[n]
        pts = sorted((k, r["speedup"]) for k, r in row.items()
                     if r["speedup"] is not None)
        best = min(row.values(), key=lambda r: r["mean_s"])
        f = amdahl_fit(pts)
        f_meas = row[min(row)].get("serial_frac_measured")
        ksat = saturation_k(pts)
        add(f"{n:>16,} {best['procs']:>6} {best['mean_s']:>10.4f} "
            f"{best['speedup']:>7.2f}x {best['efficiency']:>5.0%} "
            f"{_fmt(f, '.5f'):>9} {_limit(f):>10} "
            f"{_fmt(f_meas, '.5f'):>11} {_limit(f_meas):>10} "
            f"{('>=' + str(pts[-1][0])) if ksat is None else ksat:>6}")
    add("f fitted includes MPI overhead and imbalance; f measured is only the "
        "work every rank repeats. The gap between them is the cost of "
        "parallelising.")

    # 3. detail at the largest N
    n = ns[-1]
    row = by_n[n]
    pts = sorted((k, r["speedup"]) for k, r in row.items())
    f = amdahl_fit(pts)
    add(f"\n=== 3. Scaling at the largest N = {n:,} "
        f"(Amdahl f = {_fmt(f, '.5f')}) ===")
    add(f"{'procs':>5} {'nodes':>5} {'mean(s)':>10} {'speedup':>8} "
        f"{'Amdahl S':>9} {'eff':>5} {'marginal':>9} {'Karp-Flatt':>11} "
        f"{'MPI ovh(ms)':>12} {'ovh%':>6} {'imbal%':>7} {'latency(us)':>12}")
    marg = dict(marginal_gains(pts))
    for k in sorted(row):
        r = row[k]
        kf = _fmt(r["karp_flatt"], ".4f")
        mg = "-" if k not in marg else f"{marg[k]:.2f}"
        lat = ("-" if r["allreduce_latency_s"] is None
               else f"{r['allreduce_latency_s'] * 1e6:.0f}")
        ovh = r.get("mpi_overhead_s")
        add(f"{k:>5} {r['nodes']:>5} {r['mean_s']:>10.4f} "
            f"{r['speedup']:>7.2f}x {_fmt(amdahl_speedup(f, k), '8.2f'):>8}x "
            f"{r['efficiency']:>5.0%} "
            f"{mg:>9} {kf:>11} "
            f"{_fmt(None if ovh is None else ovh * 1e3, '.3f'):>12} "
            f"{_fmt(r.get('mpi_overhead_frac'), '.2%'):>6} "
            f"{_fmt(r.get('imbalance_frac'), '.2%'):>7} {lat:>12}")
    ksat = saturation_k(pts)
    if ksat is None:
        add(f"-> still scaling at {pts[-1][0]} processes "
            f"(marginal gain >= {MARGINAL_LIMIT}): more nodes should still help.")
    else:
        add(f"-> adding processes beyond {ksat} gives less than "
            f"{MARGINAL_LIMIT} of a process worth of speedup each.")
    slower = [k for k, g in marg.items() if g < 0]
    if slower:
        add(f"-> going to {slower} processes made it SLOWER than the previous count.")
    add("\nHow to read this: a Karp-Flatt value that grows with k means "
        "overhead (communication/imbalance) rather than inherently serial code; "
        "if it jumps when 'nodes' goes up, the network is the limit.")

    # 4. MPI message-passing overhead over all N
    if has_ovh:
        add("\n=== 4. MPI message-passing overhead per process count ===")
        add(f"{'procs':>5} {'nodes':>5} {'median ovh(ms)':>15} {'max ovh(ms)':>12} "
            f"{'ovh% at smallest N':>19} {'ovh% at largest N':>18}")
        for k in ks:
            vals = [by_n[m][k]["mpi_overhead_s"] for m in ns
                    if k in by_n[m] and by_n[m][k].get("mpi_overhead_s") is not None]
            if not vals:
                continue
            vals_sorted = sorted(vals)
            med = vals_sorted[len(vals) // 2]
            first = next(by_n[m][k] for m in ns if k in by_n[m])
            last = next(by_n[m][k] for m in reversed(ns) if k in by_n[m])
            add(f"{k:>5} {nodes[k]:>5} {med * 1e3:>15.3f} {max(vals) * 1e3:>12.3f} "
                f"{_fmt(first.get('mpi_overhead_frac'), '.2%'):>19} "
                f"{_fmt(last.get('mpi_overhead_frac'), '.2%'):>18}")
        add("The overhead is roughly a fixed time per run, so its share falls "
            "as N grows: that is why MPI only pays off above some N.")

    # 5. quality warnings
    bad = [r for r in rows if r.get("result_ok") == 0]
    hot = [r for r in rows if r.get("throttle_flags") not in (None, "", "0x0")]
    noisy = [r for r in rows if r["std_s"] and r["mean_s"]
             and r["std_s"] / r["mean_s"] > 0.15 and r["mean_s"] > 0.01]
    if bad or hot or noisy:
        add("\n=== Warnings ===")
        if bad:
            add(f"- {len(bad)} configurations gave a result differing from the "
                "baseline (check the CSV column result_ok).")
        if hot:
            add(f"- {len(hot)} configurations ran while a Pi reported "
                "throttling/under-voltage flags (column throttle_flags; the "
                "'has occurred' bits stay set until reboot).")
        if noisy:
            add(f"- {len(noisy)} configurations have run-to-run noise above 15% "
                "(std/mean); treat their speedup with care.")
    return "\n".join(out)


# ---------------------------------------------------------------- plotting
PLOT_NAMES = ("time", "speedup", "overhead", "strong_scaling", "efficiency",
              "karp_flatt")


def plot(rows, prefix, title=""):
    """Write each graph to its own PNG in the folder <prefix>_plots/
    (created if needed): <name>.png for every name in PLOT_NAMES. The
    overhead graph is skipped for CSVs without those columns.
    Returns the list of files written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if prefix.endswith(".png"):
        prefix = prefix[:-4]
    folder = f"{prefix}_plots"
    os.makedirs(folder, exist_ok=True)
    by_n = group(rows)
    ns = sorted(by_n)
    ks = sorted({r["procs"] for r in rows})
    cmap = plt.get_cmap("viridis")
    color = {k: cmap(i / max(1, len(ks) - 1) * 0.9) for i, k in enumerate(ks)}
    picks = sorted({ns[round(i * (len(ns) - 1) / min(5, len(ns) - 1))]
                    for i in range(min(5, len(ns) - 1) + 1)}) if len(ns) > 1 else ns
    pick_color = {n: plt.get_cmap("tab10")(i % 10) for i, n in enumerate(picks)}
    written = []

    def save(fig, ax, name, heading):
        ax.set_title(heading)
        if title:
            fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        path = os.path.join(folder, f"{name}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path)

    def per_k_vs_n(field, keep=lambda v: v is not None):
        fig, ax = plt.subplots(figsize=(9, 6))
        drawn = False
        for k in ks:
            xs = [n for n in ns if k in by_n[n] and keep(by_n[n][k].get(field))]
            if xs:
                drawn = True
                ax.plot(xs, [by_n[n][k][field] for n in xs], marker="o",
                        ms=3, color=color[k], label=f"{k}")
        return fig, ax, drawn

    # 1. time vs N
    fig, ax, _ = per_k_vs_n("mean_s")
    ax.set(xscale="log", yscale="log", xlabel="N", ylabel="mean time (s)")
    ax.legend(title="processes", fontsize=8)
    save(fig, ax, "time", "Time vs problem size")

    # 2. speedup vs N
    fig, ax, _ = per_k_vs_n("speedup")
    ax.axhline(1.0, color="red", ls="--", lw=1, label="speedup = 1")
    ax.set(xscale="log", xlabel="N", ylabel="speedup vs 1 process")
    ax.legend(title="processes", fontsize=8)
    save(fig, ax, "speedup",
         "Speedup vs problem size (above the red line = MPI wins)")

    # 3. MPI overhead share vs N (log axis: only positive values)
    fig, ax, drawn = per_k_vs_n("mpi_overhead_frac",
                                keep=lambda v: v is not None and v > 0)
    if drawn:
        ax.set(xscale="log", yscale="log", xlabel="N",
               ylabel="MPI overhead / run time")
        ax.legend(title="processes", fontsize=8)
        save(fig, ax, "overhead", "MPI message-passing overhead share")
    else:
        plt.close(fig)

    # 4. strong scaling at selected N, with the Amdahl fit
    fig, ax = plt.subplots(figsize=(9, 6))
    for n in picks:
        pts = sorted((k, r["speedup"]) for k, r in by_n[n].items())
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                color=pick_color[n], label=f"N={n:,}")
        f = amdahl_fit(pts)
        if f is not None:
            ax.plot(ks, [amdahl_speedup(f, k) for k in ks], ls=":",
                    color=pick_color[n], lw=1)
    ax.plot(ks, ks, "k--", lw=1, label="ideal")
    ax.set(xlabel="processes", ylabel="speedup")
    ax.legend(fontsize=8)
    save(fig, ax, "strong_scaling",
         "Strong scaling at selected N (dotted = Amdahl fit)")

    # 5. efficiency heat map
    fig, ax = plt.subplots(figsize=(9, 6))
    grid = [[by_n[n][k]["efficiency"] if k in by_n[n] else float("nan")
             for k in ks] for n in ns]
    im = ax.imshow(grid, aspect="auto", origin="lower", vmin=0, vmax=1,
                   cmap="viridis")
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    step = max(1, len(ns) // 8)
    ax.set_yticks(range(0, len(ns), step),
                  [f"{ns[i]:.1e}" for i in range(0, len(ns), step)])
    ax.set(xlabel="processes", ylabel="N")
    fig.colorbar(im, ax=ax, label="efficiency")
    save(fig, ax, "efficiency", "Parallel efficiency")

    # 6. Karp-Flatt vs k at selected N
    fig, ax = plt.subplots(figsize=(9, 6))
    for n in picks:
        kf = [(k, r["karp_flatt"]) for k, r in sorted(by_n[n].items())
              if r.get("karp_flatt") is not None]
        if kf:
            ax.plot([p[0] for p in kf], [p[1] for p in kf], marker="o",
                    color=pick_color[n], label=f"N={n:,}")
    ax.set(xlabel="processes", ylabel="Karp-Flatt e")
    ax.legend(fontsize=8)
    save(fig, ax, "karp_flatt",
         "Karp-Flatt metric (rising = overhead grows with k)")

    return written


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    rows = load_summary(sys.argv[1])
    print(report(rows))
    prefix = sys.argv[1].replace("_summary.csv", "")
    try:
        written = plot(rows, prefix, title=sys.argv[1])
        print("\nSaved " + ", ".join(written))
    except ImportError:
        print("\n(matplotlib not installed: skipped the PNGs)")


if __name__ == "__main__":
    main()