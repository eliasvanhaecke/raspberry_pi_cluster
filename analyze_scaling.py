#!/usr/bin/env python3
"""
Analyse and plot the summary CSV written by mpi_scaling_study.py.

    python3 analyze_scaling.py scaling_sieve_20261202_101500_summary.csv

Needs only the standard library for the text report; the PNG needs
matplotlib (run it on your laptop if the Pis don't have it).

Terms used in the report
  speedup     S(k) = T(baseline) / T(k)         (baseline = 1 process)
  efficiency  E(k) = S(k) / k                   (100% = perfect scaling)
  marginal    dS/dk between two consecutive process counts. 1.0 means every
              extra process still adds a full process worth of speed, 0 means
              extra processes add nothing, negative means it got slower.
  k_sat       the last process count before the marginal gain drops below 0.5,
              i.e. where adding more processes stops paying off.
  f           Amdahl "serial + overhead" fraction, fitted from S(k):
                  S(k) = 1 / (f + (1 - f) / k)
              S can never exceed 1/f however many processes you add. f includes
              communication and imbalance, not just code that is truly serial.
"""
import csv
import math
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


def report(rows):
    by_n = group(rows)
    ns = sorted(by_n)
    ks = sorted({r["procs"] for r in rows})
    nodes = {r["procs"]: r["nodes"] for r in rows}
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
    add("\n=== 2. Per problem size ===")
    add(f"{'N':>16} {'best k':>6} {'best t(s)':>10} {'speedup':>8} "
        f"{'eff':>5} {'f (Amdahl)':>11} {'max speedup':>12} {'k_sat':>6}")
    for n in ns:
        row = by_n[n]
        pts = sorted((k, r["speedup"]) for k, r in row.items()
                     if r["speedup"] is not None)
        best = min(row.values(), key=lambda r: r["mean_s"])
        f = amdahl_fit(pts)
        if f is None:
            f_s, m_s = "-", "-"
        else:
            f_s = f"{f:.4f}"
            m_s = "unbounded" if f < 1e-6 else f"{1 / f:.1f}x"
        ksat = saturation_k(pts)
        add(f"{n:>16,} {best['procs']:>6} {best['mean_s']:>10.4f} "
            f"{best['speedup']:>7.2f}x {best['efficiency']:>5.0%} "
            f"{f_s:>11} {m_s:>12} "
            f"{('>=' + str(pts[-1][0])) if ksat is None else ksat:>6}")

    # 3. detail at the largest N
    n = ns[-1]
    add(f"\n=== 3. Scaling at the largest N = {n:,} ===")
    add(f"{'procs':>5} {'nodes':>5} {'mean(s)':>10} {'speedup':>8} "
        f"{'eff':>5} {'marginal':>9} {'Karp-Flatt':>11} {'latency(us)':>12}")
    row = by_n[n]
    pts = sorted((k, r["speedup"]) for k, r in row.items())
    marg = dict(marginal_gains(pts))
    for k in sorted(row):
        r = row[k]
        kf = "-" if r["karp_flatt"] is None else f"{r['karp_flatt']:.4f}"
        mg = "-" if k not in marg else f"{marg[k]:.2f}"
        lat = ("-" if r["allreduce_latency_s"] is None
               else f"{r['allreduce_latency_s'] * 1e6:.0f}")
        add(f"{k:>5} {r['nodes']:>5} {r['mean_s']:>10.4f} "
            f"{r['speedup']:>7.2f}x {r['efficiency']:>5.0%} "
            f"{mg:>9} {kf:>11} {lat:>12}")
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

    # 4. quality warnings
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
def plot(rows, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_n = group(rows)
    ns = sorted(by_n)
    ks = sorted({r["procs"] for r in rows})
    cmap = plt.get_cmap("viridis")
    color = {k: cmap(i / max(1, len(ks) - 1) * 0.9) for i, k in enumerate(ks)}

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    for k in ks:
        xs = [n for n in ns if k in by_n[n]]
        ax[0, 0].plot(xs, [by_n[n][k]["mean_s"] for n in xs], marker="o",
                      ms=3, color=color[k], label=f"{k}")
        ax[0, 1].plot(xs, [by_n[n][k]["speedup"] for n in xs], marker="o",
                      ms=3, color=color[k], label=f"{k}")
    ax[0, 0].set(xscale="log", yscale="log", xlabel="N", ylabel="mean time (s)",
                 title="Time vs problem size")
    ax[0, 1].axhline(1.0, color="red", ls="--", lw=1, label="speedup = 1")
    ax[0, 1].set(xscale="log", xlabel="N", ylabel="speedup vs 1 process",
                 title="Speedup vs problem size (above the red line = MPI wins)")
    ax[0, 0].legend(title="processes", fontsize=8)
    ax[0, 1].legend(title="processes", fontsize=8)

    picks = sorted({ns[round(i * (len(ns) - 1) / min(5, len(ns) - 1))]
                    for i in range(min(5, len(ns) - 1) + 1)}) if len(ns) > 1 else ns
    for n in picks:
        pts = sorted((k, r["speedup"]) for k, r in by_n[n].items())
        ax[1, 0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                      label=f"N={n:,}")
    ax[1, 0].plot(ks, ks, "k--", lw=1, label="ideal")
    ax[1, 0].set(xlabel="processes", ylabel="speedup",
                 title="Strong scaling at selected N")
    ax[1, 0].legend(fontsize=8)

    grid = [[by_n[n][k]["efficiency"] if k in by_n[n] else float("nan")
             for k in ks] for n in ns]
    im = ax[1, 1].imshow(grid, aspect="auto", origin="lower", vmin=0, vmax=1,
                         cmap="viridis")
    ax[1, 1].set_xticks(range(len(ks)), [str(k) for k in ks])
    step = max(1, len(ns) // 8)
    ax[1, 1].set_yticks(range(0, len(ns), step), [f"{ns[i]:.1e}" for i in range(0, len(ns), step)])
    ax[1, 1].set(xlabel="processes", ylabel="N", title="Parallel efficiency")
    fig.colorbar(im, ax=ax[1, 1], label="efficiency")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    rows = load_summary(sys.argv[1])
    print(report(rows))
    png = sys.argv[1].replace("_summary.csv", "") + ".png"
    try:
        plot(rows, png, title=sys.argv[1])
        print(f"\nSaved {png}")
    except ImportError:
        print("\n(matplotlib not installed: skipped the PNG)")


if __name__ == "__main__":
    main()