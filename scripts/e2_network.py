"""E2: What network regime are real viewers in?

Question: prefetching only matters when the network can't already deliver the
best quality fast enough after the click. On real Puffer streams:
  - With a 1 s startup deadline, how often does the network alone deliver the
    top rung in time, only a lower rung, or nothing at all?
  - How big are prefetch budgets? Budget B = spare throughput (R - r_play)
    times the time available before the click, for long-form viewing
    (60 to 1200 s) and short-form feeds (3 to 15 s). Reported as the share of
    streams with B >= 10 top-rung chunks and B < 1 top-rung chunk.

Output:
  out/figures/fig_network.pdf/.png  histogram of first-chunk throughput, with
                                    the throughput needed for the lowest and
                                    top rung within 1 s marked
  out/results.json, key "E2":
    d_s, "top rung in time", "lower rung in time", "nothing in time",
    long_/short_budget_ge_10X, long_/short_budget_lt_1X

Usage (from the project folder):
    python scripts/e2_network.py --data data --out out
"""
import numpy as np
import matplotlib.pyplot as plt

from common import COL, INK2, D, parse_args, load_data, save, update_results


def main():
    args = parse_args(__doc__)
    dat = load_data(args)
    st, LB, X = dat.st, dat.LB, dat.X
    d = D

    # 1. Best rung each stream can fetch within d after the click (-1 = none).
    t_fetch = st.rtt_s.to_numpy()[:, None] + LB[None, :] / st.R_click.to_numpy()[:, None]
    k_net = np.where(t_fetch <= d, np.arange(len(LB))[None, :], -1).max(1)
    cats = {"top rung in time": (k_net == len(LB) - 1).mean(),
            "lower rung in time": ((k_net >= 0) & (k_net < len(LB) - 1)).mean(),
            "nothing in time": (k_net < 0).mean()}
    E2 = {"d_s": d, **{k: float(v) for k, v in cats.items()}}

    # 2. Prefetch budgets for long-form and short-form viewing.
    for name, sl in (("long", (60, 1200)), ("short", (3, 15))):
        T = np.random.default_rng(0).uniform(*sl, len(st))
        B = np.maximum(st.R - st.r_play, 0).to_numpy() * T
        E2[f"{name}_budget_ge_10X"] = float((B >= 10 * X).mean())
        E2[f"{name}_budget_lt_1X"] = float((B < X).mean())
    update_results(args.out, {"E2": E2})

    # 3. Figure: startup throughput histogram with the two rung thresholds.
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    rc = st.R_click.to_numpy() * 8 / 1e6                   # bytes/s -> Mbps
    bins = np.logspace(-2, 3, 70)
    ax.hist(rc, bins=bins, color=COL["graded"], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    for b, lab in ((LB[0], "lowest rung in 1 s"), (LB[-1], "top rung in 1 s")):
        v = b * 8 / 1e6 / d
        ax.axvline(v, color=INK2, lw=1, ls="--")
        ax.annotate(lab, (v, ax.get_ylim()[1] * 0.9), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlabel("throughput of the first chunk of a stream (Mbps, log scale)")
    ax.set_ylabel("streams")
    ax.set_title(f"Puffer startup throughput, {len(st):,} streams: {cats['top rung in time']:.0%} get the top rung "
                 f"within 1 s, {cats['nothing in time']:.0%} get nothing")
    save(fig, args, "fig_network")

    for k, v in E2.items():
        print(f"{k:22s} {v:.4f}")
    print("E2 done")


if __name__ == "__main__":
    main()
