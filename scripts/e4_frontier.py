"""E4: Quality vs. waste for top-k and RBE (graded) prefetching.

Question: for the same number of wasted bytes (prefetched but never watched),
which policy gives better startup quality and fewer late starts?
Policies, each swept over its knob to trace a frontier:
  none          no prefetch (the starting point at zero waste)
  oracle        knows the click; its top-rung chunk is local (zero cost, zero waste)
  top-k         whole top-rung first chunk of the k most likely videos (prior work)
  top-k aware   same, but skips videos the network can deliver in time anyway
  graded B      RBE: buys rung upgrades by gain per byte until a budget of b chunks
  graded        RBE: buys an upgrade only when its gain beats a waste price λ
Two settings (common.REGIMES): open catalog (long-form VoD, top 20, 60 to
1200 s of prefetch time) and slate click (feed or carousel, top 10, 3 to 15 s,
clicks always land on the slate). Each is averaged over --seeds random
pairings of clicks with Puffer streams.

Output:
  out/E4_open.csv, out/E4_slate.csv  one row per policy: mean cost_bits,
      waste_bytes, delay_s (with 95% CI columns *_ci), late (share of starts
      after the deadline), n, waste_MB. E5 reads these.
  out/figures/fig_frontier.pdf/.png  2x2: QoE loss and late starts vs. waste
  out/figures/slide_frontier_qoe, slide_frontier_late  one-row slide versions
  out/results.json, key "E4": the CSV rows for each setting

Usage (from the project folder):
    python scripts/e4_frontier.py --data data --out out --seeds 3
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from common import COL, INK2, D, REGIMES, parse_args, load_data, save, slate_filter, update_results
from rbe import sim, ladder_policies as lp

# Policy families and their sweeps: (row name, policy function).
FAMILIES = {
    "none": [("none", lp.none)],
    "oracle": [],                                          # scored directly below
    "top-k": [(f"top-{k}", lp.top_k(k, aware=False)) for k in (1, 2, 3, 5, 10)],
    "top-k aware": [(f"top-{k} aware", lp.top_k(k, aware=True)) for k in (1, 2, 3, 5, 10)],
    "graded B": [(f"graded B={b}X", lp.greedy_graded(0.0, b)) for b in (0.25, 0.5, 1, 2, 3, 5, 10)],
    "graded": [(f"graded λ={l}", lp.greedy_graded(l)) for l in (3, 1, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02)],
}

# Families drawn on the frontier plots: (family, legend label, marker).
PLOTTED = (("top-k", "top-k, whole chunk (prior work)", "o"),
           ("top-k aware", "top-k, network-aware", "s"),
           ("graded B", "graded rungs, budget sweep", "^"),
           ("graded", "graded rungs, waste-price sweep", "D"))


def run_regime(dat, cfg, seeds, d):
    """Run every policy in one setting and summarize each over all seeds.

    Args:
        dat: data from common.load_data.
        cfg: one entry of common.REGIMES.
        seeds: number of random click-to-stream pairings.
        d: startup deadline (s).
    Returns:
        DataFrame, one row per policy, with the mean and 95% CI of each metric.
    """
    per = defaultdict(lambda: defaultdict(list))           # (family, policy) -> metric -> list of arrays
    for seed in range(seeds):
        ep = sim.make_epochs(dat.P, dat.tt, dat.st, cfg["K"], cfg["slack"], d, np.random.default_rng(100 + seed))
        if cfg["slate"]:
            ep = slate_filter(ep)
        for fam, pols in FAMILIES.items():
            for name, f in pols:
                r = lp.run(ep, f, dat.LB, dat.LM, d)
                for k_, v in r.items():
                    per[(fam, name)][k_].append(np.asarray(v, float))
        # oracle: the chosen video's top-rung chunk is local
        per[("oracle", "oracle")]["cost_bits"].append(np.zeros(len(ep["B"])))
        per[("oracle", "oracle")]["waste_bytes"].append(np.zeros(len(ep["B"])))
        per[("oracle", "oracle")]["delay_s"].append(np.zeros(len(ep["B"])))
    rows = []
    for (fam, name), dct in per.items():
        row = {"family": fam, "policy": name}
        for k_, lst in dct.items():
            v = np.concatenate(lst)
            row[k_] = float(v.mean()); row[k_ + "_ci"] = float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
        dl = np.concatenate(dct["delay_s"])
        row["late"] = float((dl > d + 1e-9).mean()); row["n"] = int(len(dl))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["waste_MB"] = df["waste_bytes"] / 1e6
    return df


def draw_frontier(ax, df, metric, ms, lw, s, label_offset):
    """Draw one frontier panel: each plotted family's curve plus the no-prefetch point."""
    for fam, lab, mk in PLOTTED:
        g = df[df.family == fam].sort_values("waste_MB")
        ax.plot(g.waste_MB, g[metric], marker=mk, ms=ms, lw=lw, color=COL[fam], label=lab)
    n0 = df[df.family == "none"].iloc[0]
    ax.scatter([0], [n0[metric]], s=s, color=COL["none"], zorder=4, edgecolor="white", lw=1.5)
    ax.annotate("no prefetch", (0, n0[metric]), xytext=label_offset, textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("symlog", linthresh=0.05); ax.set_xlim(-0.005, 12)


def main():
    args = parse_args(__doc__)
    dat = load_data(args)
    d = D
    t0 = time.time()

    # 1. Simulate both settings and write the CSVs.
    E4 = {}
    for key, cfg in REGIMES.items():
        df = run_regime(dat, cfg, args.seeds, d)
        df.to_csv(os.path.join(args.out, f"E4_{key}.csv"), index=False)
        E4[key] = df.drop(columns=[c for c in df.columns if c.endswith("_ci") and c not in ("cost_bits_ci",)]).to_dict("records")
        print(f"E4 {key} done {time.time()-t0:.0f}s"); sys.stdout.flush()
    update_results(args.out, {"E4": E4})

    # 2. Paper figure: rows = metric (QoE loss, late starts), columns = setting.
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex="col")
    for c, (key, cfg) in enumerate(REGIMES.items()):
        df = pd.read_csv(os.path.join(args.out, f"E4_{key}.csv")); df["waste_MB"] = df["waste_bytes"] / 1e6
        for r_, (metric, ylab) in enumerate((("cost_bits", "QoE loss (bits of log bitrate)"),
                                              ("late", "late starts (> 1 s)"))):
            ax = axes[r_, c]
            draw_frontier(ax, df, metric, ms=3.5, lw=1.5, s=40, label_offset=(5, 3))
            if metric == "late":
                ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=1))
            ax.set_ylabel(ylab)
            if r_ == 0:
                ax.set_title(cfg["label"])
            else:
                ax.set_xlabel("wasted bytes per click (MB)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, args, "fig_frontier", tight=False)

    # 3. Slide versions: one figure per metric, the two settings side by side.
    for metric, ylab, fname in (("cost_bits", "QoE loss (bits of log bitrate)", "slide_frontier_qoe"),
                                ("late", "late starts (> 1 s)", "slide_frontier_late")):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
        for c, (key, cfg) in enumerate(REGIMES.items()):
            df = pd.read_csv(os.path.join(args.out, f"E4_{key}.csv")); df["waste_MB"] = df["waste_bytes"] / 1e6
            ax = axes[c]
            draw_frontier(ax, df, metric, ms=4, lw=1.8, s=45, label_offset=(6, 2))
            if metric == "late":
                ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=1))
            ax.set_ylabel(ylab); ax.set_xlabel("wasted bytes per click (MB)"); ax.set_title(cfg["label"])
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        save(fig, args, fname, tight=False)

    for key in REGIMES:
        df = pd.read_csv(os.path.join(args.out, f"E4_{key}.csv"))
        print(f"\n{key}:")
        print(df[["policy", "cost_bits", "late", "waste_bytes"]].assign(
            waste_MB=lambda x: x.waste_bytes / 1e6).drop(columns="waste_bytes").round(4).to_string(index=False))
    print(f"E4 done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
