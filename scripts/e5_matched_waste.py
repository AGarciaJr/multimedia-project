"""E5: RBE vs. top-k at the same waste.

Question: the E4 frontiers sample each policy at different waste levels. To
compare them head to head, read every family's curve at the same waste:
0.2, 0.5 and 1.0 MB per click. Each curve is linearly interpolated, starting
from the no-prefetch point at zero waste.

Needs: out/E4_open.csv and out/E4_slate.csv, so run e4_frontier.py first.
No raw data is loaded; this script takes a second.

Output:
  out/results.json, key "E5": for each setting ("open", "slate"), for each
    waste level, for each family: cost_bits, late, delay_s; plus "none"
    (no prefetch) for reference. Also printed as a table.

Usage (from the project folder):
    python scripts/e5_matched_waste.py --out out
"""
import os

import numpy as np
import pandas as pd

from common import REGIMES, parse_args, update_results

FAMS = ("top-k", "top-k aware", "graded B", "graded")
WASTES = (0.2, 0.5, 1.0)                                    # MB per click


def interp(df, fam, w, metric):
    """Value of `metric` on family `fam`'s frontier at waste `w` MB.

    The curve is the family's points sorted by waste, with the no-prefetch
    point prepended so it starts at zero waste.
    """
    g = df[df.family == fam].sort_values("waste_MB")
    g = pd.concat([df[df.family == "none"], g])
    return float(np.interp(w, g.waste_MB, g[metric]))


def main():
    args = parse_args(__doc__)
    E5 = {}
    for key in REGIMES:
        path = os.path.join(args.out, f"E4_{key}.csv")
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: run scripts/e4_frontier.py first")
        df = pd.read_csv(path); df["waste_MB"] = df["waste_bytes"] / 1e6
        out = {}
        for w in WASTES:
            out[str(w)] = {fam: {"cost_bits": interp(df, fam, w, "cost_bits"), "late": interp(df, fam, w, "late"),
                                 "delay_s": interp(df, fam, w, "delay_s")}
                           for fam in FAMS}
        n0 = df[df.family == "none"].iloc[0]
        out["none"] = {"cost_bits": float(n0.cost_bits), "late": float(n0.late), "delay_s": float(n0.delay_s)}
        E5[key] = out
    update_results(args.out, {"E5": E5})

    for key, out in E5.items():
        print(f"\n{REGIMES[key]['label']}   (no prefetch: cost {out['none']['cost_bits']:.3f} bits, "
              f"late {out['none']['late']:.1%})")
        print(f"{'waste MB':>8s}  " + "  ".join(f"{f:>18s}" for f in FAMS))
        for w in WASTES:
            cells = [f"{out[str(w)][f]['cost_bits']:.3f} b / {out[str(w)][f]['late']:5.1%}" for f in FAMS]
            print(f"{w:8.1f}  " + "  ".join(f"{c:>18s}" for c in cells))
    print("\n(cells: QoE loss in bits / late starts)")
    print("E5 done")


if __name__ == "__main__":
    main()
