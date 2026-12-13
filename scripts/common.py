"""Shared setup for the experiment scripts (e1_*.py ... e6_*.py).

Every experiment needs the same few things, so they live here once:
  - Command-line options: --data (raw files), --out (results), --seeds.
  - Data: the recommender's held-out predictions and the Puffer streams and
    bitrate ladder, loaded from caches in out/ after the first run.
  - Plot style: one colour per policy family, light grid, small fonts.
  - save(): writes a figure to out/figures/ as both PDF and PNG.
  - update_results(): merges one experiment's numbers into out/results.json,
    so each script adds its own section without wiping the others.
  - The two settings (REGIMES) that E4, E5 and E6 compare.

This file is not run on its own. Each experiment script does:
    from common import parse_args, load_data, save, update_results
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# Let the scripts import the rbe package from the project folder (one level up).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rbe.data import get_recommender                  # noqa: E402
from rbe.traces import ladder, stream_table            # noqa: E402

# Startup deadline in seconds: playback should begin within 1 s of the click.
D = 1.0

# The two settings of E4, E5 and E6.
#   K:     how many top candidates the prefetcher considers.
#   slack: seconds of prefetch time before the click, drawn uniformly.
#   slate: if True, keep only clicks that land on one of the K shown items,
#          and renormalize q over them (the user picks from a visible slate).
REGIMES = {
    "open": dict(label="Open catalog (long-form VoD)", K=20, slack=(60, 1200), slate=False),
    "slate": dict(label="Slate click (feed / carousel)", K=10, slack=(3, 15), slate=True),
}

# ---------------------------------------------------------------- plot style
# One colour per policy family, used by every figure.
COL = {"top-k": "#f47230", "top-k aware": "#f2a600", "graded": "#257de0", "graded B": "#00b894",
       "none": "#666666", "oracle": "#191919", "proportional": "#257de0", "water-filling": "#00b894",
       "bandit": "#6a4ce2"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8,
    "font.size": 9, "pdf.fonttype": 42,
})


def parse_args(doc=None):
    """Read the command-line options shared by every experiment script.

    Args:
        doc: the calling script's docstring, shown by --help.
    Returns:
        argparse namespace with data, out, seeds and fig (= out/figures,
        created if missing).
    """
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with ml-1m.txt, video_sent.csv, video_size.csv")
    ap.add_argument("--out", default="out", help="folder for caches, CSVs, results.json and figures")
    ap.add_argument("--seeds", type=int, default=3, help="number of random seeds (E4 only)")
    args = ap.parse_args()
    args.fig = os.path.join(args.out, "figures")
    os.makedirs(args.fig, exist_ok=True)
    return args


def load_data(args):
    """Load everything the experiments need, using caches in args.out when present.

    Steps:
      1. Recommender: fit once (rbe.data.get_recommender) and cache its
         held-out predictions in out/rec_cache.npz.
      2. Network: summarize video_sent.csv into one row per stream and cache
         it in out/streams.parquet (the CSV is ~2 GB, so this saves minutes).
      3. Ladder: one typical first-chunk size per quality rung.
      4. Record the data facts the paper quotes under "recommender", "ladder"
         and "traces" in out/results.json.

    Args:
        args: options from parse_args().
    Returns:
        SimpleNamespace with
          P (U, n)  recommender probabilities, one row per held-out user,
          tt (U,)   the item each user actually picked next,
          info      recommender facts (metrics, calibration, temperature),
          S_raw     uncalibrated (temperature 1) scores, for E3,
          st        Puffer stream table (R, R_click, r_play, rtt_s per stream),
          lad       ladder table; LB chunk bytes per rung, LM Mbps per rung,
          X         size of the top-rung chunk (the unit of waste).
    """
    t0 = time.time()
    # 1. recommender
    cache = os.path.join(args.out, "rec_cache.npz")
    P, tt, info = get_recommender(args.data, cache)
    S_raw = np.load(cache)["S"]
    # 2. network streams
    st_path = os.path.join(args.out, "streams.parquet")
    if os.path.exists(st_path):
        st = pd.read_parquet(st_path)
    else:
        st = stream_table(os.path.join(args.data, "video_sent.csv"))
        st.drop(columns=["session_id"]).to_parquet(st_path)
    # 3. bitrate ladder
    lad = ladder(os.path.join(args.data, "video_size.csv"))
    LB, LM = lad.chunk_bytes.to_numpy(float), lad.mbps.to_numpy()
    # 4. data facts for the paper
    update_results(args.out, {
        "recommender": info,
        "ladder": lad.to_dict("records"),
        "traces": {
            "streams": int(len(st)),
            "R_mbps_pct": dict(zip(["p5", "p25", "p50", "p75", "p95"],
                                   np.percentile(st.R * 8 / 1e6, [5, 25, 50, 75, 95]).round(2).tolist())),
            "Rclick_mbps_pct": dict(zip(["p5", "p10", "p25", "p50", "p75"],
                                        np.percentile(st.R_click * 8 / 1e6, [5, 10, 25, 50, 75]).round(2).tolist())),
            "rplay_mbps_median": float(np.median(st.r_play * 8 / 1e6)),
            "rtt_ms_median": float(np.median(st.rtt_s) * 1e3),
        },
    })
    print(f"data ready {time.time()-t0:.0f}s"); sys.stdout.flush()
    return SimpleNamespace(P=P, tt=tt, info=info, S_raw=S_raw, st=st, lad=lad, LB=LB, LM=LM, X=LB[-1])


def slate_filter(ep):
    """Turn open-catalog epochs into slate-click epochs.

    Keeps only clicks whose item is among the K candidates (j_pos >= 0) and
    renormalizes q over those K, since the user picks from what is shown.

    Args:
        ep: epochs dict from rbe.sim.make_epochs.
    Returns:
        A new epochs dict with the same keys.
    """
    msk = ep["j_pos"] >= 0
    ep = {k: v[msk] for k, v in ep.items()}
    ep["q"] = ep["q"] / ep["q"].sum(1, keepdims=True)
    return ep


def save(fig, args, name, tight=True):
    """Save a figure as out/figures/<name>.pdf and .png, then close it.

    Args:
        fig: matplotlib figure.
        args: options from parse_args() (gives the figures folder).
        name: file name without extension.
        tight: run tight_layout first (off when the caller laid it out already).
    """
    if tight:
        fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.fig, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def update_results(out_dir, new):
    """Merge new top-level entries into out/results.json, keeping the rest.

    Each script owns its own keys ("E1", "E2", ...), so running them in any
    order, or rerunning one, leaves the others' numbers in place.

    Args:
        out_dir: the results folder.
        new: dict of top-level keys to add or replace.
    """
    path = os.path.join(out_dir, "results.json")
    R = {}
    if os.path.exists(path):
        with open(path) as fh:
            R = json.load(fh)
    R.update(new)
    with open(path, "w") as fh:
        json.dump(R, fh, indent=1, default=float)
