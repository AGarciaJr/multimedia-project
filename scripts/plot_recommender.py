"""Figures for the recommender alone (before any networking).

Makes out/fig_recommender.png with two panels:
  (a) Hit rate @k: how often the true next movie is in the top k,
      for the Markov mixture vs. a popularity-only baseline.
  (b) Reliability diagram: predicted top-1 confidence vs. how often the
      top-1 movie was actually watched. Points on the diagonal = calibrated.

Usage (from the project folder):
    python scripts/plot_recommender.py
"""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rbe.data import get_recommender


def main(data_dir="data", out_dir="out"):
    """Load cached predictions and draw the two-panel recommender figure."""
    os.makedirs(out_dir, exist_ok=True)
    P, tt, info = get_recommender(data_dir, os.path.join(out_dir, "rec.npz"))

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))

    # (a) hit rate at k, model vs popularity baseline
    ks = [1, 5, 10, 20]
    for name, key in [("Markov mixture", "metrics"), ("Popularity only", "metrics_pop")]:
        a.plot(ks, [info[key][f"HR@{k}"] for k in ks], marker="o", label=name)
    a.set_xlabel("k (number of candidates)")
    a.set_ylabel("Hit rate @k")
    a.set_title("(a) Is the next movie in the top k?")
    a.set_xticks(ks)
    a.grid(alpha=0.3)
    a.legend()

    # (b) reliability diagram
    rel = info["reliability"]                     # rows of (confidence, accuracy, count)
    conf = [r[0] for r in rel]
    acc = [r[1] for r in rel]
    hi = max(max(conf), max(acc)) * 1.1
    b.plot([0, hi], [0, hi], "--", color="gray", label="Perfect calibration")
    b.plot(conf, acc, marker="o", label=f"Model (ECE = {info['ece']:.3f})")
    b.set_xlabel("Predicted top-1 probability")
    b.set_ylabel("Observed top-1 accuracy")
    b.set_title(f"(b) Calibration (T = {info['temp']:.2f})")
    b.grid(alpha=0.3)
    b.legend()

    fig.tight_layout()
    path = os.path.join(out_dir, "fig_recommender.png")
    fig.savefig(path, dpi=150)
    print("saved", path)


if __name__ == "__main__":
    main()
