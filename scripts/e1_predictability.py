"""E1: How predictable is the next click?

Question: prefetching only pays off if the recommender can narrow down what the
user will watch next. So:
  (a) How often is the real next video among the top K candidates, and how
      much probability does the recommender put on those K? If the two curves
      match, the recommender's probabilities can be taken at face value.
  (b) Is the top-1 probability calibrated: when the model says 20%, is it
      right about 20% of the time?
It also measures how spread out the probabilities are inside a 10-item slate
(entropy in bits): low entropy means one item dominates and top-1 prefetch is
enough; high entropy means bytes should be spread over several items.

Output:
  out/figures/fig_predictability.pdf/.png  (two panels, (a) and (b) above)
  out/results.json, key "E1":
    K, hit       fraction of clicks whose next video is in the top K
    q_mass       mean probability mass of the top K
    slate10_entropy_bits_mean   entropy of q renormalized over the top 10
    slate10_top1_share_pred/emp predicted vs. observed share of top-1 among
                                clicks that land in the top 10

Usage (from the project folder):
    python scripts/e1_predictability.py --data data --out out
"""
import numpy as np
import matplotlib.pyplot as plt

from common import COL, AXIS, parse_args, load_data, save, update_results


def main():
    args = parse_args(__doc__)
    dat = load_data(args)
    P, tt, info = dat.P, dat.tt, dat.info

    # 1. Rank of the true next item for each user (0 = the model's top pick).
    idx = np.arange(len(tt))
    pt = P[idx, tt]
    rank = (P > pt[:, None]).sum(1)

    # 2. Coverage (observed) vs. probability mass (predicted) of the top K.
    Ks = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200])
    srt = -np.sort(-P, 1)                                  # each row sorted, largest first
    cover = [(rank < k).mean() for k in Ks]
    mass = [srt[:, :k].sum(1).mean() for k in Ks]
    E1 = {"K": Ks.tolist(), "hit": np.round(cover, 4).tolist(), "q_mass": np.round(mass, 4).tolist()}

    # 3. Inside a 10-item slate: entropy, and how often the top item wins.
    top10 = srt[:, :10] / srt[:, :10].sum(1, keepdims=True)
    H10 = -(top10 * np.log2(top10)).sum(1)
    E1["slate10_entropy_bits_mean"] = float(H10.mean())
    in10 = rank < 10
    E1["slate10_top1_share_pred"] = float(top10[in10, 0].mean())
    E1["slate10_top1_share_emp"] = float((rank[in10] == 0).mean())
    update_results(args.out, {"E1": E1})

    # 4. Figure: (a) coverage vs. mass, (b) reliability diagram.
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(Ks, cover, "o-", color=COL["graded"], ms=4, label="next video in top-K (observed)")
    ax[0].plot(Ks, mass, "s--", color=COL["top-k"], ms=4, lw=1.5, label="probability mass in top-K (predicted)")
    ax[0].set_xscale("log"); ax[0].set_xlabel("K, candidates prefetched"); ax[0].set_ylabel("fraction of clicks")
    ax[0].set_title("(a) How often the next video is a candidate"); ax[0].legend(loc="upper left")
    rel = np.array(info["reliability"])                    # rows of (confidence, accuracy, count)
    m = max(rel[:, 0].max(), rel[:, 1].max()) * 1.05
    ax[1].plot([0, m], [0, m], color=AXIS, lw=1, ls="--")  # perfect calibration
    ax[1].plot(rel[:, 0], rel[:, 1], "o-", color=COL["graded"], ms=4)
    ax[1].set_xlim(0, m); ax[1].set_ylim(0, m)
    ax[1].set_xlabel("predicted top-1 probability (decile mean)"); ax[1].set_ylabel("observed top-1 accuracy")
    ax[1].set_title(f"(b) Calibration of top-1, ECE = {info['ece']:.3f}")
    save(fig, args, "fig_predictability")

    print(f"{'K':>5s} {'hit':>7s} {'q_mass':>7s}")
    for k, h, q in zip(Ks, E1["hit"], E1["q_mass"]):
        print(f"{k:5d} {h:7.3f} {q:7.3f}")
    print(f"slate-10 entropy {E1['slate10_entropy_bits_mean']:.2f} bits, top-1 share "
          f"predicted {E1['slate10_top1_share_pred']:.3f} vs observed {E1['slate10_top1_share_emp']:.3f}")
    print("E1 done")


if __name__ == "__main__":
    main()
