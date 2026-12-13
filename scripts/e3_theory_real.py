"""E3: Does the theory hold on real recommender distributions?

Two questions, one figure:
  (a) Which continuous allocation is best depends on rho = a / B, the bytes
      the network delivers after the click (a) over the prefetch budget (B).
      On 400 real q's (top 20, renormalized), with B = 3 top-rung chunks, how
      much worse than water-filling are proportional (x = B q) and top-r
      greedy, as rho varies? Where do the two curves cross (rho*)?
  (b) What does a miscalibrated recommender cost? Re-temper the raw scores
      (T < 1 sharpens q, T > 1 flattens it), run the graded policy
      (waste price 0.1) on 2000 real clicks, and report QoE cost + waste.
      The fitted temperature should sit near the minimum.

Output:
  out/figures/fig_theory_real.pdf/.png  panels (a) and (b) above
  out/results.json, key "E3":
    budget_X, rho_star_mean_curve, and "miscalibration": one row per
    temperature with T, nll_bits, cost_bits, waste_MB, objective

Usage (from the project folder):
    python scripts/e3_theory_real.py --data data --out out
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import COL, INK2, AXIS, D, parse_args, load_data, save, update_results
from rbe import theory as th, sim, ladder_policies as lp


def main():
    args = parse_args(__doc__)
    dat = load_data(args)
    P, tt, info, S_raw, st, LB, LM, X = dat.P, dat.tt, dat.info, dat.S_raw, dat.st, dat.LB, dat.LM, dat.X
    d = D
    idx = np.arange(len(tt))
    srt = -np.sort(-P, 1)                                  # each row sorted, largest first

    # 1. rho sweep: excess cost of proportional and top-r over water-filling.
    rng = np.random.default_rng(0)
    sample = rng.choice(len(tt), 400, replace=False)
    rhos = np.logspace(-3, 0, 25)
    Bc = 3.0                                               # budget, in units of X
    exc = {"proportional": np.zeros((len(sample), len(rhos))), "top-r": np.zeros((len(sample), len(rhos)))}
    for si, u in enumerate(sample):
        q = srt[u, :20] / srt[u, :20].sum()
        for ri, rho in enumerate(rhos):
            a = rho * Bc
            if a >= 1:                                     # network alone already delivers X
                continue
            opt = th.expected_log_cost(th.water_fill(q, Bc, a, 1.0), q, a, 1.0)
            exc["proportional"][si, ri] = th.expected_log_cost(th.proportional(q, Bc, a, 1.0), q, a, 1.0) - opt
            exc["top-r"][si, ri] = th.expected_log_cost(th.top_r(q, Bc, a, 1.0), q, a, 1.0) - opt
    valid = rhos * Bc < 1
    mp, mt = exc["proportional"].mean(0), exc["top-r"].mean(0)
    dlt = (mp - mt)[valid]
    cross = np.where(np.diff(np.sign(dlt)) != 0)[0]        # first sign change of the gap
    rho_star = float(rhos[valid][cross[0]]) if len(cross) else float("nan")
    E3 = {"budget_X": Bc, "rho_star_mean_curve": rho_star}

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(rhos[valid], np.maximum(mp[valid], 1e-4), color=COL["proportional"], label="proportional  x = Bq")
    ax[0].plot(rhos[valid], np.maximum(mt[valid], 1e-4), color=COL["top-k"], label="top-r greedy")
    if np.isfinite(rho_star):
        ax[0].axvline(rho_star, color=AXIS, lw=1, ls="--")
        ax[0].annotate(f"crossover ρ* ≈ {rho_star:.2f}", (rho_star, 3.0), xytext=(4, 0), ha="left",
                       textcoords="offset points", fontsize=8, color=INK2)
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-4, 10)
    ax[0].set_xscale("log"); ax[0].set_xlabel("ρ = a / B (startup floor / prefetch budget)")
    ax[0].set_ylabel("excess cost over water-filling (bits)")
    ax[0].set_title("(a) Which allocation is optimal depends on ρ"); ax[0].legend(loc="lower left")

    # 2. Miscalibration: re-temper the recommender and score the graded policy on real clicks.
    temps = np.array([0.4, 0.55, 0.7, info["temp"], 1.0, 1.3, 1.7, 2.2, 3.0])
    logS = np.log(np.maximum(S_raw, 1e-30)); logS[S_raw <= 0] = -np.inf
    ep_base = sim.make_epochs(P, tt, st, 20, (60, 1200), d, np.random.default_rng(11))
    sub = np.random.default_rng(5).choice(len(tt), 2000, replace=False)
    mis = []
    for T in temps:
        L = logS / T; L -= L.max(1, keepdims=True); PT = np.exp(L); PT /= PT.sum(1, keepdims=True)
        nll = float(-np.log2(PT[idx, tt]).mean())
        top = np.argsort(-PT[sub], 1)[:, :20]
        ep = {k: v[sub] for k, v in ep_base.items()}       # same networks, new q's
        ep["q"] = np.take_along_axis(PT[sub], top, 1)
        jp = np.where(top == tt[sub][:, None], np.arange(20)[None, :], 20).min(1); jp[jp == 20] = -1
        ep["j_pos"] = jp
        r = lp.run(ep, lp.greedy_graded(0.1), LB, LM, d)
        mis.append({"T": float(T), "nll_bits": nll, "cost_bits": float(r["cost_bits"].mean()),
                    "waste_MB": float(r["waste_bytes"].mean() / 1e6),
                    "objective": float(r["cost_bits"].mean() + 0.1 * r["waste_bytes"].mean() / X)})
    mis = pd.DataFrame(mis)
    E3["miscalibration"] = mis.to_dict("records")
    update_results(args.out, {"E3": E3})

    ax2 = ax[1]
    ax2.plot(mis["T"], mis["objective"], "o-", color=COL["graded"], ms=4, label="QoE cost + λ·waste (bits)")
    ax2.axvline(info["temp"], color=AXIS, lw=1, ls="--")
    ax2.annotate("fitted T", (info["temp"], mis["objective"].max()), xytext=(4, -8), textcoords="offset points",
                 fontsize=8, color=INK2)
    ax2.set_xscale("log"); ax2.set_xticks([0.4, 0.7, 1, 1.5, 2, 3]); ax2.set_xticklabels(["0.4", "0.7", "1", "1.5", "2", "3"])
    ax2.minorticks_off(); ax2.set_xlabel("recommender temperature T (1/T sharpens q)")
    ax2.set_ylabel("cost per click (bits)")
    ax2.set_title("(b) A miscalibrated recommender costs QoE")
    save(fig, args, "fig_theory_real")

    print(f"rho* = {rho_star:.3f} (budget {Bc:g} X)")
    print(mis.round(3).to_string(index=False))
    print("E3 done")


if __name__ == "__main__":
    main()
