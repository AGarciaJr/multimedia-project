"""E6: Can a learned policy beat the closed-form graded policy?

Question: RBE's graded policy is a fixed rule. Would a policy that learns from
experience, choosing per click among a menu of prefetch policies, do better?
Setup, for each setting (open catalog, slate click):
  - Menu of 8 actions: none, top-1, top-3, top-10, graded with λ = 1, 0.3,
    0.1, 0.03.
  - Reward per click = -(QoE cost in bits + λ0 · waste in top-rung chunks),
    with λ0 = 0.1, computed for every action on every click.
  - Context: 4 bins of the top-1 probability × 4 bins of the network
    (best rung deliverable in time) = 16 contexts.
  - Learner: epsilon-greedy (ε = 0.2), 3 passes over a random half of the
    clicks; scored on the other half by its greedy choice per context.

Output:
  out/results.json, key "E6": for each setting, lambda0, n_test and
    objective_bits (lower is better) for each fixed menu policy, the
    bandit, and the best single fixed policy in hindsight. Also printed.

Usage (from the project folder):
    python scripts/e6_bandit.py --data data --out out
"""
import numpy as np

from common import D, REGIMES, parse_args, load_data, slate_filter, update_results
from rbe import sim, ladder_policies as lp

LAM0 = 0.1                                                 # waste price in the reward
MENU = [("none", lp.none), ("top-1", lp.top_k(1)), ("top-3", lp.top_k(3)), ("top-10", lp.top_k(10)),
        ("graded λ=1", lp.greedy_graded(1)), ("graded λ=0.3", lp.greedy_graded(0.3)),
        ("graded λ=0.1", lp.greedy_graded(0.1)), ("graded λ=0.03", lp.greedy_graded(0.03))]


def main():
    args = parse_args(__doc__)
    dat = load_data(args)
    LB, LM, X = dat.LB, dat.LM, dat.X
    d = D
    E6 = {}
    for key, cfg in REGIMES.items():
        ep = sim.make_epochs(dat.P, dat.tt, dat.st, cfg["K"], cfg["slack"], d, np.random.default_rng(777))
        if cfg["slate"]:
            ep = slate_filter(ep)
        U = len(ep["B"])

        # 1. Reward of every menu action on every click.
        rew = np.zeros((U, len(MENU)))
        for a_i, (_, f) in enumerate(MENU):
            r = lp.run(ep, f, LB, LM, d)
            rew[:, a_i] = -(r["cost_bits"] + LAM0 * r["waste_bytes"] / X)

        # 2. Context: binned top-1 probability x binned network rung.
        tq = np.digitize(ep["q"].max(1), np.quantile(ep["q"].max(1), [0.25, 0.5, 0.75]))
        k_net = np.where(ep["rtt"][:, None] + LB[None, :] / ep["R_click"][:, None] <= d,
                         np.arange(len(LB))[None, :], -1).max(1)
        kn = np.digitize(k_net, [0, 6, len(LB) - 1])
        ctx = tq * 4 + kn

        # 3. Train epsilon-greedy on half the clicks (3 passes), test on the other half.
        perm = np.random.default_rng(3).permutation(U)
        tr, te = perm[: U // 2], perm[U // 2:]
        eps_rng = np.random.default_rng(4)
        Q = np.zeros((16, len(MENU))); Nc = np.zeros((16, len(MENU)))
        for step in range(3):
            for u in tr:
                c = ctx[u]
                a_i = eps_rng.integers(len(MENU)) if eps_rng.random() < 0.2 else int(np.argmax(Q[c]))
                Nc[c, a_i] += 1; Q[c, a_i] += (rew[u, a_i] - Q[c, a_i]) / Nc[c, a_i]   # running mean
        learned = np.array([rew[u, int(np.argmax(Q[ctx[u]]))] for u in te])

        # 4. Test-half objective (bits, lower is better) for every option.
        res = {name: float(-rew[te, i].mean()) for i, (name, _) in enumerate(MENU)}
        res["bandit (learned selector)"] = float(-learned.mean())
        res["best fixed in hindsight"] = float(min(-rew[te, i].mean() for i in range(len(MENU))))
        E6[key] = {"lambda0": LAM0, "objective_bits": res, "n_test": int(len(te))}

        print(f"\n{cfg['label']}  ({len(te)} test clicks, objective in bits, lower is better)")
        for name, v in res.items():
            print(f"  {name:26s} {v:.4f}")
    update_results(args.out, {"E6": E6})
    print("E6 done")


if __name__ == "__main__":
    main()
