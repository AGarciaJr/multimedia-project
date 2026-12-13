"""Rung-graded prefetch: which quality level of each candidate's first chunk to prefetch.
 
theory.py treats bytes as continuous. Real players can't do that: a chunk is
encoded at a few fixed quality levels, and you prefetch a whole chunk at 
one rung or nothing. This module is the practical, discrete version of RBE,
and it's the one used for the main results.
 
How the player works:
  - A policy picks, for each candidate i, a rung k_i whose whole first chunk
    is prefetched (-1 = nothing).
  - k_net is the best rung the network alone can deliver within the startup
    deadline d after the click.
  - When the user clicks J, playback starts at rung max(k_J, k_net). If the
    prefetched chunk is at least as good, it starts instantly from local
    storage; otherwise the player fetches rung k_net first.
 
Utility is log2 of the starting bitrate. So prefetching rung k for a video is
worth log2 b_k - log2 b_{k_net} bits if positive: a concave staircase in
bytes. That's the discrete version of Theorem 2's cost, and greedily buying
the best gain-per-byte upgrade is the discrete version of water-filling.
"""
from __future__ import annotations
 
import numpy as np
 
# Starting late (even the lowest rung misses the deadline) costs as much as halving the bitrate.
LATE_PENALTY_BITS = 1.0
 
 
def _gain(q, lad, k_net):
    """Expected utility (bits) of prefetching each rung for each candidate.
 
    Args:
        q: (N,) candidate probabilities.
        lad: (L,) chunk sizes per rung, lowest first (stands in for bitrate).
        k_net: best rung the network delivers in time (-1 if none).
    Returns:
        (N, L) array gain[i, k] = q_i * max(log2 b_k - log2 b_{k_net}, 0).
    """
    lb = np.log2(lad)
    # If nothing arrives in time, the baseline is "lowest rung, late".
    base = lb[k_net] if k_net >= 0 else lb[0] - LATE_PENALTY_BITS
    g = np.maximum(lb[None, :] - base, 0.0)
    return q[:, None] * g
 
 
# Every policy has the signature policy(q, B, k_net, lad) -> rung per candidate (-1 = none).
 
def none(q, B, k_net, lad):
    """Baseline: prefetch nothing."""
    return np.full(len(q), -1)
 
 
def top_k(k, aware=True):
    """Make the classic baseline: the top-k candidates at the top rung.
 
    Args:
        k: how many candidates to prefetch.
        aware: if True, skip prefetching when the network can already
            deliver the top rung in time (it would be pure waste).
    Returns:
        A policy function.
    """
    def f(q, B, k_net, lad):
        r = np.full(len(q), -1)
        if aware and k_net >= len(lad) - 1:
            return r
        ids = np.argsort(-q)[:k]
        n = int(min(k, B // lad[-1]))          # as many top-rung chunks as the budget allows
        r[ids[:n]] = len(lad) - 1
        return r
    f.__name__ = f"top{k}" + ("" if aware else "_oblivious")
    return f
 
 
def greedy_graded(lam=0.0, budget_cap=None):
    """Make the RBE policy: greedy upgrades by best value per byte.
 
    Repeatedly pick the (candidate, rung) upgrade with the largest
        net gain / extra bytes,
    where net gain = q_i * (gain in log2 bitrate) - lam * (1 - q_i) * extra bytes / X.
    Stop when the budget is spent or no upgrade has a positive net gain.
    lam = 0 is the discrete water-filling of Theorem 2; lam > 0 is the
    waste-priced version of Proposition 4.
 
    Args:
        lam: price of wasting one top-rung chunk, in bits.
        budget_cap: optional limit on the budget, in top-rung chunks.
    Returns:
        A policy function.
    """
    def f(q, B, k_net, lad):
        X = lad[-1]                                      # top-rung chunk size
        Bm = B if budget_cap is None else min(B, budget_cap * X)
        N, L = len(q), len(lad)
        G = _gain(q, lad, k_net)                         # (N, L) gain of each rung
        cost = lad[None, :] * np.ones((N, 1))            # (N, L) bytes of each rung's chunk
        cur = np.full(N, -1)                             # current rung per candidate
        cur_gain = np.zeros(N); cur_bytes = np.zeros(N)
        spent = 0.0
        useful = np.arange(L) > k_net                    # rungs the network can't already deliver
        while True:
            dG = G - cur_gain[:, None]                   # extra gain of each upgrade
            dB = cost - cur_bytes[:, None]               # extra bytes of each upgrade
            net = dG - lam * (1 - q[:, None]) * dB / X   # gain minus the waste charge
            ok = (dB > 0) & useful[None, :] & (net > 1e-12) & (dB <= Bm - spent + 1e-9)
            if not ok.any():
                break
            eff = np.where(ok, net / np.where(dB > 0, dB, 1), -np.inf)   # value per byte
            i, k = np.unravel_index(np.argmax(eff), eff.shape)
            spent += dB[i, k]
            cur[i], cur_gain[i], cur_bytes[i] = k, G[i, k], cost[i, k]
        return cur
    name = "graded" + (f"_lam{lam:g}" if lam else "") + (f"_B{budget_cap:g}" if budget_cap else "")
    f.__name__ = name
    return f
 
 
def run(ep, policy, lad, mbps, d):
    """Simulate the player for every user click under one policy.
 
    Args:
        ep: prepared epochs from sim.make_epochs, with per user u:
            q (candidate probabilities), B (budget), R_click (startup
            throughput), rtt, j_pos (position of the clicked video among the
            candidates, -1 if it isn't one).
        policy: a policy from this module.
        lad: chunk bytes per rung; mbps: bitrate per rung; d: startup deadline (s).
    Returns:
        dict of per-user arrays: delay_s (startup delay), start_mbps,
        cost_bits, waste_bytes (prefetched but not watched), spent_bytes,
        local_start (started from the prefetched chunk).
    """
    U = len(ep["B"])
    out = {k: np.empty(U) for k in ("delay_s", "start_mbps", "cost_bits", "waste_bytes", "spent_bytes")}
    out["local_start"] = np.zeros(U, bool)
    L = len(lad)
    for u in range(U):
        Rc, rtt = ep["R_click"][u], ep["rtt"][u]
        t = rtt + lad / Rc                                # time to fetch each rung after the click
        ok = np.where(t <= d + 1e-9)[0]
        k_net = ok.max() if len(ok) else -1               # -1: not even the lowest rung in time
        r = policy(ep["q"][u], ep["B"][u], k_net, lad)
        jp = ep["j_pos"][u]
        kj = r[jp] if jp >= 0 else -1                     # rung prefetched for the clicked video
        used = np.where(r >= 0, lad[np.maximum(r, 0)], 0.0)
        out["spent_bytes"][u] = used.sum()
        out["waste_bytes"][u] = used.sum() - (used[jp] if jp >= 0 else 0.0)
        if kj >= 0 and kj >= k_net:                       # prefetched chunk is good enough: instant start
            out["delay_s"][u], k = 0.0, kj
            out["local_start"][u] = True
        elif k_net >= 0:                                  # fetch the best rung the network allows
            out["delay_s"][u], k = t[k_net], k_net
        else:                                            # nothing arrives in time: lowest rung, late
            out["delay_s"][u], k = (0.0, kj) if kj >= 0 else (t[0], 0)
            out["local_start"][u] = kj >= 0
        late = out["delay_s"][u] > d + 1e-9
        out["start_mbps"][u] = mbps[k]
        out["cost_bits"][u] = np.log2(mbps[-1] / mbps[k]) + (LATE_PENALTY_BITS if late else 0.0)
    return out
 