"""Trace-driven simulation: real clicks meet real networks.
 
Each "epoch" is one prefetch decision. It pairs:
  - one held-out MovieLens-1M transition: the recommender's probabilities q
    over the catalog, and the video J the user actually picked next; with
  - one randomly drawn Puffer stream: throughput while playing R, throughput
    at startup R_click, playback bitrate r_play, and RTT.
A policy spends bytes on the top-K candidates before the click, and the result
is scored on the real J.
 
Two scoring models:
  Continuous (theory):  cost = log2 X - log2 min(X, a + x_J), with a = R_click * d.
  Ladder (player):      each candidate's bytes buy its first chunk at the
                        highest rung that fits. At the click the player starts
                        at once from a local chunk; otherwise it fetches the
                        highest rung that arrives within the startup deadline
                        d (the lowest rung if none does).
"""
from __future__ import annotations
 
import numpy as np
import pandas as pd
 
from . import theory
 
 
def make_epochs(P, targets, streams, K, slack, d, rng, budget_frac=1.0):
    """Build one prefetch decision per user.
 
    Args:
        P: (U, n) recommender probabilities, one row per user.
        targets: (U,) the item each user actually picked.
        streams: Puffer stream table (from traces.stream_table).
        K: number of top candidates considered for prefetching.
        slack: (lo, hi) seconds of prefetch time before the click, drawn uniformly.
        d: startup deadline in seconds.
        rng: numpy random generator (for reproducibility).
        budget_frac: fraction of the spare bandwidth the prefetcher may use.
    Returns:
        dict of arrays, one entry per user:
          q (U, K)  probabilities of the top-K candidates (not renormalized),
          j_pos     position of the picked item among them, or -1 if missed,
          R, R_click, r_play, rtt  the paired stream's network conditions,
          T         prefetch time (s), B budget (bytes), a startup floor (bytes),
          p_cover   total probability covered by the top K.
    """
    U = len(targets)
    top = np.argsort(-P, axis=1)[:, :K]                   # top-K candidates per user
    q = np.take_along_axis(P, top, 1)
    # Where the real next item sits in the top K (K means "not there", turned into -1).
    j_pos = np.where(top == targets[:, None], np.arange(K)[None, :], K).min(1)
    j_pos[j_pos == K] = -1
    s = streams.iloc[rng.integers(0, len(streams), U)]    # random network stream per user
    R, Rc, rp, rtt = (s[c].to_numpy(float) for c in ("R", "R_click", "r_play", "rtt_s"))
    T = rng.uniform(*slack, U)
    # Budget = spare bandwidth (throughput above playback rate) times prefetch time.
    B = np.maximum(R - rp, 0.0) * T * budget_frac
    a = Rc * d                                            # bytes fetchable after the click in time
    return dict(q=q, j_pos=j_pos, R=R, R_click=Rc, r_play=rp, rtt=rtt, B=B, a=a, T=T,
                p_cover=q.sum(1))
 
 
def run_continuous(ep, policy, X):
    """Score a theory.py policy with the continuous log cost.
 
    Args:
        ep: epochs from make_epochs.
        policy: a theory.py policy, policy(q, B, a, X) -> bytes per candidate.
        X: top-rung first-segment size (bytes).
    Returns:
        dict of per-user cost_bits, waste_bytes, spent_bytes.
    """
    U, K = ep["q"].shape
    cost = np.empty(U); waste = np.empty(U); spent = np.empty(U)
    for u in range(U):
        x = policy(ep["q"][u], ep["B"][u], ep["a"][u], X)
        xj = x[ep["j_pos"][u]] if ep["j_pos"][u] >= 0 else 0.0   # bytes on the picked video
        cost[u] = theory.log_cost(xj, ep["a"][u], X)
        spent[u] = x.sum(); waste[u] = spent[u] - xj
    return dict(cost_bits=cost, waste_bytes=waste, spent_bytes=spent)
 
 
def run_ladder(ep, policy, ladder_bytes, ladder_mbps, d):
    """Score a theory.py policy on a discrete ladder player.
 
    Each candidate's bytes are rounded down to the highest rung whose whole
    chunk fits. Returns per-user startup delay, start bitrate, waste, whether
    the start came from a prefetched chunk (hit), and cost in bits.
    """
    X = ladder_bytes[-1]
    U, K = ep["q"].shape
    delay = np.empty(U); mbps = np.empty(U); waste = np.empty(U); hit = np.zeros(U, bool)
    for u in range(U):
        Rc, rtt = ep["R_click"][u], ep["rtt"][u]
        # What the network alone gives at the click.
        t_fetch = rtt + ladder_bytes / Rc
        ok = np.where(t_fetch <= d)[0]
        k_net = ok.max() if len(ok) else 0
        # What the policy prefetched: the highest rung whose chunk fits in x_i.
        x = policy(ep["q"][u], ep["B"][u], Rc * max(d - rtt, 0.0), X)
        rung = np.searchsorted(ladder_bytes, x + 1e-9, side="right") - 1   # -1 = nothing
        used = np.where(rung >= 0, ladder_bytes[np.maximum(rung, 0)], 0.0)
        jp = ep["j_pos"][u]
        kj = rung[jp] if jp >= 0 else -1
        if kj >= 0:                                       # instant start from the local chunk
            delay[u], mbps[u], hit[u] = 0.0, ladder_mbps[kj], True
            waste[u] = used.sum() - used[jp]
        else:                                             # fetch from the network
            delay[u], mbps[u] = t_fetch[k_net], ladder_mbps[k_net]
            waste[u] = used.sum()
    return dict(delay_s=delay, start_mbps=mbps, waste_bytes=waste, hit=hit,
                cost_bits=np.log2(ladder_mbps[-1] / mbps))
 
 
def run_player(ep, policy, ladder_bytes, ladder_mbps, d):
    """Prefix-prefetch player.
 
    The policy prefetches x_i bytes of the first chunk of candidate i at the
    top rung (the first x_i bytes of the file). At the click the player starts
    at the highest rung whose first chunk can be complete within the deadline
    d: the top rung only needs its missing X - x_J bytes, and lower rungs need
    their whole chunk. If no rung fits, it starts at the lowest rung, late.
 
    Returns:
        dict of per-user delay_s, start_mbps, cost_bits, waste_bytes,
        spent_bytes, full_hit (the whole top chunk was prefetched).
    """
    X = ladder_bytes[-1]
    U, K = ep["q"].shape
    delay = np.empty(U); mbps = np.empty(U); waste = np.empty(U); full = np.zeros(U, bool)
    spent = np.empty(U)
    for u in range(U):
        Rc, rtt = ep["R_click"][u], ep["rtt"][u]
        x = policy(ep["q"][u], ep["B"][u], Rc * max(d - rtt, 0.0), X)
        jp = ep["j_pos"][u]
        xj = min(x[jp], X) if jp >= 0 else 0.0
        need = ladder_bytes.astype(float).copy()          # bytes still needed per rung
        need[-1] = X - xj                                 # top rung: only the missing part
        t = np.where(need > 1e-9, rtt + need / Rc, 0.0)
        ok = np.where(t <= d + 1e-9)[0]
        k = ok.max() if len(ok) else 0
        delay[u], mbps[u] = t[k], ladder_mbps[k]
        full[u] = xj >= X - 1e-9
        spent[u] = x.sum(); waste[u] = spent[u] - xj
    return dict(delay_s=delay, start_mbps=mbps, cost_bits=np.log2(ladder_mbps[-1] / mbps),
                waste_bytes=waste, spent_bytes=spent, full_hit=full)
 
 
def summarize(res, name, extra=None):
    """Turn per-user results into one table row: mean and standard error of each metric.
 
    Args:
        res: dict of per-user arrays from one of the run_* functions.
        name: policy name for the row.
        extra: optional dict of extra columns.
    Returns:
        dict with `<metric>` (mean), `<metric>_se` (standard error), and
        delay_p95 (95th-percentile startup delay) when delays are present.
    """
    row = {"policy": name}
    for k, v in res.items():
        v = np.asarray(v, float)
        row[k] = v.mean()
        row[k + "_se"] = v.std(ddof=1) / np.sqrt(len(v))
    if "delay_s" in res:
        row["delay_p95"] = float(np.quantile(res["delay_s"], 0.95))
    if extra:
        row.update(extra)
    return row
 
 