"""Allocation policies and information-theoretic quantities for RBE.
 
This is the core idea of the project: given the recommender's probabilities,
how many prefetch bytes should each candidate video get?
 
Model (one decision, made while the user watches the current video):
  - N candidate next videos, with probabilities q (the recommender's estimate
    of the true, unknown probabilities p).
  - A prefetch budget B (bytes) we can spend before the user clicks.
  - A startup floor a = R_click * d: the bytes the network can still fetch
    after the click, within the startup deadline d. Prefetching more than
    X - a for one video is pointless.
  - X: the size of one first segment at the top quality rung.
 
Cost of the video J the user actually picks (in bits):
    c(x_J) = log2 X - log2(min(X, a + x_J))
It is 0 when the whole top-quality first segment is ready at the deadline, and
grows by 1 bit each time the available bytes halve. Every policy below returns
an allocation x with sum(x) <= B and 0 <= x_i <= X - a.
"""
from __future__ import annotations
 
import numpy as np
from scipy.optimize import brentq
 
 
# --------------------------------- information -------------------------------
def entropy_bits(p) -> float:
    """Shannon entropy H(p) in bits: how unpredictable the next choice is.
 
    Args:
        p: probability vector.
    Returns:
        H(p) = -sum p_i log2 p_i (zero entries are skipped).
    """
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
 
 
def kl_bits(p, q) -> float:
    """KL divergence D(p || q) in bits: the extra cost of trusting q when p is true.
 
    Args:
        p: true probabilities.
        q: the recommender's probabilities.
    Returns:
        sum p_i log2(p_i / q_i), over entries where p_i > 0.
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float((p[m] * np.log2(p[m] / q[m])).sum())
 
 
def log_cost(x_j, a, X):
    """Cost in bits of the chosen video, given the bytes prefetched for it.
 
    Args:
        x_j: bytes prefetched for the chosen video (scalar or array).
        a: startup floor (bytes the network delivers after the click in time).
        X: size of a full top-quality first segment.
    Returns:
        log2 X - log2(min(X, a + x_j)). Infinite if nothing is available.
    """
    have = np.minimum(X, a + np.asarray(x_j, float))
    with np.errstate(divide="ignore"):
        return np.log2(X) - np.log2(have)
 
 
def expected_log_cost(x, p, a, X) -> float:
    """Average cost of an allocation x when the next video follows p.
 
    Returns:
        sum_i p_i * c(x_i), in bits.
    """
    return float((np.asarray(p) * log_cost(x, a, X)).sum())
 
 
# ------------------------------ policies----------------------------------
# Every policy has the same signature: policy(q, B, a, X) -> x (bytes per candidate).
 
def no_prefetch(q, B, a, X):
    """Baseline: prefetch nothing."""
    return np.zeros_like(np.asarray(q, float))
 
 
def top_r(q, B, a, X):
    """Greedy: fill the most likely video to its cap, then the next, until B runs out (Prop. 3).
 
    Returns:
        x with whole caps (X - a) on the top items and any remainder on the next one.
    """
    q = np.asarray(q, float)
    cap = max(X - a, 0.0)
    x = np.zeros_like(q)
    left = B
    for i in np.argsort(-q):              # most likely first
        if left <= 0 or q[i] <= 0:
            break
        take = min(cap, left)
        x[i] = take
        left -= take
    return x
 
 
def top_k_fixed(k, network_aware=False):
    """Make the classic baseline: prefetch exactly the top-k videos.
 
    Each gets its cap if the budget allows, otherwise B is split evenly.
    The classic version [Krishnan & Sitaraman] ignores the network and
    prefetches the whole first segment (cap X). With network_aware=True the
    cap is X - a, so nothing is prefetched when the network alone is fast
    enough to deliver the segment in time.
 
    Args:
        k: how many top videos to prefetch.
        network_aware: use cap X - a instead of X.
    Returns:
        A policy function f(q, B, a, X).
    """
    def f(q, B, a, X):
        q = np.asarray(q, float)
        cap = max(X - a, 0.0) if network_aware else X
        x = np.zeros_like(q)
        ids = np.argsort(-q)[:k]
        x[ids] = min(cap, B / k)
        return x
    f.__name__ = f"top{k}" + ("_aware" if network_aware else "")
    return f
 
 
def proportional(q, B, a, X):
    """Spend bytes in proportion to probability: x_i = B * q_i, capped at X - a.
 
    When a video hits its cap, the leftover bytes are shared again, in
    proportion, among the videos that are still below their cap.
    """
    q = np.asarray(q, float)
    cap = max(X - a, 0.0)
    x = np.zeros_like(q)
    free = q > 0                           # videos that can still take bytes
    left = B
    for _ in range(len(q)):
        if left <= 1e-12 or not free.any():
            break
        share = left * q * free / q[free].sum()
        over = (x + share >= cap) & free
        if not over.any():
            x += share
            break
        x[over] = cap                      # these are full; redistribute the rest
        free &= ~over
        left = B - x.sum()
    return np.minimum(x, cap)
 
 
def water_fill(q, B, a, X):
    """The optimal allocation for expected log cost (Theorem 2).
 
    x_i = clip(q_i / nu - a, 0, X - a), with the "water level" nu chosen so
    that sum(x) = B. Likely videos get more; videos with q_i / nu < a get
    nothing, because the network alone already covers them as well as it's
    worth.
    """
    q = np.asarray(q, float)
    cap = max(X - a, 0.0)
    if cap <= 0 or B <= 0:                 # nothing to gain, or nothing to spend
        return np.zeros_like(q)
    if (q > 0).sum() * cap <= B:           # enough budget to fill every candidate
        return np.where(q > 0, cap, 0.0)
    if a <= 0:                             # no floor: water-filling equals proportional
        return proportional(q, B, a, X)
    alloc = lambda nu: np.clip(q / nu - a, 0.0, cap)
    # Bracket nu, then solve sum(alloc(nu)) = B with a root finder.
    lo = q[q > 0].min() / X * 0.999
    hi = q.max() / a * 1.001
    nu = brentq(lambda nu: alloc(nu).sum() - B, lo, hi, xtol=1e-15, rtol=1e-12, maxiter=500)
    return alloc(nu)
 
 
def waste_priced(lam):
    """Make a water-filling policy that also charges for wasted bytes (Prop. 4).
 
    x_i = clip(q_i / (nu + lam (1 - q_i)) - a, 0, X - a), nu >= 0.
    Bytes spent on a video the user doesn't pick are wasted (data cost, CDN
    load). lam is the price of wasting one full segment X, in bits of
    utility; the cost minimized is sum_i q_i c(x_i) + lam * E[waste] / X.
    Larger lam means less speculative prefetching, and the budget may go unspent.
 
    Args:
        lam: waste price (0 gives plain water-filling).
    Returns:
        A policy function f(q, B, a, X).
    """
    def f(q, B, a, X):
        q = np.asarray(q, float)
        cap = max(X - a, 0.0)
        if lam == 0:
            return water_fill(q, B, a, X)
        if cap <= 0:
            return np.zeros_like(q)
        lam_nat = lam * np.log(2) / X        # price per byte, in nats
        a_ = max(a, 1e-9 * X)                # avoid dividing by zero
        alloc = lambda nu: np.clip(q / (nu + lam_nat * (1 - q)) - a_, 0.0, cap)
        if alloc(0.0).sum() <= B:            # budget isn't binding: stop where waste outweighs gain
            return alloc(0.0)
        hi = q.max() / a_ + 1.0
        nu = brentq(lambda nu: alloc(nu).sum() - B, 0.0, hi, xtol=1e-18, rtol=1e-12, maxiter=500)
        return alloc(nu)
    f.__name__ = f"waste_priced_{lam:g}"
    return f
 
 
# The policies compared in the experiments, by display name.
POLICIES = {
    "no prefetch": no_prefetch,
    "top-1": top_k_fixed(1),
    "top-3": top_k_fixed(3),
    "top-r (greedy)": top_r,
    "proportional": proportional,
    "water-filling": water_fill,
}
 
 
def with_budget(policy, m):
    """Wrap a policy so its budget never exceeds m first segments (m * X bytes)."""
    def f(q, B, a, X):
        return policy(q, min(B, m * X), a, X)
    f.__name__ = f"{getattr(policy, '__name__', 'policy')}_B{m:g}"
    return f
 