"""
This file contains the next-video recommender that will build recommendation
data for Recommendation-Based Encoding (RBE).

We use the MovieLens-1M watch sequences as prepared for SASRec (Kang & McAuley, 2018),
we have a one "user item" pair per line, in chronological order.

Predicts which movie a user will watch next, as a calibrated probability
distribution over the whole catalog. RBE later spends prefetch bytes in
proportion to these probabilities, so they must be honest (calibrated).

Data: MovieLens-1M watch sequences as prepared for SASRec (Kang & McAuley, 2018),
file `ml-1m.txt`, one "user item" pair per line, in time order.

Split (leave-one-out): per user, last item = test target, second-to-last =
validation target, everything earlier = training history.

Model (smoothed higher-order Markov mixture):
    s_j(h) = w_0 * pop_j + sum_k w_k * T_k[h_{-k}, j]
where T_k[i, j] is how often item j followed item i, k steps later, in training,
and pop_j is item j's overall popularity. Probabilities are q_j ∝ s_j^(1/T),
with the weights w and temperature T fitted on validation log-loss.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar


def load_sequences(path):
    """Read the MovieLens sequence file.

    Args:
        path: path to ml-1m.txt ("user item" per line, chronological).
    Returns:
        seqs: dict user_id -> list of item ids in watch order.
        n_items: largest item id (ids are 1-based).
    """
    seqs = {}
    with open(path) as fh:
        for line in fh:
            u, i = line.split()
            seqs.setdefault(int(u), []).append(int(i))
    n_items = max(max(s) for s in seqs.values())
    return seqs, n_items


class MarkovMixture:
    """Next-item model: popularity blended with lag-1..5 transition counts.

    Typical use:
        m = MarkovMixture(n_items).fit_counts(train)
        m.fit_weights(val_hist, val_targets)
        m.fit_temperature(val_hist, val_targets)
        P = m.probs(test_hist)        # (n_users, n_items+1) probabilities
    """

    def __init__(self, n_items, lags=(1, 2, 3, 4, 5), smooth=1e-3):
        """
        Args:
            n_items: number of items in the catalog.
            lags: how far back in the history to look (1 = last movie watched).
            smooth: small popularity floor so no unseen item gets probability 0.
        """
        self.n = n_items + 1          # item ids are 1-based; column 0 unused
        self.lags = lags
        self.smooth = smooth

    def fit_counts(self, train_seqs):
        """Learn transition matrices T_k and item popularity from training sequences.

        For each lag k, counts "item j came k steps after item i" and
        row-normalises, so T_k[i] is a distribution over what follows i.
        Args:
            train_seqs: list of item-id lists (training histories).
        Returns:
            self, so calls can be chained.
        """
        n = self.n
        self.T = []
        for k in self.lags:
            rows, cols = [], []
            for s in train_seqs:
                if len(s) > k:
                    rows.extend(s[:-k]); cols.extend(s[k:])      # pairs (i, item k later)
            M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
            rs = np.asarray(M.sum(1)).ravel()
            rs[rs == 0] = 1                                      # avoid divide-by-zero
            self.T.append(sp.diags(1.0 / rs) @ M)                # row-normalise
        pop = np.bincount(np.concatenate([np.asarray(s) for s in train_seqs]), minlength=n).astype(float)
        pop[0] = 0
        self.pop = pop / pop.sum()
        self.w = np.r_[0.05, np.full(len(self.lags), 1.0)]      # [w_pop, w_lag1, ...]
        self.temp = 1.0
        return self

    def raw_scores(self, histories):
        """Unnormalised mixture score s_j(h) for every user and item.

        Already-watched items get score 0 (each movie is rated once).
        Args:
            histories: list of item-id lists, one per user.
        Returns:
            Dense array of shape (n_users, n_items+1).
        """
        H = len(histories)
        S = np.tile(self.w[0] * self.pop, (H, 1))               # popularity term
        for k_idx, k in enumerate(self.lags):
            last = np.array([h[-k] if len(h) >= k else 0 for h in histories])
            S += self.w[k_idx + 1] * self.T[k_idx][last].toarray()  # lag-k transitions
        S += self.smooth * self.pop + 1e-12
        S[:, 0] = 0
        for r, h in enumerate(histories):
            S[r, h] = 0                                          # drop watched items
        return S

    def probs(self, histories, temp=None):
        """Calibrated next-item probabilities q_j ∝ s_j^(1/T).

        Args:
            histories: list of item-id lists.
            temp: temperature override; defaults to the fitted self.temp.
        Returns:
            Array (n_users, n_items+1); each row sums to 1.
        """
        S = self.raw_scores(histories)
        T = self.temp if temp is None else temp
        with np.errstate(divide="ignore"):
            L = np.where(S > 0, np.log(S) / T, -np.inf)
        L -= L.max(1, keepdims=True)                             # numerically stable softmax
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)

    def nll_bits(self, histories, targets, temp=None):
        """Average log-loss (bits) of the true next item. Lower is better."""
        P = self.probs(histories, temp)
        return float(-np.log2(P[np.arange(len(targets)), targets]).mean())

    def fit_weights(self, histories, targets, decay_grid=(0.3, 0.5, 0.7, 0.9, 1.0),
                    pop_grid=(0.01, 0.03, 0.1, 0.3, 1.0)):
        """Grid-search the mixture weights on validation log-loss.

        Lag weights decay geometrically (w_k = d^(k-1)); the popularity weight
        is searched separately. Sets self.w to the best pair.
        Returns:
            Best validation log-loss in bits.
        """
        best = (np.inf, None)
        for d in decay_grid:
            for wp in pop_grid:
                self.w = np.r_[wp, d ** np.arange(len(self.lags))]
                nll = self.nll_bits(histories, targets, temp=1.0)
                if nll < best[0]:
                    best = (nll, self.w.copy())
        self.w = best[1]
        return best[0]

    def fit_temperature(self, histories, targets):
        """Fit temperature T on validation log-loss so probabilities are calibrated.

        T > 1 flattens over-confident scores; T < 1 sharpens them.
        Returns:
            (T, validation log-loss in bits).
        """
        S = self.raw_scores(histories)
        logS = np.where(S > 0, np.log(np.maximum(S, 1e-300)), -np.inf)
        idx = np.arange(len(targets))

        def nll(T):
            L = logS / T
            L = L - L.max(1, keepdims=True)
            lse = np.log(np.exp(L).sum(1))
            return float(-(L[idx, targets] - lse).mean() / np.log(2))

        r = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
        self.temp = float(r.x)
        return self.temp, r.fun


def ranking_metrics(P, targets, ks=(1, 5, 10, 20)):
    """Standard recommender quality metrics.

    Args:
        P: (n_users, n_items+1) predicted probabilities.
        targets: true next item per user.
    Returns:
        dict with HR@k (true item in top k), NDCG@10, log-loss (bits),
        mean entropy H(q) (how spread out predictions are), mean top-1 prob.
    """
    idx = np.arange(len(targets))
    pt = P[idx, targets]
    rank = (P > pt[:, None]).sum(1)                              # 0 = ranked first
    out = {f"HR@{k}": float((rank < k).mean()) for k in ks}
    out["NDCG@10"] = float(np.where(rank < 10, 1 / np.log2(rank + 2), 0).mean())
    out["NLL (bits)"] = float(-np.log2(pt).mean())
    Hq = -(np.where(P > 0, P * np.log2(np.where(P > 0, P, 1)), 0)).sum(1)
    out["mean H(q) (bits)"] = float(Hq.mean())
    out["mean top-1 q"] = float(P.max(1).mean())
    return out


def reliability(P, targets, n_bins=10):
    """Calibration check: does predicted confidence match actual accuracy?

    Bins users by top-1 probability and compares mean confidence with how
    often the top-1 item was actually watched.
    Returns:
        rows: array of (mean confidence, accuracy, count) per bin.
        ece: expected calibration error (0 = perfectly calibrated).
    """
    conf = P.max(1)
    hit = (P.argmax(1) == targets).astype(float)
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    rows = [(conf[b == k].mean(), hit[b == k].mean(), (b == k).sum()) for k in range(n_bins) if (b == k).any()]
    ece = sum(n * abs(c - h) for c, h, n in rows) / len(targets)
    return np.array(rows), float(ece)
