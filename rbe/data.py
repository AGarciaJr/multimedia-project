"""Fit the recommender once and cache its held-out predictions.

Fitting the recommender takes a while, and every experiment needs the same
test-time probabilities. This module fits it once, saves the results to a
compressed .npz cache, and loads them from the cache on later runs.
"""
import os

import numpy as np

from .recommender import load_sequences, MarkovMixture, ranking_metrics, reliability


def get_recommender(data_dir, cache):
    """Return the calibrated recommender's test-time predictions.

    Steps (only on the first run; later runs just load `cache`):
      1. Load the MovieLens sequences and split them leave-one-out:
         train = all but the last two items, validation target = second-to-last,
         test target = last.
      2. Fit the Markov mixture on train, then its weights and temperature
         on validation (so the probabilities are calibrated).
      3. Predict the next item for every user from their full history
         (everything except the test item).
      4. Compute quality metrics, including a popularity-only baseline
         (lag-1 model with all weight on popularity) for comparison.
      5. Save everything to `cache`.

    Args:
        data_dir: folder containing ml-1m.txt.
        cache: path of the .npz cache file to read or write.
    Returns:
        P: (n_users, n_items+1) next-item probabilities, float32.
        tt: true next (test) item for each user.
        info: dict of summary facts and metrics (sizes, fitted weights and
              temperature, ranking metrics for the model and the popularity
              baseline, calibration table and error, mean history length).
    """
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["P"], z["tt"], z["info"].item()

    # 1. leave-one-out split
    seqs, n = load_sequences(os.path.join(data_dir, "ml-1m.txt"))
    users = sorted(seqs)
    train = [seqs[u][:-2] for u in users]
    vh, vt = [seqs[u][:-2] for u in users], np.array([seqs[u][-2] for u in users])  # validation
    th, tt = [seqs[u][:-1] for u in users], np.array([seqs[u][-1] for u in users])  # test

    # 2. fit and calibrate
    m = MarkovMixture(n).fit_counts(train)
    m.fit_weights(vh, vt)
    T, _ = m.fit_temperature(vh, vt)

    # 3. test-time predictions
    P = m.probs(th).astype(np.float32)

    # 4. popularity-only baseline and metrics
    pop = MarkovMixture(n, lags=(1,)).fit_counts(train)
    pop.w = np.r_[1.0, 0.0]
    Ppop = pop.probs(th)
    rel, ece = reliability(P, tt)
    info = dict(n_users=len(users), n_items=n, weights=m.w.tolist(), temp=T,
                metrics=ranking_metrics(P, tt), metrics_pop=ranking_metrics(Ppop, tt),
                reliability=rel.tolist(), ece=ece,
                mean_len=float(np.mean([len(seqs[u]) for u in users])))

    # 5. cache; raw (temperature 1) scores are kept for the miscalibration experiment
    S = m.raw_scores(th).astype(np.float32)
    np.savez_compressed(cache, P=P, tt=tt, info=np.array(info, dtype=object), S=S)
    return P, tt, info
