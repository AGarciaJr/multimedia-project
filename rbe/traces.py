"""Network traces and bitrate ladder for Recommendation-Based Encoding (RBE).

The recommender says which video is likely next. This module says how fast
the network is and how big each quality level is, so we can work out what a
prefetch actually costs and whether it arrives in time.

Data: one day of the Puffer data release (Yan et al., NSDI 2020), a live TV
streaming service that logged every video chunk it sent.
  - video_sent_<day>.csv: one row per chunk sent. A stream is identified by
    (session_id, index). Columns used: `size` (bytes), `delivery_rate`
    (TCP's throughput estimate, bytes/s), `min_rtt` (microseconds).
  - video_size_<day>.csv: the size of every encoded chunk at every quality
    level ("rung" of the bitrate ladder).

Each chunk is 180180 / 90000 = 2.002 seconds of video.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHUNK_S = 2.002  # seconds of video per chunk


def ladder(video_size_csv):
    """Build the bitrate ladder: one typical chunk size per quality level.

    Args:
        video_size_csv: path to video_size.csv.
    Returns:
        DataFrame with one row per rung, lowest quality first:
          format       the rung's name (resolution and encoder setting),
          chunk_bytes  median size of one 2 s chunk at that rung,
          mbps         the matching bitrate in megabits per second.
    """
    sz = pd.read_csv(video_size_csv, usecols=["format", "size"], engine="pyarrow")
    # Median, not mean: chunk sizes vary a lot with scene content.
    lad = sz.groupby("format")["size"].median().sort_values()
    return pd.DataFrame({"format": lad.index, "chunk_bytes": lad.values,
                         "mbps": lad.values * 8 / CHUNK_S / 1e6}).reset_index(drop=True)


def stream_table(video_sent_csv, min_chunks=10):
    """Summarize each viewing stream's network conditions as one row.

    Args:
        video_sent_csv: path to video_sent.csv (large, about 2 GB).
        min_chunks: drop streams shorter than this many chunks (too short
            to say anything reliable about their network).
    Returns:
        DataFrame, one row per stream:
          n_chunks  chunks sent,
          R         typical throughput while playing (median, bytes/s),
          R_click   throughput at startup, from the first chunk (bytes/s);
                    this is what a user gets right after clicking a video,
                    the moment prefetching is meant to help,
          r_play    bitrate the stream actually played at (bytes/s),
          rtt_s     typical round-trip time (seconds).
    """
    vs = pd.read_csv(video_sent_csv, engine="pyarrow",
                     usecols=["time (ns GMT)", "session_id", "index", "size", "min_rtt", "delivery_rate"])
    # Put each stream's chunks in the order they were sent, so .first() is the startup chunk.
    vs = vs.sort_values(["session_id", "index", "time (ns GMT)"])
    g = vs.groupby(["session_id", "index"], sort=False)
    st = pd.DataFrame({
        "n_chunks": g.size(),
        "R": g["delivery_rate"].median(),
        "R_click": g["delivery_rate"].first(),
        "r_play": g["size"].median() / CHUNK_S,
        "rtt_s": g["min_rtt"].median() / 1e6,          # microseconds -> seconds
    }).reset_index()
    # Keep streams long enough to trust, with a valid throughput measurement.
    st = st[(st.n_chunks >= min_chunks) & (st.R > 0) & (st.R_click > 0)]
    return st.reset_index(drop=True)
