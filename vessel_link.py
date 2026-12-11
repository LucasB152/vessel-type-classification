import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from features import distance_between_2_points_km, wrap_angle

_COLS = ["length", "width", "start_latitude", "start_longitude", "end_latitude", "end_longitude", "mean_latitude", "mean_longitude",
         "cruise_speed_kn", "speed_q95_kn", "bbox_diagonal_km", "frac_heading_missing",
         "cog_first", "cog_last", "sog_first", "sog_last"]


def _with_endpoints(tracks, features):
    """compute_features() output + longitudes and speed/course at the first and last point (continuity between tracks)."""
    s = tracks.sort_values(["track_id", "t"]).groupby("track_id")
    ends = pd.DataFrame({"start_longitude": s["lon"].first(), "end_longitude": s["lon"].last(), "mean_longitude": s["lon"].mean(),
                         "cog_first": s["cog"].first(), "cog_last": s["cog"].last(),
                         "sog_first": s["sog"].first(), "sog_last": s["sog"].last()})
    return features.join(ends)


def _pairs(F):
    """Every ordered pair of distinct tracks with the same (length, width), and features comparing them."""
    d = F[_COLS].dropna(subset=["length", "width"]).reset_index()
    p = d.merge(d, on=["length", "width"], suffixes=("_a", "_b"))
    p = p[p["track_id_a"] != p["track_id_b"]].reset_index(drop=True)
    ab = distance_between_2_points_km(p["end_latitude_a"], p["end_longitude_a"], p["start_latitude_b"], p["start_longitude_b"])
    ba = distance_between_2_points_km(p["end_latitude_b"], p["end_longitude_b"], p["start_latitude_a"], p["start_longitude_a"])
    a_first = ab <= ba
    q = pd.DataFrame({
        "chain_min": np.minimum(ab, ba), "chain_max": np.maximum(ab, ba),
        "center_km": distance_between_2_points_km(p["mean_latitude_a"], p["mean_longitude_a"], p["mean_latitude_b"], p["mean_longitude_b"]),
        "d_cruise": (p["cruise_speed_kn_a"] - p["cruise_speed_kn_b"]).abs(),
        "d_q95": (p["speed_q95_kn_a"] - p["speed_q95_kn_b"]).abs(),
        "d_sog_join": np.abs(np.where(a_first, p["sog_last_a"] - p["sog_first_b"], p["sog_last_b"] - p["sog_first_a"])),
        "d_cog_join": np.abs(wrap_angle(np.where(a_first, p["cog_last_a"] - p["cog_first_b"], p["cog_last_b"] - p["cog_first_a"]))),
        "d_area": (p["bbox_diagonal_km_a"] - p["bbox_diagonal_km_b"]).abs(),
        "d_hmiss": (p["frac_heading_missing_a"] - p["frac_heading_missing_b"]).abs(),
        "length": p["length"], "width": p["width"],
        "group_size": p.groupby(["length", "width"])["track_id_a"].transform("nunique"),
    })
    return p[["track_id_a", "track_id_b"]], q


class SameVesselLinker:
    """Learns, from training tracks whose vessel_id is known, if two tracks belong to the same vessel,
    then lets the tracks of a probable same vessel vote together (they must share one label).

    Test tracks have no vessel_id, so this is how predictions get grouped by vessel there.
    """

    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def fit(self, tracks, features, vessel_ids):
        pairs, q = _pairs(_with_endpoints(tracks, features))
        same = vessel_ids.loc[pairs["track_id_a"]].values == vessel_ids.loc[pairs["track_id_b"]].values
        self.model_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(q, same)
        return self

    def smooth(self, proba, tracks, features):
        """proba: DataFrame indexed by track_id, one column per class. Returns smoothed probabilities (rows sum to 1)."""
        pairs, q = _pairs(_with_endpoints(tracks, features.loc[proba.index]))
        w = self.model_.predict_proba(q)[:, 1]
        keep = w > self.threshold
        pairs, w = pairs[keep], w[keep]
        votes = proba.loc[pairs["track_id_b"]].mul(w, axis=0).groupby(pairs["track_id_a"].values).sum()
        out = proba + votes.reindex(proba.index, fill_value=0)
        return out.div(out.sum(axis=1), axis=0)
